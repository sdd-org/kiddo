use super::*;
use crate::leaf_strategy::VecOfArrays;
#[cfg(feature = "rkyv_08")]
use crate::traits::kd_tree::{KdTreeAccessor, StemLeafResolution};
use crate::{Donnelly, Eytzinger, SquaredEuclidean};
use std::num::NonZeroUsize;

type Tree<SS> = KdTree<f64, u32, SS, VecOfArrays<f64, u32, 2, 4>, 2, 4>;

fn entries(count: u32) -> Vec<(u32, [f64; 2])> {
    (0..count).map(|i| (i, [f64::from(i); 2])).collect()
}

fn assert_pristine<SS: StemStrategy>(tree: &Tree<SS>, depth: usize, leaves: usize) {
    assert_eq!(
        tree.stem_leaf_resolution,
        OwnedStemLeafResolution::Pristine {
            stems_depth: depth,
            leaf_count: leaves,
        }
    );
}

fn assert_contents<SS: StemStrategy>(tree: &Tree<SS>, entries: &[(u32, [f64; 2])]) {
    let mut expected = entries.to_vec();
    expected.sort_unstable_by_key(|e| e.0);
    let mut actual: Vec<_> = tree.iter().collect();
    actual.sort_unstable_by_key(|e| e.0);
    assert_eq!(actual, expected);
    assert_eq!(tree.size(), entries.len());
    for query in [[-100.; 2], [0.25; 2], [3.25; 2], [100.; 2]] {
        let mut expected_distances: Vec<_> = entries
            .iter()
            .map(|&(item, p)| {
                (
                    item,
                    p.iter()
                        .zip(query)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>(),
                )
            })
            .collect();
        let mut actual: Vec<_> = tree
            .query(&query)
            .within::<SquaredEuclidean<f64>>(f64::INFINITY)
            .execute()
            .into_iter()
            .map(|r| (r.item, r.distance))
            .collect();
        actual.sort_unstable_by_key(|e| e.0);
        let mut expected_by_item = expected_distances.clone();
        expected_by_item.sort_unstable_by_key(|e| e.0);
        assert_eq!(actual, expected_by_item);
        if entries.is_empty() {
            continue;
        }
        expected_distances.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        let nearest = tree
            .query(&query)
            .nearest_one::<SquaredEuclidean<f64>>()
            .execute();
        assert_eq!(nearest.distance, expected_distances[0].1);
        assert!(expected_distances.contains(&(nearest.item, nearest.distance)));
        let nearest = tree
            .query(&query)
            .nearest_n::<SquaredEuclidean<f64>>(NonZeroUsize::new(3).unwrap())
            .execute();
        assert_eq!(
            nearest.iter().map(|r| r.distance).collect::<Vec<_>>(),
            expected_distances
                .iter()
                .take(3)
                .map(|e| e.1)
                .collect::<Vec<_>>()
        );
    }
}

fn empty_and_regular<SS: StemStrategy>() {
    for mut tree in [
        Tree::<SS>::default(),
        Tree::<SS>::new_from_entries(&[]).unwrap(),
    ] {
        assert_pristine(&tree, 0, 1);
        assert_contents(&tree, &[]);
        tree.add(&[1.; 2], 1).unwrap();
        assert_pristine(&tree, 0, 1);
        tree.remove(&[1.; 2], 1);
        assert_pristine(&tree, 0, 1);
        assert_contents(&tree, &[]);
    }
    for source in [entries(1), entries(4), entries(8), entries(16), entries(32)] {
        let tree = Tree::<SS>::new_from_entries(&source).unwrap();
        let depth = source.len().div_ceil(4).next_power_of_two().ilog2() as usize;
        assert_pristine(&tree, depth, source.len().div_ceil(4));
        assert_contents(&tree, &source);
    }
}

#[test]
fn pristine_initial_layouts_across_stem_strategies() {
    empty_and_regular::<Eytzinger>();
    empty_and_regular::<Donnelly<3>>();
    empty_and_regular::<Donnelly<4>>();
}

fn spare_capacity<SS: StemStrategy>() {
    let mut source = entries(8);
    let mut tree = Tree::<SS>::builder()
        .with_load_factor(0.5)
        .build_from_entries(&source)
        .unwrap();
    assert_pristine(&tree, 2, 4);
    tree.add(&[0.25; 2], 8).unwrap();
    source.push((8, [0.25; 2]));
    assert_pristine(&tree, 2, 4);
    tree.remove(&[0.; 2], 0);
    source.retain(|e| e.0 != 0);
    tree.replace_item(&[0.25; 2], 8, 80).unwrap();
    source.last_mut().unwrap().0 = 80;
    assert_pristine(&tree, 2, 4);
    assert_contents(&tree, &source);
}

#[test]
fn pristine_survives_in_leaf_mutations_with_load_factor() {
    spare_capacity::<Eytzinger>();
    spare_capacity::<Donnelly<3>>();
    spare_capacity::<Donnelly<4>>();
}

fn split_transitions<SS: StemStrategy>() {
    let mut source = entries(4);
    let mut tree = Tree::<SS>::new_from_entries(&source).unwrap();
    tree.add(&[4.; 2], 4).unwrap();
    source.push((4, [4.; 2]));
    assert!(matches!(
        tree.stem_leaf_resolution,
        OwnedStemLeafResolution::Mapped { .. }
    ));
    assert_contents(&tree, &source);
    tree.add(&[5.; 2], 5).unwrap();
    source.push((5, [5.; 2]));
    tree.add(&[6.; 2], 6).unwrap();
    source.push((6, [6.; 2]));
    assert!(matches!(
        tree.stem_leaf_resolution,
        OwnedStemLeafResolution::Mapped { .. }
    ));
    assert_contents(&tree, &source);
    for i in 7..40 {
        tree.add(&[f64::from(i); 2], i).unwrap();
        source.push((i, [f64::from(i); 2]));
        assert_contents(&tree, &source);
    }
}

#[test]
fn pristine_downgrades_on_first_successful_split() {
    split_transitions::<Eytzinger>();
    split_transitions::<Donnelly<3>>();
    split_transitions::<Donnelly<4>>();
}

fn bulk_split_transition<SS: StemStrategy>() {
    // Exercise map creation across Donnelly block boundaries, with untouched
    // leaves on both sides of the split retaining their original indices.
    for inserted in [-1., 10.5, 32.] {
        let mut source = entries(32);
        let mut tree = Tree::<SS>::new_from_entries(&source).unwrap();
        assert_pristine(&tree, 3, 8);
        tree.add(&[inserted; 2], 32).unwrap();
        source.push((32, [inserted; 2]));
        assert!(matches!(
            tree.stem_leaf_resolution,
            OwnedStemLeafResolution::Mapped { .. }
        ));
        assert_contents(&tree, &source);
        for &(item, point) in &source {
            assert_eq!(
                tree.query(&point)
                    .nearest_one::<SquaredEuclidean<f64>>()
                    .execute()
                    .item,
                item
            );
        }
        tree.remove(&[inserted; 2], 32);
        source.pop();
        assert_contents(&tree, &source);
    }
}

#[test]
fn pristine_bulk_split_preserves_all_leaf_mappings() {
    bulk_split_transition::<Eytzinger>();
    bulk_split_transition::<Donnelly<3>>();
    bulk_split_transition::<Donnelly<4>>();
}

#[test]
fn regular_rebuild_restores_pristine_resolution() {
    let mut source = entries(12);
    let mut tree = Tree::<Eytzinger>::new_from_entries(&source).unwrap();
    assert!(!tree.stem_leaf_resolution.uses_arithmetic());
    tree.rebuild_with_added_entry(&[12.; 2], 12).unwrap();
    source.push((12, [12.; 2]));
    assert_pristine(&tree, 2, 4);
    assert_contents(&tree, &source);
}

#[test]
fn pristine_failed_split_keeps_resolution_and_remains_usable() {
    let mut source: Vec<_> = (0..4).map(|i| (i, [0.; 2])).collect();
    let mut tree = Tree::<Eytzinger>::new_from_entries(&source).unwrap();
    assert!(matches!(
        tree.add(&[0.; 2], 4),
        Err(ConstructionError::UnsplittableBucket { .. })
    ));
    assert_pristine(&tree, 0, 1);
    assert_contents(&tree, &source);
    tree.remove(&[0.; 2], 0);
    source.retain(|e| e.0 != 0);
    tree.add(&[1.; 2], 4).unwrap();
    source.push((4, [1.; 2]));
    assert_pristine(&tree, 0, 1);
    assert_contents(&tree, &source);
}

fn irregular_layout<SS: StemStrategy>() {
    let mut source = entries(12);
    let mut tree = Tree::<SS>::new_from_entries(&source).unwrap();
    assert!(matches!(
        tree.stem_leaf_resolution,
        OwnedStemLeafResolution::Mapped { .. }
    ));
    for i in 12..20 {
        tree.add(&[f64::from(i); 2], i).unwrap();
        source.push((i, [f64::from(i); 2]));
    }
    assert_contents(&tree, &source);
}

#[test]
fn irregular_bulk_layouts_still_start_mapped() {
    irregular_layout::<Eytzinger>();
    irregular_layout::<Donnelly<3>>();
    irregular_layout::<Donnelly<4>>();
}

#[test]
fn pristine_bulk_builds_cover_partial_buckets_and_parallel_policies() {
    for count in 0..65 {
        let source = entries(count);
        let serial = Tree::<Eytzinger>::builder()
            .with_serial_construction()
            .build_from_entries(&source)
            .unwrap();
        assert_contents(&serial, &source);
        #[cfg(feature = "multi-threaded")]
        {
            let parallel = Tree::<Eytzinger>::builder()
                .with_parallel_construction()
                .build_from_entries(&source)
                .unwrap();
            assert_eq!(serial.stem_leaf_resolution, parallel.stem_leaf_resolution);
            assert_contents(&parallel, &source);
        }
    }
}

#[cfg(feature = "serde")]
#[test]
fn pristine_and_mapped_serde_round_trips_remain_mutable() {
    let mut source = entries(16);
    let original = Tree::<Eytzinger>::new_from_entries(&source).unwrap();
    assert_pristine(&original, 2, 4);
    let bytes = postcard::to_allocvec(&original).unwrap();
    let mut tree: Tree<Eytzinger> = postcard::from_bytes(&bytes).unwrap();
    assert_pristine(&tree, 2, 4);
    tree.add(&[16.; 2], 16).unwrap();
    source.push((16, [16.; 2]));
    assert!(matches!(
        tree.stem_leaf_resolution,
        OwnedStemLeafResolution::Mapped { .. }
    ));
    let bytes = postcard::to_allocvec(&tree).unwrap();
    let mut restored: Tree<Eytzinger> = postcard::from_bytes(&bytes).unwrap();
    restored.add(&[17.; 2], 17).unwrap();
    source.push((17, [17.; 2]));
    assert_contents(&restored, &source);
}

#[cfg(feature = "rkyv_08")]
#[test]
fn archived_pristine_queries_cover_inline_and_multi_leaf_trees() {
    for count in [0, 1, 8, 16] {
        let source = entries(count);
        let tree = Tree::<Eytzinger>::new_from_entries(&source).unwrap();
        let bytes = rkyv_08::api::high::to_bytes_in::<_, rkyv_08::rancor::Error>(
            &tree,
            rkyv_08::util::AlignedVec::<{ CACHELINE_ALIGN }>::new(),
        )
        .unwrap();
        let archived =
            rkyv_08::access::<rkyv_08::Archived<Tree<Eytzinger>>, rkyv_08::rancor::Error>(&bytes)
                .unwrap();
        assert!(archived.stem_leaf_resolution().uses_arithmetic());
        assert_eq!(
            archived.iter().collect::<Vec<_>>(),
            tree.iter().collect::<Vec<_>>()
        );
        if count != 0 {
            assert_eq!(
                archived
                    .query(&[0.25; 2])
                    .nearest_one::<SquaredEuclidean<f64>>()
                    .execute()
                    .item,
                0
            );
        }
    }
}
