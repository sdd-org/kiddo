use crate::leaf_view::LeafView;
use crate::traits::leaf_strategy::{BucketLimitType, ConstructibleLeafStrategy, LeafProjection};
use crate::{Axis, Content, Immutable, LeafStrategy, StemStrategy};

/// A leaf storage strategy using vectors of fixed-size arrays with a shared
/// overflow pool.
///
/// Each leaf is a standalone `LeafNode` containing `K` fixed-capacity coordinate
/// arrays, one fixed-capacity item array, a logical `size` and an optional
/// overflow start offset.
///
/// This layout is immutable, with soft buckets.
///
/// Memory layout:
///
/// ```text
/// leaves: Vec<LeafNode>
/// overflow_points: [Vec<A>; K],
/// overflow_items: Vec<T>,
///
/// leaves[0]
///   content_points[0] = [ x00 x01 x02  ..  .. ]
///   content_points[1] = [ y00 y01 y02  ..  .. ]
///   content_points[2] = [ z00 z01 z02  ..  .. ]
///   content_items    = [ i00 i01 i02  ..  .. ]
///   size = 3
///   overflow_index = 0
///
/// leaves[1]
///   content_points[0] = [ x10 x11 .. .. .. ]
///   content_points[1] = [ y10 y11 .. .. .. ]
///   content_points[2] = [ z10 z11 .. .. .. ]
///   content_items    = [ i10 i11 .. .. .. ]
///   size = 2
///   overflow_index = 0
/// ```
///
/// The first `B` entries remain inline; additional entries occupy a contiguous
/// range in the shared overflow pool. Leaf sizes and pool lengths are limited
/// to `u32::MAX` entries.
///
/// Access leaves through [`LeafStrategy::leaf_views`]; the single contiguous
/// [`LeafStrategy::leaf_view`] projection is unsupported for this strategy.
/// Construction panics if a leaf or the overflow pool exceeds `u32::MAX` entries.
#[cfg_attr(
    feature = "rkyv_08",
    derive(rkyv_08::Archive, rkyv_08::Serialize, rkyv_08::Deserialize)
)]
#[cfg_attr(feature = "rkyv_08", rkyv(crate = rkyv_08))]
#[cfg_attr(feature = "rkyv_08", rkyv(attr(allow(missing_docs))))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "A: serde::Serialize, T: serde::Serialize",
        deserialize = "A: serde::Deserialize<'de> + Copy + Default, T: serde::Deserialize<'de> + Copy + Default"
    ))
)]
pub struct VecOfArrayStructsWithOverflow<A, T, const K: usize, const B: usize> {
    leaves: Vec<LeafNode<A, T, K, B>>,
    #[cfg_attr(feature = "serde", serde(with = "crate::custom_serde::array_of_vecs"))]
    overflow_points: [Vec<A>; K],
    overflow_items: Vec<T>,
    size: usize,
}

impl<A, T, const K: usize, const B: usize> std::fmt::Debug
    for VecOfArrayStructsWithOverflow<A, T, K, B>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VecOfArrayStructsWithOverflow")
            .field("dimensions", &K)
            .field("bucket_size", &B)
            .field("size", &self.size)
            .field("leaf_count", &self.leaves.len())
            .field("overflows_count", &self.overflow_items.len())
            .finish()
    }
}

#[cfg(feature = "rkyv_08")]
impl<A, T, const K: usize, const B: usize> std::fmt::Debug
    for ArchivedVecOfArrayStructsWithOverflow<A, T, K, B>
where
    A: rkyv_08::Archive,
    T: rkyv_08::Archive,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArchivedVecOfArrayStructsWithOverflow")
            .field("dimensions", &K)
            .field("bucket_size", &B)
            .field("size", &self.size)
            .field("leaf_count", &self.leaves.len())
            .finish()
    }
}

/// A single leaf node storing up to `B` points internally, with optional overflow
/// indices into a shared overflow pool.
///
/// Layout within one leaf:
///
/// ```text
/// content_points: [[A; B]; K]
///
/// dim 0 -> [ x0 x1 x2 ... ]
/// dim 1 -> [ y0 y1 y2 ... ]
/// dim 2 -> [ z0 z1 z2 ... ]
///
/// content_items: [ i0 i1 i2 ... ]
/// size: sum of number of items in leaf plus overflow items, if any
/// overflow_index: index into overflow pool. Only valid if size > B
///
/// ```
#[cfg_attr(
    feature = "rkyv_08",
    derive(rkyv_08::Archive, rkyv_08::Serialize, rkyv_08::Deserialize)
)]
#[cfg_attr(feature = "rkyv_08", rkyv(crate = rkyv_08))]
#[cfg_attr(feature = "rkyv_08", rkyv(attr(allow(missing_docs))))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "A: serde::Serialize, T: serde::Serialize",
        deserialize = "A: serde::Deserialize<'de> + Copy + Default, T: serde::Deserialize<'de> + Copy + Default"
    ))
)]
#[allow(missing_docs)]
#[derive(Clone, Debug, PartialEq)]
pub struct LeafNode<A, T, const K: usize, const B: usize> {
    /// Point coordinates organized by dimension
    #[cfg_attr(
        feature = "serde",
        serde(with = "crate::custom_serde::array_of_arrays")
    )]
    content_points: [[A; B]; K],

    /// Items associated with each point
    #[cfg_attr(feature = "serde", serde(with = "crate::custom_serde::array"))]
    content_items: [T; B],

    /// Number of points currently stored. Includes base items plus overflow items, if any
    size: u32,

    /// index into the overflow pool of this leaf's overflow points, if required
    /// Invalid if size <= B
    overflow_index: u32,
}

impl<AX, T, SS, const K: usize, const B: usize> LeafStrategy<AX, T, SS, K, B>
    for VecOfArrayStructsWithOverflow<AX, T, K, B>
where
    AX: Axis<Coord = AX>,
    T: Content,
    SS: StemStrategy,
{
    type Num = AX;
    type Mutability = Immutable;

    const BUCKET_LIMIT_TYPE: BucketLimitType = BucketLimitType::Soft;

    const LEAF_PROJECTION: LeafProjection = LeafProjection::LeafView;

    fn size(&self) -> usize {
        self.size
    }

    fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    fn leaf_len(&self, leaf_idx: usize) -> usize {
        self.leaves[leaf_idx].size as usize
    }

    fn leaf_view(&self, _leaf_idx: usize) -> LeafView<'_, AX, T, K, B> {
        unimplemented!("segmented leaf storage requires leaf_views()")
    }

    #[inline]
    fn leaf_views(&self, leaf_idx: usize) -> impl Iterator<Item = LeafView<'_, AX, T, K, B>> {
        let leaf = &self.leaves[leaf_idx];

        let inline_len = (leaf.size as usize).min(B);
        let base_points: [&[AX]; K] =
            array_init::array_init(|i| &leaf.content_points[i].as_slice()[..inline_len]);
        let base_items = &leaf.content_items[..inline_len];

        let base_view = LeafView::new(base_points, base_items);

        let overflow_view = if leaf.size as usize > B {
            let overflow_range = leaf.overflow_index as usize
                ..(leaf.overflow_index as usize + (leaf.size as usize - B));
            let overflow_points: [&[AX]; K] = array_init::array_init(|i| {
                &self.overflow_points[i].as_slice()[overflow_range.clone()]
            });
            let overflow_items = &self.overflow_items[overflow_range.clone()];
            Some(LeafView::new(overflow_points, overflow_items))
        } else {
            None
        };

        std::iter::once(base_view).chain(overflow_view)
    }

    fn replace_item_in_leaf(
        &mut self,
        leaf_idx: usize,
        point: &[AX; K],
        old_item: T,
        new_item: T,
    ) -> bool
    where
        T: PartialEq,
    {
        let leaf = &mut self.leaves[leaf_idx];

        for item_idx in 0..(leaf.size as usize).min(B) {
            let point_matches = (0..K).all(|dim| leaf.content_points[dim][item_idx] == point[dim]);
            if point_matches && leaf.content_items[item_idx] == old_item {
                leaf.content_items[item_idx] = new_item;
                return true;
            }
        }

        if leaf.size as usize > B {
            for overflow_idx in (leaf.overflow_index as usize)
                ..(leaf.overflow_index as usize + (leaf.size as usize - B))
            {
                let point_matches =
                    (0..K).all(|dim| self.overflow_points[dim][overflow_idx] == point[dim]);
                if point_matches && self.overflow_items[overflow_idx] == old_item {
                    self.overflow_items[overflow_idx] = new_item;
                    return true;
                }
            }
        }

        false
    }
}

#[cfg(feature = "rkyv_08")]
impl<AX, T, SS, const K: usize, const B: usize> LeafStrategy<AX, T, SS, K, B>
    for ArchivedVecOfArrayStructsWithOverflow<AX, T, K, B>
where
    AX: rkyv_08::Archive + Axis<Coord = AX>,
    T: rkyv_08::Archive + Content,
    SS: StemStrategy,
{
    type Num = AX;
    type Mutability = Immutable;

    const BUCKET_LIMIT_TYPE: BucketLimitType = BucketLimitType::Soft;
    const LEAF_PROJECTION: LeafProjection = LeafProjection::LeafView;

    fn size(&self) -> usize {
        self.size.to_native() as usize
    }

    fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    fn leaf_len(&self, leaf_idx: usize) -> usize {
        self.leaves[leaf_idx].size.to_native() as usize
    }

    fn leaf_view(&self, _leaf_idx: usize) -> LeafView<'_, AX, T, K, B> {
        unimplemented!("segmented leaf storage requires leaf_views()")
    }

    #[inline]
    fn leaf_views(&self, leaf_idx: usize) -> impl Iterator<Item = LeafView<'_, AX, T, K, B>> {
        let leaf = &self.leaves[leaf_idx];
        let leaf_len = leaf.size.to_native() as usize;
        let overflow_index = leaf.overflow_index.to_native() as usize;
        let inline_len = leaf_len.min(B);

        let base_points: [&[AX]; K] = array_init::array_init(|i| {
            crate::rkyv::utils::transform_slice::<AX, _>(
                leaf.content_points[i].as_slice().get(..inline_len).unwrap(),
            )
        });
        let base_items = crate::rkyv::utils::transform_slice::<T, _>(
            leaf.content_items.as_slice().get(..inline_len).unwrap(),
        );

        let base_view = LeafView::new(base_points, base_items);

        let overflow_view = if leaf_len > B {
            let overflow_range = overflow_index..(overflow_index + (leaf_len - B));
            let overflow_points: [&[AX]; K] = array_init::array_init(|i| {
                crate::rkyv::utils::transform_slice::<AX, _>(
                    &self.overflow_points[i].as_slice()[overflow_range.clone()],
                )
            });
            let overflow_items = crate::rkyv::utils::transform_slice::<T, _>(
                &self.overflow_items[overflow_range.clone()],
            );
            Some(LeafView::new(overflow_points, overflow_items))
        } else {
            None
        };

        std::iter::once(base_view).chain(overflow_view)
    }
}

impl<AX, T, const K: usize, const B: usize> VecOfArrayStructsWithOverflow<AX, T, K, B>
where
    AX: Axis<Coord = AX>,
    T: Content,
{
    // Keep the same minimum bucket size as VecOfArrays.
    const _VALID_B: () = {
        assert!(
            B > 1,
            "Bucket size must be at least 2 with VecOfArrayStructsWithOverflow leaf strategy"
        );
    };

    // Validate metadata before changing any storage. `append_leaf` cannot return
    // a construction error, so unsupported sizes fail with an explicit panic.
    fn checked_leaf_metadata(leaf_len: usize, overflow_pool_len: usize) -> (u32, u32) {
        let size = u32::try_from(leaf_len).expect("Leaf size exceeds u32::MAX");
        let overflow_len = leaf_len.saturating_sub(B);
        if overflow_len == 0 {
            return (size, 0);
        }
        let pool_end = overflow_pool_len
            .checked_add(overflow_len)
            .expect("Overflow pool length exceeds u32::MAX");
        u32::try_from(pool_end).expect("Overflow pool length exceeds u32::MAX");
        let overflow_start =
            u32::try_from(overflow_pool_len).expect("Overflow pool offset exceeds u32::MAX");
        (size, overflow_start)
    }

    fn new(
        leaves: Vec<LeafNode<AX, T, K, B>>,
        size: usize,
        overflow_points: [Vec<AX>; K],
        overflow_items: Vec<T>,
    ) -> Self {
        #[allow(clippy::let_unit_value)]
        let _ = Self::_VALID_B;

        Self {
            leaves,
            size,
            overflow_points,
            overflow_items,
        }
    }
}

impl<AX, T, SS, const K: usize, const B: usize> ConstructibleLeafStrategy<AX, T, SS, K, B>
    for VecOfArrayStructsWithOverflow<AX, T, K, B>
where
    AX: Axis<Coord = AX>,
    T: Content,
    SS: StemStrategy,
{
    fn new_with_capacity(capacity: usize) -> Self {
        let overflow_points: [Vec<AX>; K] = array_init::array_init(|_| Vec::new());
        Self::new(
            Vec::with_capacity(capacity / B + 1),
            0,
            overflow_points,
            Vec::new(),
        )
    }

    fn new_with_empty_leaf() -> Self {
        let overflow_points = array_init::array_init(|_| Vec::new());
        let mut result = Self::new(Vec::new(), 0, overflow_points, Vec::new());

        let leaf = LeafNode {
            content_points: [[AX::zero(); B]; K],
            content_items: [T::default(); B],
            size: 0,
            overflow_index: Default::default(),
        };

        result.leaves.push(leaf);

        result
    }

    fn append_leaf(&mut self, leaf_points: &[&[AX]; K], leaf_items: &[T]) {
        let leaf_len = leaf_items.len();
        let (size, overflow_index) =
            Self::checked_leaf_metadata(leaf_len, self.overflow_items.len());

        // Sanity: all dims should have the same length
        debug_assert!(leaf_points.iter().all(|p| p.len() == leaf_len));

        // Initialize fixed-size storage with defaults
        let mut content_points: [[AX; B]; K] = array_init::array_init(|_| [AX::zero(); B]);
        let mut content_items: [T; B] = [T::default(); B];

        // Copy the actual data into the first `leaf_len` slots
        for i in 0..leaf_len.min(B) {
            for dim in 0..K {
                content_points[dim][i] = leaf_points[dim][i];
            }
            content_items[i] = leaf_items[i];
        }

        if leaf_len > B {
            // insert the overflow points into the overflow pool
            for i in B..leaf_len {
                for dim in 0..K {
                    self.overflow_points[dim].push(leaf_points[dim][i]);
                }
                self.overflow_items.push(leaf_items[i]);
            }
        }

        self.leaves.push(LeafNode {
            content_points,
            content_items,
            size,
            overflow_index,
        });

        self.size += leaf_len;
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::dist::SquaredEuclidean;
    use crate::kd_tree::{KdTree, KdTreeAccessor, OwnedStemLeafResolution};
    use crate::Eytzinger;
    use fixed::{types::extra::U8, FixedU16};
    use std::num::NonZeroUsize;

    type Leaves = VecOfArrayStructsWithOverflow<f32, u32, 2, 4>;
    type Tree = KdTree<f32, u32, Eytzinger, Leaves, 2, 4>;

    fn empty_leaves() -> Leaves {
        <Leaves as ConstructibleLeafStrategy<f32, u32, Eytzinger, 2, 4>>::new_with_capacity(0)
    }

    fn append(leaves: &mut Leaves, entries: &[(u32, [f32; 2])]) {
        let points: [Vec<f32>; 2] =
            std::array::from_fn(|d| entries.iter().map(|e| e.1[d]).collect());
        let items: Vec<_> = entries.iter().map(|e| e.0).collect();
        <Leaves as ConstructibleLeafStrategy<f32, u32, Eytzinger, 2, 4>>::append_leaf(
            leaves,
            &points.each_ref().map(Vec::as_slice),
            &items,
        );
    }

    fn collect_leaf<LS: LeafStrategy<f32, u32, Eytzinger, 2, 4>>(
        leaves: &LS,
        leaf_idx: usize,
    ) -> Vec<(u32, [f32; 2])> {
        leaves
            .leaf_views(leaf_idx)
            .flat_map(|view| {
                let (points, items) = view.into_parts();
                items
                    .iter()
                    .enumerate()
                    .map(move |(i, &item)| (item, [points[0][i], points[1][i]]))
            })
            .collect()
    }

    fn entries() -> Vec<(u32, [f32; 2])> {
        vec![
            (50, [0., 0.1]),
            (40, [0., 0.2]),
            (30, [0., 0.3]),
            (20, [0., 0.4]),
            (10, [0., 0.95]),
        ]
    }

    fn overflow_tree() -> Tree {
        let tree = Tree::new_from_entries(&entries()).unwrap();
        assert_eq!(
            <Leaves as LeafStrategy<f32, u32, Eytzinger, 2, 4>>::leaf_len(tree.leaves(), 0),
            5
        );
        assert!(matches!(
            tree.stem_leaf_resolution,
            OwnedStemLeafResolution::Arithmetic { .. }
        ));
        tree
    }

    #[test]
    fn default_and_empty_trees() {
        for tree in [Tree::default(), Tree::new_from_slice(&[]).unwrap()] {
            assert!(tree.is_empty());
            assert_eq!(tree.iter().count(), 0);
            assert!(tree
                .query(&[0., 0.])
                .within::<SquaredEuclidean<f32>>(1.)
                .execute()
                .is_empty());
        }
    }

    #[test]
    fn single_leaf_float_fixed_and_no_items() {
        let tree = Tree::new_from_slice(&[[1., 2.]]).unwrap();
        assert_eq!(tree.iter().collect::<Vec<_>>(), vec![(0, [1., 2.])]);
        type Fixed = FixedU16<U8>;
        type FixedTree =
            KdTree<Fixed, u32, Eytzinger, VecOfArrayStructsWithOverflow<Fixed, u32, 2, 4>, 2, 4>;
        let fixed = FixedTree::new_from_slice(&[[1.into(), 2.into()]]).unwrap();
        assert_eq!(
            fixed.iter().collect::<Vec<_>>(),
            vec![(0, [1.into(), 2.into()])]
        );
        type NoItems =
            KdTree<f32, (), Eytzinger, VecOfArrayStructsWithOverflow<f32, (), 2, 4>, 2, 4>;
        let no_items = NoItems::new_from_slice_no_items(&[[1., 2.]]).unwrap();
        assert_eq!(no_items.iter().collect::<Vec<_>>(), vec![((), [1., 2.])]);
    }

    #[test]
    fn views_cover_empty_full_and_multiple_overflow_leaves() {
        let mut leaves = empty_leaves();
        append(&mut leaves, &[]);
        append(&mut leaves, &entries()[..4]);
        append(&mut leaves, &entries());
        let second: Vec<_> = entries().into_iter().map(|(i, p)| (i + 100, p)).collect();
        append(&mut leaves, &second);
        assert_eq!(
            <Leaves as LeafStrategy<f32, u32, Eytzinger, 2, 4>>::size(&leaves),
            14
        );
        for (idx, expected) in [vec![], entries()[..4].to_vec(), entries(), second]
            .iter()
            .enumerate()
        {
            assert_eq!(collect_leaf(&leaves, idx), *expected);
            assert_eq!(
                <Leaves as LeafStrategy<f32, u32, Eytzinger, 2, 4>>::leaf_len(&leaves, idx),
                expected.len()
            );
            for (pos, &(item, point)) in expected.iter().enumerate() {
                assert_eq!(
                    <Leaves as LeafStrategy<f32, u32, Eytzinger, 2, 4>>::leaf_point_item(
                        &leaves, idx, pos
                    ),
                    (point, item)
                );
            }
        }
        assert_eq!(leaves.leaves[2].overflow_index, 0);
        assert_eq!(leaves.leaves[3].overflow_index, 1);
    }

    #[test]
    fn replacement_searches_both_segments_and_updates_only_first_exact_match() {
        let mut leaves = empty_leaves();
        let original = vec![
            (1, [0., 1.]),
            (2, [0., 2.]),
            (3, [0., 3.]),
            (4, [0., 4.]),
            (5, [0., 5.]),
            (5, [0., 5.]),
        ];
        append(&mut leaves, &original);
        let second: Vec<_> = original.iter().map(|(i, p)| (i + 100, *p)).collect();
        append(&mut leaves, &second);
        let replace = |leaves: &mut Leaves, idx, point, old, new| {
            <Leaves as LeafStrategy<f32, u32, Eytzinger, 2, 4>>::replace_item_in_leaf(
                leaves, idx, point, old, new,
            )
        };
        assert!(!replace(&mut leaves, 0, &[0., 9.], 5, 99));
        assert!(!replace(&mut leaves, 0, &[0., 5.], 99, 99));
        assert!(replace(&mut leaves, 0, &[0., 1.], 1, 11));
        assert!(replace(&mut leaves, 0, &[0., 5.], 5, 55));
        assert!(replace(&mut leaves, 1, &[0., 5.], 105, 155));
        let mut expected = original;
        expected[0].0 = 11;
        expected[4].0 = 55;
        assert_eq!(collect_leaf(&leaves, 0), expected);
        let mut expected_second = second;
        expected_second[4].0 = 155;
        assert_eq!(collect_leaf(&leaves, 1), expected_second);
    }

    #[test]
    fn metadata_checks_boundaries_without_large_allocations() {
        let max = u32::MAX as usize;
        assert_eq!(Leaves::checked_leaf_metadata(4, max), (4, 0));
        assert_eq!(Leaves::checked_leaf_metadata(5, max - 1), (5, u32::MAX - 1));
        assert!(std::panic::catch_unwind(|| Leaves::checked_leaf_metadata(5, max)).is_err());
        assert!(std::panic::catch_unwind(|| Leaves::checked_leaf_metadata(5, usize::MAX)).is_err());
        if let Some(too_large) = max.checked_add(1) {
            assert!(
                std::panic::catch_unwind(|| Leaves::checked_leaf_metadata(too_large, 0)).is_err()
            );
        }
    }

    #[test]
    fn queries_and_iteration_include_overflow() {
        let tree = overflow_tree();
        let (query, item) = <Leaves as LeafStrategy<f32, u32, Eytzinger, 2, 4>>::leaf_point_item(
            tree.leaves(),
            0,
            4,
        );
        assert_eq!(
            tree.query(&query)
                .nearest_one::<SquaredEuclidean<f32>>()
                .execute()
                .item,
            item
        );
        assert_eq!(
            tree.query(&query)
                .nearest_one::<SquaredEuclidean<f32>>()
                .approx()
                .execute()
                .item,
            item
        );
        let nearest = tree
            .query(&query)
            .nearest_one::<SquaredEuclidean<f32>>()
            .with_points()
            .execute();
        assert_eq!(
            (nearest.item, nearest.point, nearest.distance),
            (item, query, 0.)
        );
        let results = tree
            .query(&query)
            .nearest_n::<SquaredEuclidean<f32>>(NonZeroUsize::new(5).unwrap())
            .execute();
        let mut expected = entries();
        expected.sort_by(|a, b| {
            (a.1[1] - query[1])
                .abs()
                .total_cmp(&(b.1[1] - query[1]).abs())
        });
        assert_eq!(
            results.iter().map(|r| r.item).collect::<Vec<_>>(),
            expected.iter().map(|e| e.0).collect::<Vec<_>>()
        );
        assert_eq!(
            tree.query(&query)
                .within::<SquaredEuclidean<f32>>(0.)
                .execute()[0]
                .item,
            item
        );
        let unsorted = tree
            .query(&query)
            .within::<SquaredEuclidean<f32>>(0.)
            .unsorted()
            .execute();
        assert_eq!(unsorted.len(), 1);
        assert_eq!(unsorted[0].item, item);
        let mut visited = vec![];
        tree.query(&query)
            .within::<SquaredEuclidean<f32>>(0.)
            .unsorted()
            .visit(|r| visited.push(r.item));
        assert_eq!(visited, vec![item]);
        let iterated: Vec<_> = tree
            .query(&query)
            .within::<SquaredEuclidean<f32>>(0.)
            .unsorted()
            .iter()
            .map(|r| r.item)
            .collect();
        assert_eq!(iterated, vec![item]);
        let best = tree
            .query(&query)
            .best_n_within::<SquaredEuclidean<f32>>(0., NonZeroUsize::new(1).unwrap())
            .execute();
        assert_eq!(best.peek().unwrap().item, item);
        let mut all: Vec<_> = tree.iter().collect();
        all.sort_by_key(|e| e.0);
        let mut expected = entries();
        expected.sort_by_key(|e| e.0);
        assert_eq!(all, expected);
        assert_eq!(tree.find_leaf_for_item(item), Some((0, 4)));
        assert!(format!("{tree}").contains("count=5"));
    }

    #[test]
    fn periodic_queries_include_overflow() {
        let tree = overflow_tree();
        let query = [0., 0.02];
        let box_size = [1., 1.];
        let nearest = tree
            .query(&query)
            .periodic_boundary_condition(&box_size)
            .nearest_one::<SquaredEuclidean<f32>>()
            .execute();
        assert_eq!(nearest.item, 10);
        let results = tree
            .query(&query)
            .periodic_boundary_condition(&box_size)
            .within::<SquaredEuclidean<f32>>(0.005)
            .execute();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].item, 10);
    }

    #[test]
    fn multiple_leaf_construction_preserves_entries() {
        let entries: Vec<_> = (0..1024)
            .map(|i| (i, [(i % 37) as f32, (i / 37) as f32]))
            .collect();
        let tree = Tree::new_from_entries(&entries).unwrap();
        let mut actual: Vec<_> = tree.iter().collect();
        actual.sort_by_key(|e| e.0);
        assert_eq!(actual, entries);
        for &(item, point) in actual.iter().step_by(37) {
            assert_eq!(
                tree.query(&point)
                    .nearest_one::<SquaredEuclidean<f32>>()
                    .execute()
                    .item,
                item
            );
        }
    }

    #[test]
    fn sorted_leaves_and_tree_joins_include_overflow() {
        type JoinTree =
            KdTree<f64, u32, Eytzinger, VecOfArrayStructsWithOverflow<f64, u32, 2, 4>, 2, 4>;
        let entries: Vec<_> = entries()
            .iter()
            .map(|&(item, p)| (item, p.map(f64::from)))
            .collect();
        let left = JoinTree::builder()
            .with_item_sorted_leaves()
            .build_from_entries(&entries)
            .unwrap();
        let right = JoinTree::new_from_entries(&entries).unwrap();
        let other = JoinTree::new_from_entries(&entries).unwrap();
        let best = left
            .query(&[0., 0.])
            .best_n_within::<SquaredEuclidean<f64>>(f64::INFINITY, NonZeroUsize::new(1).unwrap())
            .execute();
        assert_eq!(best.peek().unwrap().item, 10);
        assert_eq!(
            right
                .query_tree(&other)
                .within::<SquaredEuclidean<f64>>(0.)
                .count(),
            entries.len()
        );
        assert_eq!(
            right
                .query_tree(&other)
                .nearest_one::<SquaredEuclidean<f64>>()
                .execute()
                .len(),
            entries.len()
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serde_round_trip_preserves_overflow_and_queries() {
        let tree = overflow_tree();
        let bytes = postcard::to_allocvec(&tree).unwrap();
        let restored: Tree = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(
            restored.iter().collect::<Vec<_>>(),
            tree.iter().collect::<Vec<_>>()
        );
        assert_eq!(
            restored
                .query(&[0., 0.95])
                .nearest_one::<SquaredEuclidean<f32>>()
                .execute()
                .item,
            10
        );
    }

    #[cfg(feature = "rkyv_08")]
    #[test]
    fn archived_accessors_and_queries_include_overflow() {
        let tree = overflow_tree();
        let bytes = rkyv_08::api::high::to_bytes_in::<_, rkyv_08::rancor::Error>(
            &tree,
            rkyv_08::util::AlignedVec::<{ aligned_vec::CACHELINE_ALIGN }>::new(),
        )
        .unwrap();
        let archived =
            rkyv_08::access::<rkyv_08::Archived<Tree>, rkyv_08::rancor::Error>(&bytes).unwrap();
        for i in 0..tree.leaf_count() {
            assert_eq!(
                collect_leaf(archived.leaves(), i),
                collect_leaf(tree.leaves(), i)
            );
        }
        assert_eq!(
            archived.iter().collect::<Vec<_>>(),
            tree.iter().collect::<Vec<_>>()
        );
        let query = [0., 0.95];
        assert_eq!(
            archived
                .query(&query)
                .nearest_one::<SquaredEuclidean<f32>>()
                .execute()
                .item,
            10
        );
        assert_eq!(
            archived
                .query(&query)
                .nearest_one::<SquaredEuclidean<f32>>()
                .approx()
                .execute()
                .item,
            10
        );
        assert_eq!(
            archived
                .query(&query)
                .nearest_n::<SquaredEuclidean<f32>>(NonZeroUsize::new(5).unwrap())
                .execute()
                .len(),
            5
        );
        let best = archived
            .query(&query)
            .best_n_within::<SquaredEuclidean<f32>>(0., NonZeroUsize::new(1).unwrap())
            .execute();
        assert_eq!(best.peek().unwrap().item, 10);
        let results: Vec<_> = archived
            .query(&query)
            .within::<SquaredEuclidean<f32>>(0.)
            .unsorted()
            .iter()
            .collect();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].item, 10);
    }
}
