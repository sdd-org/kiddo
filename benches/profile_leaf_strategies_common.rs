use kiddo::kd_tree::{ConstructionError, KdTree, KdTreeAccessor, StemLeafResolution};
use kiddo::traits::leaf_strategy::{BucketLimitType, ConstructibleLeafStrategy};
use kiddo::{Eytzinger, LeafStrategy, SquaredEuclidean};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::hint::black_box;

pub const K: usize = 3;
pub const B: usize = 32;
pub const POINT_SEED: u64 = 0x5eed_0000_0000_0201;
pub const QUERY_SEED: u64 = 0x5eed_0000_0000_0202;
pub type Tree<LS> = KdTree<f64, u32, Eytzinger, LS, K, B>;

pub fn read_usize_env(var: &str, default: usize) -> usize {
    let value = std::env::var(var).map_or(default, |value| {
        value
            .parse()
            .unwrap_or_else(|_| panic!("{var} must be a positive integer"))
    });
    assert!(value > 0, "{var} must be positive");
    value
}

pub fn build_points(point_count: usize, duplicate_run: usize) -> Vec<[f64; K]> {
    let mut rng = ChaCha8Rng::seed_from_u64(POINT_SEED);
    let mut point = [0.; K];
    (0..point_count)
        .map(|idx| {
            if idx % duplicate_run == 0 {
                point = rng.random();
            }
            point
        })
        .collect()
}

pub fn build_queries(
    query_count: usize,
    points: &[[f64; K]],
    duplicate_run: usize,
) -> Vec<[f64; K]> {
    let mut rng = ChaCha8Rng::seed_from_u64(QUERY_SEED);
    (0..query_count)
        .map(|idx| {
            let query = rng.random();
            // Exercise occupied overflow leaves as well as off-data traversal.
            if duplicate_run > 1 && idx % 2 == 0 {
                points[rng.random_range(0..points.len())]
            } else {
                query
            }
        })
        .collect()
}

pub fn build_tree<LS>(name: &str, points: &[[f64; K]]) -> Option<Tree<LS>>
where
    LS: ConstructibleLeafStrategy<f64, u32, Eytzinger, K, B>,
{
    match Tree::<LS>::new_from_slice(points) {
        Ok(tree) => Some(tree),
        Err(ConstructionError::UnsplittableBucket { .. })
            if LS::BUCKET_LIMIT_TYPE == BucketLimitType::Hard =>
        {
            eprintln!("SKIP {name}: input exceeds hard bucket capacity B={B}");
            None
        }
        Err(error) => panic!("cannot construct {name}: {error}"),
    }
}

pub fn report_layout<LS>(name: &str, tree: &Tree<LS>)
where
    LS: LeafStrategy<f64, u32, Eytzinger, K, B>,
{
    let leaves = tree.leaves();
    let sizes = (0..leaves.leaf_count()).map(|idx| leaves.leaf_len(idx));
    let oversized = sizes.clone().filter(|&size| size > B).count();
    let excess: usize = sizes.map(|size| size.saturating_sub(B)).sum();
    eprintln!(
        "layout {name}: points={} leaves={} oversized_leaves={oversized} items_above_b={excess} max_leaf_len={} resolution={}",
        tree.size(), tree.leaf_count(), tree.max_leaf_len(),
        if tree.stem_leaf_resolution().uses_arithmetic() { "arithmetic" } else { "mapped" },
    );
}

pub fn nearest_distances<LS>(tree: &Tree<LS>, queries: &[[f64; K]]) -> Vec<f64>
where
    LS: LeafStrategy<f64, u32, Eytzinger, K, B>,
{
    queries
        .iter()
        .map(|query| {
            tree.query(query)
                .nearest_one::<SquaredEuclidean<f64>>()
                .execute()
                .distance
        })
        .collect()
}

pub fn validate_nearest<LS>(
    name: &str,
    tree: &Tree<LS>,
    points: &[[f64; K]],
    queries: &[[f64; K]],
    expected: &[f64],
) where
    LS: LeafStrategy<f64, u32, Eytzinger, K, B>,
{
    assert_eq!(queries.len(), expected.len());
    for (query, &expected_distance) in queries.iter().zip(expected) {
        let result = tree
            .query(query)
            .nearest_one::<SquaredEuclidean<f64>>()
            .execute();
        let tolerance = 64. * f64::EPSILON * expected_distance.abs().max(1.);
        assert!(
            (result.distance - expected_distance).abs() <= tolerance,
            "nearest distance mismatch for {name}"
        );
        // Equal-distance duplicate items may differ across layouts. Check that
        // the returned ID names an actual nearest point rather than requiring
        // an arbitrary shared tie winner or comparing only aggregate checksums.
        let point = &points[result.item as usize];
        let distance: f64 = point
            .iter()
            .zip(query)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        assert!(
            (distance - expected_distance).abs() <= tolerance,
            "nearest item mismatch for {name}"
        );
    }
    eprintln!("validated {name}: {} exact nearest queries", queries.len());
}

pub fn run_queries<LS, const APPROX: bool>(
    tree: &Tree<LS>,
    queries: &[[f64; K]],
    repeats: usize,
) -> (f64, u64)
where
    LS: LeafStrategy<f64, u32, Eytzinger, K, B>,
{
    let mut checksum_dist = 0.0;
    let mut checksum_item = 0u64;
    for _ in 0..repeats {
        for query in queries {
            let builder = tree
                .query(black_box(query))
                .nearest_one::<SquaredEuclidean<f64>>();
            let result = if APPROX {
                builder.approx().execute()
            } else {
                builder.execute()
            };
            checksum_dist += result.distance;
            checksum_item = checksum_item.wrapping_add(result.item as u64);
        }
    }
    (checksum_dist, checksum_item)
}
