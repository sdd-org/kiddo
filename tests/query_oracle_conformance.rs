//! Brute-force oracle conformance checks for exact query behaviour.
//!
//! Compares `nearest_one`, `nearest_n` and `within` (inclusive and exclusive)
//! against brute force for `ImmutableKdTree` and `MutableKdTree`.
//!
//! Coordinates are small integers so every distance is exactly representable;
//! this keeps tie handling deterministic and avoids ULP noise in the oracle.
//!
//! Empty-tree `nearest_one` and non-finite coordinate behaviour are currently
//! unspecified and intentionally not asserted here. The empty-tree test asserts
//! that `nearest_n` and `within` return no results and that
//! `checked` returns `None`; the non-finite test asserts only that
//! queries do not panic.

use std::num::NonZeroUsize;

use kiddo::dist::DistanceMetricScalar;
use kiddo::{Chebyshev, ImmutableKdTree, MutableKdTree, SquaredEuclidean};

const DIST_EPS: f64 = 0.0;

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn entries<const K: usize>(n: usize, seed: u64) -> Vec<(u32, [f64; K])> {
    let mut state = seed | 1;
    let mut out: Vec<(u32, [f64; K])> = (0..n)
        .map(|idx| {
            let point = std::array::from_fn(|_| {
                let value = xorshift(&mut state);
                (value % 9) as f64 - 4.0
            });
            (idx as u32, point)
        })
        .collect();
    if n >= 6 {
        out[n / 2] = out[0];
        out[n - 1] = out[1];
    }
    out
}

fn queries<const K: usize>(seed: u64, count: usize) -> Vec<[f64; K]> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            std::array::from_fn(|_| {
                let value = xorshift(&mut state);
                (value % 13) as f64 - 6.0
            })
        })
        .collect()
}

fn ranked<const K: usize>(
    entries: &[(u32, [f64; K])],
    query: &[f64; K],
    dist: &dyn Fn(&[f64; K], &[f64; K]) -> f64,
) -> Vec<(f64, u32)> {
    let mut out: Vec<(f64, u32)> = entries
        .iter()
        .map(|(item, point)| (dist(query, point), *item))
        .collect();
    out.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .expect("finite distances in this test")
            .then_with(|| a.1.cmp(&b.1))
    });
    out
}

fn sorted_pairs(mut pairs: Vec<(f64, u32)>) -> Vec<(f64, u32)> {
    pairs.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .expect("finite distances in this test")
            .then_with(|| a.1.cmp(&b.1))
    });
    pairs
}

fn assert_nearest_one_matches<const K: usize>(
    entries: &[(u32, [f64; K])],
    query: &[f64; K],
    dist: &dyn Fn(&[f64; K], &[f64; K]) -> f64,
    got: (f64, u32),
    context: &str,
) {
    let expected = ranked(entries, query, dist);
    assert!(!expected.is_empty(), "{context}: oracle has no candidates");
    let best_distance = expected[0].0;
    assert!(
        (got.0 - best_distance).abs() <= DIST_EPS,
        "{context}: nearest_one distance mismatch expected={best_distance} got={}",
        got.0
    );
    let tied_items: Vec<u32> = expected
        .iter()
        .take_while(|(d, _)| *d == best_distance)
        .map(|(_, item)| *item)
        .collect();
    assert!(
        tied_items.contains(&got.1),
        "{context}: nearest_one item {} not among best-distance items {:?}",
        got.1,
        tied_items
    );
}

fn assert_nearest_n_matches<const K: usize>(
    entries: &[(u32, [f64; K])],
    query: &[f64; K],
    k: usize,
    dist: &dyn Fn(&[f64; K], &[f64; K]) -> f64,
    got: Vec<(f64, u32)>,
    context: &str,
) {
    let mut expected = ranked(entries, query, dist);
    expected.truncate(k.min(expected.len()));
    assert_eq!(
        got.len(),
        expected.len(),
        "{context}: nearest_n length mismatch k={k}"
    );

    let got = sorted_pairs(got);
    for (idx, (got_pair, exp_pair)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got_pair.0 - exp_pair.0).abs() <= DIST_EPS,
            "{context}: nearest_n distance mismatch at {idx} expected={} got={}",
            exp_pair.0,
            got_pair.0
        );
    }

    let mut start = 0usize;
    while start < expected.len() {
        let mut end = start + 1;
        while end < expected.len() && expected[end].0 == expected[start].0 {
            end += 1;
        }
        if end < expected.len() {
            let mut exp_items: Vec<u32> = expected[start..end].iter().map(|p| p.1).collect();
            let mut got_items: Vec<u32> = got[start..end].iter().map(|p| p.1).collect();
            exp_items.sort_unstable();
            got_items.sort_unstable();
            assert_eq!(
                got_items, exp_items,
                "{context}: nearest_n tie-set mismatch at distance {}",
                expected[start].0
            );
        }
        start = end;
    }
}

fn assert_within_matches<const K: usize>(
    entries: &[(u32, [f64; K])],
    query: &[f64; K],
    radius: f64,
    exclusive: bool,
    dist: &dyn Fn(&[f64; K], &[f64; K]) -> f64,
    got: Vec<(f64, u32)>,
    context: &str,
) {
    let mut expected: Vec<(f64, u32)> = entries
        .iter()
        .map(|(item, point)| (dist(query, point), *item))
        .filter(|(d, _)| if exclusive { *d < radius } else { *d <= radius })
        .collect();
    expected = sorted_pairs(expected);
    let got = sorted_pairs(got);
    assert_eq!(
        got, expected,
        "{context}: within mismatch radius={radius} exclusive={exclusive}"
    );
}

macro_rules! run_matrix {
    ($tree:expr, $entries:expr, $query_points:expr, $dist:expr, $metric:ty, $radii:expr) => {{
        for query in $query_points.iter() {
            let one = $tree.query(query).nearest_one::<$metric>().execute();
            assert_nearest_one_matches(
                $entries,
                query,
                &$dist,
                (one.distance, one.item),
                concat!(stringify!($metric), " nearest_one"),
            );

            for k in [1usize, 2, 3, 5, 8, 33] {
                let got = $tree
                    .query(query)
                    .nearest_n::<$metric>(NonZeroUsize::new(k).unwrap())
                    .execute()
                    .into_iter()
                    .map(|r| (r.distance, r.item))
                    .collect();
                assert_nearest_n_matches(
                    $entries,
                    query,
                    k,
                    &$dist,
                    got,
                    concat!(stringify!($metric), " nearest_n"),
                );
            }

            for &radius in $radii.iter() {
                let inclusive = $tree
                    .query(query)
                    .within::<$metric>(radius)
                    .execute()
                    .into_iter()
                    .map(|r| (r.distance, r.item))
                    .collect();
                assert_within_matches(
                    $entries,
                    query,
                    radius,
                    false,
                    &$dist,
                    inclusive,
                    concat!(stringify!($metric), " within inclusive"),
                );

                let exclusive = $tree
                    .query(query)
                    .within::<$metric>(radius)
                    .exclusive_boundaries()
                    .execute()
                    .into_iter()
                    .map(|r| (r.distance, r.item))
                    .collect();
                assert_within_matches(
                    $entries,
                    query,
                    radius,
                    true,
                    &$dist,
                    exclusive,
                    concat!(stringify!($metric), " within exclusive"),
                );
            }
        }
    }};
}

macro_rules! run_tree {
    ($tree:expr, $entries:expr, $query_points:expr, $metric:ty, $radii:expr) => {{
        let dist =
            |a: &[f64; 3], b: &[f64; 3]| <$metric as DistanceMetricScalar<f64>>::dist_raw(a, b);
        run_matrix!($tree, $entries, $query_points, dist, $metric, $radii);
    }};
}

#[test]
fn immutable_squared_euclidean_matches_brute_force() {
    let entries = entries::<3>(257, 0x1234_5678);
    let query_points = queries::<3>(0x9e37_79b9, 24);
    let tree = ImmutableKdTree::<f64, 3>::new_from_entries(&entries).unwrap();
    run_tree!(
        &tree,
        &entries,
        &query_points,
        SquaredEuclidean<f64>,
        [0.0, 1.0, 2.0, 4.0, 9.0, 16.0, 25.0, f64::INFINITY]
    );
}

#[test]
fn mutable_squared_euclidean_matches_brute_force() {
    let entries = entries::<3>(257, 0x1234_5678);
    let query_points = queries::<3>(0x9e37_79b9, 24);
    let tree = MutableKdTree::<f64, 3>::new_from_entries(&entries).unwrap();
    run_tree!(
        &tree,
        &entries,
        &query_points,
        SquaredEuclidean<f64>,
        [0.0, 1.0, 2.0, 4.0, 9.0, 16.0, 25.0, f64::INFINITY]
    );
}

#[test]
fn immutable_chebyshev_matches_brute_force() {
    let entries = entries::<3>(257, 0xfeed_face);
    let query_points = queries::<3>(0xcafe_f00d, 24);
    let tree = ImmutableKdTree::<f64, 3>::new_from_entries(&entries).unwrap();
    run_tree!(
        &tree,
        &entries,
        &query_points,
        Chebyshev<f64>,
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, f64::INFINITY]
    );
}

#[test]
fn mutable_chebyshev_matches_brute_force() {
    let entries = entries::<3>(257, 0xfeed_face);
    let query_points = queries::<3>(0xcafe_f00d, 24);
    let tree = MutableKdTree::<f64, 3>::new_from_entries(&entries).unwrap();
    run_tree!(
        &tree,
        &entries,
        &query_points,
        Chebyshev<f64>,
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, f64::INFINITY]
    );
}

/// Checks sizes on and around the bucket boundary. For an empty tree,
/// `nearest_n` and `within` are asserted empty and `checked` is
/// asserted to return `None`; plain `nearest_one` is deliberately left
/// unspecified for now.
#[test]
fn small_sizes_and_empty_trees() {
    for n in [0usize, 1, 2, 3] {
        let entries = entries::<2>(n, 0x1111 * (n as u64 + 1));
        let query_points = queries::<2>(0x2222 * (n as u64 + 1), 8);

        let immutable = ImmutableKdTree::<f64, 2>::new_from_entries(&entries).unwrap();
        let mutable = MutableKdTree::<f64, 2>::new_from_entries(&entries).unwrap();

        if n == 0 {
            for query in &query_points {
                assert!(immutable
                    .query(query)
                    .nearest_one::<SquaredEuclidean<f64>>()
                    .checked()
                    .is_none());
                assert!(immutable
                    .query(query)
                    .nearest_n::<SquaredEuclidean<f64>>(NonZeroUsize::new(4).unwrap())
                    .execute()
                    .is_empty());
                assert!(immutable
                    .query(query)
                    .within::<SquaredEuclidean<f64>>(f64::INFINITY)
                    .execute()
                    .is_empty());
                assert!(mutable
                    .query(query)
                    .nearest_one::<SquaredEuclidean<f64>>()
                    .checked()
                    .is_none());
                assert!(mutable
                    .query(query)
                    .nearest_n::<SquaredEuclidean<f64>>(NonZeroUsize::new(4).unwrap())
                    .execute()
                    .is_empty());
                assert!(mutable
                    .query(query)
                    .within::<SquaredEuclidean<f64>>(f64::INFINITY)
                    .execute()
                    .is_empty());
            }
            continue;
        }

        macro_rules! run_small {
            ($tree:expr) => {{
                let dist = |a: &[f64; 2], b: &[f64; 2]| {
                    <SquaredEuclidean<f64> as DistanceMetricScalar<f64>>::dist_raw(a, b)
                };
                for query in &query_points {
                    let one = $tree
                        .query(query)
                        .nearest_one::<SquaredEuclidean<f64>>()
                        .execute();
                    assert_nearest_one_matches(
                        &entries,
                        query,
                        &dist,
                        (one.distance, one.item),
                        "small",
                    );
                    let checked = $tree
                        .query(query)
                        .nearest_one::<SquaredEuclidean<f64>>()
                        .checked()
                        .expect("non-empty tree should return a nearest neighbour");
                    assert_eq!((checked.distance, checked.item), (one.distance, one.item));
                    for k in [1usize, 2, 3, 5, 9] {
                        let got = $tree
                            .query(query)
                            .nearest_n::<SquaredEuclidean<f64>>(NonZeroUsize::new(k).unwrap())
                            .execute()
                            .into_iter()
                            .map(|r| (r.distance, r.item))
                            .collect();
                        assert_nearest_n_matches(&entries, query, k, &dist, got, "small");
                    }
                    for &radius in &[0.0f64, 1.0, 2.0, 4.0, 9.0, f64::INFINITY] {
                        let inclusive = $tree
                            .query(query)
                            .within::<SquaredEuclidean<f64>>(radius)
                            .execute()
                            .into_iter()
                            .map(|r| (r.distance, r.item))
                            .collect();
                        assert_within_matches(
                            &entries, query, radius, false, &dist, inclusive, "small",
                        );
                        let exclusive = $tree
                            .query(query)
                            .within::<SquaredEuclidean<f64>>(radius)
                            .exclusive_boundaries()
                            .execute()
                            .into_iter()
                            .map(|r| (r.distance, r.item))
                            .collect();
                        assert_within_matches(
                            &entries, query, radius, true, &dist, exclusive, "small",
                        );
                    }
                }
            }};
        }

        run_small!(&immutable);
        run_small!(&mutable);
    }
}

/// Smoke-checks that NaN and infinity coordinates do not panic. Result
/// semantics for non-finite distances are unspecified and are not asserted.
#[test]
fn non_finite_coordinates_do_not_panic() {
    let entries = vec![
        (0u32, [0.0f64, 0.0]),
        (1, [f64::INFINITY, 0.0]),
        (2, [f64::NAN, 0.0]),
        (3, [f64::MAX, 0.0]),
        (4, [0.0, f64::NEG_INFINITY]),
    ];
    let query = [0.0f64, 0.0];

    let immutable = ImmutableKdTree::<f64, 2>::new_from_entries(&entries).unwrap();
    let mutable = MutableKdTree::<f64, 2>::new_from_entries(&entries).unwrap();

    let _ = immutable
        .query(&query)
        .nearest_one::<SquaredEuclidean<f64>>()
        .execute();
    let _ = immutable
        .query(&query)
        .nearest_n::<SquaredEuclidean<f64>>(NonZeroUsize::new(3).unwrap())
        .execute();
    let _ = immutable
        .query(&query)
        .within::<SquaredEuclidean<f64>>(f64::INFINITY)
        .execute();

    let _ = mutable
        .query(&query)
        .nearest_one::<SquaredEuclidean<f64>>()
        .execute();
    let _ = mutable
        .query(&query)
        .nearest_n::<SquaredEuclidean<f64>>(NonZeroUsize::new(3).unwrap())
        .execute();
    let _ = mutable
        .query(&query)
        .within::<SquaredEuclidean<f64>>(f64::INFINITY)
        .execute();
}
