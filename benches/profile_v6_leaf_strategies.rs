#![cfg_attr(coverage_nightly, feature(coverage_attribute))]
#![cfg_attr(coverage_nightly, coverage(off))]

use kiddo::leaf_strategy::{FlatVec, VecOfArenas, VecOfArrayStructsWithOverflow, VecOfArrays};
use kiddo::traits::leaf_strategy::ConstructibleLeafStrategy;
use kiddo::Eytzinger;
use std::hint::black_box;
use std::time::Instant;

mod profile_leaf_strategies_common;
use profile_leaf_strategies_common::*;

#[derive(Clone, Copy)]
enum QueryKind {
    Both,
    Nearest,
    Approx,
}

fn profile<LS>(
    name: &str,
    points: &[[f64; K]],
    queries: &[[f64; K]],
    repeats: usize,
    kind: QueryKind,
    expected: Option<&[f64]>,
) where
    LS: ConstructibleLeafStrategy<f64, u32, Eytzinger, K, B>,
{
    let build_start = Instant::now();
    let Some(tree) = build_tree::<LS>(name, points) else {
        return;
    };
    println!("build {name}={:?}", build_start.elapsed());
    report_layout(name, &tree);
    if let Some(expected) = expected {
        validate_nearest(name, &tree, points, queries, expected);
    }
    macro_rules! time_query {
        ($label:literal, $approx:literal) => {
            black_box(run_queries::<_, $approx>(&tree, queries, 1));
            let start = Instant::now();
            let (distance, item) = black_box(run_queries::<_, $approx>(&tree, queries, repeats));
            let elapsed = start.elapsed();
            println!(
                "{} {name}={elapsed:?} ({:.2} ns/query) checksum=({distance:.17e}, {item})",
                $label,
                elapsed.as_nanos() as f64 / (queries.len() as f64 * repeats as f64)
            );
        };
    }
    if matches!(kind, QueryKind::Both | QueryKind::Nearest) {
        time_query!("nearest_one", false);
    }
    if matches!(kind, QueryKind::Both | QueryKind::Approx) {
        time_query!("approx_nearest_one", true);
    }
}

fn main() {
    let point_count = read_usize_env("KIDDO_PROFILE_POINTS", 262_144);
    let query_count = read_usize_env("KIDDO_PROFILE_QUERIES", 1_000);
    let repeats = read_usize_env("KIDDO_PROFILE_QUERY_BATCH_REPEATS", 100);
    let duplicate_run = read_usize_env("KIDDO_PROFILE_DUPLICATE_RUN", 1);
    let kind = match std::env::var("KIDDO_PROFILE_QUERY_KIND")
        .as_deref()
        .unwrap_or("both")
    {
        "nearest" => QueryKind::Nearest,
        "approx" => QueryKind::Approx,
        "both" | "all" => QueryKind::Both,
        value => panic!("unknown KIDDO_PROFILE_QUERY_KIND: {value}"),
    };
    let strategy = std::env::var("KIDDO_PROFILE_STRATEGY").unwrap_or_else(|_| "both".into());
    let strategy = match strategy.as_str() {
        "all" | "both" => "all",
        "flat" => "flat",
        "arena" => "arena",
        "voa" | "vec_of_arrays" => "vec_of_arrays",
        "overflow" | "voa_overflow" | "vec_of_array_structs_with_overflow" => {
            "vec_of_array_structs_with_overflow"
        }
        value => panic!("unknown KIDDO_PROFILE_STRATEGY: {value}"),
    };
    eprintln!("profiling v6 leaf strategies: dims={K} B={B} points={point_count} queries={query_count} repeats={repeats} strategy={strategy} duplicate_run={duplicate_run} point_seed={POINT_SEED} query_seed={QUERY_SEED}");
    let points = build_points(point_count, duplicate_run);
    let queries = build_queries(query_count, &points, duplicate_run);
    // All-strategy comparisons preflight every exact query against FlatVec.
    // Single-strategy profiling avoids building an extra reference tree.
    let expected = if strategy == "all" {
        let reference = build_tree::<FlatVec<f64, u32, K, B>>("reference", &points).unwrap();
        Some(nearest_distances(&reference, &queries))
    } else {
        None
    };
    macro_rules! profile_strategy {
        ($name:literal, $leaves:ty) => {
            if strategy == "all" || strategy == $name {
                profile::<$leaves>($name, &points, &queries, repeats, kind, expected.as_deref());
            }
        };
    }
    profile_strategy!("flat", FlatVec<f64, u32, K, B>);
    profile_strategy!("arena", VecOfArenas<f64, u32, K, B>);
    profile_strategy!("vec_of_arrays", VecOfArrays<f64, u32, K, B>);
    profile_strategy!("vec_of_array_structs_with_overflow", VecOfArrayStructsWithOverflow<f64, u32, K, B>);
}
