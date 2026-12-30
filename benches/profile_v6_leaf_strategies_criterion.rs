#![cfg_attr(coverage_nightly, feature(coverage_attribute))]
#![cfg_attr(coverage_nightly, coverage(off))]

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use kiddo::leaf_strategy::{FlatVec, VecOfArenas, VecOfArrayStructsWithOverflow, VecOfArrays};
use std::hint::black_box;

mod profile_leaf_strategies_common;
mod profile_tree_sizes;
use profile_leaf_strategies_common::*;

const TREE_SIZES: [usize; 6] = [1 << 16, 1 << 18, 1 << 20, 1 << 22, 1 << 24, 1 << 25];

fn leaf_strategies(c: &mut Criterion) {
    let query_count = read_usize_env("KIDDO_PROFILE_QUERIES", 1_000);
    let duplicate_run = read_usize_env("KIDDO_PROFILE_DUPLICATE_RUN", 1);
    let tree_sizes = profile_tree_sizes::from_env(&TREE_SIZES);
    // Preserve existing uniform-data IDs; duplicate runs have distinct series.
    let group_name = if duplicate_run == 1 {
        "profile_v6_leaf_strategies/f64".to_string()
    } else {
        format!("profile_v6_leaf_strategies/duplicates_{duplicate_run}/f64")
    };
    eprintln!("benchmarking v6 leaf strategies: dims={K} B={B} queries={query_count} duplicate_run={duplicate_run} point_seed={POINT_SEED} query_seed={QUERY_SEED}");
    let mut group = c.benchmark_group(group_name);
    group.throughput(Throughput::Elements(query_count as u64));

    for point_count in tree_sizes {
        let points = build_points(point_count, duplicate_run);
        let queries = build_queries(query_count, &points, duplicate_run);
        let flat = build_tree::<FlatVec<f64, u32, K, B>>("flat", &points).unwrap();
        let expected = nearest_distances(&flat, &queries);
        report_layout("flat", &flat);
        validate_nearest("flat", &flat, &points, &queries, &expected);
        group.bench_function(BenchmarkId::new("flat", point_count), |b| {
            b.iter(|| black_box(run_queries::<_, false>(&flat, &queries, 1)))
        });
        drop(flat);

        macro_rules! bench_strategy {
            ($name:literal, $leaves:ty) => {
                if let Some(tree) = build_tree::<$leaves>($name, &points) {
                    report_layout($name, &tree);
                    validate_nearest($name, &tree, &points, &queries, &expected);
                    group.bench_function(BenchmarkId::new($name, point_count), |b| {
                        b.iter(|| black_box(run_queries::<_, false>(&tree, &queries, 1)))
                    });
                }
            };
        }
        bench_strategy!("arena", VecOfArenas<f64, u32, K, B>);
        bench_strategy!("vec_of_arrays", VecOfArrays<f64, u32, K, B>);
        bench_strategy!("vec_of_array_structs_with_overflow", VecOfArrayStructsWithOverflow<f64, u32, K, B>);
    }
    group.finish();
}

criterion_group!(benches, leaf_strategies);
criterion_main!(benches);
