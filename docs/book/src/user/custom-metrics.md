# Custom metrics and QueryMetric

This page shows the pieces a custom distance metric needs.

## The scalar implementation

`DistanceMetricScalar<A>` defines the metric itself:

- `Output` is the distance type.
- `widen_coord` converts one coordinate to the output type.
- `dist1` computes one axis contribution.
- `combine_component` combines axis contributions. The default adds them. Override it for metrics such as [`Chebyshev`](https://docs.rs/kiddo/latest/kiddo/dist/struct.Chebyshev.html) that use a maximum.

The following metric sums absolute axis differences. It uses `f64` coordinates and `f64` distances:

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use std::num::NonZeroUsize;

use kiddo::dist::{
    DistanceMetricAvx2, DistanceMetricAvx512, DistanceMetricNeon, DistanceMetricScalar,
    DistanceMetricWasmSimd,
};
use kiddo::ImmutableKdTree;

struct AbsDistance;

impl DistanceMetricScalar<f64> for AbsDistance {
    type Output = f64;

    fn widen_coord(a: f64) -> Self::Output {
        a
    }

    fn dist1(a: Self::Output, b: Self::Output) -> Self::Output {
        (a - b).abs()
    }
}

impl DistanceMetricAvx512<f64> for AbsDistance {
    #[cfg(all(feature = "simd", target_feature = "avx512f"))]
    type Avx512F64Ops = kiddo::traits::dist::UnsupportedAvx512F64LeafOps;

    #[cfg(all(feature = "simd", target_feature = "avx512f"))]
    type Avx512F32Ops = kiddo::traits::dist::UnsupportedAvx512F32LeafOps;
}

impl DistanceMetricAvx2<f64> for AbsDistance {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
    type Avx2F64Ops = kiddo::traits::dist::UnsupportedAvx2F64LeafOps;

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
    type Avx2F32Ops = kiddo::traits::dist::UnsupportedAvx2F32LeafOps;
}

impl DistanceMetricNeon<f64> for AbsDistance {
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    type NeonF64Ops = kiddo::traits::dist::UnsupportedNeonF64LeafOps;

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    type NeonF32Ops = kiddo::traits::dist::UnsupportedNeonF32LeafOps;
}

impl DistanceMetricWasmSimd<f64> for AbsDistance {
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    type WasmSimdF64Ops = kiddo::traits::dist::UnsupportedWasmSimdF64LeafOps;

    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    type WasmSimdF32Ops = kiddo::traits::dist::UnsupportedWasmSimdF32LeafOps;
}

let points = [
    (10u32, [0.0f64, 0.0]),
    (20u32, [1.0, 1.0]),
    (30u32, [2.0, 2.0]),
];
let tree = ImmutableKdTree::<f64, 2>::new_from_entries(&points)?;

let results = tree
    .query(&[0.1, 0.1])
    .nearest_n::<AbsDistance>(NonZeroUsize::new(2).expect("2 is non-zero"))
    .execute();

assert_eq!(results[0].item, 10);
assert_eq!(results[1].item, 20);
#     Ok(())
# }
```

## Architecture hooks

The scalar methods define the distance. The public `DistanceMetric<A>` trait is blanket-implemented from `DistanceMetricScalar` plus the four architecture traits. The architecture traits provide optional SIMD leaf kernels and are currently required boilerplate. When the `simd` feature is disabled, empty impls are enough. The `Unsupported*LeafOps` types select scalar fallback. The full scaffold is in `tests/custom_query_metric.rs`.

> [!WARNING]
> Non-additive metrics must also override `rect_dist_after_update` and `rect_dist_after_axis_update`. The default hooks assume addition. With a maximum-based metric they can overestimate bounds and prune subtrees that contain the true nearest neighbour. `Chebyshev` shows the required overrides.

## QueryMetric

[`QueryMetric<A>`](https://docs.rs/kiddo/latest/kiddo/dist/trait.QueryMetric.html) is the sealed bound used by generic helpers that execute queries. It is implemented automatically for metrics whose `Output` implements [`QueryDistance`](https://docs.rs/kiddo/latest/kiddo/dist/trait.QueryDistance.html). The query builder requires `D: DistanceMetric<A>`, and execution requires a compatible output type. You do not implement `QueryMetric` directly.

Supported output types include `f32`, `f64`, `f16` with the `f16` feature, and the supported fixed-point types with the `fixed` feature. Integer outputs such as `u16` can implement the scalar metric but do not satisfy the query execution bound.

## Output type

The distance output can differ from the coordinate type. For a fixed-point tree, choose an output type that satisfies the query execution bound, such as `f64`. `Minkowski` requires a floating-point output type.

## See also

- [Choosing a metric](choosing-a-metric.md)
- [The query builder](query-builder.md)
- [Custom metric test](https://github.com/sdd-org/kiddo/blob/master/tests/custom_query_metric.rs)
