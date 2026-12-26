# Choosing a metric

This page describes Kiddo's built-in distance metrics and when to use each.

A distance metric defines what "near" means. Kiddo chooses the metric when a query is built, so one tree can be queried with different metrics.

## Built-in metrics

| Metric                                                                                        | Distance                                       |
| --------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| [`SquaredEuclidean<R>`](https://docs.rs/kiddo/latest/kiddo/dist/struct.SquaredEuclidean.html) | Sum of squared axis differences                |
| [`Manhattan<R>`](https://docs.rs/kiddo/latest/kiddo/dist/struct.Manhattan.html)               | Sum of absolute axis differences               |
| [`Chebyshev<R>`](https://docs.rs/kiddo/latest/kiddo/dist/struct.Chebyshev.html)               | Largest absolute axis difference               |
| [`Minkowski<P, R>`](https://docs.rs/kiddo/latest/kiddo/dist/struct.Minkowski.html)            | Sum of absolute axis differences raised to `P` |

`R` is the distance output type. On an `f64` tree, the simplest choice is `f64`:

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::{ImmutableKdTree, Manhattan, SquaredEuclidean};

let points = [[0.0f64, 0.0], [1.0, 1.0], [2.0, 2.0]];
let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points)?;

let euclidean = tree
    .query(&[0.0, 0.0])
    .nearest_one::<SquaredEuclidean<f64>>()
    .execute();
let manhattan = tree
    .query(&[0.0, 0.0])
    .nearest_one::<Manhattan<f64>>()
    .execute();

assert_eq!(euclidean.item, 0);
assert_eq!(manhattan.item, 0);
#     Ok(())
# }
```

## Squared Euclidean

Start with `SquaredEuclidean` when you do not have a specific reason to use another metric. It avoids a square root in the query path while preserving nearest-neighbour ordering.

The distance returned is squared, and radius queries use squared units:

> [!NOTE]
> For `SquaredEuclidean`, pass `r^2` as the radius. For `Minkowski<P, _>`, pass `r^P`.

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::{ImmutableKdTree, SquaredEuclidean};

let points = [[0.0f64, 0.0], [1.0, 1.0], [2.0, 2.0]];
let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points)?;

let radius = 4.0;
let results = tree
    .query(&[0.0, 0.0])
    .within::<SquaredEuclidean<f64>>(radius)
    .execute();

assert_eq!(results.len(), 2);
#     Ok(())
# }
```

The point at `[1.0, 1.0]` is a Euclidean distance of `sqrt(2)` from the query, or a squared distance of `2`. The point at `[2.0, 2.0]` has squared distance `8`, so it is outside the radius.

## Manhattan

`Manhattan` sums the absolute differences along each axis. It suits grid-like movement or when each axis contributes independently to cost.

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::{ImmutableKdTree, Manhattan};

let points = [[2.0f64, 1.0], [4.0, 4.0]];
let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points)?;

let nearest = tree
    .query(&[0.0, 0.0])
    .nearest_one::<Manhattan<f64>>()
    .execute();

assert_eq!(nearest.distance, 3.0);
assert_eq!(nearest.item, 0);
#     Ok(())
# }
```

## Chebyshev

`Chebyshev` uses the largest absolute difference along any axis. It suits problems where the worst single-axis difference is the limiting constraint.

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::{Chebyshev, ImmutableKdTree};

let points = [[4.0f64, 1.0], [3.0, 3.0]];
let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points)?;

let nearest = tree
    .query(&[0.0, 0.0])
    .nearest_one::<Chebyshev<f64>>()
    .execute();

assert_eq!(nearest.distance, 3.0);
assert_eq!(nearest.item, 1);
#     Ok(())
# }
```

## Minkowski

`Minkowski<P, R>` returns the powered sum `sum(|dx|^P)` without taking the final `P`th root. That keeps nearest-neighbour ordering and avoids a root in the query path, as `SquaredEuclidean` does for `P = 2`.

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::{ImmutableKdTree, Minkowski};

let points = [[1.0f64, 2.0], [2.0, 2.0]];
let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points)?;

let nearest = tree
    .query(&[0.0, 0.0])
    .nearest_one::<Minkowski<3, f64>>()
    .execute();

assert_eq!(nearest.distance, 9.0);
assert_eq!(nearest.item, 0);
#     Ok(())
# }
```

Use `Minkowski` for integer powers `P >= 3`. `Minkowski<1, _>` and `Minkowski<2, _>` are rejected in favour of `Manhattan` and `SquaredEuclidean`.

> [!WARNING]
> `Minkowski<0, _>` compiles but returns the number of dimensions for every point, so it is not useful as a distance.

## Metric output types

The output type is separate from the coordinate type. A fixed-point tree can use a floating-point distance output, for example, and the radius type follows the metric output.

On an `f32` tree, `SquaredEuclidean<f32>` is the simplest choice. A wider output such as `SquaredEuclidean<f64>` also works and widens the accumulator:

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::{ImmutableKdTree, SquaredEuclidean};

let points = [[0.0f32, 0.0], [1.0, 1.0], [2.0, 2.0]];
let tree = ImmutableKdTree::<f32, 2>::new_from_slice(&points)?;

let nearest = tree
    .query(&[0.0, 0.0])
    .nearest_one::<SquaredEuclidean<f64>>()
    .execute();

assert_eq!(nearest.item, 0);
assert_eq!(nearest.distance, 0.0_f64);
#     Ok(())
# }
```

Use a wider output when the distance calculation would overflow or lose precision. `SquaredEuclidean` on a fixed-point tree is one case. Squaring an `n`-bit fixed-point value can need up to `2n` bits, and Kiddo has no wider fixed-point output, so use `f32` or `f64`. Narrow coordinates are another case. An `f16` tree, or an `f32` tree with very small values, can underflow or accumulate error when squared in the coordinate type. In `SquaredEuclidean`, a wider output such as `f64` widens coordinates before subtraction and squaring. The `f16` coordinate type requires the non-default `f16` feature.

For fixed-point coordinates, choose a supported output type, for example `f64`, and use that type for the metric parameter and radius. `Minkowski` requires a floating-point output type.

## Custom metrics

The built-in metrics cover most workloads. If you need a different notion of distance, see [custom metrics and QueryMetric](custom-metrics.md).

## Quick choice

Start with `SquaredEuclidean` unless you have a specific reason to use another metric.

Use `Manhattan` for grid-like movement, `Chebyshev` when the largest per-axis difference matters, and `Minkowski` for integer powers `P >= 3`.

Remember that `SquaredEuclidean` radii are `r^2` and `Minkowski<P, _>` radii are `r^P`.

Continue with the [query builder](query-builder.md).
