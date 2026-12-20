# The query builder

This page shows how to build and run a query against a [`KdTree`](https://docs.rs/kiddo/latest/kiddo/kd_tree/struct.KdTree.html). Batch queries have their own [page](batch.md).

## Start a query

Start with a tree and a point. Choose the query family and metric on the builder, then finish with a terminal method:

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::{ImmutableKdTree, SquaredEuclidean};

let points = [[0.0f64, 0.0], [1.0, 1.0], [2.0, 2.0]];
let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points)?;
let query = [0.0f64, 0.0];

let nearest = tree
    .query(&query)
    .nearest_one::<SquaredEuclidean<f64>>()
    .execute();

assert_eq!(nearest.item, 0);
assert_eq!(nearest.distance, 0.0);
#     Ok(())
# }
```

The result is a [`QueryResultItem`](https://docs.rs/kiddo/latest/kiddo/struct.QueryResultItem.html) with `item` and `distance`. The `point` field is `()` by default.

## Query families

Each family selects a result shape:

| Query                       | Builder                             | Result                                                                                                  |
| --------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------- |
| One nearest item            | `.nearest_one::<D>()`               | `QueryResultItem`                                                                                       |
| Nearest `n` items           | `.nearest_n::<D>(n)`                | `Vec<QueryResultItem>`                                                                                  |
| Nearest `n` inside a radius | `.nearest_n::<D>(n).within(radius)` | `Vec<QueryResultItem>`                                                                                  |
| Every item inside a radius  | `.within::<D>(radius)`              | `Vec<QueryResultItem>`                                                                                  |
| Best `n` inside a radius    | `.best_n_within::<D>(radius, n)`    | [`BinaryHeap<BestQueryResultItem>`](https://docs.rs/kiddo/latest/kiddo/struct.BestQueryResultItem.html) |
| Approximate nearest item    | `.nearest_one::<D>().approx()`      | `QueryResultItem`                                                                                       |

`nearest_n` and `best_n_within` take a `NonZeroUsize`. Radius values use the metric output units. See [choosing a metric](choosing-a-metric.md) for squared and powered units.

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use std::num::NonZeroUsize;

use kiddo::{ImmutableKdTree, SquaredEuclidean};

let points = [[0.0f64, 0.0], [1.0, 1.0], [2.0, 2.0]];
let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points)?;
let query = [0.0f64, 0.0];
let n = NonZeroUsize::new(2).expect("2 is non-zero");

let nearest_n = tree
    .query(&query)
    .nearest_n::<SquaredEuclidean<f64>>(n)
    .execute();
let within = tree
    .query(&query)
    .within::<SquaredEuclidean<f64>>(4.0)
    .execute();
let best = tree
    .query(&query)
    .best_n_within::<SquaredEuclidean<f64>>(4.0, n)
    .execute()
    .into_sorted_vec();

assert_eq!(nearest_n.len(), 2);
assert_eq!(within.len(), 2);
assert_eq!(best.len(), 2);
#     Ok(())
# }
```

`best_n_within` ranks by item ordering, not by distance. The single-point query returns a `BinaryHeap`. Call `into_sorted_vec` when you need item ordering. Iteration order of the heap is unspecified.

## Query order and options

The hard ordering constraints are:

1. Start with `.query(&point)` or `.query_batch(&points)`.
2. Add `.periodic_boundary_condition(&box_size)` before choosing the query family. Every value in `box_size` must be strictly positive. Invalid values panic when the query runs.
3. Choose the query family and metric.
4. Add `.approx()` only after `nearest_one`.
5. Add `.exclusive_boundaries()` for radius-bounded families. The default is inclusive `<= radius`. Exclusive means strict `< radius`.
6. Add `.unsorted()` for `nearest_n`, `nearest_n(...).within(...)`, or `within`.
7. Add result projection methods. `.with_points()` is Cartesian-only.
8. Finish with `.execute()`, `.checked()`, `.iter()`, or `.visit(...)` where the family supports it.

`.approx()` on a periodic `nearest_one()` query drops the periodic conditions. Use exact periodic search when wrapping matters.

`best_n_within` is Cartesian-only and does not support `.unsorted()`.

`nearest_n`, `nearest_n(...).within(...)`, and `within` return results sorted by distance by default. Add `.unsorted()` to skip distance sorting. For `within(...)`, this returns traversal order. For the `nearest_n` families, the order is unspecified and may still be sorted for small `n` or periodic queries.

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::{ImmutableKdTree, SquaredEuclidean};

let points = [[0.0f64, 0.0], [1.0, 1.0], [2.0, 2.0]];
let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points)?;
let query = [0.0f64, 0.0];

let unsorted = tree
    .query(&query)
    .within::<SquaredEuclidean<f64>>(4.0)
    .unsorted()
    .execute();

assert_eq!(unsorted.len(), 2);
#     Ok(())
# }
```

## Result projection

By default, results include `item` and `distance`. Add `.with_points()` to include coordinates. Use `.with_items()` or `.with_distances()` when a previous projection removed a field.

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::{ImmutableKdTree, SquaredEuclidean};

let points = [[0.0f64, 0.0], [1.0, 1.0]];
let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points)?;

let with_points = tree
    .query(&[0.0, 0.0])
    .within::<SquaredEuclidean<f64>>(1.0)
    .with_points()
    .execute();

assert_eq!(with_points[0].point, [0.0, 0.0]);
#     Ok(())
# }
```

## Result capacity

For an eager `within` query, `.with_result_capacity(n)` reserves space before `execute`. The value must be greater than zero. It is an allocation hint and does not limit the result count.

## Terminals

- `.execute()` runs the query and returns results.
- `.checked()` is available for `nearest_one` and approximate nearest-one queries. It returns `None` for an empty tree.
- `.iter()` returns a lazy iterator for Cartesian `within(...).unsorted()` queries.
- `.visit(visitor)` calls a visitor for each result in a Cartesian `within(...).unsorted()` query.

## Batch queries

`.query_batch(&queries)` applies the same builder configuration to many query points and returns results indexed by query position. See [batch queries](batch.md).

## Scratch storage

For repeated compatible queries, [`KdTree::create_scratch()`](https://docs.rs/kiddo/latest/kiddo/kd_tree/struct.KdTree.html#method.create_scratch) creates reusable [`QueryScratch`](https://docs.rs/kiddo/latest/kiddo/kd_tree/struct.QueryScratch.html) storage. Pass it with `.with_scratch(&mut scratch)` before the terminal method. Scratch is available for Cartesian, non-approximate queries without point projection, and supports `execute` and `visit` rather than `iter`. Select a suitable scratch type with the metric.

## See also

- [Choosing a tree](choosing-a-tree.md)
- [Choosing a metric](choosing-a-metric.md)
- [Boundaries, projection, and periodic conditions](boundaries.md)
- [Batch queries](batch.md)
- [Result capacity, collections, and scratch](tuning.md)
- [Construction errors and edge cases](errors.md)
