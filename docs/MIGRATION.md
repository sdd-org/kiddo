# Migrating from Kiddo v5 to v6

Kiddo v6 is a substantial rewrite. The public types, query API, result types, distance metrics, and feature set have all changed. This guide covers the changes between v5 and v6, with notes on earlier releases.

If you are upgrading several crates at once, migrate Kiddo on its own first so that compiler errors point at Kiddo rather than at unrelated dependency changes.

## Contents

- [Before You Start](#before-you-start)
- [Quick Reference](#quick-reference)
- [Tree Types and Construction](#tree-types-and-construction)
- [Queries](#queries)
- [Result Types](#result-types)
- [Distance Metrics](#distance-metrics)
- [Serialization](#serialization)
- [Common Compiler Errors and Fixes](#common-compiler-errors-and-fixes)
- [Earlier Versions](#earlier-versions)
- [v5.x](#v5x)
- [v3.x](#v3x)
- [v2.x](#v2x)
- [See Also](#see-also)

## Before You Start

- v6 requires Rust **1.89.0**. v5 required **1.85.0**.
- The `kiddo::float`, `kiddo::fixed`, and `kiddo::immutable` module paths are not part of the v6 public API. Mutable trees were exposed through `kiddo::float::kdtree` and `kiddo::fixed::kdtree` in v5. Use the crate-root `KdTree`, `ImmutableKdTree`, and `MutableKdTree` types.
- The convenience aliases store `u32` items in v6, where v5 aliases stored `u64` items.
- Query methods such as `nearest_one`, `nearest_n`, and `within` are replaced by a fluent builder starting at `.query(&point)`.
- `new_from_slice` and `add` are fallible in v6.
- The `rkyv` 0.7 feature is not available in v6. Use `rkyv_08`.
- The `tracing` feature is not available in v6. The `multi-threaded` feature is enabled by default.

A typical v6 dependency section looks like this:

```toml
[dependencies]
kiddo = "6.3.2"

# Optional features, only as needed:
# kiddo = { version = "6.3.2", features = ["serde", "rkyv_08"] }
```

## Quick Reference

| v5 (or earlier)                                                                 | v6                                                                                    |
| ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| `KdTree<A, K>` (mutable, `u64` items)                                           | `MutableKdTree<A, K>` (`u32` items)                                                   |
| `ImmutableKdTree<A, K>` (`u64` items)                                           | `ImmutableKdTree<A, K>` (`u32` items)                                                 |
| `kiddo::float::kdtree::KdTree`                                                  | `kiddo::KdTree` with explicit parameters, or an alias                                 |
| `tree.nearest_one::<D>(&q)`                                                     | `tree.query(&q).nearest_one::<D>().execute()`                                         |
| `tree.nearest_n::<D>(&q, n)`                                                    | `tree.query(&q).nearest_n::<D>(NonZeroUsize).execute()`                               |
| `tree.nearest_n_within::<D>(&q, r, n, sorted)`                                  | `tree.query(&q).nearest_n::<D>(n).within(r).execute()`                                |
| `tree.within::<D>(&q, r)`                                                       | `tree.query(&q).within::<D>(r).execute()`                                             |
| `tree.within_unsorted::<D>(&q, r)`                                              | `tree.query(&q).within::<D>(r).unsorted().execute()`                                  |
| `tree.within_unsorted_iter::<D>(&q, r)`                                         | `tree.query(&q).within::<D>(r).unsorted().iter()`                                     |
| `tree.best_n_within::<D>(&q, r, n)`                                             | `tree.query(&q).best_n_within::<D>(r, NonZeroUsize).execute()` returns a `BinaryHeap` |
| `tree.approx_nearest_one::<D>(&q)`                                              | `tree.query(&q).nearest_one::<D>().approx().execute()`                                |
| `within_exclusive` / `within_unsorted_exclusive` / `nearest_n_within_exclusive` | `.exclusive_boundaries()`                                                             |
| `NearestNeighbour { distance, item }`                                           | `QueryResultItem { point, item, distance }`                                           |
| `BestNeighbour { distance, item }`                                              | `BestQueryResultItem { point, item, distance }`                                       |
| `SquaredEuclidean`                                                              | `SquaredEuclidean<R>`                                                                 |
| `Manhattan`, `Chebyshev`                                                        | `Manhattan<R>`, `Chebyshev<R>`                                                        |
| `Minkowski<P>`                                                                  | `Minkowski<P, R>`                                                                     |
| `SquaredEuclidean` on `f64` tree                                                | `SquaredEuclidean<f64>`                                                               |
| `new_from_slice(&points)` returning `Self`                                      | `new_from_slice(&points)` returning `Result<Self, ConstructionError>`                 |
| `add(&point, item)` returning `()`                                              | `add(&point, item)` returning `Result<(), ConstructionError>`                         |
| `rkyv` feature (0.7)                                                            | `rkyv_08` feature only                                                                |
| `ArchivedR8KdTree`                                                              | `ArchivedKdTree`                                                                      |
| `serialize` feature (v4)                                                        | `serde`                                                                               |
| `serialize_rkyv` feature (v4)                                                   | `rkyv_08` feature only. Old v4 archives need rebuilding                               |
| `max_qty: usize` (v4)                                                           | `NonZero<usize>` (since v5)                                                           |

## Tree Types and Construction

### One Generic `KdTree`

v5 had separate implementations for floating-point and fixed-point trees, and separate mutable and immutable tree types. v6 has one generic `KdTree` which is configured by parameter:

```text
KdTree<A, T, SS, LS, K, B, ITEM_LEAF_MODE>
```

That's a lot of parameters. v6 provides some convenient type aliases for the most common use cases, so usually it is not necessary to fully specify all of them:

```rust
use kiddo::{ImmutableKdTree, MutableKdTree};

// Equivalent to KdTree<f64, u32, Eytzinger, VecOfArenas<f64, u32, 2, 32>, 2, 32>
type MyImmutableTree = ImmutableKdTree<f64, 2>;

// Equivalent to KdTree<f64, u32, Eytzinger, VecOfArrays<f64, u32, 2, 32>, 2, 32>
type MyMutableTree = MutableKdTree<f64, 2>;
```

v5 code that named the old aliases:

```rust
use kiddo::{ImmutableKdTree, KdTree};

let mut mutable: KdTree<f64, 2> = KdTree::new();
let immutable: ImmutableKdTree<f64, 2> = ImmutableKdTree::new_from_slice(&points);
```

becomes:

```rust
use kiddo::{ImmutableKdTree, MutableKdTree};

let mut mutable = MutableKdTree::<f64, 2>::default();
let immutable = ImmutableKdTree::<f64, 2>::new_from_slice(&points).unwrap();
```

The v6 convenience aliases use `u32` items. If you need a different item type, use the corresponding leaf-strategy alias:

```rust
use kiddo::{Eytzinger, VecOfArenasTree};

type ImmutableTreeU64 = VecOfArenasTree<f64, u64, Eytzinger, 2, 32>;
```

The older module paths such as `kiddo::immutable::float::kdtree::ImmutableKdTree` are not part of the v6 public API. Use the crate-root names instead.

### Immutable Trees and `new_from_slice`

In v5, `ImmutableKdTree::new_from_slice` returned the tree directly. In v6 it returns a `Result`, and construction can fail for invalid or unsupported input.

```rust
// v5
let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points);

// v6
let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points).unwrap();
```

v6 also has `new_from_entries`, `new_from_source`, and the corresponding `*_no_items` and `*_parallel` variants. The parallel variants require the `multi-threaded` feature.

### Mutable Trees, `add`, and Rebalancing

v5 mutable trees were usually created with `new()` or `with_capacity()`, and `add` returned `()`. In v6, use `default()` or the builder, and handle the result from `add`:

```rust
// v5
let mut tree: KdTree<f64, 2> = KdTree::new();
tree.add(&[1.0, 2.0], 100u64);

// v6
let mut tree = MutableKdTree::<f64, 2>::default();
tree.add(&[1.0, 2.0], 100u32).unwrap();
```

There is no direct public replacement for v5's `with_capacity`. Build the tree and then add points, or use bulk construction where the points are known up front.

v6 mutable trees do not perform continuous dynamic rebalancing. A stem strategy may rebuild a pathologically unbalanced layout during insertion, but workloads with substantial growth or heavy churn may still benefit from periodic rebuilds.

Mutable trees use fixed capacity buckets, with a default bucket size of 32. If more points in a bucket share the value on the dimension being split, the bucket cannot be split and construction or `add` returns `ConstructionError::UnsplittableBucket`. `ImmutableKdTree` uses soft-capacity buckets and can represent this data. The same soft-capacity behaviour is available through `FlatVec` and `VecOfArenas`, or by using a larger bucket size with the full `KdTree` type.

### Type Aliases and Module Paths

The old public module split has gone. In particular:

- `kiddo::immutable::*` is gone.
- `kiddo::float::kdtree::KdTree` is replaced by the generic crate-root `KdTree` or one of the aliases.
- `kiddo::fixed::kdtree::KdTree` is replaced by the generic `KdTree` parameterised with a fixed-point coordinate type.
- `kiddo::float::kdtree::ArchivedR8KdTree` is replaced by `kiddo::kd_tree::ArchivedKdTree`.

## Queries

### The Query Builder

Every query starts with `.query(&point)` or `.query_batch(&points)`. The chain then selects a query family and metric, applies options, and finishes with a terminal method.

The important default is that results include the stored item and the distance, but not the point. Point coordinates are available through result projection.

A complete v6 example:

```rust
use std::num::NonZeroUsize;

use kiddo::{ImmutableKdTree, SquaredEuclidean};

fn main() {
    let points = vec![[0.0f64, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];

    let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points).unwrap();
    let query = [0.0f64, 0.0];

    let nearest = tree
        .query(&query)
        .nearest_one::<SquaredEuclidean<f64>>()
        .execute();
    assert_eq!(nearest.distance, 0.0);
    assert_eq!(nearest.item, 0);

    let nearest_n = tree
        .query(&query)
        .nearest_n::<SquaredEuclidean<f64>>(NonZeroUsize::new(3).unwrap())
        .execute();
    assert_eq!(
        nearest_n
            .iter()
            .map(|result| (result.distance, result.item))
            .collect::<Vec<_>>(),
        vec![(0.0, 0), (2.0, 1), (8.0, 2)]
    );

    // SquaredEuclidean radii are squared distances.
    let within = tree
        .query(&query)
        .within::<SquaredEuclidean<f64>>(4.0)
        .execute();
    assert_eq!(
        within
            .iter()
            .map(|result| (result.distance, result.item))
            .collect::<Vec<_>>(),
        vec![(0.0, 0), (2.0, 1)]
    );

    let within_with_points = tree
        .query(&query)
        .within::<SquaredEuclidean<f64>>(4.0)
        .with_points()
        .execute();
    assert_eq!(within_with_points[1].point, [1.0, 1.0]);
}
```

### `nearest_one`

v5:

```rust
let nearest = tree.nearest_one::<SquaredEuclidean>(&query);
assert_eq!(nearest.distance, 0.0);
assert_eq!(nearest.item, 0);
```

v6:

```rust
let nearest = tree
    .query(&query)
    .nearest_one::<SquaredEuclidean<f64>>()
    .execute();
assert_eq!(nearest.distance, 0.0);
assert_eq!(nearest.item, 0);
```

The result is a `QueryResultItem`. Its `point` field is `()` unless point projection is enabled.

### `nearest_n` and Sorting

v5 took a plain `usize` and always returned sorted results:

```rust
let nearest_n = tree.nearest_n::<SquaredEuclidean>(&query, 3);
```

v6 takes a `NonZeroUsize`:

```rust
use std::num::NonZeroUsize;

let nearest_n = tree
    .query(&query)
    .nearest_n::<SquaredEuclidean<f64>>(NonZeroUsize::new(3).unwrap())
    .execute();
```

Results are sorted nearest-first by default. Add `.unsorted()` when traversal order is acceptable:

```rust
let nearest_n_unsorted = tree
    .query(&query)
    .nearest_n::<SquaredEuclidean<f64>>(NonZeroUsize::new(3).unwrap())
    .unsorted()
    .execute();
```

The v5 `nearest_n_within` combination becomes `nearest_n(n).within(radius)`:

```rust
// v5
let results = tree.nearest_n_within::<SquaredEuclidean>(
    &query,
    radius,
    NonZeroUsize::new(3).unwrap(),
    true,
);

// v6
let results = tree
    .query(&query)
    .nearest_n::<SquaredEuclidean<f64>>(NonZeroUsize::new(3).unwrap())
    .within(radius)
    .execute();
```

Use `.unsorted()` for v5's `sorted = false`, and `.exclusive_boundaries()` for `nearest_n_within_exclusive`.

### `within` and Radius Units

v5:

```rust
let within = tree.within::<SquaredEuclidean>(&query, radius);
let within_unsorted = tree.within_unsorted::<SquaredEuclidean>(&query, radius);
```

v6:

```rust
let within = tree
    .query(&query)
    .within::<SquaredEuclidean<f64>>(radius)
    .execute();

let within_unsorted = tree
    .query(&query)
    .within::<SquaredEuclidean<f64>>(radius)
    .unsorted()
    .execute();
```

The radius is expressed in the metric's output units. This is important for squared metrics: with `SquaredEuclidean`, a radius of `4.0` means a squared distance of 4, not a Euclidean distance of 4. This is the same convention as v5, but the v6 type system also allows the metric output type to be wider than the stored coordinate type.

Radius bounds are inclusive by default. Use `.exclusive_boundaries()` for strictly-less-than semantics:

```rust
let strictly_inside = tree
    .query(&query)
    .within::<SquaredEuclidean<f64>>(radius)
    .exclusive_boundaries()
    .execute();
```

For streaming, v5's `within_unsorted_iter` becomes:

```rust
let iter = tree
    .query(&query)
    .within::<SquaredEuclidean<f64>>(radius)
    .unsorted()
    .iter();
```

### `best_n_within`

v5 returned an iterator over `BestNeighbour` values:

```rust
let best = tree.best_n_within::<SquaredEuclidean>(&query, radius, 3);
```

v6 takes a `NonZeroUsize` and returns a `BinaryHeap<BestQueryResultItem<...>>`:

```rust
use std::num::NonZeroUsize;

let best = tree
    .query(&query)
    .best_n_within::<SquaredEuclidean<f64>>(
        radius,
        NonZeroUsize::new(3).unwrap(),
    )
    .execute();

let sorted = best.into_sorted_vec();
```

"Best" is still determined by item ordering, with smaller item values ranking better. The v6 `BestQueryResultItem` exposes `.distance`, `.item`, and `.point` in the same way as `QueryResultItem`.

### Approximate Search

v5's separate `approx_nearest_one` method on immutable trees becomes a modifier on `nearest_one`:

```rust
let approx = tree
    .query(&query)
    .nearest_one::<SquaredEuclidean<f64>>()
    .approx()
    .execute();
```

Approximate search is only available for `nearest_one` and requires a metric whose output type matches the coordinate type.

## Result Types

### `QueryResultItem` and `BestQueryResultItem`

v5 returned:

```rust
use kiddo::{BestNeighbour, NearestNeighbour};

NearestNeighbour { distance: 0.0, item: 0 };
BestNeighbour { distance: 0.0, item: 0 };
```

v6 returns:

```rust
use kiddo::{BestQueryResultItem, QueryResultItem};

QueryResultItem { point: (), distance: 0.0, item: 0 };
BestQueryResultItem { point: (), distance: 0.0, item: 0 };
```

The fields are public. The main change is the extra `point` field, plus the possibility that the distance type is a widened output type rather than the coordinate type.

### Result Projection

The default result projection matches v5: each result contains `distance` and `item`. v6 adds a `point` field, which is `()` by default because point projection is disabled. Projection is configurable in v6. See the [result projection docs](https://docs.rs/kiddo/latest/kiddo/struct.QueryBuilder.html#result-content) for `with_points`, `without_distances`, and related methods.

### `NearestNeighbour`, `BestNeighbour`, and Tuples

`NearestNeighbour` and `BestNeighbour` are not part of the v6 public API. Replace field access with the equivalent `QueryResultItem` or `BestQueryResultItem` access:

```rust
// v5
let (distance, item) = (nearest.distance, nearest.item);

// v6
let (distance, item) = (nearest.distance, nearest.item);
```

The field names are unchanged, so struct field access usually works once the calls are migrated, but the struct names themselves have changed. Code that relied on the exact concrete type, or on constructing `NearestNeighbour` directly, needs to use the new result struct instead.

## Distance Metrics

### Built-in Metrics and Type Parameters

In v6, the built-in metrics carry their output type as a parameter. On an `f64` tree, `SquaredEuclidean` becomes `SquaredEuclidean<f64>`:

| v5                 | v6                    |
| ------------------ | --------------------- |
| `SquaredEuclidean` | `SquaredEuclidean<R>` |
| `Manhattan`        | `Manhattan<R>`        |
| `Chebyshev`        | `Chebyshev<R>`        |
| `Minkowski<P>`     | `Minkowski<P, R>`     |

The metric is chosen when the query family is selected:

```rust
let nearest = tree
    .query(&query)
    .nearest_one::<SquaredEuclidean<f64>>()
    .execute();
```

For fixed-point trees the output type may be a floating-point or wider integer type, which is why the output parameter is separate from the coordinate type.

### Custom Metrics: `DistanceMetric` and `QueryMetric`

Custom metrics need the most work during migration.

v5 custom metrics implemented `DistanceMetric<A, const K: usize>` with `dist`, `dist1`, and an optional `accumulate` override. v6 splits the scalar behaviour into `DistanceMetricScalar<A>` and adds architecture-specific SIMD traits.

The scalar portion of a simple custom metric looks like this:

```rust
use kiddo::dist::DistanceMetricScalar;

struct AbsDistance;

impl DistanceMetricScalar<f64> for AbsDistance {
    type Output = f64;

    fn widen_coord(a: f64) -> f64 {
        a
    }

    fn dist1(a: f64, b: f64) -> f64 {
        (a - b).abs()
    }
}
```

The scalar methods define the metric, but they are not enough on their own for `.execute()`. The metric must also implement the SIMD metric traits: `DistanceMetricAvx512`, `DistanceMetricAvx2`, `DistanceMetricNeon`, and `DistanceMetricWasmSimd`. When SIMD is disabled these can be empty impls. When SIMD is enabled they name the appropriate leaf operations. These impls are currently required boilerplate even when the metric has no SIMD-specific behaviour. The full scaffolding is in `tests/custom_query_metric.rs`.

`QueryMetric` is not a second trait you implement by hand. It is a sealed blanket bound used by generic helpers that need to execute a query with an unknown metric. Implementing the required `DistanceMetric` pieces is enough for the metric to satisfy `QueryMetric`.

### Widened Output Types and Fixed-Point Coordinates

In v5, a metric returned the same type as the coordinate. v6 lets the metric define an associated `Output` type and widens coordinates through `widen_coord`. This is most visible with fixed-point trees, where coordinates may be fixed-point but distances may be calculated as `f32` or `f64`.

When migrating fixed-point code:

- choose the distance output type explicitly in the metric parameter.
- make the radius type match that output type.
- inspect `QueryResultItem`'s distance type rather than assuming it equals the coordinate type.

## Serialization

### Removing `rkyv` 0.7 and Using `rkyv_08`

v5 could be built with `rkyv` 0.7, `rkyv_08`, or both. v6 supports only `rkyv_08`:

```toml
# v5
kiddo = { version = "5.3.3", features = ["rkyv_08"] }

# v6
kiddo = { version = "6.3.2", features = ["rkyv_08"] }
```

The archived tree type has a different path and name in v6:

```rust
// v5
use kiddo::float::kdtree::ArchivedR8KdTree;

// v6
use kiddo::kd_tree::ArchivedKdTree;
```

Code using the v4 `serialize_rkyv` feature should use `rkyv_08` instead. There is no v6 path for rkyv 0.7 archives.

Because the tree layout changed substantially between major versions, treat archives written by older Kiddo versions as incompatible unless you have verified otherwise. Rebuild and reserialise from source data when upgrading, rather than assuming an old archive can be read by v6.

### `serde`

The `serde` feature name is unchanged from v5. Deserialised data should still be regenerated across major versions rather than assumed to be wire-compatible, for the same reason as rkyv archives: the internal tree representation changed. If your application persists trees across a Kiddo upgrade, version the on-disk format or rebuild on load.

## Common Compiler Errors and Fixes

- **`no method named nearest_one`**: v6 query methods are builder methods. Start with `.query(&point)`.
- **`cannot infer type parameter R`**: annotate the metric output, for example `SquaredEuclidean<f64>` instead of `SquaredEuclidean`.
- **`expected NonZero<usize>`**: use `NonZeroUsize::new(n).unwrap()` or `NonZero::new(n).unwrap()`.
- **`no function or associated item named new found for MutableKdTree`**: use `MutableKdTree::default()` or `KdTree::builder()`.
- **`this function takes 7 generic arguments but 2 were supplied`**: use the `ImmutableKdTree` or `MutableKdTree` alias, or spell out the full `KdTree` parameters.
- **`expected QueryResultItem, found tuple`**: v6 returns result structs, not tuples or `NearestNeighbour`.
- **`feature 'rkyv' does not exist`**: use the `rkyv_08` Cargo feature in v6. The rkyv 0.7 feature is not available.
- **`unresolved import kiddo::float::kdtree::ArchivedR8KdTree`**: use `kiddo::kd_tree::ArchivedKdTree` with the `rkyv_08` feature.
- **`feature tracing does not exist`**: remove the feature from your dependency declaration. Use your application's own logging setup instead.
- **`new_from_slice` returns a `Result`**: add `.unwrap()`, or propagate the `ConstructionError`.
- **`add` returns a `Result`**: handle or propagate it. v5 discarded the result.
- **`best_n_within` returns a `BinaryHeap`**: call `.into_iter()` or `.into_sorted_vec()` instead of treating it as an iterator directly.
- **parallel construction APIs are missing**: enable the `multi-threaded` feature. With it disabled, `ParallelConstruction`, `with_parallel_construction`, and the `*_parallel` constructors are not compiled.
- **`with_capacity` is missing**: v6 has no direct public replacement. Build then insert, or use bulk construction.

## Earlier Versions

The v4 query API is close to v5. For v4 code, apply the v4 to v5 changes first, then the v5 to v6 changes above.

v4 to v5 changes:

- `max_qty` changed from `usize` to `NonZero<usize>`.
- `serialize` was renamed to `serde`.
- `serialize_rkyv` was replaced by the `rkyv` feature, and `rkyv_08` was added.
- `global_allocate` was removed.
- `ImmutableKdTree` was rewritten in v5, fixing problems with repeated coordinate values such as flat point-cloud planes and improving construction performance.

v4 to v6 mapping:

| v4                                                                       | v6                                                   |
| ------------------------------------------------------------------------ | ---------------------------------------------------- |
| `KdTree<A, K>`                                                           | `MutableKdTree<A, K>` (`u32` items)                  |
| `ImmutableKdTree<A, K>`                                                  | `ImmutableKdTree<A, K>` (`u32` items)                |
| `nearest_one`, `nearest_n`, `within`, `within_unsorted`, `best_n_within` | builder queries                                      |
| `max_qty: usize`                                                         | `NonZeroUsize`                                       |
| `serialize`                                                              | `serde`                                              |
| `serialize_rkyv` (rkyv 0.7)                                              | `rkyv_08` feature only. Old archives need rebuilding |
| `NearestNeighbour`, `BestNeighbour`                                      | `QueryResultItem`, `BestQueryResultItem`             |

## v5.x

Version 5 bundled a complete re-write of [`ImmutableKdTree`](https://docs.rs/kiddo/5.0.0/kiddo/type.ImmutableKdTree.html) alongside some rationalization of feature names and a change of type of the `max_qty` parameter present in some query methods from `usize` to `NonZero<usize>`.

### `ImmutableKdTree` rewrite

The v5 rewrite fixed problems with data containing many points that shared a value on one or more axes, such as point-cloud data on a flat axis-aligned plane. Query performance was often faster than v4, though sometimes slightly slower. Differences were generally small. Construction was considerably faster, with up to a 2x speedup that grew with tree size. Memory efficiency also improved slightly.

### Modified van Emde Boas Stem Ordering

The experimental `modified_van_emde_boas` feature allowed an alternative stem node ordering mode to be enabled. This mode was more cache-friendly. Under the standard Eytzinger ordering, a new cache line would be fetched for almost every level traversed within the stem nodes beyond the third level. The Modified van Emde Boas ordering was more cache efficient - meaning that on CPU architectures with a 64-byte cache line (ie almost all of them in servers, desktops and laptops), a cache line needed fetching only once every 3 stem levels for f64, and every 4 levels for f32. On architectures with a 128-byte cache lines (some Apple M3 and newer at the moment), this is every 4 levels for f64 and every 5 levels for f32. The downside was that logic to calculate the next stem index was significantly more complex than with the Eytzinger layout, requiring around 10 integer ops (one being a divide) vs just one integer op (a shift) for Eytzinger. Performance with `modified_van_emde_boas` was between 1% faster and 5% slower than standard on tested machines. The result depends on the machine.

### Feature name changes

Feature names were rationalised in v5:

- `serialize_rkyv` was removed. `rkyv` alone enabled rkyv serialization.
- `serialize` was renamed to `serde`.
- `half` was renamed to `f16`.

### `max_qty` Changed to `NonZero<usize>`

Setting `max_qty` to zero in version 4.2.1 with `sorted = false` caused a panic. Since a zero `max_qty` is not meaningful, the type changed to `NonZero<usize>` in v5, making it a compile-time check.

### `ImmutableKdTree` + `rkyv`

The v5 [`ImmutableKdTree`](https://docs.rs/kiddo/5.0.0/kiddo/type.ImmutableKdTree.html) used an Aligned Vec internally for storing stem nodes. It was not possible to zero-copy deserialize into an Aligned Vec with `rkyv` as there is no guarantee that the stem vec in the underlying buffer respects the alignment. As such, unfortunately this meant that [`ImmutableKdTree`](https://docs.rs/kiddo/5.0.0/kiddo/type.ImmutableKdTree.html) itself couldn't be fully zero-copy serialized / deserialized, but there were some related types that were provided that allowed zero-copy deserialization to be performed for all other parts of the tree except for the stems, which themselves got copied into an aligned array from the buffer. In practice this was still very fast as the stems were only a very small part of the overall tree.

The v5 examples `immutable-rkyv-serialize` and `immutable-rkyv-deserialize` show this approach.

## v3.x

Version 3.x changed the distance metrics syntax, switching from function pointers to a trait-based approach that permitted some ergonomics and performance improvements. This was a breaking change though: whereas prior to v3, you may have had queries that looked like this:

```
use kiddo::distance::squared_euclidean;
let result = kdtree.nearest_one(&[0f64, 0f64], &squared_euclidean);
```

For v3 onwards, you needed to switch to this syntax:

```
use kiddo::SquaredEuclidean;
let result = kdtree.nearest_one::<SquaredEuclidean>(&[0f64, 0f64]);
```

V3 also introduced the [`ImmutableKdTree`](https://docs.rs/kiddo/3.0.0/kiddo/type.ImmutableKdTree.html) variant. It was designed for use cases where all the points that you needed to add to the tree were known up-front, and no modifications needed to be made after the tree was initially populated. [`ImmutableKdTree`](https://docs.rs/kiddo/3.0.0/kiddo/type.ImmutableKdTree.html) balanced and optimised the tree at construction time, ensuring much more efficient memory usage (and a correspondingly smaller size on-disk for serialized trees). Since the interior nodes of the [`ImmutableKdTree`](https://docs.rs/kiddo/3.0.0/kiddo/type.ImmutableKdTree.html) also took up less space in memory, more of them could fit in the CPU cache, potentially improving performance in some cases.

## v2.x

Version 2.x was a complete rewrite, providing:

- a new internal architecture for **much-improved performance**.
- Added **integer / fixed point support** via the [`Fixed`](https://docs.rs/fixed/latest/fixed/) library.
- **instant zero-copy deserialization** and serialization via [`Rkyv`](https://docs.rs/rkyv/latest/rkyv/) ([`Serde`](https://docs.rs/serde/latest/serde/) still available).
- See the [changelog](https://github.com/sdd-org/kiddo/blob/master/CHANGELOG.md) for a detailed run-down on all the changes made in v2.

## See Also

- [README](../README.md) for current usage and feature descriptions.
- [CHANGELOG](../CHANGELOG.md) for the release history.
- [Examples](../examples/Readme.md) for v6 usage examples.
- [docs.rs/kiddo](https://docs.rs/kiddo) for the generated API documentation.
- [Issue tracker](https://github.com/sdd-org/kiddo/issues) for migration problems not covered here.
