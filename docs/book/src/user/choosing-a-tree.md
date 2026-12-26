# Choosing a tree

This page helps you choose between an immutable and a mutable Kiddo tree.

A k-d tree stores low-dimensional points in a tree so nearest-neighbour queries can skip most of the data. Kiddo has one generic [`KdTree`](https://docs.rs/kiddo/latest/kiddo/kd_tree/struct.KdTree.html) and two convenience aliases for the common cases: [`ImmutableKdTree`](https://docs.rs/kiddo/latest/kiddo/type.ImmutableKdTree.html) and [`MutableKdTree`](https://docs.rs/kiddo/latest/kiddo/type.MutableKdTree.html). They share the same query API, so the choice depends on how the tree is used after construction.

An item is the payload stored with each point. Kiddo tree types combine a stem strategy for the internal structure with a leaf strategy for point storage. The convenience aliases choose both for you.

[Choosing a metric](choosing-a-metric.md) is a separate decision. One tree can be queried with different metrics.

## Immutable or mutable

| Need                                          | Use                                                                                                                       |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Build once, then query many times             | [`ImmutableKdTree`](https://docs.rs/kiddo/latest/kiddo/type.ImmutableKdTree.html)                                         |
| Add or remove points after construction       | [`MutableKdTree`](https://docs.rs/kiddo/latest/kiddo/type.MutableKdTree.html)                                             |
| Replace the item stored for an existing point | Either default alias with `replace_item`                                                                                  |
| Zero-copy read-only loading with `rkyv_08`    | [`ImmutableKdTree`](https://docs.rs/kiddo/latest/kiddo/type.ImmutableKdTree.html)                                         |
| Change points frequently                      | [`MutableKdTree`](https://docs.rs/kiddo/latest/kiddo/type.MutableKdTree.html), or rebuild periodically from a fresh slice |

The `rkyv_08` feature can load a prebuilt tree from an archive without rebuilding it. Archived trees are read-only. `ImmutableKdTree` is the recommended starting point for this workflow, and a mutable tree can also be archived for query-only use.

For read-heavy workloads, start with `ImmutableKdTree`. Bulk construction balances the tree and targets query performance.

An immutable tree keeps its points fixed, but it can replace the item stored for an existing point with `replace_item` when its leaf strategy supports in-place replacement. The default `ImmutableKdTree` alias does. A custom leaf strategy may not support it.

Mutable trees support insertion and removal. They do not continuously rebalance, although a stem strategy may rebuild a pathologically unbalanced layout. Under heavy growth or churn, periodic rebuilds from a fresh slice can be appropriate.

## Immutable trees

Build an immutable tree from a slice of points:

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::{ImmutableKdTree, SquaredEuclidean};

let points = [[0.0f64, 0.0], [1.0, 1.0], [2.0, 2.0]];
let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points)?;

let nearest = tree
    .query(&[0.1, 0.1])
    .nearest_one::<SquaredEuclidean<f64>>()
    .execute();

assert_eq!(nearest.item, 0);
#     Ok(())
# }
```

`new_from_slice` stores the index of each point as its item. It returns a `Result` because bulk construction can fail, including when a generated item index does not fit the item type.

When the points come with their own item values, use `new_from_entries`. Each entry is an `(item, point)` pair:

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::ImmutableKdTree;

let entries = [(10u32, [0.0f64, 0.0]), (11, [1.0, 1.0])];
let tree = ImmutableKdTree::<f64, 2>::new_from_entries(&entries)?;

assert_eq!(tree.size(), 2);
#     Ok(())
# }
```

An immutable tree can still replace the item stored for an existing point:

```rust
# extern crate kiddo;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use kiddo::{ImmutableKdTree, SquaredEuclidean};

let entries = [(10u32, [0.0f64, 0.0]), (11, [1.0, 1.0])];
let mut tree = ImmutableKdTree::<f64, 2>::new_from_entries(&entries)?;
tree.replace_item(&[1.0, 1.0], 11, 99)?;

let nearest = tree
    .query(&[1.0, 1.0])
    .nearest_one::<SquaredEuclidean<f64>>()
    .execute();

assert_eq!(nearest.item, 99);
assert_eq!(tree.size(), 2);
#     Ok(())
# }
```

`replace_item` searches the leaf selected by `point` and swaps the first exact `(point, old_item)` match. It returns [`MutationError::EntryNotFound`](https://docs.rs/kiddo/latest/kiddo/kd_tree/enum.MutationError.html) if no exact match is present. The point coordinates and tree size stay unchanged. The tree structure stays fixed, so this does not add or remove points.

## Mutable trees

A mutable tree starts empty and grows with `add`:

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::{MutableKdTree, SquaredEuclidean};

let mut tree = MutableKdTree::<f64, 2>::default();
tree.add(&[0.0, 0.0], 0u32)?;
tree.add(&[1.0, 1.0], 1u32)?;

let nearest = tree
    .query(&[0.1, 0.1])
    .nearest_one::<SquaredEuclidean<f64>>()
    .execute();

assert_eq!(nearest.item, 0);
#     Ok(())
# }
```

`add` returns a `Result` because insertion can fail when the target bucket is full and cannot be split.

## Same query API

Queries do not depend on which alias you chose:

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::{ImmutableKdTree, MutableKdTree, SquaredEuclidean};

let query = [0.0f64, 0.0];

let immutable = ImmutableKdTree::<f64, 2>::new_from_slice(&[[0.0, 0.0], [1.0, 1.0]])?;
let mut mutable = MutableKdTree::<f64, 2>::default();
mutable.add(&[0.0, 0.0], 0u32)?;
mutable.add(&[1.0, 1.0], 1u32)?;

let a = immutable
    .query(&query)
    .nearest_one::<SquaredEuclidean<f64>>()
    .execute();
let b = mutable
    .query(&query)
    .nearest_one::<SquaredEuclidean<f64>>()
    .execute();

assert_eq!(a.item, b.item);
#     Ok(())
# }
```

## Item types

The convenience aliases store `u32` items, which is the right choice for most trees. With `new_from_slice`, items are source indices, so `u16` covers up to 65,536 points. With `new_from_entries`, the item type is independent of point count.

If memory or serialised size matters and you store up to 65,536 points, consider `u16`. A smaller item type can improve performance when more leaves fit in the CPU cache, though alignment can also make performance slightly worse. `u64` is available when you need it, but a tree with more than four billion items is unlikely, so capacity alone rarely calls for `u64`.

To use `u16` or `u64` items, choose the leaf-strategy alias that matches whether the tree is immutable or mutable:

```rust
# extern crate kiddo;
# fn main() -> Result<(), kiddo::kd_tree::ConstructionError> {
use kiddo::{Eytzinger, VecOfArenasTree, VecOfArraysTree};

type ImmutableTreeU16 = VecOfArenasTree<f64, u16, Eytzinger, 2, 32>;
type ImmutableTreeU64 = VecOfArenasTree<f64, u64, Eytzinger, 2, 32>;
type MutableTreeU16 = VecOfArraysTree<f64, u16, Eytzinger, 2, 32>;
type MutableTreeU64 = VecOfArraysTree<f64, u64, Eytzinger, 2, 32>;

let points = [[0.0f64, 0.0], [1.0, 1.0]];
let tree: ImmutableTreeU16 = ImmutableTreeU16::new_from_slice(&points)?;
assert_eq!(tree.size(), 2);
#     Ok(())
# }
```

The third generic parameter is the stem strategy. The alias fixes the leaf strategy: arenas for immutable trees, arrays for mutable trees. See the [`leaf_strategies`](https://docs.rs/kiddo/latest/kiddo/leaf_strategies/index.html) and [`stem_strategies`](https://docs.rs/kiddo/latest/kiddo/stem_strategies/index.html) modules for the underlying types.

## Bucket capacity and unsplittable data

Mutable trees store points in fixed capacity buckets, the fixed-size storage inside each leaf, with a default bucket size of 32. A full bucket cannot be split when every point in it has the same value on the chosen split dimension. With the default bucket size, adding a 33rd point that shares that coordinate with all 32 existing points returns [`ConstructionError::UnsplittableBucket`](https://docs.rs/kiddo/latest/kiddo/kd_tree/enum.ConstructionError.html).

Immutable trees use soft capacity buckets, which can grow beyond the nominal bucket size when needed, so they can represent that data. The `FlatVec` and `VecOfArenas` leaf strategies are also soft, but they are immutable. Increasing the bucket size on a hard bucket raises the limit but does not make it soft.

## Quick choice

Use `ImmutableKdTree` when the points are known up front and the tree is mostly read.

Use `MutableKdTree` when points need to be added or removed. Under heavy growth or churn, periodic rebuilds from a fresh slice can be appropriate.

Continue with [choosing a metric](choosing-a-metric.md), then the [query builder](query-builder.md).
