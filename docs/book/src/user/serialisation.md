# Serialisation and zero-copy

Kiddo can serialise owned trees and load archived trees for read-only queries. Serialisation is opt-in.

## Feature flags

| Feature   | Adds                                 |
| --------- | ------------------------------------ |
| `serde`   | Serde support for owned trees        |
| `rkyv_08` | rkyv 0.8 archives and archived trees |

Kiddo v6 does not support rkyv 0.7. Use `rkyv_08` for zero-copy work.

## rkyv_08

Enable the feature in `Cargo.toml`:

```toml
[dependencies]
kiddo = { version = "6.4.0", features = ["rkyv_08"] }
rkyv = "0.8"
```

Kiddo does not re-export rkyv. Kiddo also needs its cached stem data to be cacheline-aligned. `rkyv::to_bytes` returns a buffer with 16-byte alignment, so use `to_bytes_in` with `AlignedVec::<128>` or write the archive to a file and memory-map it.

```rust,ignore
use kiddo::ImmutableKdTree;
use rkyv::rancor::Error as RkyvError;

let points = [[0.0f64, 0.0], [1.0, 1.0], [2.0, 2.0]];
let tree = ImmutableKdTree::<f64, 2>::new_from_slice(&points)?;
let bytes = rkyv::api::high::to_bytes_in::<_, RkyvError>(
    &tree,
    rkyv::util::AlignedVec::<128>::new(),
)?;
```

Deserialise into an owned tree with `rkyv::from_bytes` when you need a mutable or owned tree:

```rust,ignore
use kiddo::ImmutableKdTree;
use rkyv::rancor::Error as RkyvError;

let tree = rkyv::from_bytes::<ImmutableKdTree<f64, 2>, RkyvError>(bytes.as_slice())?;
```

For query-only loading, access an [`ArchivedKdTree`](https://docs.rs/kiddo/latest/kiddo/kd_tree/struct.ArchivedKdTree.html). `access` validates the archive. `access_unchecked` skips validation and is only appropriate for trusted data:

```rust,ignore
use kiddo::kd_tree::ArchivedKdTree;
use kiddo::leaf_strategies::VecOfArenas;
use kiddo::Eytzinger;
use rkyv::rancor::Error as RkyvError;

type ArchivedTree =
    ArchivedKdTree<f64, u32, Eytzinger, VecOfArenas<f64, u32, 2, 32>, 2, 32>;

let archived = rkyv::access::<ArchivedTree, RkyvError>(bytes.as_slice())?;
let nearest = archived
    .query(&[0.0, 0.0])
    .nearest_one::<kiddo::SquaredEuclidean<f64>>()
    .execute();
```

## Memory-mapped archives

Archived trees work well with memory-mapped files. Loading an archive does not rebuild the tree. The data stays read-only, and queries run directly against the mapped archive. The examples cover the file, `memmap`, and mapping setup.

## serde

The `serde` feature adds `Serialize` and `Deserialize` to owned trees. This is useful when your application already uses a serde format.

```toml
[dependencies]
kiddo = { version = "6.4.0", features = ["serde"] }
```

For a complete example, see `examples/serde.rs`.

## Version compatibility

Treat serialised trees and archives as tied to the Kiddo major version, the rkyv 0.8 archive format, and the target endianness and pointer width. The internal tree layout can change between major versions. Rebuild and reserialise when you upgrade Kiddo.

## See also

- [Choosing a tree](choosing-a-tree.md)
- [The query builder](query-builder.md)
- [rkyv examples](https://github.com/sdd-org/kiddo/tree/master/examples)
- [serde example](https://github.com/sdd-org/kiddo/blob/master/examples/serde.rs)
