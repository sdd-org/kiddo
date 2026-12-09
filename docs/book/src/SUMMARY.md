# Summary

[Introduction](README.md)

# User guide

- [Installation and features](user/installation.md)
- [Your first tree and query](user/first-tree.md)
- [Choosing a tree](user/choosing-a-tree.md)
- [Choosing a metric](user/choosing-a-metric.md)
- [Coordinates and payloads](user/coordinates.md)
- [The query builder](user/query-builder.md)
- [Boundaries, projection, and periodic conditions](user/boundaries.md)
- [Batch queries](user/batch.md)
- [Result capacity, collections, and scratch](user/tuning.md)
- [Serialization and zero-copy](user/serialization.md)
- [Custom metrics and QueryMetric](user/custom-metrics.md)
- [Construction errors and edge cases](user/errors.md)

# Migration

- [Migrating from v5](migration/v5-to-v6.md)
- [Version history](migration/history.md)

# Examples

- [Overview](examples/index.md)
- [Cities and geospatial data](examples/cities.md)
- [Serde serialization](examples/serde.md)
- [Rkyv and zero-copy](examples/rkyv.md)
- [Point clouds: CSV and LAS](examples/pointclouds.md)
- [Embedded and WASM](examples/embedded.md)

# Performance

- [Benchmarking overview](performance/overview.md)
- [Reproducible local benchmarking](performance/local.md)
- [CI benchmark options](performance/ci.md)
- [Interpreting the results](performance/interpreting.md)

# Internals

- [Architecture](internals/architecture.md)
- [Stem strategies](internals/stems.md)
- [Leaf strategies](internals/leaves.md)
- [Construction and capacity](internals/construction.md)
- [Query stack and backtracking](internals/query-stack.md)
- [SIMD backends](internals/simd.md)
- [Correctness and invariants](internals/correctness.md)

# Contributing

- [Repository map](contributing/repository-map.md)
- [Development setup](contributing/setup.md)
- [Testing and QA](contributing/testing.md)
- [Fuzzing](contributing/fuzzing.md)
- [Benchmarking for contributors](contributing/benchmarking.md)
- [Release process](contributing/release.md)
- [MSRV policy](contributing/msrv.md)
- [Security](contributing/security.md)
- [Code of conduct](contributing/code-of-conduct.md)
- [Contributors](contributing/contributors.md)

# Reference

- [API reference](reference/api.md)
- [Feature matrix](reference/features.md)
- [Changelog](reference/changelog.md)
- [Citation and license](reference/citation.md)
- [Glossary](reference/glossary.md)
- [FAQ and troubleshooting](reference/faq.md)
