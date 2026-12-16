# Comparing leaf strategies

`profile_v6_leaf_strategies_criterion` compares `FlatVec`, `VecOfArenas`,
`VecOfArrays`, and `VecOfArrayStructsWithOverflow` using exact `nearest_one`
queries. All four use the same seeded points and queries, f64 coordinates,
u32 items, three dimensions, `B=32`, and Eytzinger stems. Construction,
layout reporting, and correctness checks happen outside the timed region.
Each Criterion iteration processes `KIDDO_PROFILE_QUERIES` queries (default
1,000); the reported throughput is queries per second.

Run a scalar comparison, restricting the size range if desired:

```bash
KIDDO_PROFILE_MIN_LOG2_POINTS=16 KIDDO_PROFILE_MAX_LOG2_POINTS=20 \
  cargo bench --locked --features=test_utils,logging_off \
  --bench profile_v6_leaf_strategies_criterion
```

The existing `just bench-v6-leaf-strategies` recipe also includes the new
strategy in its JSON export. Its default features include `simd`; pass
`test_utils,logging_off` as its third argument for a scalar run. Keep feature
flags, target CPU, core affinity, power and thermal conditions the same when
comparing results.

Set `KIDDO_PROFILE_DUPLICATE_RUN=33` to repeat every generated point 33 times,
forcing overflow beyond `B`. In this mode half the queries are sampled from
the indexed points and half are uniform off-data queries. All strategies still
receive identical inputs. `VecOfArrays` reports `SKIP` if construction fails
because of its hard bucket limit; the benchmark compares the three supporting
strategies rather than changing the input to accommodate it. Duplicate runs
have separate Criterion group names, preserving the existing uniform IDs.
Use a separate result key/output directory when exporting this workload:

```bash
KIDDO_PROFILE_MIN_LOG2_POINTS=16 KIDDO_PROFILE_MAX_LOG2_POINTS=20 \
KIDDO_PROFILE_DUPLICATE_RUN=33 \
  just bench-v6-leaf-strategies overflow-33 ./tmp/leaf-overflow test_utils,logging_off 1000
```

Both targets print leaf counts, oversized leaf counts, entries above `B`,
maximum leaf length, and arithmetic versus mapped resolution. This exposes
topology and occupancy differences as part of the strategy comparison.
Before timing, exact results are checked per query against `FlatVec`, including
that each returned item identifies an actual nearest point. Equal-distance
ties may return different valid items.

The manual profiler supports both exact and approximate `nearest_one`, and
prints nanoseconds per query:

```bash
KIDDO_PROFILE_POINTS=262144 KIDDO_PROFILE_QUERIES=1000 \
KIDDO_PROFILE_QUERY_BATCH_REPEATS=100 \
  cargo bench --locked --features=test_utils,logging_off \
  --bench profile_v6_leaf_strategies
```

`KIDDO_PROFILE_STRATEGY=overflow` selects just the new strategy for the existing
`perf-v6-leaf-strategies` recipes; `flat`, `arena`, and `voa` remain available.
`both` (the existing default) or `all` selects all four. Single-strategy runs
omit the extra reference tree and cross-strategy validation for profiling.
`KIDDO_PROFILE_QUERY_KIND=nearest`, `approx`, or `both` selects the query mode.
Approximate results can differ between strategies because their topology can
differ; their checksums are diagnostic, not an equivalence assertion.

## PR benchmark trigger

Comment `/benchmark leaf` on a PR targeting `master` to run the four-strategy
uniform-data Criterion comparison on the PR's exact head commit. The command
`/benchmark leaf_strategies` is not supported. The default workflow does not
set `KIDDO_PROFILE_DUPLICATE_RUN`, so overflow workloads require the local
commands above.
