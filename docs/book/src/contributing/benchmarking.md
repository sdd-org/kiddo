# Benchmarking for contributors

> [!WARNING]
> This page is under construction.

TODO: explain how to add or update benchmarks, what belongs in CI, and how to avoid noisy or unreproducible results.

## Automated leaf strategy reports

Comment `/benchmark leaf` on a pull request to benchmark its head commit. The
report updates the existing benchmark comment, or creates one for the first run.
The comment links to the full report and the exported Criterion JSON results.

Each leaf strategy report includes an overview comparing all strategies measured
on that commit, with mean query times and confidence intervals. This overview
contains no historical baseline series and is featured in the PR comment. Each
scalar type and dataset gets its own overview.

Individual strategy charts retain historical baseline comparisons where matching
results exist. Strategies without a historical counterpart get a current-run
chart, so adding a strategy does not silently omit its chart. Reports also work
when there is no historical leaf strategy baseline at all.

The comment dispatcher runs the workflow from the PR's base branch. The benchmark
job checks out the PR commit, while the publishing job uses the base branch's
reporting scripts. Changes to chart generation must therefore land on the base
branch before comment-triggered runs can use them. Existing JSON exports can be
rendered again without repeating the benchmarks.

Run the reporting regression tests with Python and Matplotlib installed:

```bash
python3 -m unittest discover -s scripts -p 'test_chart_benchmark_results.py' -v
```
