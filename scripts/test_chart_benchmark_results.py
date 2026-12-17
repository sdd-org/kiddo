"""Regression coverage for same-run leaf strategy reports."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import chart_benchmark_results as charts
import benchmark_site as site


class LeafStrategyCharts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.results = self.root / "results"
        self.results.mkdir()
        self.output = self.root / "charts"

    def export(self, key, strategies, group="profile_v6_leaf_strategies/f64", suite="v6-leaf-strategies"):
        results = []
        for name, sizes in strategies.items():
            for size in sizes:
                results.append({
                    "metadata": {"group_id": group, "function_id": name,
                                 "value_str": str(size), "throughput": {"Elements": 1000}},
                    "estimates": {"mean": {"point_estimate": 100_000.,
                        "confidence_interval": {"confidence_level": 0.95,
                                                 "lower_bound": 99_000., "upper_bound": 101_000.}}},
                })
        path = self.results / f"bench_result-{suite}-{key}.json"
        if path.exists():
            results = json.loads(path.read_text())["results"] + results
        path.write_text(json.dumps({"results": results}))
        return path

    def fixture(self, baseline=True):
        existing = {name: [65536, 262144] for name in ("flat", "arena", "vec_of_arrays")}
        if baseline:
            self.export("baseline", existing)
        return self.export("new-leaf", {**existing, "brand_new_leaf": [65536, 262144]})

    def test_new_strategy_appears_without_a_baseline_counterpart(self):
        self.fixture()
        baseline = self.results / "bench_result-v6-leaf-strategies-baseline.json"
        data = json.loads(baseline.read_text())
        for result in data["results"]:
            result["estimates"]["mean"]["point_estimate"] = 1_000_000.
            result["estimates"]["mean"]["confidence_interval"].update(
                lower_bound=990_000., upper_bound=1_010_000.)
        baseline.write_text(json.dumps(data))
        with mock.patch.object(charts, "render_leaf_strategy_chart", wraps=charts.render_leaf_strategy_chart) as render:
            metadata = charts.generate_charts("new-leaf", self.results, self.output)
        series = render.call_args_list[0].args[2]
        self.assertEqual(set(series), {"flat", "arena", "vec_of_arrays", "brand_new_leaf"})
        self.assertTrue(all(point.duration_ns == 100. for points in series.values() for point in points))
        self.assertEqual(set(render.call_args_list[1].args[2]), {"brand_new_leaf"})
        combined = [item for item in metadata if item["function_id"] == "all-strategies"]
        self.assertEqual(len(combined), 1)
        self.assertEqual(len(metadata), 5)  # Three historical, one new-strategy chart, one overview.
        individual = [item for item in metadata if item.get("chart_kind") == "leaf-strategy-current"]
        self.assertEqual([item["function_id"] for item in individual], ["brand_new_leaf"])
        self.assertTrue((self.output / combined[0]["file_name"]).read_bytes().startswith(b"\x89PNG"))

    def test_current_run_needs_no_historical_baseline(self):
        self.fixture(baseline=False)
        metadata = charts.generate_charts("new-leaf", self.results, self.output)
        self.assertEqual({item["function_id"] for item in metadata}, {
            "all-strategies", "flat", "arena", "vec_of_arrays", "brand_new_leaf"})

    def test_groups_remain_separate_and_sparse_strategies_are_included(self):
        self.fixture()
        self.export("new-leaf", {"flat": [65536], "future_strategy": [262144]},
                    group="profile_v6_leaf_strategies/duplicates_33/f64")
        self.export("new-leaf", {"future_strategy": [65536]},
                    group="profile_v6_leaf_strategies/f32")
        metadata = charts.generate_charts("new-leaf", self.results, self.output)
        combined = [item for item in metadata if item["function_id"] == "all-strategies"]
        self.assertEqual({item["group_id"] for item in combined}, {
            "profile_v6_leaf_strategies/f64", "profile_v6_leaf_strategies/f32",
            "profile_v6_leaf_strategies/duplicates_33/f64"})
        self.assertEqual(len({item["file_name"] for item in combined}), 3)

    def test_publisher_features_same_run_chart_without_a_baseline(self):
        self.fixture(baseline=False)
        summary = site.publish_run(
            ref_name="feature/new-leaf", sha="abc123" * 7, benchmark_variant="leaf",
            baseline_ref_name="master", results_dir=self.results,
            pages_root=self.root / "pages", site_url_base="https://example.test/v6", pr_numbers=[676],
            created_at=datetime(2026, 12, 16, tzinfo=timezone.utc))
        self.assertIsNone(summary.baseline_run_id)
        self.assertEqual(len(summary.chart_files), 5)
        self.assertIn("all-strategies", summary.featured_chart_file)
        comment = site.render_pr_comment(summary, "https://example.test/v6")
        self.assertIn("Leaf strategies in this run", comment)
        self.assertNotIn("Most changed chart vs baseline", comment)
        page = self.root / "pages" / summary.run_page_path
        self.assertIn(summary.featured_chart_file, page.read_text())

    def test_non_leaf_comparisons_are_preserved(self):
        for key in ("baseline", "new-leaf"):
            self.export(key, {"nearest_one": [65536]}, group="profile_v6_nearest_one/f64",
                        suite="v6-nearest_one")
        metadata = charts.generate_charts("new-leaf", self.results, self.output)
        self.assertEqual([item["function_id"] for item in metadata], ["nearest_one"])

    def test_overview_is_featured_when_historical_comparisons_exist(self):
        self.fixture()
        pages = self.root / "pages"
        baseline = pages / "baseline/latest/results"
        baseline.mkdir(parents=True)
        (baseline / "bench_result-v6-leaf-strategies-baseline.json").write_bytes(
            (self.results / "bench_result-v6-leaf-strategies-baseline.json").read_bytes())
        files, featured = site.build_comparison_charts(pages, self.results, "new-leaf", self.output)
        self.assertEqual(len(files), 5)
        self.assertTrue(charts.is_leaf_strategy_overview(featured))

    def test_non_leaf_run_without_baseline_keeps_existing_behavior(self):
        self.export("new-leaf", {"nearest_one": [65536]},
                    group="profile_v6_nearest_one/f64", suite="v6-nearest_one")
        self.assertEqual(site.build_comparison_charts(
            self.root / "pages", self.results, "new-leaf", self.output), ([], None))

    def test_legacy_baseline_key_does_not_duplicate_matched_strategies(self):
        self.fixture()
        metadata = charts.generate_charts("new-leaf", self.results, self.output,
                                          baseline_key="v6-baseline")
        current = [item["function_id"] for item in metadata
                   if item.get("chart_kind") == "leaf-strategy-current"]
        self.assertEqual(current, ["brand_new_leaf"])


if __name__ == "__main__":
    unittest.main()
