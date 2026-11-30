import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_t02_predictions import build_report, average_precision, main, roc_auc


class T02ComparisonTests(unittest.TestCase):
    def write_csv(self, path, headers, rows):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(rows)
        return path

    def test_metrics_handle_ties(self):
        self.assertEqual(roc_auc([0, 1], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(average_precision([1, 0], [0.8, 0.8]), 0.5)

    def test_predictions_align_by_id_and_report_segments(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels = self.write_csv(root / "labels.csv", ["id", "is_fraud"], [
                ["a", 1], ["b", 0], ["c", 1], ["d", 0],
            ])
            lightgbm = self.write_csv(root / "lgb.csv", ["id", "is_fraud"], [
                ["a", 0.9], ["b", 0.2], ["c", 0.7], ["d", 0.1],
            ])
            xgboost = self.write_csv(root / "xgb.csv", ["id", "is_fraud"], [
                ["d", 0.1], ["c", 0.7], ["b", 0.2], ["a", 0.9],
            ])
            segments = self.write_csv(root / "segments.csv", ["id", "amount_group"], [
                ["d", "low"], ["c", "high"], ["b", "low"], ["a", "high"],
            ])

            report = build_report(
                labels, {"lightgbm": lightgbm, "xgboost": xgboost}, segments
            )

            self.assertEqual(report["rows"], 4)
            self.assertEqual(report["metrics"]["lightgbm"]["roc_auc"], 1.0)
            self.assertEqual(report["metrics"]["xgboost"]["average_precision"], 1.0)
            self.assertAlmostEqual(
                report["pearson_correlation"]["lightgbm"]["xgboost"], 1.0
            )
            self.assertEqual(len(report["segment_metrics"]), 2)

    def test_mismatched_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels = self.write_csv(root / "labels.csv", ["id", "is_fraud"], [
                ["a", 1], ["b", 0],
            ])
            first = self.write_csv(root / "first.csv", ["id", "is_fraud"], [
                ["a", 0.8], ["b", 0.2],
            ])
            wrong = self.write_csv(root / "wrong.csv", ["id", "is_fraud"], [
                ["a", 0.8], ["c", 0.2],
            ])
            with self.assertRaisesRegex(ValueError, "IDs do not match"):
                build_report(labels, {"first": first, "wrong": wrong})

    def test_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels = self.write_csv(root / "labels.csv", ["id", "is_fraud"], [
                ["a", 1], ["b", 0],
            ])
            first = self.write_csv(root / "first.csv", ["id", "is_fraud"], [
                ["a", 0.8], ["b", 0.2],
            ])
            duplicate = self.write_csv(root / "duplicate.csv", ["id", "is_fraud"], [
                ["a", 0.8], ["a", 0.2],
            ])
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                build_report(labels, {"first": first, "duplicate": duplicate})

    def test_run_metadata_is_attached_to_model_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels = self.write_csv(root / "labels.csv", ["id", "is_fraud"], [
                ["a", 1], ["b", 0],
            ])
            first = self.write_csv(root / "first.csv", ["id", "is_fraud"], [
                ["a", 0.8], ["b", 0.2],
            ])
            second = self.write_csv(root / "second.csv", ["id", "is_fraud"], [
                ["a", 0.7], ["b", 0.3],
            ])
            metadata = root / "metadata.json"
            metadata.write_text(
                '{"models":{"first":{"runtime_seconds":12.5,"rounds":300}}}',
                encoding="utf-8",
            )

            report = build_report(
                labels, {"first": first, "second": second}, metadata_path=metadata
            )

            self.assertEqual(
                report["metrics"]["first"]["run_metadata"]["runtime_seconds"], 12.5
            )
            self.assertEqual(report["metrics"]["second"]["run_metadata"], {})

    def test_cli_writes_json_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels = self.write_csv(root / "labels.csv", ["id", "is_fraud"], [
                ["a", 1], ["b", 0],
            ])
            first = self.write_csv(root / "first.csv", ["id", "is_fraud"], [
                ["a", 0.8], ["b", 0.2],
            ])
            second = self.write_csv(root / "second.csv", ["id", "is_fraud"], [
                ["a", 0.7], ["b", 0.3],
            ])
            output = root / "reports" / "comparison.json"

            main([
                "--labels", str(labels),
                "--prediction", f"first={first}",
                "--prediction", f"second={second}",
                "--output", str(output),
            ])

            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["rows"], 2)
            self.assertIn("input_hashes", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
