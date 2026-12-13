import json
import unittest
from pathlib import Path

from pipeline import (
    analyze_errors,
    load_json,
    validate_fixture,
    validate_split
)

BASE = Path(__file__).parent

FIXTURE = load_json(BASE / "fixture.json")
PREDICTION_DATA = load_json(BASE / "predictions.json")
MANIFEST = load_json(BASE / "split_manifest.json")


class FloodErrorAnalysisTests(unittest.TestCase):

    def setUp(self):
        self.rows = [dict(row) for row in FIXTURE["rows"]]
        self.predictions = [
            dict(item) for item in PREDICTION_DATA["predictions"]
        ]
        self.manifest = {
            key: list(value) if isinstance(value, list) else value
            for key, value in MANIFEST.items()
        }

    def test_fixture_has_eight_records(self):
        self.assertEqual(len(self.rows), 8)
        validate_fixture(self.rows)

    def test_fixture_values_match_contract(self):
        self.assertEqual(
            [row["x1"] for row in self.rows],
            list(range(8))
        )
        self.assertEqual(
            [row["x2"] for row in self.rows],
            [1] * 8
        )
        self.assertEqual(
            [row["label"] for row in self.rows],
            [0, 0, 0, 0, 1, 1, 1, 1]
        )

    def test_split_is_complete_and_disjoint(self):
        validate_split(self.rows, self.manifest)

    def test_split_rejects_overlap(self):
        self.manifest["validation"].append("R001")

        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_split(self.rows, self.manifest)

    def test_fixture_rejects_duplicate_record_id(self):
        self.rows[1]["record_id"] = self.rows[0]["record_id"]

        with self.assertRaisesRegex(ValueError, "Duplicate record IDs"):
            validate_fixture(self.rows)

    def test_fixture_rejects_duplicate_group_id(self):
        self.rows[1]["group_id"] = self.rows[0]["group_id"]

        with self.assertRaisesRegex(ValueError, "Duplicate group IDs"):
            validate_fixture(self.rows)

    def test_missing_prediction_is_rejected(self):
        self.predictions.pop()

        with self.assertRaisesRegex(ValueError, "cover every fixture"):
            analyze_errors(self.rows, self.predictions, self.manifest)

    def test_non_binary_prediction_is_rejected(self):
        self.predictions[-1]["predicted"] = 2

        with self.assertRaisesRegex(ValueError, "binary"):
            analyze_errors(self.rows, self.predictions, self.manifest)

    def test_duplicate_prediction_is_rejected(self):
        self.predictions[1]["record_id"] = "R001"

        with self.assertRaisesRegex(ValueError, "Duplicate prediction IDs"):
            analyze_errors(self.rows, self.predictions, self.manifest)

    def test_injected_error_has_correct_record_id(self):
        report = analyze_errors(
            self.rows, self.predictions, self.manifest
        )

        self.assertEqual(len(report["errors"]), 1)
        self.assertEqual(report["errors"][0], {
            "record_id": "R008",
            "expected": 1,
            "predicted": 0,
            "reason_category": "prediction_mismatch"
        })

    def test_correct_prediction_does_not_appear(self):
        report = analyze_errors(
            self.rows, self.predictions, self.manifest
        )

        reported_ids = {
            error["record_id"] for error in report["errors"]
        }

        self.assertNotIn("R004", reported_ids)

    def test_aggregate_error_counts_match_details(self):
        report = analyze_errors(
            self.rows, self.predictions, self.manifest
        )

        self.assertEqual(report["error_count"], len(report["errors"]))
        self.assertEqual(
            sum(report["error_counts_by_reason"].values()),
            len(report["errors"])
        )
        self.assertEqual(report["error_count"], 1)

    def test_report_is_labeled_synthetic(self):
        report = analyze_errors(
            self.rows, self.predictions, self.manifest
        )

        self.assertEqual(report["dataset_type"], "synthetic")
        self.assertEqual(
            report["purpose"], "pipeline verification only"
        )
        self.assertEqual(report["evaluated_test_records"], 2)


if __name__ == "__main__":
    unittest.main()
