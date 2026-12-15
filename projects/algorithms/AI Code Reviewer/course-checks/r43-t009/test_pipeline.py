"""Unit tests for the synthetic record-order robustness contract."""

import json
import unittest
from pathlib import Path

from pipeline import (
    classify_records,
    run_robustness_check,
    validate_rows,
    validate_split,
)

BASE = Path(__file__).parent
FIXTURE = json.loads((BASE / "fixture.json").read_text())
MANIFEST = json.loads((BASE / "split_manifest.json").read_text())
ROWS = FIXTURE["rows"]


class RecordOrderRobustnessTests(unittest.TestCase):

    def test_fixture_contains_exactly_eight_rows(self):
        self.assertEqual(len(ROWS), 8)

    def test_fixture_values_match_contract(self):
        self.assertEqual([row["x1"] for row in ROWS], list(range(8)))
        self.assertEqual([row["x2"] for row in ROWS], [1] * 8)
        self.assertEqual(
            [row["label"] for row in ROWS],
            [0, 0, 0, 0, 1, 1, 1, 1]
        )

    def test_fixture_has_stable_unique_ids(self):
        validate_rows(ROWS)
        self.assertEqual(len({r["record_id"] for r in ROWS}), 8)
        self.assertEqual(len({r["group_id"] for r in ROWS}), 8)

    def test_split_is_complete_disjoint_and_stratified(self):
        validate_split(ROWS, MANIFEST)

    def test_classification_rule_returns_expected_predictions(self):
        expected = {
            "R001": 0, "R002": 0, "R003": 0, "R004": 0,
            "R005": 1, "R006": 1, "R007": 1, "R008": 1
        }
        self.assertEqual(classify_records(ROWS), expected)

    def test_reordering_preserves_predictions_after_id_alignment(self):
        original = classify_records(ROWS)
        reordered = classify_records(list(reversed(ROWS)))
        self.assertEqual(original, reordered)

    def test_robustness_report_confirms_order_invariance(self):
        report = run_robustness_check(ROWS, MANIFEST)
        self.assertTrue(report["order_invariance_preserved"])
        self.assertEqual(report["evaluated_test_records"], 2)
        self.assertEqual(
            report["original_test_predictions"],
            report["reordered_test_predictions"]
        )

    def test_missing_required_field_is_rejected(self):
        changed = [dict(row) for row in ROWS]
        del changed[0]["x2"]
        with self.assertRaisesRegex(ValueError, "required fields"):
            classify_records(changed)

    def test_duplicate_record_id_is_rejected(self):
        changed = [dict(row) for row in ROWS]
        changed[1]["record_id"] = changed[0]["record_id"]
        with self.assertRaisesRegex(ValueError, "Record IDs"):
            validate_rows(changed)

    def test_duplicate_group_id_is_rejected(self):
        changed = [dict(row) for row in ROWS]
        changed[1]["group_id"] = changed[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "Group IDs"):
            validate_rows(changed)

    def test_non_binary_label_is_rejected(self):
        changed = [dict(row) for row in ROWS]
        changed[0]["label"] = 2
        with self.assertRaisesRegex(ValueError, "binary"):
            validate_rows(changed)

    def test_non_integer_feature_is_rejected(self):
        changed = [dict(row) for row in ROWS]
        changed[0]["x1"] = 0.5
        with self.assertRaisesRegex(ValueError, "integer"):
            validate_rows(changed)

    def test_overlapping_split_is_rejected(self):
        changed = dict(MANIFEST)
        changed["validation"] = changed["validation"] + ["R001"]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            validate_split(ROWS, changed)


if __name__ == "__main__":
    unittest.main()
