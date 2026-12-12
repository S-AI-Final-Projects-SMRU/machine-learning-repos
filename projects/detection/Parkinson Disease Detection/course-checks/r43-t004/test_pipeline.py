"""Tests for the synthetic Parkinson project evaluation checks."""

import copy
import unittest

from pipeline import (
    classification_metrics,
    load_fixture,
    mean_absolute_error,
    run_evaluation,
    validate_fixture,
)


class TestEvaluationPipeline(unittest.TestCase):

    def setUp(self):
        self.data = load_fixture()

    def test_fixture_is_synthetic(self):
        self.assertEqual(self.data["dataset_type"], "synthetic")

    def test_fixture_has_eight_records(self):
        self.assertEqual(len(self.data["records"]), 8)

    def test_feature_values(self):
        self.assertEqual(
            [row["x1"] for row in self.data["records"]],
            list(range(8))
        )
        self.assertEqual(
            [row["x2"] for row in self.data["records"]],
            [1] * 8
        )

    def test_labels(self):
        self.assertEqual(
            [row["label"] for row in self.data["records"]],
            [0, 0, 0, 0, 1, 1, 1, 1]
        )

    def test_splits_are_complete_and_disjoint(self):
        splits = self.data["splits"]
        all_ids = [
            record_id
            for ids in splits.values()
            for record_id in ids
        ]

        self.assertEqual(len(all_ids), 8)
        self.assertEqual(len(set(all_ids)), 8)

    def test_splits_are_stratified(self):
        records = {
            row["record_id"]: row for row in self.data["records"]
        }

        for ids in self.data["splits"].values():
            labels = [records[item]["label"] for item in ids]
            self.assertEqual(labels.count(0), labels.count(1))

    def test_valid_fixture_passes(self):
        validate_fixture(self.data)

    def test_duplicate_record_id_is_rejected(self):
        invalid = copy.deepcopy(self.data)
        invalid["records"][1]["record_id"] = "R001"

        with self.assertRaises(ValueError):
            validate_fixture(invalid)

    def test_duplicate_group_id_is_rejected(self):
        invalid = copy.deepcopy(self.data)
        invalid["records"][1]["group_id"] = "G001"

        with self.assertRaises(ValueError):
            validate_fixture(invalid)

    def test_split_overlap_is_rejected(self):
        invalid = copy.deepcopy(self.data)
        invalid["splits"]["validation"].append("R001")

        with self.assertRaises(ValueError):
            validate_fixture(invalid)

    def test_invalid_label_is_rejected(self):
        invalid = copy.deepcopy(self.data)
        invalid["records"][0]["label"] = 2

        with self.assertRaises(ValueError):
            validate_fixture(invalid)

    def test_classification_precision_and_recall(self):
        result = classification_metrics(
            [1, 1, 0, 0],
            [1, 0, 1, 0]
        )

        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["averaging"], "binary")
        self.assertEqual(result["positive_label"], 1)

    def test_classification_confusion_counts(self):
        result = classification_metrics(
            [1, 1, 0, 0],
            [1, 0, 1, 0]
        )

        self.assertEqual(result["true_positive"], 1)
        self.assertEqual(result["false_positive"], 1)
        self.assertEqual(result["false_negative"], 1)
        self.assertEqual(result["true_negative"], 1)

    def test_zero_predicted_positives_gives_zero_precision(self):
        result = classification_metrics([1, 0], [0, 0])
        self.assertEqual(result["precision"], 0.0)

    def test_zero_actual_positives_gives_zero_recall(self):
        result = classification_metrics([0, 0], [1, 0])
        self.assertEqual(result["recall"], 0.0)

    def test_classification_rejects_empty_inputs(self):
        with self.assertRaises(ValueError):
            classification_metrics([], [])

    def test_classification_rejects_different_lengths(self):
        with self.assertRaises(ValueError):
            classification_metrics([0, 1], [0])

    def test_classification_rejects_non_binary_values(self):
        with self.assertRaises(ValueError):
            classification_metrics([0, 2], [0, 1])

    def test_classification_rejects_unsupported_zero_division(self):
        with self.assertRaises(ValueError):
            classification_metrics([0], [0], zero_division=1)

    def test_regression_mae(self):
        result = mean_absolute_error([1, 2, 3], [1, 3, 2])
        self.assertAlmostEqual(result, 2 / 3)

    def test_regression_rejects_empty_inputs(self):
        with self.assertRaises(ValueError):
            mean_absolute_error([], [])

    def test_regression_rejects_different_lengths(self):
        with self.assertRaises(ValueError):
            mean_absolute_error([1, 2], [1])

    def test_regression_rejects_non_numeric_values(self):
        with self.assertRaises(ValueError):
            mean_absolute_error([1, "two"], [1, 2])

    def test_complete_evaluation_output(self):
        result = run_evaluation()

        self.assertEqual(result["dataset_type"], "synthetic")
        self.assertEqual(result["record_count"], 8)
        self.assertEqual(result["classification"]["precision"], 0.5)
        self.assertEqual(result["classification"]["recall"], 0.5)
        self.assertAlmostEqual(result["regression"]["value"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
