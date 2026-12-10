
"""Tests for the synthetic butterfly classification baseline."""

import copy
import unittest

from pipeline import (
    calculate_accuracy,
    load_fixture,
    majority_class,
    predict_majority,
    run_baseline,
    validate_fixture,
)


class TestButterflyPipeline(unittest.TestCase):

    def setUp(self):
        self.data = load_fixture()

    def test_fixture_is_synthetic(self):
        self.assertEqual(self.data["dataset_type"], "synthetic")

    def test_fixture_has_six_records(self):
        self.assertEqual(len(self.data["records"]), 6)

    def test_fixture_images_are_four_by_four(self):
        for record in self.data["records"]:
            self.assertEqual(len(record["pixels"]), 4)
            for row in record["pixels"]:
                self.assertEqual(len(row), 4)

    def test_fixture_has_all_splits(self):
        self.assertEqual(
            set(self.data["splits"]),
            {"train", "validation", "test"}
        )

    def test_valid_fixture_passes_validation(self):
        validate_fixture(self.data)

    def test_duplicate_group_ids_are_rejected(self):
        invalid_data = copy.deepcopy(self.data)
        invalid_data["records"][1]["group_id"] = "G001"

        with self.assertRaises(ValueError):
            validate_fixture(invalid_data)

    def test_overlapping_splits_are_rejected(self):
        invalid_data = copy.deepcopy(self.data)
        invalid_data["splits"]["validation"].append("R001")

        with self.assertRaises(ValueError):
            validate_fixture(invalid_data)

    def test_missing_split_record_is_rejected(self):
        invalid_data = copy.deepcopy(self.data)
        invalid_data["splits"]["test"].remove("R006")

        with self.assertRaises(ValueError):
            validate_fixture(invalid_data)

    def test_invalid_pixel_value_is_rejected(self):
        invalid_data = copy.deepcopy(self.data)
        invalid_data["records"][0]["pixels"][0][0] = 300

        with self.assertRaises(ValueError):
            validate_fixture(invalid_data)

    def test_invalid_label_is_rejected(self):
        invalid_data = copy.deepcopy(self.data)
        invalid_data["records"][0]["label"] = 2

        with self.assertRaises(ValueError):
            validate_fixture(invalid_data)

    def test_majority_class_tie_selects_smallest_label(self):
        self.assertEqual(majority_class([0, 1]), 0)

    def test_majority_class_selects_most_frequent_label(self):
        self.assertEqual(majority_class([1, 0, 1]), 1)

    def test_majority_class_rejects_empty_labels(self):
        with self.assertRaises(ValueError):
            majority_class([])

    def test_predictions_match_selected_class(self):
        predictions = predict_majority(0, [[1], [2], [3]])
        self.assertEqual(predictions, [0, 0, 0])

    def test_accuracy_is_calculated_correctly(self):
        self.assertEqual(calculate_accuracy([0, 1], [0, 0]), 0.5)

    def test_accuracy_rejects_empty_inputs(self):
        with self.assertRaises(ValueError):
            calculate_accuracy([], [])

    def test_accuracy_rejects_different_lengths(self):
        with self.assertRaises(ValueError):
            calculate_accuracy([0, 1], [0])

    def test_baseline_output(self):
        result = run_baseline()

        self.assertEqual(result["dataset_type"], "synthetic")
        self.assertEqual(result["training_labels"], [0, 1])
        self.assertEqual(result["selected_class"], 0)
        self.assertEqual(result["test_record_ids"], ["R003", "R006"])
        self.assertEqual(result["actual_labels"], [0, 1])
        self.assertEqual(result["predictions"], [0, 0])
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["test_count"], 2)


if __name__ == "__main__":
    unittest.main()
