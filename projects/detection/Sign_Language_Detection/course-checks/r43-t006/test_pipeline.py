
"""Unit tests for the deterministic synthetic text pipeline."""

import copy
import json
import math
import unittest
from pathlib import Path

from pipeline import (
    ContractError,
    DeterministicTextBaseline,
    load_fixture,
    run_pipeline,
    validate_fixture,
    validate_splits,
)


FIXTURE_PATH = Path(__file__).with_name("fixture.json")


class TestTextPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture(FIXTURE_PATH)

    def test_fixture_is_explicitly_synthetic(self):
        self.assertTrue(validate_fixture(self.fixture))
        self.assertEqual(len(self.fixture["records"]), 6)

    def test_exact_fixture_records(self):
        actual = [
            (row["record_id"], row["text"], row["label"])
            for row in self.fixture["records"]
        ]
        expected = [
            ("t1", "red apple", 1),
            ("t2", "green apple", 1),
            ("t3", "blue sky", 0),
            ("t4", "dark sky", 0),
            ("t5", "red fruit", 1),
            ("t6", "blue cloud", 0),
        ]
        self.assertEqual(actual, expected)

    def test_fixed_seed_and_resource_limits(self):
        self.assertEqual(self.fixture["seed"], 42)
        limits = self.fixture["limits"]
        self.assertLessEqual(
            len(self.fixture["records"]),
            limits["max_samples"],
        )
        self.assertLessEqual(limits["max_epochs"], 1)
        self.assertLessEqual(limits["max_update_steps"], 20)

    def test_split_manifest_is_complete_and_disjoint(self):
        self.assertTrue(
            validate_splits(
                self.fixture["splits"],
                self.fixture["records"],
            )
        )

    def test_pipeline_concrete_predictions_and_interface(self):
        result = run_pipeline(self.fixture)

        self.assertEqual(result["validation_predictions"], [1])
        self.assertEqual(result["test_predictions"], [0])
        self.assertEqual(
            result["vocabulary"],
            ["apple", "blue", "cloud", "fruit", "red", "sky"],
        )
        self.assertEqual(result["training_samples"], 4)
        self.assertEqual(result["validation_samples"], 1)
        self.assertEqual(result["test_samples"], 1)
        self.assertEqual(result["seed"], 42)
        self.assertEqual(result["epochs"], 0)
        self.assertEqual(result["update_steps"], 0)

    def test_vocabulary_is_learned_from_training_only(self):
        result = run_pipeline(self.fixture)
        self.assertNotIn("green", result["vocabulary"])
        self.assertNotIn("dark", result["vocabulary"])

    def test_prediction_does_not_change_learned_state(self):
        rows = {
            row["record_id"]: row for row in self.fixture["records"]
        }
        training = [
            rows[item] for item in self.fixture["splits"]["train"]
        ]
        held_out = [
            rows[item]
            for item in (
                self.fixture["splits"]["validation"]
                + self.fixture["splits"]["test"]
            )
        ]

        model = DeterministicTextBaseline(seed=42).fit(training)
        vocabulary_before = model.vocabulary
        counts_before = copy.deepcopy(model.token_counts)

        model.predict(held_out)

        self.assertEqual(model.vocabulary, vocabulary_before)
        self.assertEqual(model.token_counts, counts_before)

    def test_duplicate_record_id_rejected(self):
        data = copy.deepcopy(self.fixture)
        data["records"][1]["record_id"] = "t1"

        with self.assertRaises(ContractError):
            validate_fixture(data)

    def test_invalid_label_rejected(self):
        data = copy.deepcopy(self.fixture)
        data["records"][0]["label"] = 2

        with self.assertRaises(ContractError):
            validate_fixture(data)

    def test_boolean_label_rejected(self):
        data = copy.deepcopy(self.fixture)
        data["records"][0]["label"] = True

        with self.assertRaises(ContractError):
            validate_fixture(data)

    def test_empty_text_rejected(self):
        data = copy.deepcopy(self.fixture)
        data["records"][0]["text"] = "   "

        with self.assertRaises(ContractError):
            validate_fixture(data)

    def test_non_synthetic_fixture_rejected(self):
        data = copy.deepcopy(self.fixture)
        data["dataset_type"] = "real_dataset"

        with self.assertRaises(ContractError):
            validate_fixture(data)

    def test_more_than_32_samples_rejected(self):
        data = copy.deepcopy(self.fixture)
        data["records"] = data["records"] * 6

        with self.assertRaises(ContractError):
            validate_fixture(data)

    def test_split_overlap_rejected(self):
        splits = copy.deepcopy(self.fixture["splits"])
        splits["validation"].append("t1")

        with self.assertRaises(ContractError):
            validate_splits(splits, self.fixture["records"])

    def test_incomplete_split_rejected(self):
        splits = copy.deepcopy(self.fixture["splits"])
        splits["test"] = []

        with self.assertRaises(ContractError):
            validate_splits(splits, self.fixture["records"])

    def test_unknown_split_id_rejected(self):
        splits = copy.deepcopy(self.fixture["splits"])
        splits["test"] = ["unknown"]

        with self.assertRaises(ContractError):
            validate_splits(splits, self.fixture["records"])

    def test_prediction_before_fit_rejected(self):
        model = DeterministicTextBaseline()

        with self.assertRaises(ContractError):
            model.predict_one("red apple")

    def test_empty_prediction_text_rejected(self):
        rows = {
            row["record_id"]: row for row in self.fixture["records"]
        }
        training = [
            rows[item] for item in self.fixture["splits"]["train"]
        ]
        model = DeterministicTextBaseline().fit(training)

        with self.assertRaises(ContractError):
            model.predict_one("  ")

    def test_all_log_scores_are_finite(self):
        result = run_pipeline(self.fixture)

        for split in ("train", "validation", "test"):
            for record_scores in result[f"{split}_scores"]:
                for score in record_scores.values():
                    self.assertTrue(math.isfinite(score))

    def test_prediction_lengths_match_split_sizes(self):
        result = run_pipeline(self.fixture)

        self.assertEqual(
            len(result["train_predictions"]),
            len(self.fixture["splits"]["train"]),
        )
        self.assertEqual(
            len(result["validation_predictions"]),
            len(self.fixture["splits"]["validation"]),
        )
        self.assertEqual(
            len(result["test_predictions"]),
            len(self.fixture["splits"]["test"]),
        )


if __name__ == "__main__":
    unittest.main()
