"""Offline tests for R43-T005 preprocessing contract."""

import json
import math
import random
import unittest
from pathlib import Path

from pipeline import (
    ContractError,
    NumericPreprocessor,
    validate_split_manifest,
)


HERE = Path(__file__).parent


def load_json(filename):
    with (HERE / filename).open(encoding="utf-8") as file:
        return json.load(file)


class TestPreprocessing(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.fixture = load_json("fixture.json")
        cls.rows = cls.fixture["rows"]
        cls.splits = cls.fixture["splits"]

        cls.row_map = {
            row["record_id"]: row for row in cls.rows
        }

        cls.train = [
            cls.row_map[record_id]
            for record_id in cls.splits["train"]
        ]

        cls.validation = [
            cls.row_map[record_id]
            for record_id in cls.splits["validation"]
        ]

        cls.test = [
            cls.row_map[record_id]
            for record_id in cls.splits["test"]
        ]

    def setUp(self):
        self.preprocessor = NumericPreprocessor()
        self.preprocessor.fit(self.train)

    def test_fixture_values_and_split_sizes(self):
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

        self.assertEqual(len(self.train), 4)
        self.assertEqual(len(self.validation), 2)
        self.assertEqual(len(self.test), 2)

    def test_fixed_seed_and_stratification(self):
        self.assertEqual(self.fixture["split_seed"], 42)

        for split in self.splits.values():
            labels = [
                self.row_map[record_id]["label"]
                for record_id in split
            ]
            self.assertEqual(labels.count(0), labels.count(1))

    def test_split_isolation(self):
        self.assertTrue(
            validate_split_manifest(self.splits, self.rows)
        )

    def test_training_only_statistics(self):
        self.assertAlmostEqual(self.preprocessor.means[0], 2.5)
        self.assertAlmostEqual(self.preprocessor.means[1], 1.0)

        self.assertAlmostEqual(
            self.preprocessor.scales[0],
            math.sqrt(4.25)
        )
        self.assertAlmostEqual(self.preprocessor.scales[1], 1.0)

        self.assertEqual(
            set(self.preprocessor.training_record_ids),
            {"R001", "R002", "R005", "R006"}
        )

    def test_training_output_values_dtype_and_shape(self):
        result = self.preprocessor.transform(self.train)

        expected_x1 = [
            -2.5 / math.sqrt(4.25),
            -1.5 / math.sqrt(4.25),
            1.5 / math.sqrt(4.25),
            2.5 / math.sqrt(4.25),
        ]

        self.assertEqual(result.shape, (4, 2))
        self.assertEqual(result.dtype, "float64")

        for actual, expected in zip(
            [row[0] for row in result.values],
            expected_x1
        ):
            self.assertAlmostEqual(actual, expected)

        for row in result.values:
            self.assertAlmostEqual(row[1], 0.0)

    def test_validation_and_test_use_training_statistics(self):
        original_means = self.preprocessor.means
        original_scales = self.preprocessor.scales

        validation_result = self.preprocessor.transform(
            self.validation
        )
        test_result = self.preprocessor.transform(self.test)

        self.assertEqual(validation_result.shape, (2, 2))
        self.assertEqual(test_result.shape, (2, 2))

        self.assertEqual(self.preprocessor.means, original_means)
        self.assertEqual(self.preprocessor.scales, original_scales)

    def test_transform_cannot_fit_unfitted_instance(self):
        fresh = NumericPreprocessor()

        with self.assertRaises(ContractError):
            fresh.transform(self.validation)

    def test_feature_order_rejected(self):
        with self.assertRaises(ContractError):
            self.preprocessor.transform(
                self.validation,
                feature_order=("x2", "x1")
            )

    def test_invalid_label_rejected(self):
        row = dict(self.train[0])
        row["label"] = 2

        with self.assertRaises(ContractError):
            self.preprocessor.transform([row])

    def test_missing_value_rejected(self):
        for missing_value in (None, float("nan"), float("inf")):
            row = dict(self.train[0])
            row["x1"] = missing_value

            with self.subTest(value=missing_value):
                with self.assertRaises(ContractError):
                    self.preprocessor.transform([row])

    def test_non_numeric_feature_rejected(self):
        row = dict(self.train[0])
        row["x1"] = "not-a-number"

        with self.assertRaises(ContractError):
            self.preprocessor.transform([row])

    def test_contamination_fixture_rejected(self):
        contaminated = load_json("contamination.json")

        with self.assertRaises(ContractError):
            validate_split_manifest(
                contaminated["splits"],
                self.rows
            )

    def test_group_overlap_rejected(self):
        contaminated = {
            "train": ["R001", "R002", "R005", "R006"],
            "validation": ["R003", "R007"],
            "test": ["R004", "R008"],
        }

        rows = [dict(row) for row in self.rows]
        rows[2]["group_id"] = "G001"

        with self.assertRaises(ContractError):
            validate_split_manifest(contaminated, rows)

    def test_empty_training_data_rejected(self):
        with self.assertRaises(ContractError):
            NumericPreprocessor().fit([])


if __name__ == "__main__":
    random.seed(42)
    unittest.main(verbosity=2)
