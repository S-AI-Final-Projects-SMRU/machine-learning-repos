"""Tests for the R43-T007 synthetic classification pipeline."""

import copy
import json
import unittest
from pathlib import Path

from pipeline import (
    ContractError,
    MajorityClassBaseline,
    load_json,
    run_pipeline,
    validate_config,
    validate_fixture,
    validate_splits,
)


HERE = Path(__file__).parent


class TestClassificationPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.fixture = load_json(HERE / "fixture.json")
        cls.config = load_json(HERE / "config.json")

    def test_fixture_contract(self):
        self.assertTrue(validate_fixture(self.fixture))
        self.assertEqual(len(self.fixture["records"]), 8)

    def test_exact_synthetic_data(self):
        records = self.fixture["records"]

        self.assertEqual(
            [row["x1"] for row in records],
            list(range(8)),
        )
        self.assertEqual(
            [row["x2"] for row in records],
            [1] * 8,
        )
        self.assertEqual(
            [row["label"] for row in records],
            [0, 0, 0, 0, 1, 1, 1, 1],
        )

    def test_stable_record_and_group_ids(self):
        records = self.fixture["records"]

        self.assertEqual(
            len({row["record_id"] for row in records}), 8
        )
        self.assertEqual(
            len({row["group_id"] for row in records}), 8
        )

    def test_configuration_contract(self):
        self.assertTrue(
            validate_config(self.config, self.fixture["records"])
        )
        self.assertEqual(self.config["seed"], 42)
        self.assertEqual(self.config["schema_version"], 1)
        self.assertEqual(self.config["feature_order"], ["x1", "x2"])

    def test_configuration_json_reload_reproduces_results(self):
        original = run_pipeline(self.fixture, self.config)

        serialized = json.dumps(self.config)
        reloaded_config = json.loads(serialized)

        repeated = run_pipeline(self.fixture, reloaded_config)

        self.assertEqual(original, repeated)

    def test_fixed_split_manifest(self):
        splits = self.config["split_ids"]

        self.assertEqual(
            splits["train"],
            ["R001", "R002", "R005", "R006"],
        )
        self.assertEqual(
            splits["validation"],
            ["R003", "R007"],
        )
        self.assertEqual(
            splits["test"],
            ["R004", "R008"],
        )

        self.assertTrue(validate_splits(splits, self.fixture["records"]))

    def test_concrete_predictions_and_result(self):
        result = run_pipeline(self.fixture, self.config)

        self.assertEqual(result["validation_predictions"], [0, 0])
        self.assertEqual(result["test_predictions"], [0, 0])
        self.assertEqual(result["selected_class"], 0)
        self.assertEqual(result["training_samples"], 4)
        self.assertEqual(result["validation_samples"], 2)
        self.assertEqual(result["test_samples"], 2)
        self.assertEqual(result["seed"], 42)
        self.assertEqual(result["algorithm"], "majority_class")

    def test_unknown_configuration_field_rejected(self):
        config = copy.deepcopy(self.config)
        config["unknown_setting"] = True

        with self.assertRaises(ContractError):
            validate_config(config, self.fixture["records"])

    def test_unknown_algorithm_setting_rejected(self):
        config = copy.deepcopy(self.config)
        config["algorithm"]["learning_rate"] = 0.1

        with self.assertRaises(ContractError):
            validate_config(config, self.fixture["records"])

    def test_incompatible_algorithm_rejected(self):
        config = copy.deepcopy(self.config)
        config["algorithm"]["name"] = "unsupported_algorithm"

        with self.assertRaises(ContractError):
            validate_config(config, self.fixture["records"])

    def test_invalid_tie_break_setting_rejected(self):
        config = copy.deepcopy(self.config)
        config["algorithm"]["tie_break_label"] = 2

        with self.assertRaises(ContractError):
            validate_config(config, self.fixture["records"])

    def test_incompatible_feature_order_rejected(self):
        config = copy.deepcopy(self.config)
        config["feature_order"] = ["x2", "x1"]

        with self.assertRaises(ContractError):
            validate_config(config, self.fixture["records"])

    def test_incompatible_input_shape_rejected(self):
        model = MajorityClassBaseline()
        model.fit([[0, 1], [1, 1]], [0, 1])

        with self.assertRaises(ContractError):
            model.predict([[1]])

    def test_non_numeric_input_rejected(self):
        model = MajorityClassBaseline()
        model.fit([[0, 1], [1, 1]], [0, 1])

        with self.assertRaises(ContractError):
            model.predict([[1, "invalid"]])

    def test_overlapping_splits_rejected(self):
        splits = copy.deepcopy(self.config["split_ids"])
        splits["validation"].append("R001")

        with self.assertRaises(ContractError):
            validate_splits(splits, self.fixture["records"])

    def test_incomplete_splits_rejected(self):
        splits = copy.deepcopy(self.config["split_ids"])
        splits["test"].remove("R008")

        with self.assertRaises(ContractError):
            validate_splits(splits, self.fixture["records"])

    def test_group_leakage_rejected(self):
        records = copy.deepcopy(self.fixture["records"])
        records[2]["group_id"] = records[0]["group_id"]

        with self.assertRaises(ContractError):
            validate_splits(self.config["split_ids"], records)

    def test_invalid_fixture_rejected(self):
        fixture = copy.deepcopy(self.fixture)
        fixture["dataset_type"] = "real_dataset"

        with self.assertRaises(ContractError):
            validate_fixture(fixture)

    def test_boolean_label_rejected(self):
        fixture = copy.deepcopy(self.fixture)
        fixture["records"][0]["label"] = True

        with self.assertRaises(ContractError):
            validate_fixture(fixture)

    def test_unknown_fixture_field_rejected(self):
        fixture = copy.deepcopy(self.fixture)
        fixture["unexpected"] = "value"

        with self.assertRaises(ContractError):
            validate_fixture(fixture)

    def test_prediction_before_fit_rejected(self):
        model = MajorityClassBaseline()

        with self.assertRaises(ContractError):
            model.predict([[0, 1]])


if __name__ == "__main__":
    unittest.main()
