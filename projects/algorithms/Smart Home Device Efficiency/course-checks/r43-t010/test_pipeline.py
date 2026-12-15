"""Offline CPU-only tests for the synthetic regression pipeline."""

import json
import tempfile
import unittest
from pathlib import Path

from pipeline import (
    load_fixture,
    fit_model,
    save_model,
    load_model,
    predict,
    validate_records,
)


TASK_DIR = Path(__file__).parent
FIXTURE_PATH = TASK_DIR / "fixture.json"
TOLERANCE = 1e-9


class RegressionPipelineTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.fixture = load_fixture(FIXTURE_PATH)
        cls.records = cls.fixture["records"]
        cls.train_ids = cls.fixture["splits"]["train"]
        cls.train_records = [
            row for row in cls.records
            if row["record_id"] in cls.train_ids
        ]
        cls.model = fit_model(cls.train_records, seed=42)

    def test_fixture_has_six_synthetic_rows(self):
        self.assertEqual(len(self.records), 6)
        self.assertEqual(self.fixture["dataset_type"], "synthetic")

    def test_fixture_formula(self):
        for row in self.records:
            self.assertEqual(row["target"], 2 * row["x1"] + 1)

    def test_split_separation(self):
        splits = self.fixture["splits"]
        self.assertEqual(splits["train"], ["r1", "r2", "r3", "r4"])
        self.assertEqual(splits["validation"], ["r5"])
        self.assertEqual(splits["test"], ["r6"])

        self.assertTrue(
            set(splits["train"]).isdisjoint(splits["validation"])
        )
        self.assertTrue(
            set(splits["train"]).isdisjoint(splits["test"])
        )
        self.assertTrue(
            set(splits["validation"]).isdisjoint(splits["test"])
        )

    def test_training_uses_expected_parameters(self):
        self.assertAlmostEqual(
            self.model["coefficients"][0], 2.0, delta=TOLERANCE
        )
        self.assertAlmostEqual(
            self.model["coefficients"][1], 0.0, delta=TOLERANCE
        )
        self.assertAlmostEqual(
            self.model["intercept"], 1.0, delta=TOLERANCE
        )

    def test_predictions_match_formula(self):
        inputs = [
            {key: row[key] for key in ("record_id", "x1", "x2")}
            for row in self.records
        ]
        actual = predict(self.model, inputs)
        expected = [1, 3, 5, 7, 9, 11]

        for result, target in zip(actual, expected):
            self.assertAlmostEqual(
                result, target, delta=TOLERANCE
            )

    def test_before_and_after_save_predictions_agree(self):
        inputs = [
            {key: row[key] for key in ("record_id", "x1", "x2")}
            for row in self.records
        ]
        before = predict(self.model, inputs)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            save_model(self.model, path)
            reloaded = load_model(path)
            after = predict(reloaded, inputs)

        for first, second in zip(before, after):
            self.assertAlmostEqual(
                first, second, delta=TOLERANCE
            )

    def test_model_file_is_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            save_model(self.model, path)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["model_version"], 1)

    def test_loaded_model_predicts_without_training_data(self):
        inputs = [{"record_id": "new1", "x1": 10, "x2": 1}]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            save_model(self.model, path)
            reloaded = load_model(path)

        self.assertEqual(predict(reloaded, inputs), [21.0])

    def test_schema_version_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            changed = dict(self.model)
            changed["schema_version"] = 999
            path.write_text(json.dumps(changed), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "schema version"):
                load_model(path)

    def test_model_version_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            changed = dict(self.model)
            changed["model_version"] = 999
            path.write_text(json.dumps(changed), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "model version"):
                load_model(path)

    def test_missing_input_field_fails(self):
        with self.assertRaisesRegex(ValueError, "schema mismatch"):
            validate_records([
                {"record_id": "bad", "x1": 2}
            ], require_target=False)

    def test_extra_input_field_fails(self):
        with self.assertRaisesRegex(ValueError, "schema mismatch"):
            validate_records([
                {
                    "record_id": "bad",
                    "x1": 2,
                    "x2": 1,
                    "unexpected": 5,
                }
            ], require_target=False)

    def test_duplicate_record_id_fails(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_records([
                {"record_id": "same", "x1": 1, "x2": 1},
                {"record_id": "same", "x1": 2, "x2": 1},
            ], require_target=False)

    def test_non_finite_input_fails(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_records([
                {"record_id": "bad", "x1": float("nan"), "x2": 1}
            ], require_target=False)

    def test_invalid_fixture_split_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            changed = dict(self.fixture)
            changed["splits"] = {
                "train": ["r1", "r2"],
                "validation": ["r2"],
                "test": ["r6"],
            }
            path.write_text(json.dumps(changed), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "split"):
                load_fixture(path)


if __name__ == "__main__":
    unittest.main()
