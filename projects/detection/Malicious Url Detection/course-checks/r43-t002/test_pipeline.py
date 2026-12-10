
import json
import unittest
from pathlib import Path

from pipeline import create_split_manifest, validate_manifest


class TestSplitManifest(unittest.TestCase):

    def setUp(self):
        self.records = [
            {
                "record_id": f"R{i:03d}",
                "group_id": f"G{i:03d}",
                "x1": i - 1,
                "x2": 1,
                "label": 0 if i <= 4 else 1
            }
            for i in range(1, 9)
        ]

    def test_fixture_exact_manifest(self):
        fixture_path = Path(__file__).with_name("fixture.json")

        with fixture_path.open(encoding="utf-8") as file:
            fixture = json.load(file)

        manifest = create_split_manifest(fixture["records"])

        expected_manifest = {
            "train": ["R002", "R003", "R007", "R008"],
            "validation": ["R004", "R005"],
            "test": ["R001", "R006"]
        }

        self.assertEqual(manifest, expected_manifest)

    def test_reproducibility(self):
        first = create_split_manifest(self.records)
        second = create_split_manifest(self.records)

        self.assertEqual(first, second)

    def test_all_records_assigned_once(self):
        manifest = create_split_manifest(self.records)

        assigned = (
            manifest["train"]
            + manifest["validation"]
            + manifest["test"]
        )

        expected = [r["record_id"] for r in self.records]

        self.assertCountEqual(assigned, expected)
        self.assertEqual(len(assigned), len(set(assigned)))

    def test_expected_split_sizes(self):
        manifest = create_split_manifest(self.records)

        self.assertEqual(len(manifest["train"]), 4)
        self.assertEqual(len(manifest["validation"]), 2)
        self.assertEqual(len(manifest["test"]), 2)

    def test_stratification(self):
        manifest = create_split_manifest(self.records)

        lookup = {
            r["record_id"]: r["label"]
            for r in self.records
        }

        for split in ("train", "validation", "test"):
            labels = {
                lookup[record_id]
                for record_id in manifest[split]
            }

            self.assertEqual(labels, {0, 1})

    def test_different_seed_is_supported(self):
        manifest = create_split_manifest(self.records, seed=7)

        expected_manifest = {
            "train": ["R002", "R004", "R006", "R007"],
            "validation": ["R001", "R008"],
            "test": ["R003", "R005"]
        }

        self.assertEqual(manifest, expected_manifest)

    def test_duplicate_record_ids_rejected(self):
        records = self.records + [self.records[0]]

        with self.assertRaises(ValueError):
            create_split_manifest(records)

    def test_duplicate_record_across_splits_rejected(self):
        bad_manifest = {
            "train": ["R001", "R002", "R003"],
            "validation": ["R001", "R004"],
            "test": ["R005", "R006", "R007", "R008"]
        }

        with self.assertRaises(ValueError):
            validate_manifest(self.records, bad_manifest)

    def test_groups_are_not_split(self):
        records = [
            {"record_id": "A", "group_id": "G1",
             "x1": 0, "x2": 1, "label": 0},
            {"record_id": "B", "group_id": "G1",
             "x1": 1, "x2": 1, "label": 0},
            {"record_id": "C", "group_id": "G2",
             "x1": 2, "x2": 1, "label": 1},
            {"record_id": "D", "group_id": "G3",
             "x1": 3, "x2": 1, "label": 1}
        ]

        manifest = create_split_manifest(records)

        record_groups = {
            r["record_id"]: r["group_id"]
            for r in records
        }

        group_splits = {}

        for split, record_ids in manifest.items():
            for record_id in record_ids:
                group_id = record_groups[record_id]

                if group_id in group_splits:
                    self.assertEqual(group_splits[group_id], split)

                group_splits[group_id] = split

    def test_invalid_label_rejected(self):
        records = [dict(r) for r in self.records]
        records[0]["label"] = 5

        with self.assertRaises(ValueError):
            create_split_manifest(records)

    def test_group_leakage_rejected(self):
        records = [
            {"record_id": "A", "group_id": "G1",
             "x1": 0, "x2": 1, "label": 0},
            {"record_id": "B", "group_id": "G1",
             "x1": 1, "x2": 1, "label": 0},
            {"record_id": "C", "group_id": "G2",
             "x1": 2, "x2": 1, "label": 1}
        ]

        bad_manifest = {
            "train": ["A"],
            "validation": ["B"],
            "test": ["C"]
        }

        with self.assertRaises(ValueError):
            validate_manifest(records, bad_manifest)

    def test_user_isolation(self):
        records = [
            {"record_id": "A", "group_id": "G1", "user_id": "U1",
             "x1": 0, "x2": 1, "label": 0},
            {"record_id": "B", "group_id": "G2", "user_id": "U1",
             "x1": 1, "x2": 1, "label": 0},
            {"record_id": "C", "group_id": "G3", "user_id": "U2",
             "x1": 2, "x2": 1, "label": 1},
            {"record_id": "D", "group_id": "G4", "user_id": "U3",
             "x1": 3, "x2": 1, "label": 1},
            {"record_id": "E", "group_id": "G5", "user_id": "U4",
             "x1": 4, "x2": 1, "label": 0},
            {"record_id": "F", "group_id": "G6", "user_id": "U5",
             "x1": 5, "x2": 1, "label": 1}
        ]

        manifest = create_split_manifest(records)
        user_splits = {}

        for split, record_ids in manifest.items():
            for record_id in record_ids:
                user_id = next(
                    r["user_id"] for r in records
                    if r["record_id"] == record_id
                )

                if user_id in user_splits:
                    self.assertEqual(user_splits[user_id], split)

                user_splits[user_id] = split

    def test_user_leakage_rejected(self):
        records = [
            {"record_id": "A", "group_id": "G1", "user_id": "U1",
             "x1": 0, "x2": 1, "label": 0},
            {"record_id": "B", "group_id": "G2", "user_id": "U1",
             "x1": 1, "x2": 1, "label": 0},
            {"record_id": "C", "group_id": "G3", "user_id": "U2",
             "x1": 2, "x2": 1, "label": 1}
        ]

        bad_manifest = {
            "train": ["A"],
            "validation": ["B"],
            "test": ["C"]
        }

        with self.assertRaises(ValueError):
            validate_manifest(records, bad_manifest)

    def test_chronological_splitting(self):
        records = [
            {
                "record_id": f"R{i}",
                "group_id": f"G{i}",
                "x1": i - 1,
                "x2": 1,
                "label": i % 2,
                "timestamp": f"2026-01-{i:02d}T10:00:00"
            }
            for i in range(1, 9)
        ]

        manifest = create_split_manifest(records)

        lookup = {
            r["record_id"]: r["timestamp"]
            for r in records
        }

        train_latest = max(
            lookup[rid] for rid in manifest["train"]
        )

        validation_earliest = min(
            lookup[rid] for rid in manifest["validation"]
        )

        validation_latest = max(
            lookup[rid] for rid in manifest["validation"]
        )

        test_earliest = min(
            lookup[rid] for rid in manifest["test"]
        )

        self.assertLessEqual(train_latest, validation_earliest)
        self.assertLessEqual(validation_latest, test_earliest)

    def test_chronological_order_violation_rejected(self):
        records = [
            {
                "record_id": "A",
                "group_id": "G1",
                "x1": 0,
                "x2": 1,
                "label": 0,
                "timestamp": "2026-01-01T10:00:00"
            },
            {
                "record_id": "B",
                "group_id": "G2",
                "x1": 1,
                "x2": 1,
                "label": 0,
                "timestamp": "2026-01-02T10:00:00"
            },
            {
                "record_id": "C",
                "group_id": "G3",
                "x1": 2,
                "x2": 1,
                "label": 1,
                "timestamp": "2026-01-03T10:00:00"
            }
        ]

        bad_manifest = {
            "train": ["B"],
            "validation": ["A"],
            "test": ["C"]
        }

        with self.assertRaises(ValueError):
            validate_manifest(records, bad_manifest)

    def test_missing_records_rejected(self):
        bad_manifest = {
            "train": ["R001", "R002", "R003", "R004"],
            "validation": ["R005", "R006"],
            "test": ["R007"]
        }

        with self.assertRaises(ValueError):
            validate_manifest(self.records, bad_manifest)


if __name__ == "__main__":
    unittest.main()
