
import json
from pathlib import Path
import unittest

from pipeline import (
    first_sentence_baseline,
    validate_record,
    validate_records
)


class TestSummarization(unittest.TestCase):

    def test_first_sentence(self):
        text = "Ada wrote notes. Bo reviewed them."
        expected = "Ada wrote notes."

        actual = first_sentence_baseline(text)

        self.assertEqual(actual, expected)

    def test_single_sentence(self):
        text = "One sentence."
        expected = "One sentence."

        actual = first_sentence_baseline(text)

        self.assertEqual(actual, expected)

    def test_empty_text(self):
        text = ""
        expected = ""

        actual = first_sentence_baseline(text)

        self.assertEqual(actual, expected)

    def test_missing_field(self):
        record = {
            "record_id": "R004",
            "source_text": "Hello."
        }

        errors = validate_record(record)

        self.assertTrue(
            any(
                "expected_first_sentence" in error
                and "Field is missing" in error
                for error in errors
            )
        )

    def test_invalid_source_text(self):
        record = {
            "record_id": "R005",
            "source_text": 123,
            "expected_first_sentence": "Hello."
        }

        errors = validate_record(record)

        self.assertTrue(
            any(
                "source_text" in error and "Must be a string" in error
                for error in errors
            )
        )

    def test_duplicate_record_id(self):
        records = [
            {
                "record_id": "R006",
                "source_text": "Hello.",
                "expected_first_sentence": "Hello."
            },
            {
                "record_id": "R006",
                "source_text": "World.",
                "expected_first_sentence": "World."
            }
        ]

        errors = validate_records(records)

        self.assertTrue(
            any(
                "record_id" in error and "Duplicate record ID" in error
                for error in errors
            )
        )

    def test_invalid_record_id(self):
        record = {
            "record_id": 123,
            "source_text": "Hello.",
            "expected_first_sentence": "Hello."
        }

        errors = validate_record(record)

        self.assertTrue(
            any(
                "record_id" in error
                and "Must be a non-empty string" in error
                for error in errors
            )
        )

    def test_non_dictionary_record(self):
        record = ["R007", "Hello."]

        errors = validate_record(record)

        self.assertTrue(
            any(
                "record" in error and "Must be a dictionary" in error
                for error in errors
            )
        )

    def test_invalid_expected_sentence(self):
        record = {
            "record_id": "R008",
            "source_text": "Hello.",
            "expected_first_sentence": 123
        }

        errors = validate_record(record)

        self.assertTrue(
            any(
                "expected_first_sentence" in error
                and "Must be a string" in error
                for error in errors
            )
        )

    def test_fixture_validation(self):
        fixture_path = Path(__file__).parent / "fixture.json"

        with open(fixture_path, encoding="utf-8") as file:
            data = json.load(file)

        self.assertEqual(data["dataset_type"], "synthetic")
        self.assertEqual(validate_records(data["records"]), [])

    def test_non_string_object_rejected(self):
        record = {
            "record_id": "R009",
            "source_text": object(),
            "expected_first_sentence": "Hello."
        }

        errors = validate_record(record)

        self.assertTrue(
            any(
                "source_text" in error and "Must be a string" in error
                for error in errors
            )
        )

    def test_invalid_record_is_reported(self):
        records = [
            {
                "record_id": "R010",
                "source_text": "Hello.",
                "expected_first_sentence": "Hello."
            },
            {
                "record_id": "R011",
                "source_text": 123,
                "expected_first_sentence": "World."
            }
        ]

        errors = validate_records(records)

        self.assertTrue(
            any(
                "R011" in error
                and "source_text" in error
                and "Must be a string" in error
                for error in errors
            )
        )

    def test_missing_record_id(self):
        record = {
            "source_text": "Hello.",
            "expected_first_sentence": "Hello."
        }

        errors = validate_record(record)

        self.assertTrue(
            any(
                "record_id" in error and "Field is missing" in error
                for error in errors
            )
        )

    def test_baseline_matches_all_fixture_records(self):
        fixture_path = Path(__file__).parent / "fixture.json"

        with open(fixture_path, encoding="utf-8") as file:
            data = json.load(file)

        for record in data["records"]:
            actual = first_sentence_baseline(record["source_text"])
            expected = record["expected_first_sentence"]

            self.assertEqual(actual, expected, record["record_id"])


if __name__ == "__main__":
    unittest.main()
