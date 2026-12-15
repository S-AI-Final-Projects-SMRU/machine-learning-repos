"""Synthetic record-order robustness check for the AI Code Reviewer section."""

import json
from pathlib import Path

SEED = 42
REQUIRED_FIELDS = {"record_id", "group_id", "x1", "x2", "label"}


def validate_rows(rows):
    """Validate the exact synthetic row contract."""
    if not isinstance(rows, list) or len(rows) != 8:
        raise ValueError("Exactly eight rows are required.")

    record_ids = []
    group_ids = []

    for row in rows:
        if not isinstance(row, dict) or set(row) != REQUIRED_FIELDS:
            raise ValueError("Each row must contain exactly the required fields.")

        for field in ("record_id", "group_id"):
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError(f"{field} must be a non-empty string.")

        for field in ("x1", "x2", "label"):
            if type(row[field]) is not int:
                raise ValueError(f"{field} must be an integer.")

        if row["label"] not in (0, 1):
            raise ValueError("Labels must be binary: 0 or 1.")

        record_ids.append(row["record_id"])
        group_ids.append(row["group_id"])

    if len(record_ids) != len(set(record_ids)):
        raise ValueError("Record IDs must be unique.")

    if len(group_ids) != len(set(group_ids)):
        raise ValueError("Group IDs must be unique.")


def validate_split(rows, manifest):
    """Ensure the fixed split is complete, disjoint, and stratified."""
    validate_rows(rows)

    split_names = ("train", "validation", "test")
    split_ids = []

    for name in split_names:
        ids = manifest.get(name)
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{name} split must be a non-empty list.")
        if len(ids) != len(set(ids)):
            raise ValueError(f"{name} split contains duplicate IDs.")

        split_ids.extend(ids)
        labels = {
            row["label"]
            for row in rows
            if row["record_id"] in ids
        }
        if labels != {0, 1}:
            raise ValueError(f"{name} split must contain both classes.")

    if len(split_ids) != len(set(split_ids)):
        raise ValueError("Splits must be disjoint.")

    if set(split_ids) != {row["record_id"] for row in rows}:
        raise ValueError("Splits must cover every fixture record exactly once.")


def classify_records(rows):
    """
    Apply a deterministic synthetic classification rule.

    This is a test adapter, not a trained model or a modification of
    the original AI Code Reviewer implementation.
    """
    validate_rows(rows)
    return {
        row["record_id"]: int(row["x1"] >= 4)
        for row in rows
    }


def run_robustness_check(rows, manifest):
    """Compare original and reversed input order using stable record IDs."""
    validate_split(rows, manifest)

    original_predictions = classify_records(rows)
    reordered_predictions = classify_records(list(reversed(rows)))

    test_ids = manifest["test"]
    original_test = {
        record_id: original_predictions[record_id]
        for record_id in test_ids
    }
    reordered_test = {
        record_id: reordered_predictions[record_id]
        for record_id in test_ids
    }

    if original_test != reordered_test:
        raise AssertionError("Predictions changed after record reordering.")

    unsupported_row = dict(rows[0])
    del unsupported_row["x2"]

    try:
        classify_records([unsupported_row] + rows[1:])
    except ValueError as exc:
        missing_field_result = {
            "rejected": True,
            "reason": str(exc)
        }
    else:
        raise AssertionError("A row with a missing field was not rejected.")

    return {
        "dataset_type": "synthetic",
        "purpose": "pipeline verification only",
        "seed": SEED,
        "transformation": "reverse record order",
        "alignment_key": "record_id",
        "evaluated_test_records": len(test_ids),
        "original_test_predictions": original_test,
        "reordered_test_predictions": reordered_test,
        "order_invariance_preserved": True,
        "unsupported_input": "missing x2 field",
        "unsupported_input_result": missing_field_result
    }


def main():
    base = Path(__file__).parent
    fixture = json.loads((base / "fixture.json").read_text())
    manifest = json.loads((base / "split_manifest.json").read_text())

    report = run_robustness_check(fixture["rows"], manifest)
    output = base / "robustness_report.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
