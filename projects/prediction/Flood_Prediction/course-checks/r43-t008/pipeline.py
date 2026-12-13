"""Offline synthetic error-analysis checks for Flood Prediction."""

import json
from collections import Counter
from pathlib import Path

SEED = 42
REQUIRED_FIELDS = {"record_id", "group_id", "x1", "x2", "label"}


def validate_fixture(rows):
    if len(rows) != 8:
        raise ValueError("Fixture must contain exactly eight rows.")

    record_ids = []
    group_ids = []

    for row in rows:
        if set(row) != REQUIRED_FIELDS:
            raise ValueError("Fixture row does not match the required schema.")

        if not isinstance(row["record_id"], str) or not row["record_id"]:
            raise ValueError("Invalid record ID.")

        if not isinstance(row["group_id"], str) or not row["group_id"]:
            raise ValueError("Invalid group ID.")

        for field in ("x1", "x2", "label"):
            if type(row[field]) is not int:
                raise ValueError(f"{field} must be an integer.")

        if row["label"] not in (0, 1):
            raise ValueError("Labels must be binary: 0 or 1.")

        record_ids.append(row["record_id"])
        group_ids.append(row["group_id"])

    if len(record_ids) != len(set(record_ids)):
        raise ValueError("Duplicate record IDs.")

    if len(group_ids) != len(set(group_ids)):
        raise ValueError("Duplicate group IDs.")


def validate_split(rows, manifest):
    record_ids = {row["record_id"] for row in rows}
    split_names = ("train", "validation", "test")

    assigned = []

    for split_name in split_names:
        ids = manifest[split_name]

        if not isinstance(ids, list):
            raise ValueError(f"{split_name} must be a list.")

        assigned.extend(ids)

        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate IDs in {split_name}.")

    if len(assigned) != len(set(assigned)):
        raise ValueError("Data leakage: splits overlap.")

    if set(assigned) != record_ids:
        raise ValueError("Split manifest must cover every fixture record.")

    labels = {row["record_id"]: row["label"] for row in rows}

    for split_name in split_names:
        split_labels = {labels[record_id] for record_id in manifest[split_name]}

        if split_labels != {0, 1}:
            raise ValueError(f"{split_name} must contain both classes.")


def analyze_errors(rows, predictions, manifest):
    validate_fixture(rows)
    validate_split(rows, manifest)

    expected_ids = {row["record_id"] for row in rows}
    prediction_ids = [item["record_id"] for item in predictions]

    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("Duplicate prediction IDs.")

    if set(prediction_ids) != expected_ids:
        raise ValueError("Predictions must cover every fixture record exactly once.")

    prediction_map = {}

    for item in predictions:
        if set(item) != {"record_id", "predicted"}:
            raise ValueError("Invalid prediction schema.")

        if type(item["predicted"]) is not int or item["predicted"] not in (0, 1):
            raise ValueError("Predictions must be binary integers.")

        prediction_map[item["record_id"]] = item["predicted"]

    test_ids = set(manifest["test"])
    errors = []

    for row in rows:
        record_id = row["record_id"]

        if record_id not in test_ids:
            continue

        expected = row["label"]
        predicted = prediction_map[record_id]

        if expected != predicted:
            errors.append({
                "record_id": record_id,
                "expected": expected,
                "predicted": predicted,
                "reason_category": "prediction_mismatch"
            })

    reason_counts = dict(
        Counter(error["reason_category"] for error in errors)
    )

    return {
        "dataset_type": "synthetic",
        "purpose": "pipeline verification only",
        "seed": SEED,
        "evaluated_test_records": len(test_ids),
        "error_count": len(errors),
        "error_counts_by_reason": reason_counts,
        "errors": errors
    }


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    base = Path(__file__).parent

    fixture = load_json(base / "fixture.json")
    prediction_data = load_json(base / "predictions.json")
    manifest = load_json(base / "split_manifest.json")

    report = analyze_errors(
        fixture["rows"],
        prediction_data["predictions"],
        manifest
    )

    output_path = base / "error_report.json"
    output_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8"
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
