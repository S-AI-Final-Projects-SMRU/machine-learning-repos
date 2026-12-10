
"""Majority-class baseline for a synthetic image-classification fixture."""

import json
from collections import Counter
from pathlib import Path


FIXTURE_PATH = Path(__file__).with_name("fixture.json")
EXPECTED_SCHEMA = ["record_id", "group_id", "pixels", "label"]
EXPECTED_SPLITS = {"train", "validation", "test"}


def load_fixture(path=FIXTURE_PATH):
    """Load and validate the synthetic fixture."""
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    validate_fixture(data)
    return data


def validate_fixture(data):
    """Check the fixture schema, images, IDs and split isolation."""

    if data.get("dataset_type") != "synthetic":
        raise ValueError("Dataset must be explicitly labelled synthetic.")

    if data.get("schema") != EXPECTED_SCHEMA:
        raise ValueError("Unexpected fixture schema.")

    if data.get("image_shape") != [4, 4]:
        raise ValueError("Images must have shape 4x4.")

    records = data.get("records")
    splits = data.get("splits")

    if not isinstance(records, list) or not records:
        raise ValueError("Records must be a non-empty list.")

    if not isinstance(splits, dict) or set(splits) != EXPECTED_SPLITS:
        raise ValueError("Expected train, validation and test splits.")

    record_ids = [record.get("record_id") for record in records]
    group_ids = [record.get("group_id") for record in records]

    if len(record_ids) != len(set(record_ids)):
        raise ValueError("Duplicate record IDs found.")

    if len(group_ids) != len(set(group_ids)):
        raise ValueError("Duplicate group IDs found.")

    for record in records:
        if set(record) != set(EXPECTED_SCHEMA):
            raise ValueError("Record does not match the declared schema.")

        pixels = record["pixels"]

        if (
            not isinstance(pixels, list)
            or len(pixels) != 4
            or any(not isinstance(row, list) or len(row) != 4
                   for row in pixels)
        ):
            raise ValueError("Every image must be a 4x4 matrix.")

        for row in pixels:
            for pixel in row:
                if type(pixel) is not int or not 0 <= pixel <= 255:
                    raise ValueError("Pixels must be integers from 0 to 255.")

        if type(record["label"]) is not int or record["label"] not in (0, 1):
            raise ValueError("Labels must be integer values 0 or 1.")

        if not record["record_id"] or not record["group_id"]:
            raise ValueError("Record and group IDs cannot be empty.")

    all_split_ids = []

    for split_name, ids in splits.items():
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{split_name} split must be non-empty.")

        all_split_ids.extend(ids)

    if len(all_split_ids) != len(set(all_split_ids)):
        raise ValueError("Record overlap detected between splits.")

    if set(all_split_ids) != set(record_ids):
        raise ValueError("Every record must belong to exactly one split.")

    record_to_group = {
        record["record_id"]: record["group_id"]
        for record in records
    }

    split_groups = {}

    for split_name, ids in splits.items():
        split_groups[split_name] = {
            record_to_group[record_id] for record_id in ids
        }

    split_names = list(split_groups)

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            if split_groups[split_names[i]] & split_groups[split_names[j]]:
                raise ValueError("Group leakage detected between splits.")


def majority_class(training_labels):
    """Find the most frequent training label.

    Ties are resolved by choosing the smallest label.
    """
    if not training_labels:
        raise ValueError("Training labels cannot be empty.")

    counts = Counter(training_labels)

    return min(
        counts,
        key=lambda label: (-counts[label], label)
    )


def predict_majority(class_label, images):
    """Predict the same majority class for every image."""
    return [class_label] * len(images)


def calculate_accuracy(actual, predicted):
    """Calculate classification accuracy."""
    if not actual or len(actual) != len(predicted):
        raise ValueError("Actual and predicted labels must have equal, non-zero lengths.")

    correct = sum(
        1 for actual_label, predicted_label
        in zip(actual, predicted)
        if actual_label == predicted_label
    )

    return correct / len(actual)


def run_baseline(path=FIXTURE_PATH):
    """Train using training labels and evaluate on the test split."""
    data = load_fixture(path)

    records = {
        record["record_id"]: record
        for record in data["records"]
    }

    train_records = [
        records[record_id]
        for record_id in data["splits"]["train"]
    ]

    test_records = [
        records[record_id]
        for record_id in data["splits"]["test"]
    ]

    training_labels = [
        record["label"] for record in train_records
    ]

    test_labels = [
        record["label"] for record in test_records
    ]

    test_images = [
        record["pixels"] for record in test_records
    ]

    selected_class = majority_class(training_labels)

    predictions = predict_majority(
        selected_class, test_images
    )

    accuracy = calculate_accuracy(test_labels, predictions)

    return {
        "dataset_type": data["dataset_type"],
        "training_labels": training_labels,
        "selected_class": selected_class,
        "test_record_ids": data["splits"]["test"],
        "actual_labels": test_labels,
        "predictions": predictions,
        "accuracy": accuracy,
        "test_count": len(test_labels)
    }


if __name__ == "__main__":
    result = run_baseline()
    print(json.dumps(result, indent=2))
