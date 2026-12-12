"""Offline evaluation metrics for a synthetic classification fixture."""

import json
from collections import Counter
from pathlib import Path


FIXTURE_PATH = Path(__file__).with_name("fixture.json")
EXPECTED_SCHEMA = ["record_id", "group_id", "x1", "x2", "label"]
EXPECTED_SPLITS = {"train", "validation", "test"}


def load_fixture(path=FIXTURE_PATH):
    """Load and validate the synthetic fixture."""
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    validate_fixture(data)
    return data


def validate_fixture(data):
    """Validate schema, records, splits, and group isolation."""
    if data.get("dataset_type") != "synthetic":
        raise ValueError("Fixture must be explicitly labelled synthetic.")

    if data.get("seed") != 42:
        raise ValueError("Fixture seed must be 42.")

    if data.get("schema") != EXPECTED_SCHEMA:
        raise ValueError("Unexpected fixture schema.")

    records = data.get("records")
    splits = data.get("splits")

    if not isinstance(records, list) or len(records) != 8:
        raise ValueError("Fixture must contain exactly eight records.")

    if not isinstance(splits, dict) or set(splits) != EXPECTED_SPLITS:
        raise ValueError("Expected train, validation, and test splits.")

    record_ids = [record.get("record_id") for record in records]
    group_ids = [record.get("group_id") for record in records]

    if len(record_ids) != len(set(record_ids)):
        raise ValueError("Duplicate record IDs found.")

    if len(group_ids) != len(set(group_ids)):
        raise ValueError("Duplicate group IDs found.")

    for index, record in enumerate(records):
        if set(record) != set(EXPECTED_SCHEMA):
            raise ValueError("Record does not match the declared schema.")

        if record["record_id"] != f"R{index + 1:03d}":
            raise ValueError("Unexpected record ID.")

        if record["group_id"] != f"G{index + 1:03d}":
            raise ValueError("Unexpected group ID.")

        if record["x1"] != index or record["x2"] != 1:
            raise ValueError("Unexpected synthetic feature values.")

        if type(record["label"]) is not int or record["label"] not in (0, 1):
            raise ValueError("Labels must be integer values 0 or 1.")

    all_ids = []

    for split_name, ids in splits.items():
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{split_name} split must be non-empty.")

        all_ids.extend(ids)

    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Record overlap detected between splits.")

    if set(all_ids) != set(record_ids):
        raise ValueError("Every record must belong to exactly one split.")

    record_map = {
        record["record_id"]: record for record in records
    }

    split_groups = {}
    for split_name, ids in splits.items():
        split_groups[split_name] = {
            record_map[record_id]["group_id"] for record_id in ids
        }

        labels = [
            record_map[record_id]["label"] for record_id in ids
        ]
        counts = Counter(labels)

        if counts.get(0, 0) != counts.get(1, 0):
            raise ValueError(
                f"{split_name} split must contain equal class counts."
            )

    split_names = list(split_groups)

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            if split_groups[split_names[i]] & split_groups[split_names[j]]:
                raise ValueError("Group leakage detected between splits.")


def _validate_binary_inputs(y_true, y_pred):
    """Validate non-empty binary classification inputs."""
    if not isinstance(y_true, (list, tuple)):
        raise ValueError("Truth values must be a list or tuple.")

    if not isinstance(y_pred, (list, tuple)):
        raise ValueError("Predictions must be a list or tuple.")

    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Inputs must have equal, non-zero lengths.")

    for value in list(y_true) + list(y_pred):
        if type(value) is not int or value not in (0, 1):
            raise ValueError("Classification values must be 0 or 1.")


def classification_metrics(y_true, y_pred, zero_division=0):
    """Calculate binary precision, recall, and F1 for positive class 1.

    Averaging: binary (positive class = 1).
    Zero denominator: return zero for the affected metric.
    """
    _validate_binary_inputs(y_true, y_pred)

    if zero_division != 0:
        raise ValueError("Only zero_division=0 is supported.")

    true_positive = sum(
        truth == 1 and prediction == 1
        for truth, prediction in zip(y_true, y_pred)
    )
    false_positive = sum(
        truth == 0 and prediction == 1
        for truth, prediction in zip(y_true, y_pred)
    )
    false_negative = sum(
        truth == 1 and prediction == 0
        for truth, prediction in zip(y_true, y_pred)
    )
    true_negative = sum(
        truth == 0 and prediction == 0
        for truth, prediction in zip(y_true, y_pred)
    )

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative

    precision = (
        true_positive / precision_denominator
        if precision_denominator else 0.0
    )
    recall = (
        true_positive / recall_denominator
        if recall_denominator else 0.0
    )

    f1_denominator = precision + recall
    f1 = (
        2 * precision * recall / f1_denominator
        if f1_denominator else 0.0
    )

    return {
        "averaging": "binary",
        "positive_label": 1,
        "zero_division": 0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative
    }


def mean_absolute_error(y_true, y_pred):
    """Calculate mean absolute error for regression."""
    if not isinstance(y_true, (list, tuple)):
        raise ValueError("Truth values must be a list or tuple.")

    if not isinstance(y_pred, (list, tuple)):
        raise ValueError("Predictions must be a list or tuple.")

    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Inputs must have equal, non-zero lengths.")

    values = list(y_true) + list(y_pred)

    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        for value in values
    ):
        raise ValueError("Regression values must be numeric.")

    return sum(
        abs(truth - prediction)
        for truth, prediction in zip(y_true, y_pred)
    ) / len(y_true)


def run_evaluation(path=FIXTURE_PATH):
    """Run the documented classification and regression examples."""
    data = load_fixture()

    classification = data["metric_examples"]["classification"]
    regression = data["metric_examples"]["regression"]

    return {
        "dataset_type": data["dataset_type"],
        "seed": data["seed"],
        "record_count": len(data["records"]),
        "splits": data["splits"],
        "classification": classification_metrics(
            classification["truth"],
            classification["prediction"]
        ),
        "regression": {
            "metric": "MAE",
            "value": mean_absolute_error(
                regression["truth"],
                regression["prediction"]
            )
        }
    }


if __name__ == "__main__":
    print(json.dumps(run_evaluation(), indent=2))
