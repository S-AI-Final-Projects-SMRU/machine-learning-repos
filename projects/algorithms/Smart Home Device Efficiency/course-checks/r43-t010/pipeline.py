"""Small JSON-serializable regression pipeline for synthetic verification."""

import json
import math
from pathlib import Path

SCHEMA_VERSION = 1
MODEL_VERSION = 1
FEATURES = ("x1", "x2")
RECORD_FIELDS = {"record_id", "x1", "x2", "target"}


def validate_records(records, require_target=True):
    """Validate record structure, numeric values, and unique IDs."""
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a non-empty list")

    required = RECORD_FIELDS if require_target else {
        "record_id", "x1", "x2"
    }
    seen = set()

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"record {index} must be an object")

        if set(record) != required:
            raise ValueError(
                f"record {index} schema mismatch: "
                f"expected {sorted(required)}, got {sorted(record)}"
            )

        record_id = record["record_id"]
        if not isinstance(record_id, str) or not record_id:
            raise ValueError(f"record {index} has invalid record_id")

        if record_id in seen:
            raise ValueError(f"duplicate record_id: {record_id}")
        seen.add(record_id)

        for field in FEATURES:
            value = record[field]
            if isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
                raise ValueError(f"{field} must be numeric")
            if not math.isfinite(value):
                raise ValueError(f"{field} must be finite")

        if require_target:
            value = record["target"]
            if isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
                raise ValueError("target must be numeric")
            if not math.isfinite(value):
                raise ValueError("target must be finite")

    return True


def load_fixture(path):
    """Load and validate the deterministic synthetic fixture."""
    fixture = json.loads(Path(path).read_text(encoding="utf-8"))

    if fixture.get("dataset_type") != "synthetic":
        raise ValueError("fixture must be explicitly labelled synthetic")

    if fixture.get("schema") != {
        "record_id": "string",
        "x1": "number",
        "x2": "number",
        "target": "number",
    }:
        raise ValueError("fixture schema mismatch")

    validate_records(fixture.get("records"))

    splits = fixture.get("splits", {})
    expected = {
        "train": ["r1", "r2", "r3", "r4"],
        "validation": ["r5"],
        "test": ["r6"],
    }

    if splits != expected:
        raise ValueError("split definition mismatch")

    all_ids = [item for group in splits.values() for item in group]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("split IDs overlap")

    actual_ids = {row["record_id"] for row in fixture["records"]}
    if set(all_ids) != actual_ids:
        raise ValueError("split IDs do not match fixture records")

    return fixture


def fit_model(records, seed=42):
    """Fit a one-dimensional linear regression using training records."""
    validate_records(records)

    x_values = [float(row["x1"]) for row in records]
    y_values = [float(row["target"]) for row in records]

    x_mean = sum(x_values) / len(x_values)
    y_mean = sum(y_values) / len(y_values)

    denominator = sum((x - x_mean) ** 2 for x in x_values)
    if denominator == 0:
        raise ValueError("training x1 values must vary")

    slope = sum(
        (x - x_mean) * (y - y_mean)
        for x, y in zip(x_values, y_values)
    ) / denominator

    intercept = y_mean - slope * x_mean

    return {
        "model_version": MODEL_VERSION,
        "schema_version": SCHEMA_VERSION,
        "feature_names": list(FEATURES),
        "coefficients": [slope, 0.0],
        "intercept": intercept,
        "seed": seed,
        "training_method": "closed_form_linear_regression",
    }


def save_model(model, path):
    """Save model parameters as portable JSON."""
    if model.get("model_version") != MODEL_VERSION:
        raise ValueError("unsupported model version")
    Path(path).write_text(
        json.dumps(model, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_model(path):
    """Reload and validate a JSON model without unpickling."""
    model = json.loads(Path(path).read_text(encoding="utf-8"))

    if model.get("model_version") != MODEL_VERSION:
        raise ValueError("unsupported model version")
    if model.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported schema version")
    if model.get("feature_names") != list(FEATURES):
        raise ValueError("model feature schema mismatch")

    coefficients = model.get("coefficients")
    intercept = model.get("intercept")

    if not isinstance(coefficients, list) or len(coefficients) != 2:
        raise ValueError("invalid model coefficients")

    values = coefficients + [intercept]
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in values
    ):
        raise ValueError("model parameters must be finite numbers")

    return model


def predict(model, records):
    """Predict from validated feature records using a loaded model."""
    if model.get("model_version") != MODEL_VERSION:
        raise ValueError("unsupported model version")
    if model.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported schema version")
    if model.get("feature_names") != list(FEATURES):
        raise ValueError("model feature schema mismatch")

    validate_records(records, require_target=False)

    coefficients = model["coefficients"]
    intercept = model["intercept"]

    return [
        coefficients[0] * row["x1"]
        + coefficients[1] * row["x2"]
        + intercept
        for row in records
    ]
