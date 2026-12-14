"""Serializable, deterministic synthetic classification pipeline."""

import json
import math
from collections import Counter


EXPECTED_SCHEMA = ["record_id", "group_id", "x1", "x2", "label"]
EXPECTED_FEATURES = ["x1", "x2"]
REQUIRED_SPLITS = {"train", "validation", "test"}
ALLOWED_LABELS = {0, 1}


class ContractError(ValueError):
    """Raised when fixture, configuration, or input violates its contract."""


def load_json(path):
    """Load a JSON document."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def validate_fixture(data):
    """Validate the exact bounded synthetic fixture."""
    if not isinstance(data, dict):
        raise ContractError("Fixture must be an object")

    if set(data) != {"dataset_type", "description", "schema", "records"}:
        raise ContractError("Unknown or missing fixture fields")

    if data["dataset_type"] != "synthetic_classification_fixture":
        raise ContractError("Fixture must be explicitly synthetic")

    if not isinstance(data["description"], str) or not data["description"]:
        raise ContractError("Fixture description is required")

    if data["schema"] != EXPECTED_SCHEMA:
        raise ContractError("Unexpected fixture schema")

    records = data["records"]

    if not isinstance(records, list) or len(records) != 8:
        raise ContractError("Fixture must contain exactly eight records")

    record_ids = set()
    group_ids = set()

    for row in records:
        if not isinstance(row, dict):
            raise ContractError("Each record must be an object")

        if set(row) != set(EXPECTED_SCHEMA):
            raise ContractError("Record fields do not match schema")

        record_id = row["record_id"]
        group_id = row["group_id"]

        if not isinstance(record_id, str) or not record_id:
            raise ContractError("record_id must be a non-empty string")

        if not isinstance(group_id, str) or not group_id:
            raise ContractError("group_id must be a non-empty string")

        if record_id in record_ids:
            raise ContractError("Duplicate record_id")

        if group_id in group_ids:
            raise ContractError("Duplicate group_id")

        record_ids.add(record_id)
        group_ids.add(group_id)

        for feature in EXPECTED_FEATURES:
            value = row[feature]

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ContractError("Features must be numeric")

            if not math.isfinite(value):
                raise ContractError("Features must be finite")

        label = row["label"]

        if type(label) is not int or label not in ALLOWED_LABELS:
            raise ContractError("Label must be integer 0 or 1")

    expected_x1 = list(range(8))
    actual_x1 = [row["x1"] for row in records]

    if actual_x1 != expected_x1:
        raise ContractError("Unexpected x1 values or ordering")

    if any(row["x2"] != 1 for row in records):
        raise ContractError("Every x2 value must equal 1")

    if [row["label"] for row in records] != [0, 0, 0, 0, 1, 1, 1, 1]:
        raise ContractError("Unexpected fixture labels")

    return True


def validate_config(config, records):
    """Reject unknown, missing, or contradictory configuration settings."""
    if not isinstance(config, dict):
        raise ContractError("Configuration must be an object")

    expected_fields = {
        "schema_version",
        "seed",
        "feature_order",
        "split_ids",
        "algorithm",
    }

    if set(config) != expected_fields:
        raise ContractError("Unknown or missing configuration fields")

    if type(config["schema_version"]) is not int:
        raise ContractError("schema_version must be an integer")

    if config["schema_version"] != 1:
        raise ContractError("Unsupported schema version")

    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ContractError("seed must be a non-negative integer")

    if config["feature_order"] != EXPECTED_FEATURES:
        raise ContractError("Feature ordering does not match fixture schema")

    algorithm = config["algorithm"]

    if not isinstance(algorithm, dict):
        raise ContractError("Algorithm settings must be an object")

    if set(algorithm) != {"name", "tie_break_label"}:
        raise ContractError("Unknown or missing algorithm settings")

    if algorithm["name"] != "majority_class":
        raise ContractError("Unsupported algorithm")

    tie_label = algorithm["tie_break_label"]

    if type(tie_label) is not int or tie_label not in ALLOWED_LABELS:
        raise ContractError("Invalid tie-breaking label")

    validate_splits(config["split_ids"], records)
    return True


def validate_splits(splits, records):
    """Require complete, disjoint and stratified splits."""
    if not isinstance(splits, dict) or set(splits) != REQUIRED_SPLITS:
        raise ContractError("Expected train, validation and test splits")

    record_map = {row["record_id"]: row for row in records}
    all_ids = []
    seen_groups = set()

    for name in ("train", "validation", "test"):
        ids = splits[name]

        if not isinstance(ids, list) or not ids:
            raise ContractError(f"{name} split must not be empty")

        if any(not isinstance(item, str) for item in ids):
            raise ContractError("Split IDs must be strings")

        if len(ids) != len(set(ids)):
            raise ContractError(f"Duplicate IDs in {name} split")

        for record_id in ids:
            if record_id not in record_map:
                raise ContractError("Unknown record ID")

            group_id = record_map[record_id]["group_id"]

            if group_id in seen_groups:
                raise ContractError("Group leakage between splits")

            seen_groups.add(group_id)

        labels = {record_map[item]["label"] for item in ids}

        if labels != ALLOWED_LABELS:
            raise ContractError(f"{name} split must contain both classes")

        all_ids.extend(ids)

    if len(all_ids) != len(set(all_ids)):
        raise ContractError("Records overlap between splits")

    if set(all_ids) != set(record_map):
        raise ContractError("Splits must cover every record")

    return True


def build_feature_matrix(records, feature_order):
    """Build ordered numeric feature vectors."""
    matrix = []

    for row in records:
        vector = [row[name] for name in feature_order]

        if len(vector) != len(feature_order):
            raise ContractError("Incompatible feature shape")

        matrix.append(vector)

    return matrix


class MajorityClassBaseline:
    """Deterministic majority-class classifier."""

    def __init__(self, tie_break_label=0):
        if type(tie_break_label) is not int:
            raise ContractError("Tie-breaking label must be an integer")

        if tie_break_label not in ALLOWED_LABELS:
            raise ContractError("Invalid tie-breaking label")

        self.tie_break_label = tie_break_label
        self.fitted = False

    def fit(self, features, labels):
        """Fit using training data only."""
        if not isinstance(features, list) or not features:
            raise ContractError("Training features must be non-empty")

        if len(features) != len(labels):
            raise ContractError("Feature and label counts must match")

        for vector in features:
            self._validate_vector(vector)

        if any(type(label) is not int or label not in ALLOWED_LABELS
               for label in labels):
            raise ContractError("Invalid training label")

        counts = Counter(labels)

        if set(counts) != ALLOWED_LABELS:
            raise ContractError("Training data must contain both classes")

        highest_count = max(counts.values())
        winners = [
            label for label, count in counts.items()
            if count == highest_count
        ]

        self.selected_class = (
            self.tie_break_label if self.tie_break_label in winners
            else min(winners)
        )

        self.fitted = True
        return self

    @staticmethod
    def _validate_vector(vector):
        """Require a two-feature numeric input vector."""
        if not isinstance(vector, (list, tuple)) or len(vector) != 2:
            raise ContractError("Each input must contain exactly two features")

        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ContractError("Input features must be numeric")

            if not math.isfinite(value):
                raise ContractError("Input features must be finite")

    def predict(self, features):
        """Predict labels without changing fitted state."""
        if not self.fitted:
            raise ContractError("Model must be fitted before prediction")

        if not isinstance(features, list):
            raise ContractError("Prediction input must be a list")

        for vector in features:
            self._validate_vector(vector)

        return [self.selected_class for _ in features]


def run_pipeline(fixture, config):
    """Validate, fit on training records, and predict held-out records."""
    validate_fixture(fixture)
    validate_config(config, fixture["records"])

    row_map = {row["record_id"]: row for row in fixture["records"]}
    splits = config["split_ids"]
    feature_order = config["feature_order"]

    train = [row_map[item] for item in splits["train"]]
    validation = [row_map[item] for item in splits["validation"]]
    test = [row_map[item] for item in splits["test"]]

    training_features = build_feature_matrix(train, feature_order)
    validation_features = build_feature_matrix(validation, feature_order)
    test_features = build_feature_matrix(test, feature_order)

    training_labels = [row["label"] for row in train]

    model = MajorityClassBaseline(
        tie_break_label=config["algorithm"]["tie_break_label"]
    )
    model.fit(training_features, training_labels)

    return {
        "validation_predictions": model.predict(validation_features),
        "test_predictions": model.predict(test_features),
        "selected_class": model.selected_class,
        "training_samples": len(train),
        "validation_samples": len(validation),
        "test_samples": len(test),
        "feature_order": list(feature_order),
        "split_ids": splits,
        "algorithm": config["algorithm"]["name"],
        "seed": config["seed"],
        "schema_version": config["schema_version"],
    }
