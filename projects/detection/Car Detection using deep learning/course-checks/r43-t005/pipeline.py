"""Training-only numeric preprocessing and split validation."""

import math
from dataclasses import dataclass

FEATURES = ("x1", "x2")
ALLOWED_LABELS = {0, 1}
MISSING_POLICY = "reject"


class ContractError(ValueError):
    """Raised when input data violates the preprocessing contract."""


@dataclass(frozen=True)
class NumericBatch:
    """Standard-library representation of a float64 numeric matrix."""

    values: tuple

    @property
    def dtype(self):
        return "float64"

    @property
    def shape(self):
        rows = len(self.values)
        columns = len(self.values[0]) if rows else 0
        return (rows, columns)


def validate_row(row, feature_order=FEATURES):
    """Validate one row's features, ID and label."""
    if not isinstance(row.get("record_id"), str):
        raise ContractError("record_id must be a string")

    if not isinstance(row.get("group_id"), str):
        raise ContractError("group_id must be a string")

    if row.get("label") not in ALLOWED_LABELS:
        raise ContractError("label must be 0 or 1")

    values = []

    for feature in feature_order:
        value = row.get(feature)

        if value is None:
            raise ContractError(
                f"Missing value in feature: {feature}"
            )

        if isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):
            raise ContractError(
                f"Feature {feature} must be numeric"
            )

        value = float(value)

        if not math.isfinite(value):
            raise ContractError(
                f"Feature {feature} must be finite"
            )

        values.append(value)

    return values


def validate_split_manifest(splits, rows):
    """Ensure splits are complete, disjoint and group-isolated."""
    required = {"train", "validation", "test"}

    if set(splits) != required:
        raise ContractError("Expected train, validation and test")

    row_map = {row["record_id"]: row for row in rows}

    if len(row_map) != len(rows):
        raise ContractError("Duplicate record IDs in fixture")

    all_ids = []

    for split_name in ("train", "validation", "test"):
        split_ids = splits[split_name]

        if len(split_ids) != len(set(split_ids)):
            raise ContractError(
                f"Duplicate IDs in {split_name} split"
            )

        for record_id in split_ids:
            if record_id not in row_map:
                raise ContractError(
                    f"Unknown record ID: {record_id}"
                )

        all_ids.extend(split_ids)

    if len(all_ids) != len(set(all_ids)):
        raise ContractError("Record overlap between splits")

    if set(all_ids) != set(row_map):
        raise ContractError("Split manifest is incomplete")

    group_sets = {}

    for split_name in ("train", "validation", "test"):
        group_sets[split_name] = {
            row_map[record_id]["group_id"]
            for record_id in splits[split_name]
        }

    names = ("train", "validation", "test")

    for index, first in enumerate(names):
        for second in names[index + 1:]:
            if group_sets[first] & group_sets[second]:
                raise ContractError(
                    "Group overlap between splits"
                )

    return True


class NumericPreprocessor:
    """Fit standardization statistics on training rows only."""

    def __init__(self, feature_order=FEATURES):
        self.feature_order = tuple(feature_order)
        self.fitted = False

    def fit(self, training_rows):
        """Learn feature statistics exclusively from supplied rows."""
        if self.feature_order != FEATURES:
            raise ContractError("Unexpected feature order")

        if not training_rows:
            raise ContractError("Training data cannot be empty")

        if len({
            row["record_id"] for row in training_rows
        }) != len(training_rows):
            raise ContractError("Duplicate training record IDs")

        columns = [[] for _ in self.feature_order]

        for row in training_rows:
            values = validate_row(row, self.feature_order)

            for index, value in enumerate(values):
                columns[index].append(value)

        self.means = tuple(
            sum(column) / len(column) for column in columns
        )

        self.scales = tuple(
            math.sqrt(
                sum((value - mean) ** 2 for value in column)
                / len(column)
            )
            or 1.0
            for column, mean in zip(columns, self.means)
        )

        self.training_record_ids = tuple(
            row["record_id"] for row in training_rows
        )

        self.fitted = True
        return self

    def transform(self, rows, feature_order=FEATURES):
        """Transform rows using stored training statistics only."""
        if not self.fitted:
            raise ContractError("Fit must be called before transform")

        if tuple(feature_order) != self.feature_order:
            raise ContractError("Feature order mismatch")

        if not rows:
            raise ContractError("Input rows cannot be empty")

        transformed = []

        for row in rows:
            values = validate_row(row, self.feature_order)

            transformed.append(tuple(
                (value - mean) / scale
                for value, mean, scale in zip(
                    values, self.means, self.scales
                )
            ))

        return NumericBatch(tuple(transformed))
