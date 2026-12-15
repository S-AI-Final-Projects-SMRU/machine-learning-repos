
"""Deterministic, standard-library text classification smoke test."""

import json
import math
from collections import Counter


ALLOWED_LABELS = {0, 1}
REQUIRED_SPLITS = {"train", "validation", "test"}
EXPECTED_SCHEMA = ["record_id", "text", "label"]


class ContractError(ValueError):
    """Raised when the fixture violates the text pipeline contract."""


def load_fixture(path):
    """Load a JSON fixture from disk."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def validate_fixture(data):
    """Validate records, schema, labels, IDs, and sample limit."""
    if data.get("dataset_type") != "synthetic_text_pipeline_fixture":
        raise ContractError("Fixture must be explicitly synthetic")

    if data.get("schema") != EXPECTED_SCHEMA:
        raise ContractError("Unexpected record schema")

    records = data.get("records")

    if not isinstance(records, list) or not records:
        raise ContractError("Records must be a non-empty list")

    if len(records) > 32:
        raise ContractError("Sample limit exceeded")

    seen_ids = set()

    for row in records:
        if not isinstance(row, dict):
            raise ContractError("Each record must be an object")

        if set(row) != set(EXPECTED_SCHEMA):
            raise ContractError("Record fields do not match schema")

        record_id = row["record_id"]
        text = row["text"]
        label = row["label"]

        if not isinstance(record_id, str) or not record_id:
            raise ContractError("record_id must be a non-empty string")

        if record_id in seen_ids:
            raise ContractError("Duplicate record_id")

        seen_ids.add(record_id)

        if not isinstance(text, str) or not text.strip():
            raise ContractError("text must be a non-empty string")

        if isinstance(label, bool) or label not in ALLOWED_LABELS:
            raise ContractError("label must be integer 0 or 1")

    if data.get("seed") != 42:
        raise ContractError("Expected fixed seed 42")

    limits = data.get("limits", {})

    if limits.get("max_samples", 0) > 32:
        raise ContractError("Sample limit must not exceed 32")

    if limits.get("max_epochs", 0) > 1:
        raise ContractError("Epoch limit must not exceed 1")

    if limits.get("max_update_steps", 0) > 20:
        raise ContractError("Update-step limit must not exceed 20")

    return True


def validate_splits(splits, records):
    """Require complete, disjoint train, validation, and test splits."""
    if set(splits) != REQUIRED_SPLITS:
        raise ContractError("Expected train, validation and test splits")

    record_ids = {row["record_id"] for row in records}
    all_ids = []

    for split_name in ("train", "validation", "test"):
        ids = splits[split_name]

        if not isinstance(ids, list) or not ids:
            raise ContractError(f"{split_name} split must not be empty")

        if len(ids) != len(set(ids)):
            raise ContractError(f"Duplicate IDs in {split_name}")

        if not set(ids).issubset(record_ids):
            raise ContractError(f"Unknown ID in {split_name}")

        all_ids.extend(ids)

    if len(all_ids) != len(set(all_ids)):
        raise ContractError("Record overlap between splits")

    if set(all_ids) != record_ids:
        raise ContractError("Split manifest must cover every record")

    row_map = {row["record_id"]: row for row in records}
    training_labels = {
        row_map[record_id]["label"] for record_id in splits["train"]
    }

    if training_labels != ALLOWED_LABELS:
        raise ContractError("Training split must contain both labels")

    return True


def tokenize(text):
    """Convert text to lowercase whitespace-separated tokens."""
    return text.lower().split()


class DeterministicTextBaseline:
    """Small multinomial Naive Bayes baseline with no update loop."""

    def __init__(self, seed=42):
        self.seed = seed
        self.fitted = False

    def fit(self, training_records):
        """Learn vocabulary and token counts from training records only."""
        if not training_records or len(training_records) > 32:
            raise ContractError(
                "Training sample count must be between 1 and 32"
            )

        self.vocabulary = set()
        self.token_counts = {
            label: Counter() for label in ALLOWED_LABELS
        }
        self.document_counts = Counter()
        self.total_tokens = Counter()

        for row in training_records:
            label = row["label"]
            tokens = tokenize(row["text"])

            if label not in ALLOWED_LABELS or not tokens:
                raise ContractError("Invalid training record")

            self.document_counts[label] += 1
            self.token_counts[label].update(tokens)
            self.total_tokens[label] += len(tokens)
            self.vocabulary.update(tokens)

        if set(self.document_counts) != ALLOWED_LABELS:
            raise ContractError("Training data must contain both labels")

        self.vocabulary = tuple(sorted(self.vocabulary))
        self.fitted = True
        return self

    def predict_scores(self, text):
        """Return per-class log scores for a text record."""
        if not self.fitted:
            raise ContractError("Model must be fitted before prediction")

        if not isinstance(text, str) or not text.strip():
            raise ContractError("Prediction text must not be empty")

        vocabulary_size = len(self.vocabulary)
        total_documents = sum(self.document_counts.values())
        scores = {}

        for label in sorted(ALLOWED_LABELS):
            prior = self.document_counts[label] / total_documents
            score = math.log(prior)

            denominator = self.total_tokens[label] + vocabulary_size

            for token in tokenize(text):
                if token in self.vocabulary:
                    count = self.token_counts[label][token]
                    score += math.log(
                        (count + 1) / denominator
                    )

            scores[label] = score

        return scores

    def predict_one(self, text):
        """Predict one label using learned training-only counts."""
        scores = self.predict_scores(text)
        return max(scores, key=scores.get)

    def predict(self, records):
        """Predict labels for a batch without changing fitted state."""
        return [self.predict_one(row["text"]) for row in records]


def run_pipeline(data):
    """Validate fixture, fit on train, and predict all splits."""
    validate_fixture(data)
    validate_splits(data["splits"], data["records"])

    row_map = {row["record_id"]: row for row in data["records"]}

    train = [row_map[item] for item in data["splits"]["train"]]
    validation = [
        row_map[item] for item in data["splits"]["validation"]
    ]
    test = [row_map[item] for item in data["splits"]["test"]]

    model = DeterministicTextBaseline(seed=data["seed"])
    model.fit(train)

    return {
        "train_predictions": model.predict(train),
        "validation_predictions": model.predict(validation),
        "test_predictions": model.predict(test),
        "train_scores": [
            model.predict_scores(row["text"]) for row in train
        ],
        "validation_scores": [
            model.predict_scores(row["text"]) for row in validation
        ],
        "test_scores": [
            model.predict_scores(row["text"]) for row in test
        ],
        "vocabulary": list(model.vocabulary),
        "training_samples": len(train),
        "validation_samples": len(validation),
        "test_samples": len(test),
        "seed": data["seed"],
        "epochs": 0,
        "update_steps": 0,
    }
