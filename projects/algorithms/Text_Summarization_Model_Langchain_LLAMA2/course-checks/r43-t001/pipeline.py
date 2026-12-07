
import math
import numbers
from array import array


def get_string_error(value):
    """Return a specific validation reason for a value expected to be text."""

    if isinstance(value, bool):
        return "Must be a string; boolean values are not valid text"

    if isinstance(value, numbers.Number):
        if isinstance(value, numbers.Real) and math.isnan(value):
            return "Must not be NaN"

        return "Must be a string; numeric values are not valid text"

    if isinstance(value, (list, tuple, array)):
        return "Must be a string; lists and arrays are not supported"

    if hasattr(value, "shape") or hasattr(value, "__array__"):
        return "Must be a string; array or tensor-like values are not supported"

    return "Must be a string"


def validate_record(record):
    if not isinstance(record, dict):
        return [
            "Record <unknown> | Field: record | Reason: Must be a dictionary"
        ]

    errors = []
    record_id = record.get("record_id", "<missing>")

    # Validate record_id
    if "record_id" not in record:
        errors.append(
            f"Record {record_id} | Field: record_id | Reason: Field is missing"
        )

    elif isinstance(record_id, bool):
        errors.append(
            f"Record {record_id} | Field: record_id | Reason: Boolean values are not valid IDs"
        )

    elif isinstance(record_id, numbers.Number):
        if isinstance(record_id, numbers.Real) and math.isnan(record_id):
            reason = "Must not be NaN"
        else:
            reason = "Numeric values are not valid IDs"

        errors.append(
            f"Record {record_id} | Field: record_id | Reason: {reason}"
        )

    elif not isinstance(record_id, str) or not record_id.strip():
        errors.append(
            f"Record {record_id} | Field: record_id | Reason: Must be a non-empty string"
        )

    # Validate source_text
    if "source_text" not in record:
        errors.append(
            f"Record {record_id} | Field: source_text | Reason: Field is missing"
        )

    elif not isinstance(record["source_text"], str):
        reason = get_string_error(record["source_text"])

        errors.append(
            f"Record {record_id} | Field: source_text | Reason: {reason}"
        )

    # Validate expected_first_sentence
    if "expected_first_sentence" not in record:
        errors.append(
            f"Record {record_id} | Field: expected_first_sentence | Reason: Field is missing"
        )

    elif not isinstance(record["expected_first_sentence"], str):
        reason = get_string_error(record["expected_first_sentence"])

        errors.append(
            f"Record {record_id} | Field: expected_first_sentence | Reason: {reason}"
        )

    return errors


def validate_records(records):
    seen_ids = set()
    errors = []

    for record in records:
        record_errors = validate_record(record)
        errors.extend(record_errors)

        if isinstance(record, dict):
            record_id = record.get("record_id")

            if isinstance(record_id, str):
                record_id = record_id.strip()

                if record_id:
                    if record_id in seen_ids:
                        errors.append(
                            f"Record {record_id} | Field: record_id | Reason: Duplicate record ID"
                        )
                    else:
                        seen_ids.add(record_id)

    return errors


def first_sentence_baseline(text):
    if not isinstance(text, str):
        raise TypeError("Input must be a string")

    text = text.strip()

    if not text:
        return ""

    return text.split(".")[0].strip() + "."
