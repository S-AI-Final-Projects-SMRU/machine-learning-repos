def validate_record(record):
    if not isinstance(record, dict):
        return [
            "Record <unknown> | Field: record | Reason: Must be a dictionary"
        ]

    errors = []
    record_id = record.get("record_id", "<missing>")

    if "record_id" not in record:
        errors.append(
            f"Record {record_id} | Field: record_id | Reason: Field is missing"
        )

    elif not isinstance(record_id, str) or not record_id.strip():
        errors.append(
            f"Record {record_id} | Field: record_id | Reason: Must be a non-empty string"
        )

    if "source_text" not in record:
        errors.append(
            f"Record {record_id} | Field: source_text | Reason: Field is missing"
        )

    elif not isinstance(record.get("source_text"), str):
        errors.append(
            f"Record {record_id} | Field: source_text | Reason: Must be a string"
        )

    if "expected_first_sentence" not in record:
        errors.append(
            f"Record {record_id} | Field: expected_first_sentence | Reason: Field is missing"
        )

    elif not isinstance(record.get("expected_first_sentence"), str):
        errors.append(
            f"Record {record_id} | Field: expected_first_sentence | Reason: Must be a string"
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

            if isinstance(record_id, str) and record_id.strip():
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