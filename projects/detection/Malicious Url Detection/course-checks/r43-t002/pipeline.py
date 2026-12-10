
import random
from datetime import datetime, timezone


def validate_records(records):
    """Validate input records and their required fields."""

    if not records:
        raise ValueError("Records cannot be empty")

    required = {
        "record_id", "group_id", "x1", "x2", "label"
    }

    seen_ids = set()
    timestamps_present = []

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each record must be a dictionary")

        if not required.issubset(record):
            raise ValueError("Missing required fields")

        record_id = record["record_id"]
        group_id = record["group_id"]
        x1 = record["x1"]
        x2 = record["x2"]
        label = record["label"]

        if not isinstance(record_id, str) or not record_id:
            raise ValueError("Invalid record ID")

        if not isinstance(group_id, str) or not group_id:
            raise ValueError("Invalid group ID")

        if record_id in seen_ids:
            raise ValueError("Duplicate record IDs detected")

        seen_ids.add(record_id)

        if type(x1) is not int or type(x2) is not int:
            raise ValueError("Features x1 and x2 must be integers")

        if type(label) is not int or label not in (0, 1):
            raise ValueError("Labels must be 0 or 1")

        timestamps_present.append("timestamp" in record)

    if any(timestamps_present) and not all(timestamps_present):
        raise ValueError("All records must have timestamps or none")

    user_presence = ["user_id" in record for record in records]

    if any(user_presence) and not all(user_presence):
        raise ValueError("All records must have user_id or none")

    for record in records:
        if "user_id" in record:
            if not isinstance(record["user_id"], str) or not record["user_id"]:
                raise ValueError("Invalid user ID")

    return True


def parse_timestamp(value):
    """Parse an ISO-8601 timestamp."""

    if not isinstance(value, str):
        raise ValueError("Timestamp must be a string")

    try:
        return datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("Invalid timestamp format") from exc


def create_split_manifest(records, seed=42):
    """Create deterministic train, validation and test splits."""

    validate_records(records)

    groups = {}

    for record in records:
        groups.setdefault(record["group_id"], []).append(record)

    # A user must remain in one split, even across multiple groups.
    user_groups = {}

    for group_id, group_records in groups.items():
        labels = {record["label"] for record in group_records}

        if len(labels) != 1:
            raise ValueError("A group cannot contain multiple labels")

        if "user_id" in group_records[0]:
            user_id = group_records[0]["user_id"]
            user_groups.setdefault(user_id, []).append(group_id)

    if "timestamp" in records[0]:

        group_times = {}

        for group_id, group_records in groups.items():
            timestamps = {
                parse_timestamp(record["timestamp"])
                for record in group_records
            }

            if len(timestamps) != 1:
                raise ValueError(
                    "All records in a group must share a timestamp"
                )

            group_times[group_id] = timestamps.pop()

        awareness = {
            value.tzinfo is not None
            for value in group_times.values()
        }

        if len(awareness) != 1:
            raise ValueError(
                "Mixed timezone awareness is not supported"
            )

        if True in awareness:
            group_times = {
                group_id: value.astimezone(timezone.utc)
                for group_id, value in group_times.items()
            }

        ordered_groups = sorted(
            groups,
            key=lambda group_id: (
                group_times[group_id], group_id
            )
        )

        n = len(ordered_groups)

        if n < 3:
            raise ValueError("At least three groups are required")

        candidates = [
            index
            for index in range(1, n)
            if group_times[ordered_groups[index - 1]]
            < group_times[ordered_groups[index]]
        ]

        if len(candidates) < 2:
            raise ValueError(
                "At least three distinct timestamps are required"
            )

        train_end = min(
            candidates,
            key=lambda index: (
                abs(index - round(n * 0.5)), index
            )
        )

        remaining = [
            index for index in candidates
            if index > train_end
        ]

        if not remaining:
            raise ValueError(
                "Cannot create three chronological splits"
            )

        validation_end = min(
            remaining,
            key=lambda index: (
                abs(index - round(n * 0.75)), index
            )
        )

        split_groups = {
            "train": ordered_groups[:train_end],
            "validation": ordered_groups[train_end:validation_end],
            "test": ordered_groups[validation_end:]
        }

    else:
        rng = random.Random(seed)

        # Treat all groups belonging to one user as a single
        # allocation unit when user_id is available.
        if user_groups:
            units = {
                user_id: group_ids
                for user_id, group_ids in user_groups.items()
            }
            grouped_users = {
                group_id
                for group_ids in units.values()
                for group_id in group_ids
            }

            for group_id in groups:
                if group_id not in grouped_users:
                    units[f"__group__{group_id}"] = [group_id]
        else:
            units = {
                group_id: [group_id]
                for group_id in groups
            }

        unit_labels = {}

        for unit_id, group_ids in units.items():
            labels = {
                groups[group_id][0]["label"]
                for group_id in group_ids
            }

            if len(labels) != 1:
                raise ValueError(
                    "Groups belonging to one user must share a label"
                )

            unit_labels[unit_id] = labels.pop()

        split_groups = {
            "train": [],
            "validation": [],
            "test": []
        }

        for label in sorted(set(unit_labels.values())):
            label_units = [
                unit_id
                for unit_id, unit_label in unit_labels.items()
                if unit_label == label
            ]

            label_units.sort()
            rng.shuffle(label_units)

            count = len(label_units)
            train_count = round(count * 0.5)
            validation_count = round(count * 0.25)

            split_groups["train"].extend(
                group_id
                for unit_id in label_units[:train_count]
                for group_id in units[unit_id]
            )

            split_groups["validation"].extend(
                group_id
                for unit_id in label_units[
                    train_count:train_count + validation_count
                ]
                for group_id in units[unit_id]
            )

            split_groups["test"].extend(
                group_id
                for unit_id in label_units[
                    train_count + validation_count:
                ]
                for group_id in units[unit_id]
            )

    manifest = {}

    for split_name, group_ids in split_groups.items():
        manifest[split_name] = sorted(
            record["record_id"]
            for record in records
            if record["group_id"] in group_ids
        )

    validate_manifest(records, manifest)

    return manifest


def validate_manifest(records, manifest):
    """Reject missing records, overlaps and group or user leakage."""

    expected_splits = {"train", "validation", "test"}

    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a dictionary")

    if set(manifest) != expected_splits:
        raise ValueError("Invalid split names")

    record_lookup = {
        record["record_id"]: record
        for record in records
    }

    assigned_ids = set()
    group_splits = {}
    user_splits = {}

    for split_name in ("train", "validation", "test"):
        split_ids = manifest[split_name]

        if not isinstance(split_ids, list):
            raise ValueError("Split assignments must be lists")

        for record_id in split_ids:
            if record_id not in record_lookup:
                raise ValueError("Unknown record ID")

            if record_id in assigned_ids:
                raise ValueError("Overlapping record IDs")

            record = record_lookup[record_id]
            group_id = record["group_id"]

            if (
                group_id in group_splits
                and group_splits[group_id] != split_name
            ):
                raise ValueError("Group leakage detected")

            group_splits[group_id] = split_name

            if "user_id" in record:
                user_id = record["user_id"]

                if (
                    user_id in user_splits
                    and user_splits[user_id] != split_name
                ):
                    raise ValueError("User leakage detected")

                user_splits[user_id] = split_name

            assigned_ids.add(record_id)

    if assigned_ids != set(record_lookup):
        raise ValueError("Some records are missing from the manifest")

    if records and "timestamp" in records[0]:
        split_min = {}
        split_max = {}

        for split_name, record_ids in manifest.items():
            if not record_ids:
                raise ValueError(
                    "Chronological splits cannot be empty"
                )

            times = [
                parse_timestamp(record_lookup[rid]["timestamp"])
                for rid in record_ids
            ]

            split_min[split_name] = min(times)
            split_max[split_name] = max(times)

        if not (
            split_max["train"] <= split_min["validation"]
            and split_max["validation"] <= split_min["test"]
        ):
            raise ValueError("Chronological order violated")

    return True
