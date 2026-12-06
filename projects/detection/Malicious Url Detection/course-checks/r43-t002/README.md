
# R43-T002: Deterministic Split Manifest

## Overview

This contribution implements a deterministic, group-aware train/validation/test splitting pipeline for a small binary classification fixture.

The implementation uses Python's standard library and requires no external machine learning dependencies.

## Dataset

The fixture contains eight synthetic records.

Features:
- x1: Integer feature ranging from 0 to 7.
- x2: Constant integer feature with value 1.
- label: Binary target (0 or 1).

Schema:
- record_id
- group_id
- x1
- x2
- label

All records are simulated exclusively for pipeline verification.

They are NOT observations from the named real dataset and must not be used as evidence of real-world or clinical performance.

## Splitting Strategy

The pipeline supports two splitting modes.

### Random stratified splitting

When timestamps are absent:
- Uses a fixed random seed (42 by default).
- Maintains group isolation.
- Stratifies by binary label.
- Targets a 50% / 25% / 25% train/validation/test allocation.

### Chronological splitting

When timestamps are supplied:
- Groups are ordered chronologically.
- Records belonging to the same group remain together.
- Earlier groups are assigned before later groups.
- Chronological ordering takes priority over class stratification.

## Validation

The pipeline checks:
- Duplicate record IDs.
- Invalid labels.
- Missing required fields.
- Mixed labels within a group.
- Record overlap.
- Group leakage.
- Missing manifest assignments.
- Chronological ordering.

## Running Tests

From the repository root:

```bash
python3 -m unittest discover -s "projects/detection/Malicious Url Detection/course-checks/r43-t002" -p "test_*.py" -v
```

## Limitations

- The fixture contains only eight synthetic records.
- The results demonstrate pipeline correctness, not model accuracy.
- Chronological splitting does not guarantee class balance.
- No real dataset is downloaded or processed.
- No model training or performance evaluation is performed.

## Dependencies

Python 3 standard library only.

No NumPy, scikit-learn, paid services, or external datasets are required.
