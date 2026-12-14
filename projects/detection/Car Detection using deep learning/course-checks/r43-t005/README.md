# R43-T005: Numeric Preprocessing Contract

## Purpose

This component verifies numeric preprocessing contracts for the Car Detection using MobileNetSSD project.

This is a bounded pipeline-verification exercise, not a reproduction of the original image-detection model.

## Dataset

The fixture contains eight synthetic records with:

- x1 = [0, 1, 2, 3, 4, 5, 6, 7]
- x2 = [1, 1, 1, 1, 1, 1, 1, 1]
- label = [0, 0, 0, 0, 1, 1, 1, 1]

These rows are simulated and are not observations from the original car detection dataset.

## Data Contract

Each record must contain:

- `record_id`: stable unique record identifier.
- `group_id`: stable group identifier.
- `x1`, `x2`: finite numeric features.
- `label`: integer class label, either 0 or 1.

Feature order is fixed as `x1`, `x2`.

Missing values, non-numeric values, NaN and infinity are rejected. No imputation is performed.

## Split Design

Fixed stratified split using seed 42.

| Split | Record IDs | Size |
|---|---|---:|
| Train | R001, R002, R005, R006 | 4 |
| Validation | R003, R007 | 2 |
| Test | R004, R008 | 2 |

Every split contains both labels. Record IDs and group IDs must remain isolated.

## Preprocessing

Standardization is fitted exclusively on training rows:

`z = (x - training_mean) / training_standard_deviation`

Population standard deviation is used. Constant features receive a scale of 1.0.

Expected training statistics:

| Feature | Mean | Scale |
|---|---:|---:|
| x1 | 2.5 | sqrt(4.25) |
| x2 | 1.0 | 1.0 |

The public transform interface only applies stored statistics. It cannot refit using validation or test rows.

## Validation

Run from the repository root:

```bash
python3 -m unittest discover -s 'projects/detection/Car Detection using deep learning/course-checks/r43-t005' -p "test_*.py"
```

Tests cover output values, shape, dtype, training-only statistics, feature order, labels, missing values, split isolation and deliberately contaminated data.

The check uses only the Python standard library. It is offline and CPU-only.

## Limitations

This fixture verifies a numeric preprocessing contract only. It does not train MobileNetSSD, process images, detect cars or measure real-world detection performance.

No precision, recall or mAP claims can be inferred from these synthetic results.

## Optional Real-Data Extension

Any future real-data extension must independently document:

- Dataset source and version.
- Licence and permitted usage.
- Access requirements.
- Record and group identifiers.
- Train, validation and test split design.
- Image preprocessing and model-specific requirements.