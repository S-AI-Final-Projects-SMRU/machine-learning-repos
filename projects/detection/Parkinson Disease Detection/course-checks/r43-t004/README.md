# R43-T004: Evaluation Metric Verification

## Objective

Independently verify classification and regression evaluation metrics using
a small, deterministic, synthetic fixture.

This is a bounded offline pipeline check. It does not reproduce the complete
Parkinson Disease Detection project.

## Synthetic fixture

The fixture contains eight generated rows.

- x1: 0, 1, 2, 3, 4, 5, 6, 7
- x2: 1 for every row
- labels: 0, 0, 0, 0, 1, 1, 1, 1
- IDs: R001 through R008
- Group IDs: G001 through G008
- Seed recorded: 42

These rows are synthetic and are not observations from a Parkinson's disease
dataset or from patients.

## Fixed data split

| Split | Record IDs | Class 0 | Class 1 |
|---|---|---:|---:|
| Train | R001, R004, R005, R008 | 2 | 2 |
| Validation | R002, R006 | 1 | 1 |
| Test | R003, R007 | 1 | 1 |

The split manifest is fixed and stored in fixture.json. Every record and
group appears in exactly one split.

## Classification metrics

The implementation uses binary averaging with positive class 1.

- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 * precision * recall / (precision + recall)

When a metric denominator is zero, its value is defined as 0.0.
This is equivalent to zero_division=0.

Example:

- Truth: [1, 1, 0, 0]
- Prediction: [1, 0, 1, 0]
- TP = 1, FP = 1, FN = 1, TN = 1
- Precision = 0.5
- Recall = 0.5
- F1 = 0.5

## Regression metric

Mean Absolute Error (MAE):

MAE = sum(abs(truth - prediction)) / number of observations

Example:

- Truth: [1, 2, 3]
- Prediction: [1, 3, 2]
- MAE = (0 + 1 + 1) / 3 = 2/3

## Data contract

Each fixture record contains exactly:

- record_id: stable row identifier
- group_id: stable group identifier
- x1: integer synthetic feature
- x2: integer synthetic feature
- label: binary integer label, 0 or 1

## Running the checks

From the repository root:

```bash
python3 -m unittest discover \
  -s "projects/detection/Parkinson Disease Detection/course-checks/r43-t004" \
  -p "test_*.py" -v