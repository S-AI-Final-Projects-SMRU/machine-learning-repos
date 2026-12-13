# R43-T008: Flood Prediction Error Analysis

## Scope

This is a bounded, offline classification error-analysis component.
It is not a reproduction of the original Flood Prediction project.

## Data contract

The fixture contains exactly eight synthetic records.

| Field | Type | Description |
|---|---|---|
| record_id | string | Stable unique row ID |
| group_id | string | Stable unique group ID |
| x1 | integer | Synthetic feature |
| x2 | integer | Synthetic feature |
| label | integer | Binary expected class (0 or 1) |

The fixture uses x1 = [0,1,2,3,4,5,6,7],
x2 = [1,1,1,1,1,1,1,1], and labels
[0,0,0,0,1,1,1,1].

These records are simulated and are not observations from the
named real flood dataset.

## Split design

A fixed stratified manifest is provided in split_manifest.json.

- Train: R001, R003, R005, R007
- Validation: R002, R006
- Test: R004, R008

Every split contains both classes. Each record belongs to exactly
one split. Group IDs are unique.

Seed 42 is recorded as reproducibility metadata. The explicit
manifest is deterministic and does not use random sampling.

## Error analysis

predictions.json contains deterministic simulated predictions.
R008 is deliberately assigned predicted class 0 although its
expected class is 1.

The pipeline evaluates only test records and reports mismatches
with these fields:

- record_id
- expected
- predicted
- reason_category

Correct predictions are excluded from the detailed error report.
Aggregate error counts are calculated from the detailed rows.

## Expected pipeline verification result

- Evaluated test records: 2
- Error count: 1
- Incorrect record: R008
- Expected: 1
- Predicted: 0
- Reason category: prediction_mismatch

## Limitations

This fixture and its simulated predictions verify data contracts,
split isolation, report generation and error-count consistency.
They do not measure real-world flood prediction performance,
model accuracy or operational suitability.

No real dataset is downloaded or used.

Any future real-data extension must separately document its
source, licence, access requirements and split design.

## Running checks

From the repository root:

    python3 -m unittest discover -s projects/prediction/Flood_Prediction/course-checks/r43-t008 -p "test_*.py"

Generate the report:

    python3 projects/prediction/Flood_Prediction/course-checks/r43-t008/pipeline.py

The checks use Python standard-library modules only.
