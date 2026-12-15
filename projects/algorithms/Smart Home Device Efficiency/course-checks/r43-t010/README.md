# R43-T010: Smart Home Device Efficiency

## Scope

This is a bounded, offline, CPU-only regression pipeline verification
component. It is not a reproduction of the original project notebook.

The original notebook is a separate classification workflow. This
course check uses a deterministic synthetic regression fixture.

## Data contract

The fixture is stored in `fixture.json` and contains exactly six
synthetic records with these fields:

| Field | Type | Description |
|---|---|---|
| record_id | string | Unique record identifier |
| x1 | number | First input feature |
| x2 | number | Second input feature |
| target | number | Synthetic regression target |

The deterministic formula is:

`target = 2 * x1 + 1`

The fixture has x1 values 0 through 5 and x2 equal to 1.

## Split design

- Training: r1, r2, r3, r4
- Validation: r5
- Test: r6

Only the training records are used to fit the regression parameters.
Validation and test records remain separate.

## Pipeline and persistence

`pipeline.py` implements a small closed-form linear regression using
the training x1 values. The second feature is retained in the input
schema with a zero coefficient because it is constant in this fixture.

Model coefficients, intercept, feature names, seed, and version
metadata are saved as JSON.

The model is reloaded and validated before prediction. Inference
requires only the saved JSON model and feature records; it does not
require training data or credentials.

No pickle loading is used.

The prediction API validates exact input fields, numeric finite
values, unique record IDs, model version, and schema version.

## Verification

Run from the repository root:

```bash
python3 -m unittest discover -s 'projects/algorithms/Smart Home Device Efficiency/course-checks/r43-t010' -p "test_*.py" -v
```

Tests cover formula predictions, parameter fitting, split separation,
JSON persistence, before/after prediction agreement, inference without
training records, schema/version failures, and invalid inputs.

The explicit prediction tolerance is 1e-9.

## Limits

The six rows are a deterministic formula fixture, not observations
from smart home devices. Results demonstrate pipeline behavior only.
They do not establish real-world accuracy, generalization, or
performance on the original dataset.

No real-data extension is claimed in this task.
