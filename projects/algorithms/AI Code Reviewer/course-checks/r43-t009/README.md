# R43-T009: Synthetic record-order robustness check

## Scope

The original `code_reviwer.py` is a rule-based Python source-code analyzer. It does not expose a trained numeric classification model. This task adds a standalone deterministic synthetic classification adapter under `course-checks`; it does not modify or claim to reproduce the original project.

## Data contract

`fixture.json` contains exactly eight synthetic rows with stable, unique `record_id` and `group_id` values, integer features `x1` and `x2`, and a binary integer `label`.

- x1: [0,1,2,3,4,5,6,7]
- x2: [1,1,1,1,1,1,1,1]
- label: [0,0,0,0,1,1,1,1]

These are synthetic verification records, not observations from a real dataset.

## Classification adapter

The deterministic rule predicts class 1 when `x1 >= 4`, otherwise 0. It is a test adapter only, not a trained model or a modification of the original AI Code Reviewer.

## Robustness property

The test reverses input record order and compares predictions by `record_id`. Predictions must remain identical after ID alignment. A row missing the required `x2` field must be rejected with `ValueError`.

This checks one order-invariance property and one input-contract failure. It does not establish broad adversarial robustness.

## Split design

The fixed stratified split is recorded in `split_manifest.json`:

- Train: R001, R003, R005, R007
- Validation: R002, R006
- Test: R004, R008

Each split contains both classes. Seed 42 is recorded as metadata; the explicit manifest does not use random sampling.

## Verification

Run from the repository root:

```bash
python3 -m unittest discover -s "projects/algorithms/AI Code Reviewer/course-checks/r43-t009" -p "test_*.py"
python3 "projects/algorithms/AI Code Reviewer/course-checks/r43-t009/pipeline.py"
```

The checks use only the Python standard library, are offline and CPU-only.

## Limitations

Synthetic predictions demonstrate only the contract and order-invariance behavior of this adapter. They are not evidence of real-world classification accuracy or performance