# R43-T007: Serializable Synthetic Classification Configuration

## 1. Purpose

This folder contains a bounded, offline classification pipeline verification component for the Domestic Violence Against Women Classification project.

The implementation demonstrates how to create, serialize, validate, reload, and execute a deterministic classification configuration.

**Important:** This is a synthetic pipeline verification exercise. It does not reproduce the original research model, dataset, or reported performance.

## 2. Dataset Contract

The fixture is explicitly labelled:

`synthetic_classification_fixture`

It contains eight artificial records with the following schema:

| Field | Type | Description |
|---|---|---|
| `record_id` | String | Unique record identifier |
| `group_id` | String | Unique group identifier |
| `x1` | Integer | Synthetic numerical feature |
| `x2` | Integer | Synthetic numerical feature |
| `label` | Integer | Binary classification label (0 or 1) |

### Fixture values

- `x1`: [0, 1, 2, 3, 4, 5, 6, 7]
- `x2`: [1, 1, 1, 1, 1, 1, 1, 1]
- `label`: [0, 0, 0, 0, 1, 1, 1, 1]

The fixture uses stable record IDs (`R001`–`R008`) and group IDs (`G001`–`G008`).

These records are entirely synthetic and are not observations from the named real dataset.

## 3. Serializable Configuration

The `config.json` file defines all settings required to reconstruct the pipeline.

It contains:

- Schema version: `1`
- Random seed: `42`
- Feature ordering: `["x1", "x2"]`
- Explicit train, validation, and test split IDs
- Algorithm name: `majority_class`
- Tie-breaking label: `0`

The configuration uses JSON serialization and can be reloaded without changing the resulting split or predictions.

Unknown fields, missing settings, unsupported algorithms, invalid feature ordering, and contradictory settings are rejected through configuration validation.

## 4. Fixed Stratified Split

The fixture uses a fixed, explicitly documented stratified split.

| Split | Record IDs | Count |
|---|---|---:|
| Train | R001, R002, R005, R006 | 4 |
| Validation | R003, R007 | 2 |
| Test | R004, R008 | 2 |

Both classes are represented in every split.

All records are assigned exactly once. The splits are mutually exclusive, and no group appears in multiple splits.

## 5. Classification Algorithm

The implementation uses a deterministic majority-class baseline written entirely with the Python standard library.

The algorithm:

1. Receives the training feature matrix and labels.
2. Counts the occurrences of each class in the training data.
3. Selects the majority class.
4. Uses the configured tie-breaking label if class frequencies are equal.
5. Predicts the selected class for validation and test records.

The algorithm is intentionally simple and does not attempt to learn relationships between features.

### Expected results

| Metric | Expected result |
|---|---:|
| Training samples | 4 |
| Validation samples | 2 |
| Test samples | 2 |
| Selected class | 0 |
| Validation predictions | [0, 0] |
| Test predictions | [0, 0] |

These results verify deterministic pipeline execution and configuration reproducibility. They do not represent meaningful classification accuracy.

## 6. Configuration Reproducibility

The pipeline verifies that:

- Configuration can be serialized into JSON.
- Reloaded configuration passes the same validation.
- The explicit split manifest remains unchanged.
- Repeated execution produces identical predictions.

This makes the configuration independently inspectable and reproducible.

## 7. Validation and Unit Tests

The test suite covers:

- Synthetic fixture identification and schema validation.
- Exact fixture values and stable IDs.
- Configuration validation.
- JSON configuration serialization and reload.
- Fixed split integrity and group isolation.
- Concrete validation and test predictions.
- Unknown configuration fields.
- Unknown algorithm settings.
- Unsupported algorithms.
- Invalid tie-breaking settings.
- Incompatible feature ordering.
- Incompatible input shapes.
- Invalid numerical inputs.
- Duplicate and overlapping split IDs.
- Incomplete splits.
- Group leakage.
- Invalid fixture labels and dataset identification.

### Run the tests

Execute the following command from the repository root:

```bash
python3 -m unittest discover -s 'projects/classification/Domestic Violence Against Women Classification/course-checks/r43-t007' -p "test_*.py"
```

The checks are offline, CPU-only, and use Python's built-in `unittest` framework.

A failed assertion causes the test command to exit with a non-zero status.

## 8. Limitations

This component is intended only for pipeline and configuration verification.

It does not:

- Reproduce the original research dataset.
- Train the original XGBoost model.
- Perform real-world classification.
- Establish statistical or clinical validity.
- Support conclusions about domestic violence or individual circumstances.

The synthetic fixture must not be used as evidence of real-world or clinical performance.

Any optional real-data extension must separately document its dataset source, version, licence, access requirements, actual schema, preprocessing methodology, and split design.

## 9. Conclusion

R43-T007 provides a small, reproducible classification configuration with explicit data contracts, deterministic split definitions, strict validation, and unit tests.

The implementation demonstrates configuration serialization and reliable pipeline verification without depending on the original dataset or external machine-learning libraries.