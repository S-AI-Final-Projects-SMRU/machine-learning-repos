# Domestic Violence Against Women

### Overview

This model is trained on a dataset that contains information on domestic violence against women in a specific rural area of a developing country. The data is collected to help understand the correlation between various socio-economic factors and domestic violence.

### Libraries Used 

- Scikit-learn: For preprocessing , Accuracy calculation.
- XGBoost : To train the model
- Matplotlib , seaborn : For data visualization


### What have I done 

1. Downloading dataset using Kaggle API
2. Importing necessary libraries
3. Data preprocessing
4. Data summary
5. Splitting of data
6. Training the model

### Statistics 

![Correlation](https://github.com/AmrutaJayanti/machine-learning-repos/assets/142327526/5144d3e4-caad-46ea-9adc-144b97bb0d06)

Above is the correlation between the features and target variable 'Violence'.

![Boxplot](https://github.com/AmrutaJayanti/machine-learning-repos/assets/142327526/f7c3bf7b-ed7f-4c69-aeff-86d19fb4c114)

![education](https://github.com/AmrutaJayanti/machine-learning-repos/assets/142327526/f9ef8ffd-4a99-4ab2-89b2-8e3adcfb49c2)

![employment](https://github.com/AmrutaJayanti/machine-learning-repos/assets/142327526/5b87bfa1-3df1-4b07-8c8f-c4dc1d15252d)


### Model Results 

Model has given accuracy of 74% 

### Conclusion 

This model extracts the relations between factors mentioned.

---

## Scoped Course Checks (R43-T007)

### Purpose

A separate, bounded synthetic classification pipeline has been added for configuration serialization, validation, split reproducibility, and deterministic prediction checks.

This component is intended for offline pipeline verification only. It does not reproduce the original dataset, XGBoost model, or complete research workflow.

### Synthetic Data Contract

The verification fixture contains eight synthetic records with the following fields:

- `record_id`: Unique record identifier.
- `group_id`: Unique group identifier.
- `x1`: Synthetic numerical feature.
- `x2`: Synthetic numerical feature.
- `label`: Binary classification label (0 or 1).

The fixture uses:

- `x1`: [0, 1, 2, 3, 4, 5, 6, 7]
- `x2`: [1, 1, 1, 1, 1, 1, 1, 1]
- `label`: [0, 0, 0, 0, 1, 1, 1, 1]

These records are entirely synthetic and are not observations from the original dataset.

### Serializable Configuration

The configuration specifies:

- Schema version: 1
- Fixed seed: 42
- Feature ordering: x1, x2
- Explicit training, validation, and test record IDs
- Majority-class baseline algorithm
- Tie-breaking label: 0

The configuration is JSON serializable and can be reloaded to reconstruct the same splits and predictions. Unknown or incompatible settings are rejected.

### Fixed Data Split

| Split | Record IDs | Count |
|---|---|---:|
| Train | R001, R002, R005, R006 | 4 |
| Validation | R003, R007 | 2 |
| Test | R004, R008 | 2 |

Both classes are represented in each split, with no record or group overlap.

### Validation

The implementation includes standard-library unit tests covering:

- Fixture and schema validation.
- Configuration serialization and reload.
- Split integrity and group isolation.
- Deterministic predictions.
- Unknown and contradictory configuration settings.
- Incompatible feature ordering and input shapes.
- Invalid labels and fixture data.

Run the checks from the repository root:

```bash
python3 -m unittest discover -s 'projects/classification/Domestic Violence Against Women Classification/course-checks/r43-t007' -p "test_*.py"
```

### Limitations

The synthetic pipeline uses a deterministic majority-class baseline and does not learn feature relationships.

Its outputs demonstrate pipeline correctness only. They must not be interpreted as real-world classification accuracy, clinical performance, or evidence about domestic violence.

Any future real-data extension must separately document its source, licence, access requirements, schema, preprocessing, and split methodology.