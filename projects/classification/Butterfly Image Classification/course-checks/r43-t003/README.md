
# R43-T003: Butterfly Image Classification Baseline

## Objective

Implement a lightweight, deterministic image-classification baseline for verifying the Butterfly Image Classification pipeline.

## Dataset

This task uses six synthetic 4x4 grayscale images.

- Dataset type: Synthetic
- Image dimensions: 4x4
- Pixel range: 0-255
- Labels: 0 and 1
- Random seed: 42
- Dependencies: Python standard library only

These records are created exclusively for pipeline verification. They are not the original butterfly dataset.

## Data Splits

| Split | Record IDs |
|---|---|
| Training | R001, R004 |
| Validation | R002, R005 |
| Testing | R003, R006 |

Each record and group belongs to exactly one split.

## Baseline

The implementation uses a majority-class classifier.

1. Load and validate the synthetic fixture.
2. Obtain labels from the training records.
3. Select the most frequent training label.
4. Resolve ties by choosing the smallest label.
5. Predict the selected class for each test image.
6. Calculate test accuracy.

The validation split is reserved and is not used for training or testing.

## Expected Output

- Training labels: [0, 1]
- Selected class: 0
- Test predictions: [0, 0]
- Actual test labels: [0, 1]
- Test accuracy: 0.5
- Test records: 2

## Testing

Run the test suite:

```bash
python3 -m unittest discover -s "projects/classification/Butterfly Image Classification/course-checks/r43-t003" -v
```

## Limitations

This is a synthetic CPU-only pipeline verification exercise.

The majority-class baseline is not a trained CNN, ResNet, or EfficientNet model. Its accuracy must not be interpreted as real butterfly classification performance.
