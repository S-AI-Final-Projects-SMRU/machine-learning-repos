# R43-T006: Synthetic Text Pipeline Smoke Test

## Purpose

This folder contains a small, offline text-classification smoke test for the Sign Language Detection project.

It is a separate bounded component. It does not reproduce the original webcam, MediaPipe, landmark extraction, or LSTM application.

## Dataset Contract

The fixture is explicitly labelled `synthetic_text_pipeline_fixture`.

It contains six fictional records with these fields:

- `record_id`: unique string identifier
- `text`: non-empty text string
- `label`: integer class label, 0 or 1

These records are not a real sign-language corpus and must not be used to make recognition-performance claims.

## Split Manifest

The fixed split uses seed 42.

| Split | Record IDs | Count |
|---|---|---:|
| Train | t1, t3, t5, t6 | 4 |
| Validation | t2 | 1 |
| Test | t4 | 1 |

All records are assigned exactly once, and the three splits are disjoint.

## Pipeline

The implementation uses a deterministic Multinomial Naive Bayes baseline written with the Python standard library.

- Vocabulary and token counts are learned from training records only.
- Validation and test records are used only for prediction.
- Training epochs: 0.
- Training update steps: 0.
- Fixture sample count: 6.
- Fixed seed metadata: 42.

Expected smoke-test predictions:

| Record | Split | Expected label |
|---|---|---:|
| t2 | Validation | 1 |
| t4 | Test | 0 |

These values verify the pipeline contract, not meaningful classification accuracy.

## Validation

Run from the repository root:

```bash
python3 -m unittest discover -s projects/detection/Sign_Language_Detection/course-checks/r43-t006 -p "test_*.py" -v
```

The tests cover schema validation, exact fixture records, resource limits, split isolation, predictions, training-only vocabulary, and invalid inputs.

A failed assertion causes unittest to exit with a non-zero status.

## Limitations

This smoke test does not process images, camera frames, hand landmarks, or sign-language gestures.

Any future real-data extension must separately document its source, version, licence, access requirements, record schema, split design, and preprocessing methodology.

No real-data performance claim is supported by this synthetic fixture.