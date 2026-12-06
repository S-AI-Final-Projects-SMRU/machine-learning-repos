# Text Summarization Model using Langchain and LLAMA2

Welcome to the Text Summarization Model repository! This project leverages the power of Langchain and LLAMA2 to create an efficient and effective text summarization solution. This README file provides an overview of the project, installation instructions, and usage guidelines.

## Table of Contents

- Introduction
- Installation
- Usage
- Contributing

## Introduction

Text summarization is the process of distilling the main ideas and important information from a piece of text, allowing users to quickly grasp its key points. This project combines the capabilities of Langchain, a language modeling tool, and LLAMA2, a summarization framework, to build a text summarization model that can handle a variety of input texts and generate concise and coherent summaries.

## Installation

To get started with using the text summarization model, follow these steps:

Clone the Repository

Follow these steps to use the text summarization model:

Input Data: Prepare the text data you want to summarize. This could be a single document, a paragraph, or a series of sentences.

Run the Model: Use the provided scripts to run the text summarization model. The specifics will depend on the implementation details of Langchain and LLAMA2. Generally, you will need to load the pre-trained models, process the input text, and generate a summary.

Output: The model will generate a summarized version of the input text. This summary should capture the essential information and key points from the original text.

## Contributing

We welcome contributions to enhance the capabilities of this text summarization model. If you'd like to contribute, please follow these steps:

1. Fork the repository.
2. Create a new branch for your feature or bug fix: `git checkout -b feature-name`.
3. Make your modifications and commit changes: `git commit -am 'Add feature'`.
4. Push to the branch: `git push origin feature-name`.
5. Create a pull request outlining your changes.

---

## Scoped Contribution: R43-T001

### Overview

This contribution implements a lightweight, first-sentence summarization baseline with input schema validation.

It is a bounded, CPU-only component and does not attempt to reproduce or evaluate the original LLAMA2-based summarization system.

### Data Contract

Each input record must contain:

| Field | Type | Requirement |
|---|---|---|
| `record_id` | String | Non-empty and unique |
| `source_text` | String | May be empty |
| `expected_first_sentence` | String | May be empty |

Invalid records are reported with their record ID, field, and reason. Records are not silently discarded.

The validator also rejects malformed values, including numeric or Boolean record IDs, NaN values, lists, arrays, and tensor-like values where text is expected.

### Baseline

The implementation extracts the first sentence using a simple full-stop-based approach.

This is a demonstration baseline, not an LLM-quality summarization model.

### Results

The implementation was tested using 20 unit tests covering valid inputs, invalid records, duplicate IDs, missing fields, malformed numeric and Boolean values, lists, arrays, NaN values, tensor-like values, and summarization outputs.

All 20 tests passed. A deliberately incorrect expected output also produced a test failure, confirming that the checks detect incorrect results.

These results demonstrate the correctness of the bounded implementation against its synthetic test cases only.

### Test Data

The test fixture contains three fictional records and is explicitly labelled as synthetic.

Results from this fixture must not be interpreted as real-world model performance.

### Running the Tests

From the repository root:

```bash
python3 -m unittest discover -s projects/algorithms/Text_Summarization_Model_Langchain_LLAMA2/course-checks/r43-t001 -p "test_*.py"
```

The test suite covers valid inputs, malformed records, duplicate IDs, missing fields, empty text, and expected summarization outputs.

### Limitations

- Uses a simple first-sentence baseline.
- Splits text only on the full-stop (`.`) character to identify the first sentence.
- Does not treat question marks (`?`) or exclamation marks (`!`) as sentence boundaries.
- Appends a full stop (`.`) to non-empty text even when the original text has no full stop.
- Is not a complete sentence parser and may not handle all punctuation or formatting correctly.
- Does not use LangChain, LLAMA2, or an external language model.
- Uses synthetic data only.
- Does not claim real-world summarization performance.

### Future Real-Data Extension

This contribution currently uses synthetic data only. No real-world dataset is included or used for performance evaluation.

If a real dataset is introduced in the future, its documentation must separately specify:

- **Source:** Original dataset name and provider.
- **Licence:** Applicable licence and usage permissions.
- **Access requirements:** Any registration, credentials, approval, or download restrictions.
- **Split design:** Explicit separation of training, validation, and test data, including the method used to prevent data leakage.

Real-data results must be reported separately from synthetic fixture results.