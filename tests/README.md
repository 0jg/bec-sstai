# Tests for bec-sstai: Single-shot thermometry of Bose--Einstein Condensates with AI

This directory contains unit tests for the core modules of the bec-sstai project.

## Test Files

- `test_1.py`: Tests for data loading and dataset utilities
  - `test_pad_and_move`: Verifies correct padding and random movement of arrays.
  - `test_becdataset`: Checks the PyTorch dataset wrapper for correct shape and types.
  - `test_load_data_and_labels`: Mocks a minimal directory structure and checks that data and labels are loaded and parsed correctly.

- `test_2.py`: Tests for model and training utilities
  - `test_becnet_forward`: Ensures the BECNet model produces outputs of the correct shape and returns intermediate feature maps.
  - `test_train_and_validate`: Runs a minimal training and validation loop on dummy data to check for basic functionality and nonzero loss.

## Running Tests

All tests can be run with:

```sh
uv run pytest tests
```

## Project Context

These tests are part of the "Single-shot thermometry of Bose--Einstein Condensates with AI" (bec-sstai) project, which uses deep learning to infer temperature and chemical potential from single-shot images of BECs. 