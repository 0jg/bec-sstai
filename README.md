# Single-shot thermometry of Bose--Einstein Condensates with AI (bec-sstai)

This repository contains a PyTorch-based machine learning pipeline for regression on BEC (Bose-Einstein Condensate) data.

## Structure
- `main.py`: Entry point for training and evaluation.
- `model.py`: Model definition and training/validation utilities.
- `dataset.py`: Data loading and dataset utilities.
- `visualization.py`: Visualization utilities for feature maps and results.
- `feature_maps/`: Output directory for model checkpoints and results.
- `training_data/`: Directory containing the training data (see below).
- `tests/`: Unit tests for core functionality (see `tests/README.md` for details).

## Setup

Install dependencies (using [uv](https://github.com/astral-sh/uv)):

```sh
uv sync --all-extras --dev
```

## Data

Place your training data in the `./training_data/` directory. Each subfolder should contain a `params.txt` and at least one `.txt` data file as described in the code.

## Running

To train and evaluate the model:

```sh
uv run python main.py
```

## Testing

To run all unit tests:

```sh
uv run -m pytest tests
```

See `tests/README.md` for a description of each test and its purpose.

## Output

Model checkpoints and loss curves will be saved in the `feature_maps/` directory.

## Workflow: Training and Visualization

This project now uses a two-script workflow:

### 1. Training Script (`main.py`)
- Trains the model and saves all relevant data outputs (model weights, loss curves, predictions, feature maps, etc.)
- Supports a `--test` flag to quickly run on a small sample for pipeline verification.
- Example usage:
  ```sh
  python main.py
  python main.py --test  # For a quick test run
  ```

### 2. Visualization Script (`visualize.py`)
- Loads the saved data from training and generates all publication-quality plots, including:
  - Loss curves (single or multi-batch)
  - Error histograms (single or multi-batch)
  - Feature progression plots
  - **Individual feature map images**: Each feature map from each layer is saved as a separate image (no annotations, axes, or colorbars) in a folder structure:
    ```
    ./plots/feature_maps/<layer_name>/<batch_size>/feature_map_<i>.png
    ```
- Example usage:
  ```sh
  python visualize.py
  ```

## Saving Individual Feature Maps

The function `save_individual_feature_maps(feature_maps, layer_name, batch_size, save_dir)` in `visualization.py` saves each feature map as a separate PNG file with no annotations, axes, or colorbars. The folder structure is:

```
./plots/feature_maps/<layer_name>/<batch_size>/feature_map_<i>.png
```

This is useful for downstream analysis or for creating custom figure panels.
