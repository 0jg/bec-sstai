#!/usr/bin/env python
# coding: utf-8

"""
Visualization script for bec-sstai project.
Loads saved training/evaluation outputs and generates all plots.
"""

import os
import numpy as np
import torch
import glob
import visualization # Your helper module
from model import BECNet # To load the model structure

# --- User Configuration ---
# Index of the test datum to use for detailed feature map visualizations (e.g., progression, individual maps)
# 0 for the first test sample, 9 for the 10th, etc.
TARGET_TEST_DATUM_INDEX = 4
# Specify the batch size of the trained model you want to use for generating these sample-specific feature maps.
# If None, it will try to use the first non-test batch size detected.
TARGET_MODEL_BATCH_SIZE = None 

# --- Script Configuration ---
FEATURE_MAPS_DIR = './feature_maps/'
PLOTS_DIR = './plots/'

# Ensure plots directory exists
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(os.path.join(PLOTS_DIR, 'feature_maps'), exist_ok=True)

# --- Device Setup for Model Inference ---
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")
device = get_device()
print(f"[visualize.py] Using device: {device} for model inference if needed.")

# --- Helper to get feature maps for a specific sample ---
def get_feature_maps_for_sample(model_path, full_dataset_data_path, test_indices_path, datum_idx, target_device):
    print(f"[visualize.py] Generating feature maps for target test datum index: {datum_idx}")
    try:
        model_state_dict = torch.load(model_path, map_location=target_device)
        # Assuming input_size of 256 for BECNet, adjust if your model is different or dynamic
        model = BECNet(input_size=256) 
        model.load_state_dict(model_state_dict)
        model.to(target_device)
        model.eval()

        all_data = np.load(full_dataset_data_path)
        test_indices = np.load(test_indices_path)
        
        if datum_idx >= len(test_indices):
            print(f"[visualize.py] Error: TARGET_TEST_DATUM_INDEX {datum_idx} is out of bounds for the test set of size {len(test_indices)}.")
            print(f"[visualize.py] Please choose an index between 0 and {len(test_indices) - 1}.")
            return None, None

        # Get the specific test sample
        target_original_index = test_indices[datum_idx]
        sample_data_np = all_data[target_original_index]
        
        # Prepare sample for model (add batch dim, channel dim, convert to tensor, move to device)
        sample_tensor = torch.from_numpy(sample_data_np).unsqueeze(0).unsqueeze(0).float().to(target_device)
        
        with torch.no_grad():
            _, intermediates = model(sample_tensor, return_intermediate=True)
        
        # Detach and move to CPU for easier handling by plotting functions (they often expect numpy)
        cpu_intermediates = {k: v.cpu() for k, v in intermediates.items()}
        print(f"[visualize.py] Successfully generated feature maps for sample from original index {target_original_index}.")
        return cpu_intermediates

    except FileNotFoundError as e:
        print(f"[visualize.py] Error: Required file not found for generating sample feature maps: {e}")
        return None
    except Exception as e:
        print(f"[visualize.py] Error during feature map generation for sample: {e}")
        return None

# --- Detect available batch sizes from saved data (prioritizing non-test) ---
print("[visualize.py] Detecting available batch sizes for general plotting...")
data_files = glob.glob(os.path.join(FEATURE_MAPS_DIR, 'actual_*.npy'))
batch_sizes_detected = set()
for f_path in data_files:
    base = os.path.basename(f_path)
    if base.endswith("_test.npy"): continue
    try:
        bs_str = base.replace('actual_', '').replace('.npy', '')
        if bs_str.isdigit(): batch_sizes_detected.add(int(bs_str))
    except ValueError: print(f"[visualize.py] Warning: Could not parse batch size from {base}")

if not batch_sizes_detected:
    print("[visualize.py] No non-test batch data. Checking for any completed run (including _test runs if only those exist).")
    all_loss_files = glob.glob(os.path.join(FEATURE_MAPS_DIR, 'train_losses_*.npy'))
    for f_path in all_loss_files:
        base = os.path.basename(f_path)
        bs_str = base.replace('train_losses_', '').replace('_test.npy', '').replace('.npy', '')
        if bs_str.isdigit():
            batch_sizes_detected.add(int(bs_str))
            print(f"[visualize.py] Found batch size {bs_str} from loss files (could be from a _test run).")
            break 
    if not batch_sizes_detected and os.path.exists(os.path.join(FEATURE_MAPS_DIR, 'actual_16.npy')):
        batch_sizes_detected.add(16)
    elif not batch_sizes_detected:
        print("[visualize.py] No data found. Exiting visualization script.")
        exit()
batch_sizes_plot = sorted(list(batch_sizes_detected))
print(f"[visualize.py] Will attempt summary plots for batch sizes: {batch_sizes_plot}")

# --- Determine Batch Size for Sample-Specific Feature Maps ---
model_bs_for_sample_features = TARGET_MODEL_BATCH_SIZE
if model_bs_for_sample_features is None:
    # Prioritize non-test batch sizes found earlier
    non_test_batch_sizes = sorted([bs for bs in batch_sizes_detected if not os.path.exists(os.path.join(FEATURE_MAPS_DIR, f'model_{bs}_test.pt'))])
    if non_test_batch_sizes:
        model_bs_for_sample_features = non_test_batch_sizes[0]
    elif batch_sizes_plot: # Fallback to the first detected batch size (might be from a test run)
         model_bs_for_sample_features = batch_sizes_plot[0]
    else: # Last resort default
        model_bs_for_sample_features = 16 
print(f"[visualize.py] Using model from batch size {model_bs_for_sample_features} for sample-specific feature maps.")

# --- Generate Feature Maps for the TARGET_TEST_DATUM_INDEX (if paths exist) ---
sample_feature_maps = None
model_path_for_sample = os.path.join(FEATURE_MAPS_DIR, f'model_{model_bs_for_sample_features}.pt') # Non-test version
all_data_path_for_sample = os.path.join(FEATURE_MAPS_DIR, 'all_data.npy') # Non-test version
test_indices_path_for_sample = os.path.join(FEATURE_MAPS_DIR, f'test_indices_{model_bs_for_sample_features}.npy') # Non-test version

if os.path.exists(model_path_for_sample) and \
   os.path.exists(all_data_path_for_sample) and \
   os.path.exists(test_indices_path_for_sample):
    sample_feature_maps = get_feature_maps_for_sample(
        model_path_for_sample, 
        all_data_path_for_sample, 
        test_indices_path_for_sample, 
        TARGET_TEST_DATUM_INDEX, 
        device
    )
else:
    print("[visualize.py] Warning: Could not find all necessary files (model, all_data.npy, test_indices.npy) for generating sample-specific feature maps. Skipping these plots.")
    print(f"  Checked for model: {model_path_for_sample}")
    print(f"  Checked for data: {all_data_path_for_sample}")
    print(f"  Checked for indices: {test_indices_path_for_sample}")

# --- 1. Loss Curves (Uses previously detected batch_sizes_plot) ---
print("\n[visualize.py] Generating Loss Curves...")
train_losses_plot_dict = {}
val_losses_plot_dict = {}
for bs in batch_sizes_plot:
    try:
        train_losses_plot_dict[bs] = np.load(os.path.join(FEATURE_MAPS_DIR, f'train_losses_{bs}.npy'))
        val_losses_plot_dict[bs] = np.load(os.path.join(FEATURE_MAPS_DIR, f'val_losses_{bs}.npy'))
    except FileNotFoundError:
        print(f"[visualize.py] Warning: Loss data for batch size {bs} not found. Skipping for this batch size.")
        continue

if len(batch_sizes_plot) == 1 and batch_sizes_plot[0] in train_losses_plot_dict:
    b = batch_sizes_plot[0]
    print(f"Plotting single loss curve for batch size: {b}")
    visualization.plot_loss_curves(
        train_losses_plot_dict[b], val_losses_plot_dict[b],
        save_path=os.path.join(PLOTS_DIR, f'loss_curves_{b}.pdf'),
        title=f'Training and Validation Loss Curves (Batch {b})'
    )
elif len(batch_sizes_plot) > 1 and all(bs in train_losses_plot_dict for bs in batch_sizes_plot):
    print(f"Plotting multi-batch loss curves for batch sizes: {batch_sizes_plot}")
    visualization.plot_multi_batch_loss_curves(
        batch_sizes_plot, train_losses_plot_dict, val_losses_plot_dict,
        save_path=os.path.join(PLOTS_DIR, 'multi_batch_loss_curves.pdf')
    )
else:
    print("[visualize.py] Not enough consistent data to plot loss curves.")


# --- 2. Error Histograms (Uses previously detected batch_sizes_plot) ---
print("\n[visualize.py] Generating Error Histograms...")
actuals_plot_dict = {}
predicteds_plot_dict = {}
for bs in batch_sizes_plot:
    try:
        actuals_plot_dict[bs] = np.load(os.path.join(FEATURE_MAPS_DIR, f'actual_{bs}.npy'))
        predicteds_plot_dict[bs] = np.load(os.path.join(FEATURE_MAPS_DIR, f'predicted_{bs}.npy'))
    except FileNotFoundError:
        print(f"[visualize.py] Warning: Actual/Predicted data for batch size {bs} not found. Skipping for this batch size.")
        continue

if len(batch_sizes_plot) == 1 and batch_sizes_plot[0] in actuals_plot_dict:
    b = batch_sizes_plot[0]
    print(f"Plotting single error histogram for batch size: {b}")
    visualization.plot_error_histograms(
        actuals_plot_dict[b], predicteds_plot_dict[b],
        save_path=os.path.join(PLOTS_DIR, f'error_histograms_{b}.pdf')
    )
elif len(batch_sizes_plot) > 1 and all(bs in actuals_plot_dict for bs in batch_sizes_plot):
    print(f"Plotting multi-batch error histograms for batch sizes: {batch_sizes_plot}")
    visualization.plot_multi_batch_error_histograms(
        batch_sizes_plot, actuals_plot_dict, predicteds_plot_dict,
        save_path=os.path.join(PLOTS_DIR, 'multi_batch_error_histograms.pdf')
    )
else:
    print("[visualize.py] Not enough consistent data to plot error histograms.")


# --- 3. Feature Progression Plots (Uses on-the-fly generated sample_feature_maps) ---
print("\n[visualize.py] Generating Feature Progression Plots...")
layers_for_progression = ['input', 'conv1_pre_activation', 'conv1', 'pool1']
if sample_feature_maps and all(layer in sample_feature_maps for layer in layers_for_progression):
    print(f"Generating feature progression plot for batch size {model_bs_for_sample_features} (using target sample index {TARGET_TEST_DATUM_INDEX})...")
    try:
        visualization.plot_feature_progression(
            sample_feature_maps, 
            feature_index=7, center_size=32,
            save_path=os.path.join(PLOTS_DIR, f'feature_progression_sampleidx{TARGET_TEST_DATUM_INDEX}_bs{model_bs_for_sample_features}.pdf')
        )
    except Exception as e:
            print(f"[visualize.py] Error during feature progression plot: {e}")
elif sample_feature_maps: # If maps were generated but missing required layers
    print("[visualize.py] Skipping feature progression plot because not all required layers were found in generated feature maps.")
else: # If sample_feature_maps is None (likely due to missing files for generation)
    print("[visualize.py] Skipping feature progression plot as sample-specific feature maps could not be generated.")

# --- 4. Individual Feature Maps (Uses on-the-fly generated sample_feature_maps) ---
print("\n[visualize.py] Saving Individual Feature Maps...")
if sample_feature_maps:
    # Define the full list of layers for which we want individual maps
    layers_for_individual_maps = [
        'input', 
        'conv1_pre_activation', 'conv1', 'pool1',
        'conv2_pre_activation', 'conv2', 'pool2',
        'conv3_pre_activation', 'conv3', 'pool3',
        'adaptive_pool', 'fc1', 'fc2' 
    ]
    print(f"Saving individual feature maps for batch size {model_bs_for_sample_features} (using target sample index {TARGET_TEST_DATUM_INDEX})...")
    for layer_name in layers_for_individual_maps:
        if layer_name in sample_feature_maps:
            try:
                visualization.save_individual_feature_maps(
                    sample_feature_maps[layer_name], 
                    layer_name, 
                    model_bs_for_sample_features, # Use the batch size of the model that generated these maps
                    save_dir=os.path.join(PLOTS_DIR, 'feature_maps')
                )
                print(f"  Saved individual maps for layer: {layer_name}")
            except Exception as e:
                print(f"[visualize.py] Warning: Could not save individual feature maps for {layer_name}: {e}")
        else:
            print(f"[visualize.py] Info: Layer {layer_name} not found in generated sample feature maps for individual saving.")
else:
    print("[visualize.py] Skipping saving individual feature maps as sample-specific feature maps could not be generated.")

print("\n[visualize.py] All plotting tasks complete.")
