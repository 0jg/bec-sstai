# -*- coding: utf-8 -*-
"""Main entry point for BECNet training and evaluation.

This script loads training data from ./training_data/, trains the BECNet model, evaluates it, and provides utilities for feature map visualization.
"""

import numpy as np
import os
import torch
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import multiprocessing
from model import BECNet, train, validate, evaluate_and_plot
from dataset import BECDataset, pad_and_move, load_data_and_labels
import visualization
import argparse
import glob

# Local output directories
FEATURE_MAPS_DIR = './feature_maps/'
PLOTS_DIR = './plots/'

plt.rcParams.update({
	"text.usetex": False,
	"font.family": "serif",
	"font.serif": ["Times New Roman"],
})

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times'] + plt.rcParams['font.serif']
plt.rcParams['font.size'] = 11

if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Train and evaluate BECNet.")
	parser.add_argument('--test', action='store_true', help='Run on a sample of 10 for testing pipeline.')
	args = parser.parse_args()

	is_test = args.test
	num_samples = 10 if is_test else None
	suffix = '_test' if is_test else ''

	print("[bec-sstai] Loading data from ./training_data/ ...")
	full_data, full_labels = load_data_and_labels() # Load all data first
	np.save(os.path.join(FEATURE_MAPS_DIR, f'all_data{suffix}.npy'), full_data)
	np.save(os.path.join(FEATURE_MAPS_DIR, f'all_labels{suffix}.npy'), full_labels)

	if num_samples:
		all_data = full_data[:num_samples]
		all_labels = full_labels[:num_samples]
	else:
		all_data = full_data
		all_labels = full_labels

	print(f"[bec-sstai] Loaded {len(all_data)} samples for processing (total available: {len(full_data)}).")

	BATCH_SIZE = 16
	dataset = BECDataset(all_data, all_labels)
	test_size = int(0.1 * len(dataset))
	val_size = int(0.1 * len(dataset))
	train_size = len(dataset) - val_size - test_size
	train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])
	# Save the indices used for the test_dataset for this run
	np.save(os.path.join(FEATURE_MAPS_DIR, f'test_indices_{BATCH_SIZE}{suffix}.npy'), test_dataset.indices)

	num_workers = min(8, multiprocessing.cpu_count())
	print(f"[bec-sstai] Using {num_workers} workers for DataLoader.")
	train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available())
	val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, num_workers=num_workers, pin_memory=torch.cuda.is_available())
	test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, num_workers=num_workers, pin_memory=torch.cuda.is_available())

	if torch.backends.mps.is_available():
		device = torch.device("mps")
	elif torch.cuda.is_available():
		device = torch.device("cuda")
	else:
		device = torch.device("cpu")
	print(f"[bec-sstai] Using device: {device}")
	net = BECNet(input_size=256).to(device)
	criterion = torch.nn.SmoothL1Loss()
	optimizer = optim.Adam(net.parameters(), lr=0.001)
	scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

	epochs = 50
	train_losses = []
	val_losses = []
	loss_threshold = 0.01
	print("[bec-sstai] Starting training loop...")
	for epoch in tqdm(range(epochs), desc="Training Progress"):
		train_loss = train(net, train_loader, optimizer, criterion, device)
		val_loss = validate(net, val_loader, criterion, device)
		train_losses.append(train_loss)
		val_losses.append(val_loss)
		old_lr = optimizer.param_groups[0]['lr']
		scheduler.step(val_loss)
		new_lr = optimizer.param_groups[0]['lr']
		if new_lr != old_lr:
			print(f"[bec-sstai] Learning rate reduced to {new_lr}")
		if val_loss < loss_threshold:
			print(f"[bec-sstai] Stopping early: Validation loss {val_loss:.4f} below threshold {loss_threshold}")
			break
		if epoch % 10 == 0:
			print(f"[bec-sstai] Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
	print("[bec-sstai] Training complete.")
	os.makedirs(FEATURE_MAPS_DIR, exist_ok=True)
	os.makedirs(PLOTS_DIR, exist_ok=True)
	np.save(os.path.join(FEATURE_MAPS_DIR, f'train_losses_{BATCH_SIZE}{suffix}.npy'), train_losses)
	np.save(os.path.join(FEATURE_MAPS_DIR, f'val_losses_{BATCH_SIZE}{suffix}.npy'), val_losses)
	torch.save(net.state_dict(), os.path.join(FEATURE_MAPS_DIR, f'model_{BATCH_SIZE}{suffix}.pt'))
	print(f"[bec-sstai] Model and losses saved to {FEATURE_MAPS_DIR}")

	# Save loss curves to ./plots
	visualization.plot_loss_curves(
		train_losses, val_losses,
		save_path=os.path.join(PLOTS_DIR, f'loss_curves{suffix}.png'),
		title='Training and Validation Loss Curves'
	)

	print("[bec-sstai] Evaluating on test set...")
	# Evaluate and plot predictions vs actuals, save to ./plots
	net.eval()
	actual = []
	predicted = []
	with torch.no_grad():
		for inputs, labels in test_loader:
			inputs, labels = inputs.to(device), labels.to(device)
			outputs = net(inputs)
			actual.extend(labels.cpu().numpy())
			predicted.extend(outputs.cpu().numpy())
	actual = np.array(actual)
	predicted = np.array(predicted)

	# Save actual and predicted arrays for the current run
	np.save(os.path.join(FEATURE_MAPS_DIR, f'actual_{BATCH_SIZE}{suffix}.npy'), actual)
	np.save(os.path.join(FEATURE_MAPS_DIR, f'predicted_{BATCH_SIZE}{suffix}.npy'), predicted)

	# --- Save specific intermediate feature maps for visualization ---
	if not is_test: 
		try:
			sample_inputs, _ = next(iter(test_loader))
			sample_inputs = sample_inputs.to(device)
			net.eval()
			with torch.no_grad():
				_, intermediates = net(sample_inputs, return_intermediate=True)
			
			# Define ALL intermediate layers you might want to visualize
			layers_to_save = [
				'input', 
				'conv1_pre_activation', 'conv1', 'pool1',
				'conv2_pre_activation', 'conv2', 'pool2',
				'conv3_pre_activation', 'conv3', 'pool3',
				'adaptive_pool', 'fc1', 'fc2' # Optional: include FC layers if needed
			]
			
			for layer_name in layers_to_save:
				if layer_name in intermediates:
					feature_map_tensor = intermediates[layer_name].cpu()
					filename = f'{layer_name}_feature_maps_{BATCH_SIZE}.pt' # Suffix removed here, assuming main runs aren't tests
					torch.save(feature_map_tensor, os.path.join(FEATURE_MAPS_DIR, filename))
					print(f"[bec-sstai] Saved feature map: {filename}")
				else:
					print(f"[bec-sstai] Warning: Layer '{layer_name}' not found in model intermediates.")
		except Exception as e:
			print(f"[bec-sstai] Error saving feature maps: {e}")

	visualization.plot_error_histograms(
		actual, predicted,
		save_path=os.path.join(PLOTS_DIR, f'error_histograms_{BATCH_SIZE}{suffix}.pdf')
	)
	print(f"[bec-sstai] Evaluation complete. Results and plots saved to {FEATURE_MAPS_DIR} and {PLOTS_DIR}")

	if not is_test:
		# --- Detect available batch sizes from saved data ---
		# Detect based on actual_{bs}.npy files as they are essential for error histograms
		actual_files = glob.glob(os.path.join(FEATURE_MAPS_DIR, 'actual_*.npy'))
		batch_sizes = set()
		for f_path in actual_files:
			base = os.path.basename(f_path)
			if '_test.npy' in base: # Skip test files for multi-batch plotting
				continue
			try:
				# Expects actual_BATCHSIZE.npy
				bs_str = base.replace('actual_', '').replace('.npy', '')
				if bs_str.isdigit():
					batch_sizes.add(int(bs_str))
			except ValueError:
				continue
		batch_sizes = sorted(list(batch_sizes))

		# If no specific batch_size files found, and this is not a test run,
		# use the BATCH_SIZE of the current run for single plots.
		if not batch_sizes and not is_test:
			# Check if current run's actuals exist, to prevent KeyError if it was just a test run before
			if os.path.exists(os.path.join(FEATURE_MAPS_DIR, f'actual_{BATCH_SIZE}.npy')):
				batch_sizes = [BATCH_SIZE]
			else:
				print("[bec-sstai] No suitable data found for multi-batch plotting. Skipping.")
				batch_sizes = [] # Ensure it's empty to skip loops

		# --- Loss curves ---
		train_losses_dict = {}
		val_losses_dict = {}
		for bs_plot in batch_sizes: # Use a different variable name to avoid confusion
			try:
				train_losses_dict[bs_plot] = np.load(os.path.join(FEATURE_MAPS_DIR, f'train_losses_{bs_plot}.npy'))
				val_losses_dict[bs_plot] = np.load(os.path.join(FEATURE_MAPS_DIR, f'val_losses_{bs_plot}.npy'))
			except Exception:
				print(f"[bec-sstai] Warning: Could not load loss data for batch size {bs_plot}")
				continue
		if len(batch_sizes) == 1 and batch_sizes[0] in train_losses_dict:
			b = batch_sizes[0]
			visualization.plot_loss_curves(
				train_losses_dict[b], val_losses_dict[b],
				save_path=os.path.join(PLOTS_DIR, f'loss_curves_{b}.pdf'),
				title=f'Training and Validation Loss Curves (Batch {b})'
			)
		elif len(batch_sizes) > 1 and all(bs_plot in train_losses_dict for bs_plot in batch_sizes):
			visualization.plot_multi_batch_loss_curves(
				batch_sizes, train_losses_dict, val_losses_dict,
				save_path=os.path.join(PLOTS_DIR, 'multi_batch_loss_curves.pdf')
			)

		# --- Error histograms ---
		actuals_plot_dict = {}
		predicteds_plot_dict = {}
		for bs_plot in batch_sizes:
			try:
				loaded_actual = np.load(os.path.join(FEATURE_MAPS_DIR, f'actual_{bs_plot}.npy'))
				loaded_predicted = np.load(os.path.join(FEATURE_MAPS_DIR, f'predicted_{bs_plot}.npy'))
				actuals_plot_dict[bs_plot] = loaded_actual
				predicteds_plot_dict[bs_plot] = loaded_predicted
			except Exception:
				print(f"[bec-sstai] Warning: Could not load actual/predicted data for batch size {bs_plot}")
				continue

		if len(batch_sizes) == 1 and batch_sizes[0] in actuals_plot_dict:
			b = batch_sizes[0]
			visualization.plot_error_histograms(
				actuals_plot_dict[b], predicteds_plot_dict[b],
				save_path=os.path.join(PLOTS_DIR, f'error_histograms_{b}.pdf')
			)
		elif len(batch_sizes) > 1 and all(bs_plot in actuals_plot_dict for bs_plot in batch_sizes):
			visualization.plot_multi_batch_error_histograms(
				batch_sizes, actuals_plot_dict, predicteds_plot_dict,
				save_path=os.path.join(PLOTS_DIR, 'multi_batch_error_histograms.pdf')
			)

		# --- Feature progression plot (for each batch size present) ---
		for bs_plot in batch_sizes:
			try:
				# Feature maps are saved by visualize_and_save_feature_maps during training/evaluation of specific samples, 
				# or should be generated by a dedicated feature extraction step if needed for all batches.
				# This section assumes they exist in FEATURE_MAPS_DIR with batch size in name.
				base_path_fp = FEATURE_MAPS_DIR 
				feature_maps_dict = {}
				layers_for_progression = ['input', 'conv1_pre_activation', 'conv1', 'pool1']
				for layer in layers_for_progression:
					# Assuming feature maps were saved like: {layer}_feature_maps_{bs_plot}.pt
					file_path = os.path.join(base_path_fp, f'{layer}_feature_maps_{bs_plot}.pt') 
					if os.path.exists(file_path):
						feature_maps_dict[layer] = torch.load(file_path)
					else:
						print(f"[bec-sstai] Warning: Feature map file not found for progression: {file_path}")
				if all(k in feature_maps_dict for k in layers_for_progression) and len(feature_maps_dict) == len(layers_for_progression):
					visualization.plot_feature_progression(
						feature_maps_dict, feature_index=7, center_size=32,
						save_path=os.path.join(PLOTS_DIR, f'feature_progression_{bs_plot}.pdf')
					)
				elif feature_maps_dict: # if some but not all maps were found
					print(f"[bec-sstai] Skipping feature progression for batch {bs_plot} due to missing layers.")
			except Exception as e:
				print(f"[bec-sstai] Error during feature progression plot for batch {bs_plot}: {e}")
				pass

def visualize_and_save_feature_maps(feature_maps, layer_name, save_dir):
	n_maps = feature_maps.size(1)
	grid_size = int(np.ceil(np.sqrt(n_maps)))
	fig, axes = plt.subplots(grid_size, grid_size, figsize=(grid_size * 3, grid_size * 2))

	if grid_size == 1:
		axes = np.array([[axes]])

	axes_flat = axes.flatten()

	for i in range(n_maps):
		ax = axes_flat[i]
		im = ax.imshow(feature_maps[7, i].cpu().detach().numpy(), cmap='magma')
		ax.axis('off')

	for i in range(n_maps, len(axes_flat)):
		axes_flat[i].axis('off')

	plt.tight_layout()
	plt.suptitle(f"{layer_name} Feature Maps")
	plt.savefig(os.path.join(save_dir, f"{layer_name}_feature_maps.png"))
	plt.close()

	# Save feature maps as tensor
	os.makedirs(save_dir, exist_ok=True)
	feature_map_data = feature_maps.cpu().detach()
	torch.save(feature_map_data, os.path.join(save_dir, f"{layer_name}_feature_maps_{BATCH_SIZE}{suffix}.pt"))

# Function to read in the feature map data
def load_feature_maps(load_dir, layer_name):
	load_path = os.path.join(load_dir, f"{layer_name}_feature_maps.pt")
	if os.path.exists(load_path):
		return torch.load(load_path)
	else:
		print(f"No saved feature maps found at {load_path}")
		return None

def visualize_feature_maps_for_sample(sample, model, layer_name, save_dir):
	model.eval()
	with torch.no_grad():
		# Convert sample to tensor if it's not already, and add a batch dimension
		input_data = torch.tensor(sample[0], dtype=torch.float).unsqueeze(0)  # Ensure it's a float tensor
		# sample[0] contains the data, sample[1] would be its label. Convert to tensor and add batch dimension

		# Ensure device compatibility
		input_data = input_data.to(device)  # Make sure 'device' is defined (e.g., as "cuda" or "cpu")

		_, intermediates = model(input_data, return_intermediate=True)
		feature_maps = intermediates[layer_name]

		# Check if the save_dir exists and create it if it does not
		if not os.path.exists(save_dir):
			os.makedirs(save_dir)

		# Now call the visualize function with the feature maps
		visualize_and_save_feature_maps_with_colorbar(feature_maps, layer_name, save_dir)