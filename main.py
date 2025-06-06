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
from dataset import BECDataset, load_data_and_labels
import visualization
import argparse
import glob

# Local output directories
FEATURE_MAPS_DIR = './feature_maps/'
PLOTS_DIR = './plots/'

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

	# Early stopping parameters
	patience = 10
	min_delta = 0.0001
	best_val_loss = float('inf')
	patience_counter = 0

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

		# Early stopping logic
		if best_val_loss - val_loss > min_delta:
			best_val_loss = val_loss
			patience_counter = 0
			# Save the best model
			torch.save(net.state_dict(), os.path.join(FEATURE_MAPS_DIR, f'model_best_{BATCH_SIZE}{suffix}.pt'))
		else:
			patience_counter += 1
		
		if patience_counter >= patience:
			print(f"[bec-sstai] Stopping early: Validation loss did not improve for {patience} consecutive epochs.")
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