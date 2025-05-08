import os
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

def pad_and_move(data: np.ndarray, output_size: int, pad_value: float = 0) -> np.ndarray:
    """
    Adds padding to the data and moves the data randomly within the new padded area.
    Used in the bec-sstai project (Single-shot thermometry of Bose--Einstein Condensates with AI).

    Args:
        data (np.ndarray): 2D array, the original data.
        output_size (int): The size of one dimension (assuming square output).
        pad_value (float): The value to be used for padding.
    Returns:
        np.ndarray: 2D array with the original data moved randomly within the padded area.
    """
    h, w = data.shape
    padding = output_size - np.array(data.shape)
    padding[padding < 0] = 0  # No negative padding
    pad_top = np.random.randint(0, padding[0]+1)
    pad_left = np.random.randint(0, padding[1]+1)
    pad_bottom = padding[0] - pad_top
    pad_right = padding[1] - pad_left
    new_data = np.pad(data, ((pad_top, pad_bottom), (pad_left, pad_right)), 'constant', constant_values=pad_value)
    return new_data


def _load_single_folder(folder_path, grid_size):
    params_path = os.path.join(folder_path, "params.txt")
    if not os.path.exists(params_path):
        print(f"[bec-sstai] params.txt not found in {folder_path}. Skipping.")
        return None
    with open(params_path, 'r') as file:
        line = file.readline().replace(' ', '')
        chemical_potential, temperature = map(float, line.split(','))
    txt_files = [f for f in os.listdir(folder_path) if f.endswith(".txt") and f != "params.txt"]
    if not txt_files:
        print(f"[bec-sstai] No valid txt files in folder {os.path.basename(folder_path)}. Skipping.")
        return None
    highest_file = max(txt_files, key=lambda x: int(os.path.splitext(x)[0]))
    highest_file_path = os.path.join(folder_path, highest_file)
    data_0 = np.genfromtxt(highest_file_path, delimiter=',', dtype=np.float64)
    n = m = grid_size
    data_0 = data_0.reshape(n, 2*m)
    data_complex_0 = data_0[:, ::2] + 1j * data_0[:, 1::2]
    data_density = np.abs(data_complex_0)**2
    return data_density, [chemical_potential, temperature]


def load_data_and_labels(root_folder: str = "./training_data", num_samples: int = None, grid_size: int = 256) -> tuple:
    """
    Loads data and labels from the specified root_folder for bec-sstai (Single-shot thermometry of Bose--Einstein Condensates with AI).
    Each subfolder should contain a params.txt and at least one .txt data file.

    Args:
        root_folder (str): Path to the root data folder.
        num_samples (int, optional): Number of samples to load. Loads all if None.
        grid_size (int): Size of the grid (assumed square).
    Returns:
        tuple: (all_data, all_labels) as numpy arrays.
    """
    if num_samples is not None:
        all_data = np.empty((num_samples, grid_size, grid_size), dtype=np.float64)
        all_labels = np.empty((num_samples, 2), dtype=np.float64)
        idx = 0
    else:
        all_data = []
        all_labels = []
    folders = [f for f in os.listdir(root_folder) if os.path.isdir(os.path.join(root_folder, f)) and f != "debug"]
    print(f"[bec-sstai] Found {len(folders)} data folders in {root_folder}.")
    max_workers = min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for folder_name in folders:
            folder_path = os.path.join(root_folder, folder_name)
            futures.append(executor.submit(_load_single_folder, folder_path, grid_size))
        for f in tqdm(as_completed(futures), total=len(futures), desc="Loading data (parallel)"):
            result = f.result()
            if result is not None:
                data_density, label = result
                if num_samples is not None:
                    if idx >= num_samples:
                        break
                    all_data[idx] = data_density
                    all_labels[idx] = label
                    idx += 1
                else:
                    all_data.append(data_density)
                    all_labels.append(label)
                if num_samples is not None and idx >= num_samples:
                    break
    print(f"[bec-sstai] Finished loading {len(all_data)} samples.")
    return np.array(all_data), np.array(all_labels)


class BECDataset(Dataset):
    """
    PyTorch Dataset for BEC data for bec-sstai (Single-shot thermometry of Bose--Einstein Condensates with AI).
    Args:
        data (np.ndarray): Array of data samples.
        labels (np.ndarray): Array of labels.
    """
    def __init__(self, data: np.ndarray, labels: np.ndarray):
        self.data = torch.from_numpy(data).unsqueeze(1).float()  # Add channel dimension
        self.labels = torch.from_numpy(labels).float()

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx], self.labels[idx] 