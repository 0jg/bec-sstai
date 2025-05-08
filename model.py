import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

class BECNet(nn.Module):
    """
    Convolutional Neural Network for BEC regression.
    Part of the bec-sstai project (Single-shot thermometry of Bose--Einstein Condensates with AI).
    Args:
        input_size (int): Size of the input image (assumed square).
    """
    def __init__(self, input_size: int):
        super(BECNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 12, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(12, 24, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(24, 48, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(48, 512)
        self.fc2 = nn.Linear(512, 2)

    def forward(self, x: torch.Tensor, return_intermediate: bool = False):
        """
        Forward pass with optional intermediate feature map return.
        Returns intermediate feature maps for visualization in bec-sstai.
        """
        intermediates = {}
        intermediates['input'] = x
        conv1_out = self.conv1(x)
        intermediates['conv1_pre_activation'] = conv1_out
        x = F.relu(conv1_out)
        intermediates['conv1'] = x
        x = self.pool(x)
        intermediates['pool1'] = x
        conv2_out = self.conv2(x)
        intermediates['conv2_pre_activation'] = conv2_out
        x = F.relu(conv2_out)
        intermediates['conv2'] = x
        x = self.pool(x)
        intermediates['pool2'] = x
        conv3_out = self.conv3(x)
        intermediates['conv3_pre_activation'] = conv3_out
        x = F.relu(conv3_out)
        intermediates['conv3'] = x
        x = self.pool(x)
        intermediates['pool3'] = x
        x = self.adaptive_pool(x)
        intermediates['adaptive_pool'] = x
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        intermediates['fc1'] = x
        x = self.fc2(x)
        intermediates['fc2'] = x
        if return_intermediate:
            return x, intermediates
        return x

def train(net: nn.Module, loader: torch.utils.data.DataLoader, optimizer: torch.optim.Optimizer, criterion: torch.nn.Module, device: torch.device) -> float:
    """
    Training loop for one epoch for bec-sstai (Single-shot thermometry of Bose--Einstein Condensates with AI).
    """
    net.train()
    running_loss = 0.0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        # Uncomment for mixed precision training:
        # with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    return running_loss / len(loader)

def validate(net: nn.Module, loader: torch.utils.data.DataLoader, criterion: torch.nn.Module, device: torch.device) -> float:
    """
    Validation loop for one epoch for bec-sstai (Single-shot thermometry of Bose--Einstein Condensates with AI).
    """
    net.eval()
    running_loss = 0.0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
    return running_loss / len(loader)

def evaluate_and_plot(net: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device, dataset_len: int, batch_size: int, save_dir: str = None):
    """
    Evaluate the model and plot predictions vs. actual values for bec-sstai (Single-shot thermometry of Bose--Einstein Condensates with AI).
    """
    net.eval()
    actual = []
    predicted = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = net(inputs)
            actual.extend(labels.cpu().numpy())
            predicted.extend(outputs.cpu().numpy())
    actual = np.array(actual)
    predicted = np.array(predicted)
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        np.save(os.path.join(save_dir, 'actual_mu.npy'), actual[:, 0])
        np.save(os.path.join(save_dir, 'predicted_mu.npy'), predicted[:, 0])
        np.save(os.path.join(save_dir, 'actual_T.npy'), actual[:, 1])
        np.save(os.path.join(save_dir, 'predicted_T.npy'), predicted[:, 1])
    r2_mu = r2_score(actual[:, 0], predicted[:, 0])
    r2_temp = r2_score(actual[:, 1], predicted[:, 1])
    plt.figure(figsize=(10, 4), dpi=600)
    plt.subplot(1, 2, 1)
    plt.scatter(actual[:, 0], predicted[:, 0], color='k', alpha=0.5)
    min_max_range = [np.min(actual[:, 0]), np.max(actual[:, 0])]
    plt.plot(min_max_range, min_max_range, 'k--')
    plt.xlabel('Actual Chemical Potential [nK]')
    plt.ylabel('Predicted Chemical Potential [nK]')
    plt.title(f'Samples: ' + str(dataset_len) + f'\n$R^2$ Score: {r2_mu:.2f}')
    plt.subplot(1, 2, 2)
    plt.scatter(actual[:, 1], predicted[:, 1], color='k', alpha=0.5)
    min_max_range = [np.min(actual[:, 1]), np.max(actual[:, 1])]
    plt.plot(min_max_range, min_max_range, 'k--')
    plt.xlabel('Actual Temperature [nK]')
    plt.ylabel('Predicted Temperature [nK]')
    plt.title(f'Samples: ' + str(dataset_len) + f'\n$R^2$ Score: {r2_temp:.2f}')
    plt.show() 