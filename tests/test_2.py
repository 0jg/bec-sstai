import torch
import numpy as np
from model import BECNet, train, validate
from dataset import BECDataset

def test_becnet_forward():
    model = BECNet(input_size=8)
    x = torch.randn(2, 1, 8, 8)
    out = model(x)
    assert out.shape == (2, 2)
    out2, intermediates = model(x, return_intermediate=True)
    assert isinstance(intermediates, dict)
    assert 'conv1' in intermediates
    assert out2.shape == (2, 2)

def test_train_and_validate():
    # Small dummy dataset
    data = np.random.rand(10, 8, 8)
    labels = np.random.rand(10, 2)
    ds = BECDataset(data, labels)
    loader = torch.utils.data.DataLoader(ds, batch_size=2)
    model = BECNet(input_size=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.MSELoss()
    device = torch.device('cpu')
    model.to(device)
    train_loss = train(model, loader, optimizer, criterion, device)
    val_loss = validate(model, loader, criterion, device)
    assert train_loss > 0
    assert val_loss > 0 