import numpy as np
import os
import shutil
import tempfile
import torch
from dataset import pad_and_move, load_data_and_labels, BECDataset

def test_pad_and_move():
    arr = np.ones((2, 2))
    out = pad_and_move(arr, 4, pad_value=5)
    assert out.shape == (4, 4)
    assert np.all((out == 1) | (out == 5))

def test_becdataset():
    data = np.random.rand(3, 4, 4)
    labels = np.random.rand(3, 2)
    ds = BECDataset(data, labels)
    assert len(ds) == 3
    x, y = ds[0]
    assert x.shape == (1, 4, 4)
    assert y.shape == (2,)
    assert isinstance(x, torch.Tensor)
    assert isinstance(y, torch.Tensor)

def test_load_data_and_labels():
    # Create a temporary directory structure
    tmpdir = tempfile.mkdtemp()
    try:
        folder = os.path.join(tmpdir, "sample1")
        os.makedirs(folder)
        with open(os.path.join(folder, "params.txt"), "w") as f:
            f.write("1.0, 2.0\n")
        arr = np.zeros((256, 512))
        arr[:, ::2] = 1.0
        arr[:, 1::2] = 0.0
        np.savetxt(os.path.join(folder, "0.txt"), arr, delimiter=",")
        data, labels = load_data_and_labels(root_folder=tmpdir, grid_size=256)
        assert data.shape[0] == 1
        assert labels.shape[0] == 1
        assert data.shape[1:] == (256, 256)
        assert np.allclose(labels[0], [1.0, 2.0])
    finally:
        shutil.rmtree(tmpdir) 