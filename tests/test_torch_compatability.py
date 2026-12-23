# test_torch_compatibility.py
# Tests for PyTorch compatibility across supported devices and platforms.

import torch
import numpy as np


def test_torch_version():
    assert torch.__version__.startswith("2.2.2") or \
           torch.__version__.startswith("2.6.0")


def test_tensor_operations():
    x = torch.randn(2, 4, 100)
    assert x.shape == (2, 4, 100)


def test_cnn_forward_backward():
    model = torch.nn.Conv1d(
        in_channels=4,
        out_channels=8,
        kernel_size=5
    )

    x = torch.randn(2, 4, 100)
    output = model(x)

    assert output.shape == (2, 8, 96)

    loss = output.mean()
    loss.backward()

    assert model.weight.grad is not None


def test_numpy_tensor_conversion():
    array = np.random.rand(2, 4, 100).astype(np.float32)
    tensor = torch.from_numpy(array)

    assert tensor.shape == (2, 4, 100)
