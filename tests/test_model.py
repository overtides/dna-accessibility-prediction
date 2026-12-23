# test_model.py
# Tests for CNN model architecture, initialization, forward pass, and input/output dimensions.

import pytest
import torch

from modeling.model import Net


@pytest.fixture
def model():
    return Net(seq_len=100, kernel_size=5)


def test_model_initialization(model):
    assert isinstance(model, Net)
    assert model.seq_len == 100
    assert model.kernel_size == 5


def test_model_has_expected_layers(model):
    assert isinstance(model.conv1, torch.nn.Conv1d)
    assert isinstance(model.conv2, torch.nn.Conv1d)
    assert isinstance(model.conv3, torch.nn.Conv1d)

    assert isinstance(model.pool1, torch.nn.MaxPool1d)
    assert isinstance(model.pool2, torch.nn.MaxPool1d)
    assert isinstance(model.pool3, torch.nn.MaxPool1d)

    assert isinstance(model.fc1, torch.nn.Linear)
    assert isinstance(model.fc2, torch.nn.Linear)


def test_convolutional_layer_dimensions(model):
    assert model.conv1.in_channels == 4
    assert model.conv1.out_channels == 16

    assert model.conv2.in_channels == 16
    assert model.conv2.out_channels == 32

    assert model.conv3.in_channels == 32
    assert model.conv3.out_channels == 64


def test_output_layer_has_one_neuron(model):
    assert model.fc2.out_features == 1


def test_forward_pass(model):
    inputs = torch.randn(8, 4, 100)

    outputs = model(inputs)

    assert outputs is not None
    assert isinstance(outputs, torch.Tensor)


def test_forward_pass_output_shape(model):
    batch_size = 8
    inputs = torch.randn(batch_size, 4, 100)

    outputs = model(inputs)

    assert outputs.shape == (batch_size, 1)


def test_forward_pass_outputs_between_zero_and_one(model):
    inputs = torch.randn(8, 4, 100)

    outputs = model(inputs)

    assert torch.all(outputs >= 0)
    assert torch.all(outputs <= 1)


def test_forward_pass_with_single_sequence(model):
    inputs = torch.randn(1, 4, 100)

    outputs = model(inputs)

    assert outputs.shape == (1, 1)


def test_forward_pass_with_different_batch_sizes(model):
    for batch_size in [1, 2, 16, 32]:
        inputs = torch.randn(batch_size, 4, 100)

        outputs = model(inputs)

        assert outputs.shape == (batch_size, 1)


def test_model_runs_on_cpu(model):
    device = torch.device("cpu")
    model = model.to(device)

    inputs = torch.randn(4, 4, 100, device=device)

    outputs = model(inputs)

    assert outputs.device.type == "cpu"
    assert outputs.shape == (4, 1)


def test_model_parameters_are_trainable(model):
    for parameter in model.parameters():
        assert parameter.requires_grad


def test_forward_pass_supports_gradients(model):
    inputs = torch.randn(4, 4, 100, requires_grad=True)

    outputs = model(inputs)
    loss = outputs.sum()
    loss.backward()

    assert inputs.grad is not None
    assert model.conv1.weight.grad is not None
    assert model.fc2.weight.grad is not None


def test_model_rejects_wrong_number_of_input_channels(model):
    inputs = torch.randn(4, 3, 100)

    with pytest.raises(RuntimeError):
        model(inputs)


def test_model_rejects_input_with_wrong_sequence_length(model):
    inputs = torch.randn(4, 4, 90)

    with pytest.raises(RuntimeError):
        model(inputs)


def test_model_rejects_two_dimensional_input(model):
    inputs = torch.randn(4, 100)

    with pytest.raises((RuntimeError, IndexError)):
        model(inputs)


def test_model_rejects_sequence_length_too_short():
    with pytest.raises(RuntimeError):
        Net(seq_len=10, kernel_size=5)
