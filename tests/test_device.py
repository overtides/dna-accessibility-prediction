# test_device.py
# Tests for automatic device selection across CUDA, MPS, and CPU.

import torch
from modeling.device import get_device


def test_get_device_selects_cuda_when_available(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    device = get_device()

    assert device == torch.device("cuda")
    assert "Using device: cuda" in capsys.readouterr().out


def test_get_device_selects_mps_when_cuda_unavailable(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    device = get_device()

    assert device == torch.device("mps")
    assert "Using device: mps" in capsys.readouterr().out


def test_get_device_selects_cpu_when_no_accelerator_available(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    device = get_device()

    assert device == torch.device("cpu")
    assert "Using device: cpu" in capsys.readouterr().out


def test_cuda_takes_priority_over_mps(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    assert get_device() == torch.device("cuda")
