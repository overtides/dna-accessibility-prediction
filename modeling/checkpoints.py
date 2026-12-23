# checkpoints.py
# Standard checkpoint format, saving, discovery, and loading for trained models.
#
# Layout for every experiment (including grid-search runs):
#
#   runs/<exp_name>/checkpoints/
#       best.pth        best-performing epoch so far
#       last.pth        most recent epoch (includes optimizer state, so training can resume)
#       manifest.json   small human-readable index of the files above
#
# Each .pth file is a dictionary (see save_checkpoint) that carries the weights together
# with the model settings needed to rebuild the network, so a checkpoint can be loaded and
# evaluated without re-running the training pipeline.

import json
import os
from datetime import datetime
from pathlib import Path

import torch

from paths import RUNS_DIR, resolve_path

CHECKPOINT_FORMAT_VERSION = 1

BEST_NAME = "best.pth"
LAST_NAME = "last.pth"
MANIFEST_NAME = "manifest.json"
CHECKPOINT_KINDS = ("best", "last")

_KIND_TO_FILE = {"best": BEST_NAME, "last": LAST_NAME}


def get_checkpoint_dir(exp_name):
    # Directory that holds the checkpoints of one experiment.
    return resolve_path(RUNS_DIR / exp_name / "checkpoints")


def get_model_config(model):
    # Settings needed to rebuild the model.
    config = {}

    for key in ("seq_len", "kernel_size"):
        value = getattr(model, key, None)

        if isinstance(value, int):
            config[key] = value

    return config


def _to_float(value):
    return None if value is None else float(value)


def _atomic_torch_save(payload, path):
    # Write to a temporary file first so an interrupted run never leaves a corrupt checkpoint.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)

    return path


def save_checkpoint(path, model, epoch, metrics=None, optimizer=None, exp_name=None):
    # `epoch` is 1-based, matching the epoch numbers in results.json.
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "exp_name": exp_name,
        "epoch": int(epoch),
        "metrics": {name: _to_float(value) for name, value in (metrics or {}).items()},
        "model_config": get_model_config(model),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_state_dict": model.state_dict(),
    }

    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    return _atomic_torch_save(payload, path)


def update_manifest(checkpoint_dir, kind, path, epoch, metrics):
    # Record which epoch each checkpoint file holds without having to open the tensors.
    manifest_path = Path(checkpoint_dir) / MANIFEST_NAME
    manifest = {}

    if manifest_path.is_file():
        try:
            with manifest_path.open() as f:
                manifest = json.load(f)

        except (OSError, json.JSONDecodeError):
            manifest = {}

    manifest["format_version"] = CHECKPOINT_FORMAT_VERSION
    manifest[kind] = {
        "file": Path(path).name,
        "epoch": int(epoch),
        "metrics": {name: _to_float(value) for name, value in (metrics or {}).items()},
    }

    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)

    return manifest_path


def find_checkpoint(source, kind="best"):
    # `source` can be a checkpoint file, a checkpoints directory, a run directory,
    # or an experiment name such as "Experiment_1" (looked up under runs/).
    if kind not in CHECKPOINT_KINDS:
        raise ValueError(f"kind must be one of {CHECKPOINT_KINDS}, got {kind!r}")

    path = resolve_path(source)

    if path.is_file():
        return path

    if not path.is_dir():
        path = get_checkpoint_dir(str(source))

    elif (path / "checkpoints").is_dir():
        path = path / "checkpoints"

    candidate = path / _KIND_TO_FILE[kind]

    if candidate.is_file():
        return candidate

    # Older runs saved best_epoch<N>.pth files; fall back to the latest of those for "best".
    if kind == "best":
        legacy = _latest_legacy_checkpoint(path)

        if legacy is not None:
            return legacy

    raise FileNotFoundError(
        f"No '{kind}' checkpoint found for {source!r} (looked in {path}). "
        "Try running main.py first."
    )


def _latest_legacy_checkpoint(checkpoint_dir):
    best, best_epoch = None, -1

    for candidate in Path(checkpoint_dir).glob("best_epoch*.pth"):
        try:
            epoch = int(candidate.stem.split("_epoch")[-1])

        except ValueError:
            continue

        if epoch > best_epoch:
            best, best_epoch = candidate, epoch

    return best


def load_checkpoint(path, device="cpu"):
    # Always returns a dictionary with at least "model_state_dict".
    # Legacy files (a bare state_dict) are wrapped and flagged with legacy=True.
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    # weights_only=True refuses to unpickle arbitrary objects from untrusted files.
    data = torch.load(path, map_location=device, weights_only=True)

    if not isinstance(data, dict):
        raise ValueError(f"Unrecognized checkpoint contents in {path}: {type(data).__name__}")

    if "model_state_dict" not in data:
        return {
            "format_version": 0,
            "legacy": True,
            "epoch": None,
            "metrics": {},
            "model_config": {},
            "model_state_dict": data,
        }

    version = data.get("format_version", CHECKPOINT_FORMAT_VERSION)

    if version > CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"{path} uses checkpoint format {version}, "
            f"but this code only understands up to {CHECKPOINT_FORMAT_VERSION}"
        )

    data["legacy"] = False
    return data


def build_model_from_checkpoint(checkpoint, device="cpu", seq_len=None, kernel_size=None):
    # Recreate the network the checkpoint was trained with and load its weights.
    # seq_len / kernel_size override the stored values.
    from modeling.model import Net

    config = dict(checkpoint.get("model_config") or {})

    if seq_len is not None:
        config["seq_len"] = seq_len

    if kernel_size is not None:
        config["kernel_size"] = kernel_size

    missing = [key for key in ("seq_len", "kernel_size") if key not in config]

    if missing:
        raise ValueError(
            f"Checkpoint has no stored {missing}; pass them explicitly "
            "(older checkpoints do not record the model settings)."
        )

    model = Net(seq_len=config["seq_len"], kernel_size=config["kernel_size"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


def restore_training_state(checkpoint, model, optimizer=None):
    # Load weights (and optimizer state when available) to continue training.
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        if "optimizer_state_dict" not in checkpoint:
            raise ValueError("Checkpoint has no optimizer state, so training cannot be resumed from it.")

        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint.get("epoch") or 0