# config.py
# Centralized experiment configuration: defaults, loading, validation, and saving.

import json
import subprocess
from dataclasses import dataclass, field, fields, asdict
from datetime import datetime
from typing import List, Optional

from paths import resolve_path


@dataclass
class PreprocessingConfig:
    reference_genome: str = "reference/hg38.fa"
    max_positives: int = 6250      # cap on positive sequences per experiment
    max_negatives: int = 6250      # cap on negative windows per experiment
    balance_count: int = 6250      # per-class cap when balancing a dataset
    final_pos_total: int = 25000   # cap on the combined positive set (Exp 1-4)
    final_neg_total: int = 25000   # cap on the combined negative set (Exp 1-4)

@dataclass
class SplitConfig:
    val_chroms: List[str] = field(default_factory=lambda: ["chr11", "chr12", "chr13"])
    test_chroms: List[str] = field(default_factory=lambda: ["chr8", "chr9", "chr10"])

@dataclass
class ModelConfig:
    kernel_size: int = 5
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 5
    patience: int = 5

@dataclass
class FrozenBackboneConfig:
    bed_file: str = "ENCFF791XKF.bed"
    exp_name: str = "FrozenBackbone"
    pretrained_exp_name: str = "Experiment_1"  # checkpoint to load conv weights from
    kernel_size: int = 5                        # must match the pretrained model
    learning_rate: float = 0.001
    batch_size: int = 64
    epochs: int = 5

def _default_experiments():
    return [
        ModelConfig(kernel_size=5, learning_rate=0.001, batch_size=64),
        ModelConfig(kernel_size=11, learning_rate=0.001, batch_size=64),
        ModelConfig(kernel_size=5, learning_rate=0.01, batch_size=64),
        ModelConfig(kernel_size=5, learning_rate=0.001, batch_size=16),
        ModelConfig(kernel_size=5, learning_rate=0.001, batch_size=64),  # cross-cell-type
    ]

@dataclass
class Config:
    seed: Optional[int] = None
    num_workers: int = 4
    beds: List[str] = field(default_factory=lambda: [
        "ENCFF742CTJ.bed", "ENCFF351SNL.bed", "ENCFF990FZY.bed", "ENCFF678EOZ.bed",
    ])
    
    # [train tissue, test tissue] for the cross-cell-type experiment
    cross_cell_type_beds: List[str] = field(default_factory=lambda: [
        "ENCFF838MJD.bed", "ENCFF478ZBE.bed",
    ])

    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    split: SplitConfig = field(default_factory=SplitConfig)

    # One entry per BED in `beds`, plus one final entry for the cross-cell-type experiment.
    experiments: List[ModelConfig] = field(default_factory=_default_experiments)
    frozen: FrozenBackboneConfig = field(default_factory=FrozenBackboneConfig)

    def validate(self):
        if len(self.cross_cell_type_beds) != 2:
            raise ValueError("cross_cell_type_beds must be [train_bed, test_bed]")

        expected = len(self.beds) + 1
        if len(self.experiments) != expected:
            raise ValueError(
                f"Expected {expected} entries in 'experiments' "
                f"({len(self.beds)} standard + 1 cross-cell-type), got {len(self.experiments)}")

        if not self.split.val_chroms or not self.split.test_chroms:
            raise ValueError("split.val_chroms and split.test_chroms must not be empty")

        if set(self.split.val_chroms) & set(self.split.test_chroms):
            raise ValueError("split.val_chroms and split.test_chroms must not overlap")
        
        # Validate standard experiments
        for exp in self.experiments:
            if (
                exp.kernel_size < 1
                or exp.batch_size < 1
                or exp.epochs < 1
                or exp.learning_rate <= 0
                or exp.patience < 1
            ):
                raise ValueError(f"Invalid model settings: {exp}")

        # Validate frozen backbone separately
        if (
            self.frozen.kernel_size < 1
            or self.frozen.batch_size < 1
            or self.frozen.epochs < 1
            or self.frozen.learning_rate <= 0
        ):
            raise ValueError(f"Invalid model settings: {self.frozen}")

        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")
        
# - - - - - - - - - - - - - - - - loading - - - - - - - - - - - - - - - - -
_NESTED = {
    "preprocessing": PreprocessingConfig,
    "split": SplitConfig,
    "frozen": FrozenBackboneConfig,
}

def _build(cls, data, where):
    valid_fields = set()

    for f in fields(cls):
        valid_fields.add(f.name)

    provided_keys = set(data.keys())

    unknown = provided_keys - valid_fields

    if unknown:
        raise ValueError(f"Unknown key(s) in {where}: {sorted(unknown)}")

    return cls(**data)

def config_from_dict(data):
    data = dict(data)
    kwargs = {}

    for key, cls in _NESTED.items():
        if key in data:
            kwargs[key] = _build(cls, data.pop(key), key)

    if "experiments" in data:
        experiment_data = data.pop("experiments")
        experiment_configs = []

        for i, experiment in enumerate(experiment_data):
            config = _build(ModelConfig, experiment, f"experiments[{i}]")
            experiment_configs.append(config)

        kwargs["experiments"] = experiment_configs

    cfg = _build(Config, {**data, **kwargs}, "config")
    cfg.validate()
    return cfg

def load_config(path=None):
    if path is None:
        cfg = Config()
        cfg.validate()
        return cfg

    path = resolve_path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open() as f:
        return config_from_dict(json.load(f))

# - - - - - - - - - - - - - - - - saving - - - - - - - - - - - - - - - - - -
def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,)
        return out.stdout.strip()

    except (OSError, subprocess.CalledProcessError):
        return None

def _write_json(path, payload):
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as f:
        json.dump(payload, f, indent=2)

    return path

def save_config(cfg, path):
    return _write_json(path, asdict(cfg))

# Write one experiment's settings and per-epoch results together
def save_run_record(path, cfg, exp_id, exp_name, history, extra=None):
    best = None

    if history:
        best_accuracy = float("-inf")

        for epoch in history:
            accuracy = epoch.get("val_acc", float("-inf"))

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best = epoch

    return _write_json(path, {
        "experiment": exp_id,
        "name": exp_name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "settings": extra or {},
        "best_epoch": best,
        "history": history,
        "config": asdict(cfg),
    })