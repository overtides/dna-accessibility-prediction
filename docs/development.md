# Development Guide

This guide covers development and maintenance tasks, including independent model checkpoint evaluation and cleanup of generated project files.

## Independent Checkpoint Evaluation

Saved model checkpoints can be evaluated independently without rerunning training.

The following commands can be run from the project root in the Conda environment or inside the Docker container.

**Evaluate the best checkpoint on the test split:**

```bash
python -m modeling.evaluate Experiment_1
```

By default, the evaluator loads `best.pth` and evaluates it on the held-out test split.

**Evaluate the latest checkpoint:**

```bash
python -m modeling.evaluate Experiment_1 --which last
```

**Evaluate the validation split:**

```bash
python -m modeling.evaluate Experiment_1 --split val
```

**Evaluate the training split:**

```bash
python -m modeling.evaluate Experiment_1 --split train
```

**Evaluate all available data:**

```bash
python -m modeling.evaluate Experiment_1 --split all
```

The evaluator produces a JSON report containing classification metrics and a confusion matrix. The default output is:

```text
runs/Experiment_1/evaluation_best_test.json
```

## Cleanup

The project includes Makefile commands for removing generated files.

**Remove temporary preprocessing files and Python cache:**

```bash
make clean
```

**Remove temporary files, experiment outputs, checkpoints, and generated plots:**

```bash
make clean-all
```

`make clean-all` removes generated contents of `runs/` while preserving its `.gitkeep` placeholder. Original input data and the reference genome are preserved.

Run these commands from the project root. Review the cleanup targets in the `Makefile` before removing generated files.