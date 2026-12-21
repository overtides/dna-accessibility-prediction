# DNA Accessibility Prediction Using a 1D CNN

## Overview

This repository contains a deep-learning project focused on predicting DNA accessibility from genomic sequences using a one-dimensional convolutional neural network (1D CNN) implemented in PyTorch.

The pipeline processes genomic regions, generates negative samples, extracts DNA sequences, and converts them into one-hot encoded representations for model training and evaluation.

The project is actively being developed, with ongoing improvements to preprocessing, model training, reproducibility, and cross-platform compatibility.

## Project Workflow

The current pipeline consists of the following steps:

1. **Genomic preprocessing:** Cleans, filters, sorts, and merges genomic intervals.
2. **Negative sample generation:** Generates negative genomic regions and extracts their corresponding DNA sequences.
3. **Sequence preparation:** Loads FASTA sequences, assigns labels, and performs one-hot encoding.
4. **Model training:** Trains a 1D CNN using PyTorch.
5. **Evaluation:** Evaluates model performance using classification metrics and visualizations.

## Technologies

- Python 3.10
- PyTorch
- NumPy
- scikit-learn
- TensorBoard
- BEDTools
- Biopython

## Requirements

- Python 3.10
- Conda
- BEDTools
- Python packages listed in `requirements.txt`
- Reference genome and genomic BED input files

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/overtides/dna-accessibility-prediction.git
cd dna-accessibility-prediction
```

### 2. Create and activate the Conda environment

```bash
conda create -n dna-accessibility python=3.10
conda activate dna-accessibility
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install BEDTools

```bash
conda install -c bioconda bedtools
```

Verify the installation:

```bash
bedtools --version
```

## Input Data

The pipeline requires a reference genome and genomic BED files.

The current project uses the hg38 human reference genome and genomic region files obtained from ENCODE.

Expected input files include:

- `hg38.fa` — hg38 reference genome in FASTA format.
- `ENCFF742CTJ.bed`
- `ENCFF351SNL.bed`
- `ENCFF990FZY.bed`
- `ENCFF678EOZ.bed`
- `ENCFF838MJD.bed`
- `ENCFF478ZBE.bed`

Place the required input files in the locations expected by the preprocessing scripts.

**Note:** Input datasets and the reference genome are not included in this repository. Obtain the corresponding files from [ENCODE](https://www.encodeproject.org/) and the appropriate reference genome source before running the pipeline.

## Running the Pipeline

After installing the dependencies and placing the required input files in their expected locations, activate the Conda environment and run:

```bash
python main.py
```

The pipeline will perform genomic preprocessing, generate negative samples, prepare DNA sequences, and execute the model training and evaluation workflow.

Some file paths are currently configured within the source code and may need to be adjusted for your local environment.

## Cleanup

The repository includes a Makefile with commands for removing generated files and experiment outputs.

Remove temporary preprocessing files and Python cache:

```bash
make clean
```

Remove temporary files, experiment outputs, model checkpoints, and generated plots:

```bash
make clean-all
```

**Note:** `make clean-all` removes the contents of `runs/` while preserving its `.gitkeep` placeholder. Original input data and the reference genome are preserved.

## Repository Structure

```text
dna-accessibility-prediction/
├── reference/
│   └── .gitkeep
├── runs/
│   └── .gitkeep
├── tests/
│   └── .gitkeep
├── main.py
├── bed_processor.py
├── dataset.py
├── experiment_pipeline.py
├── frozen_backbone.py
├── genome_manager.py
├── grid_search.py
├── model.py
├── negative_generator.py
├── sequence_processor.py
├── train.py
├── requirements.txt
├── Makefile
├── .gitignore
└── README.md
```

Additional Python modules contain the preprocessing, dataset preparation, model architecture, training, and evaluation implementations.

## Current Development Status

The project has completed an initial model experiment and is undergoing further development.

Planned improvements include:

- Refactoring genomic preprocessing components.
- Replacing hard-coded paths with project-relative paths.
- Improving experiment configuration and output organization.
- Adding random seed control for reproducibility.
- Supporting CPU, NVIDIA CUDA, and Apple MPS devices.
- Improving model checkpoint management.
- Preventing genomic data leakage during dataset splitting.
- Validating the pipeline in a clean Linux Docker environment.

## Notes

- Generated genomic files, model checkpoints, training logs, and experiment directories are excluded from version control.
- BEDTools must be installed separately from the Python dependencies.
- Reproducibility and cross-platform compatibility are ongoing development goals.