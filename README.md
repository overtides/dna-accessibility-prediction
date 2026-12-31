# DNA Accessibility Prediction Using a 1D CNN

## Overview

DNA accessibility describes how easily regulatory proteins can interact with regions of DNA. These accessible regions often contain promoters and enhancers that help control gene expression, influencing cell identity, development, and disease.

This project uses a one-dimensional convolutional neural network (1D CNN) built with PyTorch to predict DNA accessibility from genomic sequences. It implements an end-to-end pipeline for genomic preprocessing, negative sample generation, DNA sequence extraction, and one-hot encoding for model training and evaluation.

The project also explores chromosome-based data splitting, cross-cell-type generalization, frozen-backbone training, and independent model checkpoint evaluation.

## Key Features

- **Genomic preprocessing:** Processes BED intervals, generates negative genomic regions, and extracts DNA sequences from the hg38 reference genome.
- **Sequence processing:** Filters and standardizes FASTA sequences and converts them into one-hot encoded representations.
- **1D CNN classification:** Implements and trains a PyTorch convolutional neural network to predict accessible and inaccessible genomic regions.
- **Leakage-aware evaluation:** Uses chromosome-based dataset splitting to reduce genomic overlap between training, validation, and test sets.
- **Experiment workflows:** Supports standard training, cross-cell-type evaluation, grid search, and frozen-backbone experiments.
- **Model management:** Saves best and latest checkpoints, training results, and evaluation reports.
- **Automated testing:** Includes unit and integration tests for preprocessing, modeling, training, and evaluation.

## Project Workflow

The pipeline follows these main steps:

1. **Genomic preprocessing:** Processes genomic intervals using BEDTools.
2. **Negative sample generation:** Generates negative genomic regions and extracts their corresponding DNA sequences.
3. **Sequence preparation:** Filters and standardizes FASTA sequences, assigns binary labels, and performs one-hot encoding.
4. **Dataset preparation:** Creates training, validation, and test datasets using chromosome-based splitting to reduce genomic data leakage.
5. **Model training:** Trains a PyTorch 1D CNN using the prepared datasets.
6. **Evaluation:** Measures classification performance using accuracy, precision, recall, F1-score, specificity, MCC, and confusion matrices.

## What the Model Learns
DNA sequences are converted into one-hot encoded representations, where each nucleotide (A, C, G, or T) is represented by a separate binary channel. This preserves nucleotide identity and sequence order while allowing the 1D CNN to process the input as numerical data.

During training, the convolutional layers learn filters that respond to local patterns in the nucleotide sequence. As these filters scan across the sequence, they extract features that help distinguish accessible from inaccessible genomic regions.

Deeper layers combine these local features into higher-level representations, allowing the network to learn more complex relationships between sequence patterns. The final classification layers use these learned representations to predict whether an input genomic region is accessible or inaccessible.

These learned features represent statistical patterns associated with accessibility in the training data. They should not automatically be interpreted as specific transcription factor binding motifs or known regulatory elements. Establishing such biological interpretations would require additional analyses, such as motif enrichment, filter visualization, or in-silico mutagenesis.

## Technologies

- Python 3.10
- PyTorch
- NumPy
- scikit-learn
- Biopython
- BEDTools
- TensorBoard
- pytest

## Getting Started

### Requirements

- Python 3.10
- Conda
- BEDTools
- Python packages listed in `requirements.txt`
- hg38 reference genome
- Genomic BED input files

### Installation

**1. Clone the repository**

```bash
git clone https://github.com/overtides/dna-accessibility-prediction.git
cd dna-accessibility-prediction
```

**2. Create and activate the Conda environment**

```bash
conda create -n dna-accessibility python=3.10
conda activate dna-accessibility
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
conda install -c bioconda bedtools
```

Verify BEDTools is available:

```bash
bedtools --version
```

## Input Data

The pipeline requires the hg38 human reference genome and genomic BED files obtained from ENCODE. These input datasets are not included in the repository and must be downloaded separately.

### Reference Genome

Download the hg38 reference genome from the [UCSC Genome Browser](https://hgdownload.cse.ucsc.edu/goldenPath/hg38/bigZips/).

Use `hg38.fa.gz`, extract it as `hg38.fa`, and place it in the `reference/` directory:

```text
reference/
└── hg38.fa
```

### ENCODE BED Files

Download the following genomic region files from ENCODE and place them in the project root:

| Filename | ENCODE Record |
|---|---|
| `ENCFF742CTJ.bed` | [ENCFF742CTJ](https://www.encodeproject.org/files/ENCFF742CTJ/) |
| `ENCFF351SNL.bed` | [ENCFF351SNL](https://www.encodeproject.org/files/ENCFF351SNL/) |
| `ENCFF990FZY.bed` | [ENCFF990FZY](https://www.encodeproject.org/files/ENCFF990FZY/) |
| `ENCFF678EOZ.bed` | [ENCFF678EOZ](https://www.encodeproject.org/files/ENCFF678EOZ/) |
| `ENCFF838MJD.bed` | [ENCFF838MJD](https://www.encodeproject.org/files/ENCFF838MJD/) |
| `ENCFF478ZBE.bed` | [ENCFF478ZBE](https://www.encodeproject.org/files/ENCFF478ZBE/) |

The BED files are divided into standard and cross-cell-type datasets according to the project configuration.

- **Standard datasets:**
  - `ENCFF742CTJ.bed`: Activated regulatory T cells (CD4-positive, CD25-positive, alpha-beta).
  - `ENCFF351SNL.bed`: Activated regulatory T cells (CD4-positive, CD25-positive, alpha-beta).
  - `ENCFF990FZY.bed`: Activated B cells.
  - `ENCFF678EOZ.bed`: Activated B cells.

- **Cross-cell-type datasets:**
  - `ENCFF838MJD.bed`: DNase-seq peaks from the GM12878 human lymphoblastoid cell line.
  - `ENCFF478ZBE.bed`: DNase-seq peaks from primary CD4-positive, CD25-positive, alpha-beta regulatory T cells.

The cross-cell-type experiment uses the GM12878 dataset for training and the primary regulatory T-cell dataset for independent testing.

**Genome assembly:** All six datasets use GRCh38.

**Processing note:** The standard datasets use the ENCODE Hotspot3 pipeline. The cross-cell-type files do not all share the same processing pipeline: `ENCFF478ZBE.bed` was generated using the ENCODE DNase-seq pipeline and is provided in narrowPeak format.

## Running the Pipeline

After installing the dependencies and placing the input files in their expected locations, activate the environment:

```bash
conda activate dna-accessibility
```

**Run the standard pipeline:**
f
```bash
python main.py
```

**Run the frozen-backbone workflow:**

```bash
python frozen_backbone.py
```

**Run grid search:**

```bash
python grid_search.py
```

The pipeline generates processed genomic data, model checkpoints, plots, and training logs under `runs/`.

## Model Evaluation

Model checkpoints are saved separately for each experiment. A typical experiment directory contains:

```text
runs/
└── Experiment_1/
    ├── best.pth
    ├── last.pth
    ├── manifest.json
    ├── results.json
    └── evaluation_metrics.json
```

The best checkpoint is selected using validation accuracy. Early stopping is handled separately using validation loss and the configured patience. The held-out test set is reserved for final evaluation.

### Independent Checkpoint Evaluation

Saved checkpoints can be evaluated without rerunning training:

```bash
python -m modeling.evaluate Experiment_1
```

By default, the evaluator loads `best.pth` and evaluates it on the held-out test split.

Additional checkpoint and data-split options are available through the evaluator. See the project documentation for details.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Proportion of predictions that are correct. |
| Precision | Proportion of predicted accessible regions that are actually accessible. |
| Recall | Proportion of accessible regions correctly identified. |
| F1-score | Harmonic mean of precision and recall. |
| Specificity | Proportion of inaccessible regions correctly identified. |
| MCC | Balanced measure of correlation between predicted and actual labels. |
| Confusion Matrix | Summarizes true negatives, false positives, false negatives, and true positives. |

Specificity is calculated as:

**Specificity** = `TN / (TN + FP)`

## Selected Model Results

The following figure provides a visual comparison of test performance across Experiments 1–4, covering the baseline model and variations in kernel size, learning rate, and batch size.

![Overall Experimental Results](docs/assets/experiments/overall_results/overall_experiment_comparison.png)

Additional experiments include grid search and frozen-backbone training. See the [Grid Search Documentation](docs/experiments/grid_search.md) for the full hyperparameter search results and analysis.

*Figure: Test performance comparison across Experiments 1–4.*

The following table summarizes the held-out test performance across all five experiments. Experiments 1–4 investigate the effects of different model and training configurations, while Experiment 5 evaluates performance on an independent cell type.

### Experimental Comparison

| Experiment | Configuration | Accuracy | Precision | Recall | F1-score | Specificity | MCC |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Baseline | 84.46% | 80.08% | 86.36% | 83.10% | 82.94% | 0.6892 |
| 2 | Kernel size 3 | 85.05% | 80.94% | 86.60% | 83.68% | 83.81% | 0.7004 |
| 2 | Kernel size 5 | 84.46% | 80.08% | 86.36% | 83.10% | 82.94% | 0.6892 |
| 2 | Kernel size 7 | 84.03% | 82.10% | 81.74% | 81.92% | 85.85% | 0.6762 |
| 3 | Learning rate 0.0001 | 83.91% | 79.00% | 86.69% | 82.66% | 81.70% | 0.6796 |
| 3 | Learning rate 0.001 | 84.46% | 80.08% | 86.36% | 83.10% | 82.94% | 0.6892 |
| 3 | Learning rate 0.003 | 85.24% | 82.94% | 83.91% | 83.42% | 86.30% | 0.7013 |
| 4 | Batch size 32 | 84.74% | 82.49% | 83.19% | 82.84% | 85.98% | 0.6911 |
| 4 | Batch size 64 | 84.46% | 80.08% | 86.36% | 83.10% | 82.94% | 0.6892 |
| 4 | Batch size 128 | 84.94% | 81.73% | 84.96% | 83.31% | 84.92% | 0.6964 |
| 5 | Cross-cell-type evaluation | 93.04% | 85.33% | 87.35% | 86.33% | 94.96% | 0.8167 |

### Key Findings

- **Baseline performance:** Experiment 1 achieved 84.46% test accuracy and an F1-score of 83.10%.
- **Kernel size:** Experiment 2 achieved its highest accuracy with a kernel size of 3 (85.05%).
- **Learning rate:** Experiment 3 achieved its highest accuracy with a learning rate of 0.003 (85.24%).
- **Batch size:** Experiment 4 achieved its highest accuracy with a batch size of 128 (84.94%).
- **Cross-cell-type evaluation:** Experiment 5 achieved 93.04% test accuracy and an F1-score of 86.33% on an independent cell-type dataset.

**Note:** Experiments 1–4 use the standard held-out evaluation setup. Experiment 5 uses a different cell type for independent testing and has different dataset characteristics and processing. Its results should therefore be interpreted separately rather than as a directly comparable improvement over Experiments 1–4.

For experimental methodology, training curves, and detailed results, see [Experiment Documentation](docs/experiments.md).

## Testing

The project includes an automated test suite built with `pytest`, covering genomic preprocessing, sequence processing, chromosome-based dataset splitting, model training, checkpoint management, evaluation, and experiment workflows.

Run the test suite from the project root:

```bash
pytest
```

Run with line coverage reporting:

```bash
python -m pytest \
  --cov=config \
  --cov=main \
  --cov=experiment_pipeline \
  --cov=grid_search \
  --cov=frozen_backbone \
  --cov=splits \
  --cov=paths \
  --cov=modeling \
  --cov=preprocessing \
  --cov-report=term-missing \
  --cov-report=html
```

The HTML coverage report is generated in `htmlcov/`. Open it locally with:

```bash
open htmlcov/index.html
```

### Latest Test Results

| Result | Value |
|---|---:|
| Tests passed | [actual passing count] |
| Tests failed | [actual failing count] |
| Overall line coverage | 96% |

Coverage by module:

| Module | Coverage |
|---|---:|
| `config.py` | 99% |
| `experiment_pipeline.py` | 100% |
| `frozen_backbone.py` | 95% |
| `grid_search.py` | 86% |
| `main.py` | 83% |
| `modeling/checkpoints.py` | 98% |
| `modeling/custom_dataloader.py` | 100% |
| `modeling/device.py` | 100% |
| `modeling/evaluate.py` | 84% |
| `modeling/model.py` | 100% |
| `modeling/train.py` | 85% |
| `paths.py` | 100% |
| `preprocessing/genomic_preprocessor.py` | 100% |
| `preprocessing/sequence_processor.py` | 100% |
| `splits.py` | 94% |
| **Overall** | **96%** |

## Repository Structure

```text
dna-accessibility-prediction/
├── .github/
│   └── workflows/
├── docs/
│   ├── assets/
│   │   └── experiments/
│   │       ├── baseline/
│   │       ├── batch_32/
│   │       ├── batch_128/
│   │       ├── exp5/
│   │       ├── frozen_backbone/
│   │       ├── grid_search/
│   │       │   ├── lr_0.001_bs_32_ks_3/
│   │       │   ├── lr_0.001_bs_32_ks_5/
│   │       │   ├── lr_0.001_bs_32_ks_7/
│   │       │   ├── lr_0.001_bs_64_ks_3/
│   │       │   ├── lr_0.001_bs_64_ks_5/
│   │       │   ├── lr_0.001_bs_64_ks_7/
│   │       │   ├── lr_0.003_bs_32_ks_3/
│   │       │   ├── lr_0.003_bs_32_ks_5/
│   │       │   ├── lr_0.003_bs_32_ks_7/
│   │       │   ├── lr_0.003_bs_64_ks_3/
│   │       │   ├── lr_0.003_bs_64_ks_5/
│   │       │   └── lr_0.003_bs_64_ks_7/
│   │       └── kernel_3/
│   │       └── kernel_7/
│   │       └── lr_001/
│   │       └── lr_003/
│   │       └── overall_results/
│   ├── system-architecture.md
│   ├── sequence-diagram.md
│   ├── class-diagram.md
│   ├── configuration.md
│   ├── docker.md
│   └── experiments.md
├── preprocessing/
├── modeling/
├── reference/
├── runs/                   # Generated experiment outputs
├── tests/
├── readme_assets/
├── paths.py
├── main.py
├── experiment_pipeline.py
├── grid_search.py
├── frozen_backbone.py
├── splits.py
├── config.py
├── config.json
├── checkpoints.py
├── requirements.txt
├── Dockerfile
├── Makefile
└── README.md
```

The `preprocessing/` package handles genomic interval processing and DNA sequence preparation. The `modeling/` package contains the CNN, dataset implementation, training logic, and device selection. The `splits.py` module manages chromosome-based dataset assignment and overlap checks.

## Documentation

Detailed project documentation is available in the [`docs/`](docs/) directory:

| Document | Description |
|---|---|
| [System Architecture](docs/system-architecture.md) | Project architecture, main components, and experiment workflows. |
| [Sequence Diagram](docs/sequence-diagram.md) | Sequence diagram illustrating the training and evaluation workflow. |
| [Class Diagram](docs/class-diagram.md) | UML class diagram showing the project's main classes and relationships. |
| [Configuration](docs/configuration.md) | Configuration options, parameters, and dataset settings. |
| [Docker Guide](docs/docker.md) | Instructions for building and running the project with Docker. |
| [Experiments and Results](docs/experiments.md) | Experiment configurations, performance metrics, training plots, and confusion matrices. |
| [Grid Search](docs/experiments/grid_search.md) | Hyperparameter search configurations, results, and performance analysis. |