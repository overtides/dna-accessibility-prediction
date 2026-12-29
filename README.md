# DNA Accessibility Prediction Using a 1D CNN

## Overview

This repository contains a deep-learning project focused on predicting DNA accessibility from genomic sequences using a one-dimensional convolutional neural network (1D CNN) implemented in PyTorch.

The pipeline processes genomic regions, generates negative samples, extracts DNA sequences, and converts them into one-hot encoded representations for model training and evaluation.

The project explores how convolutional neural networks can identify sequence patterns associated with DNA accessibility and evaluates model performance across multiple experiments, including cross-tissue generalization and frozen-backbone experiments.

## System Architecture

The project is organized as an end-to-end genomic machine-learning pipeline. The main workflow coordinates genomic preprocessing, sequence preparation, chromosome-based dataset splitting, 1D CNN training, checkpoint management, and evaluation. The cross-tissue experiment uses a separate training-tissue dataset and held-out test-tissue dataset.

```mermaid
flowchart TB
    USER([User / CLI]) --> MAIN[main.py]
    MAIN --> CFG[config.py<br/>Experiment configuration]

    subgraph INPUT[Input data]
        REF[hg38 reference genome]
        BED[ENCODE BED files]
    end

    subgraph PRE[Genomic preprocessing]
        GP[GenomicPreprocessor]
        CLIP[Clip BED intervals<br/>and extract positive FASTA]
        NEG[Generate negative genomic windows]
        NEGFA[Extract negative FASTA]
        SP[SequenceProcessor<br/>trim, filter, verify]
        REF --> GP
        BED --> GP
        GP --> CLIP
        GP --> NEG
        NEG --> NEGFA
        CLIP --> SP
        NEGFA --> SP
    end

    subgraph DATA[Dataset preparation]
        DS[SequenceDataset]
        OH[One-hot encode A, C, G, T<br/>unknown bases as zero]
        SPLIT[Chromosome-based splitting<br/>and dataset balancing]
        LOAD[PyTorch DataLoaders]
        SP --> DS
        DS --> OH
        OH --> SPLIT
        SPLIT --> LOAD
    end

    subgraph TRAINING[Model training]
        NET[Net<br/>1D CNN]
        TR[Train<br/>training and validation epochs]
        TEST[Held-out test evaluation]
        LOAD --> TR
        TR <--> NET
        TR --> TEST
        NET --> TEST
    end

    subgraph EXP[Experiment outputs]
        CKPT[Checkpoint utilities]
        BEST[best.pth]
        LAST[last.pth]
        MAN[manifest.json]
        TB[TensorBoard logs and plots]
        TR --> CKPT
        CKPT --> BEST
        CKPT --> LAST
        CKPT --> MAN
        TR --> TB
    end

    subgraph EVALUATION[Independent evaluation]
        EVAL[modeling/evaluate.py]
        MET[Loss and classification metrics]
        REPORT[JSON report and confusion matrix]
        BEST --> EVAL
        LAST --> EVAL
        EVAL --> MET
        MET --> REPORT
    end

    CFG --> MAIN
    MAIN --> GP
    MAIN --> SP
    MAIN --> DS
    MAIN --> SPLIT
    MAIN --> TR
```

### Experiment Workflows

In addition to the standard and cross-tissue workflows, the repository provides separate entry points for grid-search and frozen-backbone experiments.

```mermaid
flowchart TB
    USER([User / CLI])

    USER --> MAIN[main.py]
    USER --> GRID[grid_search.py]
    USER --> FROZEN[frozen_backbone.py]

    MAIN --> STANDARD[Standard experiments]
    MAIN --> CROSS[Cross-tissue experiment]

    GRID --> SEARCH[Grid-search experiments]

    FROZEN --> PRETRAINED[Load pretrained checkpoint]
    PRETRAINED --> BACKBONE[Frozen-backbone experiment]

    STANDARD --> SHARED[Shared preprocessing, dataset, and model components]
    CROSS --> SHARED
    SEARCH --> SHARED
    BACKBONE --> SHARED

    SHARED --> OUTPUT[Experiment outputs and checkpoints]
```

### Architecture Components

| Component | Responsibility |
|---|---|
| `main.py` and `config.py` | Load and validate experiment settings, then coordinate the standard and cross-tissue workflows. |
| `GenomicPreprocessor` | Prepare the reference genome, clean BED intervals, generate negative genomic windows, and extract sequences. |
| `SequenceProcessor` | Determine a target sequence length, trim/filter FASTA records, and verify processed sequences. |
| `SequenceDataset` | Read positive and negative FASTA files, assign binary labels, and one-hot encode DNA sequences. |
| `splits.py` | Assign sequences to training, validation, and test datasets by chromosome and check for overlap. |
| `Net` and `Train` | Define the PyTorch 1D CNN and manage training, validation, metrics, and test evaluation. |
| Checkpoint utilities | Save and load best/latest checkpoints and maintain checkpoint metadata. |
| `modeling/evaluate.py` | Evaluate saved checkpoints independently of the training run and write evaluation reports. |

## UML Diagrams

### Sequence Diagram

The sequence diagram shows the standard experiment flow: configuration and genomic preprocessing, sequence preparation, dataset splitting, model training, checkpoint saving, and final test evaluation. The independent checkpoint evaluation path is shown separately because it can be run without training again.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Main as main.py
    participant Config as config.py
    participant GP as GenomicPreprocessor
    participant Pipeline as ExperimentPipeline
    participant SP as SequenceProcessor
    participant DS as SequenceDataset
    participant Split as splits.py
    participant Net as Net (1D CNN)
    participant Trainer as Train
    participant CKPT as Checkpoint utilities
    participant Eval as modeling/evaluate.py

    User->>Main: Run pipeline
    Main->>Config: Load and validate configuration
    Config-->>Main: Experiment settings
    Main->>GP: Initialize reference genome
    GP->>GP: setup()
    Main->>GP: Clip BED intervals and extract positive FASTA
    GP-->>Main: Clipped BED and raw FASTA files

    Main->>Pipeline: Initialize experiment pipeline
    Pipeline->>SP: calculate_length(reference_fastas)
    SP-->>Pipeline: Target sequence length X

    loop Each standard BED experiment
        Main->>Pipeline: run(bed_file, exp_id, raw_fasta)
        Pipeline->>GP: clean_bed(bed_file)
        GP-->>Pipeline: Clean BED intervals
        Pipeline->>SP: trim_and_filter() and verify() positives
        Pipeline->>GP: generate_sliding_windows()
        GP-->>Pipeline: Negative BED windows
        Pipeline->>GP: extract_sequences()
        GP-->>Pipeline: Negative FASTA
    end

    Main->>Main: Combine final positive and negative FASTA files
    Main->>DS: Create SequenceDataset
    DS->>DS: Read FASTA and assign labels
    DS->>DS: One-hot encode sequences
    DS-->>Main: Encoded dataset

    Main->>Split: split_by_chromosome(dataset, chromosomes, val, test)
    Split-->>Main: Train, validation, and test datasets
    Main->>Net: Initialize Net(seq_len, kernel_size)
    Net-->>Main: CNN model
    Main->>Trainer: Initialize Train with loaders and optimizer

    loop Each training epoch
        Main->>Trainer: train_epoch(epoch)
        Trainer->>Net: Forward pass and optimization
        Net-->>Trainer: Predictions
        Trainer-->>Main: Training loss and accuracy
        Main->>Trainer: val_epoch(epoch)
        Trainer->>Net: Validation forward pass
        Net-->>Trainer: Predictions
        Trainer-->>Main: Validation loss and accuracy
        Main->>Trainer: save_best_model(val_acc, epoch)
        Trainer->>CKPT: Save latest checkpoint
        opt Validation accuracy improves
            Trainer->>CKPT: Save best checkpoint
        end
    end

    Main->>Trainer: plot_best_confusion_matrix(test_loader)
    Trainer->>CKPT: Load best checkpoint
    CKPT-->>Trainer: Best model weights
    Main->>Trainer: test_model(test_loader)
    Trainer->>Net: Predict held-out test samples
    Net-->>Trainer: Predictions
    Trainer-->>Main: Test loss and accuracy
    Main-->>User: Experiment outputs and metrics

    opt Independent evaluation at a later time
        User->>Eval: python -m modeling.evaluate Experiment_1
        Eval->>CKPT: find_checkpoint() and load_checkpoint()
        CKPT-->>Eval: Saved checkpoint
        Eval->>DS: Load evaluation sequences
        DS-->>Eval: Encoded evaluation dataset
        Eval->>Net: build_model_from_checkpoint()
        Net-->>Eval: Restored model
        Eval->>Eval: evaluate_model()
        Eval-->>User: Metrics, confusion matrix, and JSON report
    end
```

### Class Diagram

The class diagram shows the principal classes in the codebase. Checkpoint handling and device selection are represented as modules of utility functions rather than classes.

```mermaid
classDiagram
    direction TB

    class ExperimentPipeline {
        +pre
        +cfg
        +seq
        +X
        +run(bed_file, exp_id, raw_fasta)
        +cross_tissue_run(train_bed, train_fasta, test_fasta, exp_id)
    }

    class GenomicPreprocessor {
        +genome
        +genome_file
        +setup()
        +clean_bed(bed_file)
        +generate_sliding_windows(clean_bed, X, max_negatives)
        +extract_sequences(bed_file, output_fasta, genome_fasta)
    }

    class SequenceProcessor {
        +calculate_length(fasta_files)
        +trim_and_filter(input_fasta, output_fasta, X, max_sequences)
        +verify(fasta_file, X)
        +process_multiple_lengths(fasta_files)
    }

    class SequenceDataset {
        +sequences
        +labels
        +encoded_sequences
        +encoding_map
        +__init__(pos_file, neg_file)
        +__len__()
        +__getitem__(idx)
    }

    class Net {
        +seq_len
        +kernel_size
        +conv1
        +conv2
        +conv3
        +fc1
        +fc2
        +forward(x)
    }

    class Train {
        +model
        +train_loader
        +val_loader
        +optimizer
        +num_epochs
        +device
        +compute_epoch(data_loader, train)
        +compute_f1(data_loader)
        +train_epoch(epoch)
        +val_epoch(epoch)
        +test_model(test_loader)
        +graph_metrics()
        +graph_f1()
        +plot_confusion_matrix(test_loader)
        +plot_best_confusion_matrix(test_loader)
        +save_best_model(val_acc, epoch)
    }

    class Config {
        +seed
        +num_workers
        +beds
        +cross_tissue_beds
        +preprocessing
        +split
        +experiments
        +frozen
        +validate()
    }

    class PreprocessingConfig {
        +reference_genome
        +max_positives
        +max_negatives
        +balance_count
        +final_pos_total
        +final_neg_total
    }

    class SplitConfig {
        +val_chroms
        +test_chroms
    }

    class ModelConfig {
        +kernel_size
        +learning_rate
        +batch_size
        +epochs
    }

    class FrozenBackboneConfig {
        +bed_file
        +exp_name
        +pretrained_exp_name
        +kernel_size
        +learning_rate
        +batch_size
        +epochs
    }

    class CheckpointUtilities {
        <<module: modeling/checkpoints.py>>
        +save_checkpoint()
        +update_manifest()
        +find_checkpoint()
        +load_checkpoint()
        +build_model_from_checkpoint()
        +restore_training_state()
    }

    class EvaluationUtilities {
        <<module: modeling/evaluate.py>>
        +select_split()
        +check_sequence_length()
        +evaluate_model()
        +evaluate_checkpoint()
    }

    class DeviceUtilities {
        <<module: modeling/device.py>>
        +get_device()
    }

    ExperimentPipeline --> GenomicPreprocessor : uses
    ExperimentPipeline --> SequenceProcessor : uses
    ExperimentPipeline ..> Config : configured by
    SequenceDataset ..> Train : supplies DataLoaders
    Train --> Net : trains and evaluates
    Train ..> CheckpointUtilities : saves checkpoints
    Train ..> DeviceUtilities : selects device
    CheckpointUtilities ..> Net : saves/restores weights
    EvaluationUtilities ..> CheckpointUtilities : loads checkpoints
    EvaluationUtilities ..> SequenceDataset : evaluates sequences
    EvaluationUtilities ..> Net : builds and evaluates model

    Config *-- PreprocessingConfig
    Config *-- SplitConfig
    Config o-- ModelConfig
    Config o-- FrozenBackboneConfig
```

## Project Workflow

The pipeline consists of the following steps:

1. **Genomic preprocessing:** Cleans and processes genomic intervals using BEDTools.
2. **Negative sample generation:** Generates negative genomic regions and extracts their corresponding DNA sequences.
3. **Sequence preparation:** Loads FASTA sequences, filters and standardizes sequence lengths, assigns labels, and performs one-hot encoding.
4. **Dataset preparation:** Creates training, validation, and test datasets using chromosome-based splitting to prevent genomic data leakage between datasets.
5. **Model training:** Trains a 1D CNN using PyTorch across multiple experimental configurations.
6. **Evaluation:** Evaluates model performance using classification metrics, confusion matrices, and training visualizations.

## Technologies

- Python 3.10
- PyTorch
- NumPy
- scikit-learn
- TensorBoard
- BEDTools
- Biopython
- pytest
- Docker

## Requirements

### Local Installation

- Python 3.10
- Conda
- BEDTools
- Python packages listed in `requirements.txt`
- hg38 reference genome
- Genomic BED input files

### Docker

- Docker Desktop or Docker Engine
- hg38 reference genome
- Genomic BED input files

Docker installs Python dependencies and BEDTools inside the container, so a separate local Python or BEDTools installation is not required when using Docker.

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

The pipeline requires the hg38 human reference genome and genomic BED files obtained from ENCODE.

### Reference Genome

Download the hg38 reference genome from the [UCSC Genome Browser](https://hgdownload.cse.ucsc.edu/goldenPath/hg38/bigZips/).

Use the `hg38.fa.gz` file and extract it so the resulting file is named `hg38.fa`.

Place it in the `reference/` directory:

```text
reference/
└── hg38.fa
```

### ENCODE BED Files

Download the following genomic region files directly from ENCODE:

| Filename | ENCODE Record |
|---|---|
| `ENCFF742CTJ.bed` | [ENCFF742CTJ](https://www.encodeproject.org/files/ENCFF742CTJ/) |
| `ENCFF351SNL.bed` | [ENCFF351SNL](https://www.encodeproject.org/files/ENCFF351SNL/) |
| `ENCFF990FZY.bed` | [ENCFF990FZY](https://www.encodeproject.org/files/ENCFF990FZY/) |
| `ENCFF678EOZ.bed` | [ENCFF678EOZ](https://www.encodeproject.org/files/ENCFF678EOZ/) |
| `ENCFF838MJD.bed` | [ENCFF838MJD](https://www.encodeproject.org/files/ENCFF838MJD/) |
| `ENCFF478ZBE.bed` | [ENCFF478ZBE](https://www.encodeproject.org/files/ENCFF478ZBE/) |

Place all six BED files in the project root directory.

**Note:** Input datasets and the reference genome are not included in this repository. Download the files from the linked sources before running the pipeline. Make sure to use the correct genome assembly (hg38/GRCh38) for compatibility with the BED coordinates.

## Running the Pipeline Locally

After installing dependencies and placing the required input files in their expected locations, activate the Conda environment:

```bash
conda activate dna-accessibility
```

### Standard Pipeline

Run the pipeline using the default configurations defined in `config.py`:

```bash
python main.py
```

To run the pipeline with a custom JSON configuration file:

```bash
python main.py --config config.json
```

### Frozen Backbone Experiment

Run the frozen-backbone experiment:

```bash
python frozen_backbone.py
```

With a custom configuration:

```bash
python frozen_backbone.py --config config.json
```

### Grid Search

Run the grid search:

```bash
python grid_search.py
```

The pipeline will preprocess genomic intervals, generate positive and negative DNA sequences, prepare datasets, and run the configured model experiments.

The configuration loaded for each run is saved in the `runs/` directory. Generated FASTA files, BED files, model checkpoints, plots, and TensorBoard logs are also stored there.

## Model Checkpoint Management

Model checkpoints are saved in each experiment's `checkpoints/` directory.

```text
runs/
└── Experiment_1/
    └── checkpoints/
        ├── best.pth
        ├── last.pth
        └── manifest.json
```

| File | Description |
|---|---|
| `best.pth` | Best-performing model checkpoint. |
| `last.pth` | Most recently saved checkpoint. |
| `manifest.json` | Records checkpoint metadata, including epoch and metrics. |

Checkpoints store model weights, model configuration, epoch, experiment name, timestamp, and recorded metrics. Training checkpoints can also store optimizer state.

Checkpoint selection: The best model checkpoint is selected based on validation accuracy during training. The test set is held out and used only for final model evaluation.
### Independent Checkpoint Evaluation

The project supports evaluating saved checkpoints without rerunning training.

Run from the project root:

```bash
python -m modeling.evaluate Experiment_1
```

By default, the evaluator:
- Loads `best.pth` from the specified experiment.
- Evaluates on the held-out test split.
- Reports loss, accuracy, precision, recall, specificity, and Matthews correlation coefficient (MCC), and a confusion matrix.
- Saves a JSON report in the experiment directory.

The default output is:

```text
runs/Experiment_1/evaluation_best_test.json
```

Additional options:

```bash
# Evaluate the last checkpoint
python -m modeling.evaluate Experiment_1 --which last

# Evaluate the validation split
python -m modeling.evaluate Experiment_1 --split val

# Evaluate the training split
python -m modeling.evaluate Experiment_1 --split train

# Evaluate all available data
python -m modeling.evaluate Experiment_1 --split all
```

The evaluator also supports custom FASTA files, configuration files, batch sizes, and output paths. Use `--help` to see all available arguments.

### Evaluation Metrics

The model uses the following classification metrics to evaluate its ability to distinguish accessible and inaccessible genomic regions:

| Metric | Description |
|---|---|
| Accuracy | Proportion of all predictions that are correct. |
| Precision | Proportion of predicted accessible regions that are actually accessible. |
| Recall | Proportion of actual accessible regions correctly identified. |
| F1-score | Harmonic mean of precision and recall. |
| Specificity | Proportion of actual inaccessible regions correctly identified. |
| Matthews correlation coefficient (MCC) | Balanced measure of the correlation between predicted and actual labels. |
| Confusion Matrix | Shows true negatives, false positives, false negatives, and true positives. |

Specificity is calculated as:

**Specificity** = `TN / (TN + FP)`

where TN represents true negatives and FP represents false positives.

These metrics are calculated during model evaluation. Validation F1-score is also tracked during training.

## Running with Docker

Docker provides a containerized environment with Python, BEDTools, and the project's Python dependencies installed. This allows the project to run without installing these dependencies directly on the host machine.

### 1. Install Docker

Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) or [Docker Engine](https://docs.docker.com/engine/install/) for your operating system.

Verify Docker is installed and running:

```bash
docker --version
docker info
```

### 2. Build the Docker Image

From the project root directory, build the image:

```bash
docker build -t dna-accessibility .
```

The Dockerfile installs the required system dependencies and Python packages from `requirements.txt`.

### 3. Verify the Docker Environment

Check the Python version:

```bash
docker run --rm dna-accessibility python --version
```

Check the BEDTools installation:

```bash
docker run --rm dna-accessibility bedtools --version
```

Check the PyTorch installation:

```bash
docker run --rm dna-accessibility python -c "import torch; print(torch.__version__)"
```

Check the container architecture:

```bash
docker run --rm dna-accessibility python -c "import platform; print(platform.machine())"
```

### 4. Run the Pipeline in Docker

Mount the project directory into the container so that it can access the local genomic input files and save generated outputs to the host machine.

**Standard Pipeline:**

```bash
docker run --rm -v "$PWD:/app" dna-accessibility
```

**Standard Pipeline with a Custom Configuration:**

```bash
docker run --rm -v "$PWD:/app" dna-accessibility python main.py --config config.json
```

**Frozen Backbone Experiment:**

```bash
docker run --rm -v "$PWD:/app" dna-accessibility python frozen_backbone.py
```

With a custom configuration:

```bash
docker run --rm -v "$PWD:/app" dna-accessibility python frozen_backbone.py --config config.json
```

**Grid Search:**

```bash
docker run --rm -v "$PWD:/app" dna-accessibility python grid_search.py
```

The default Docker command runs `main.py`. To run another script, specify its command after the image name.


### 5. Launch TensorBoard with Docker

Training metrics are logged using TensorBoard to monitor model performance across epochs and compare experiments.


From the project root directory, run:

```bash
docker run --rm -it \
  -v "$(pwd):/app" \
  -p 6007:6006 \
  dna-accessibility \
  tensorboard --logdir=runs --host=0.0.0.0 --port=6006
```

Open [http://localhost:6007](http://localhost:6007) in your browser.

**View all experiments:** Using `--logdir=runs` loads all experiment logs, allowing you to compare metrics across experiments in TensorBoard.

**View one experiment:** Replace `runs` with the specific experiment directory:

```bash
docker run --rm -it \
  -v "$(pwd):/app" \
  -p 6007:6006 \
  dna-accessibility \
  tensorboard --logdir=runs/Experiment_1 --host=0.0.0.0 --port=6006
```

### Logged Metrics

TensorBoard tracks the following metrics during training:

- **Training Loss:** Training loss across epochs.
- **Validation Loss:** Validation loss across epochs.
- **Validation Accuracy:** Validation accuracy across epochs.
- **Validation F1 Score:** Validation F1 score across epochs.

Final evaluation metrics are also logged, including precision, recall, F1 score, specificity, and MCC.

### Output Files

Experiment results are saved in their respective directories under `runs/`.

Static plots include:

- `metrics.png` – Training and validation loss and accuracy.
- `f1_score.png` – Validation F1 score across epochs.
- `confusion_matrix.png` – Final test-set confusion matrix.

TensorBoard stores per-epoch metric logs, while static PNG graphs show the completed training history.

### 6. Evaluate a Checkpoint in Docker

Run independent checkpoint evaluation using Python module syntax:

```bash
docker run --rm -it \
  -v "$PWD:/app" \
  dna-accessibility \
  python -m modeling.evaluate Experiment_1
```

Evaluate the last checkpoint:

```bash
docker run --rm -it \
  -v "$PWD:/app" \
  dna-accessibility \
  python -m modeling.evaluate Experiment_1 --which last
```

The project directory is mounted into the container, so evaluation reports are saved to the local `runs/` directory. Docker uses CPU for evaluation in the standard macOS setup.

### 7. Run Tests in Docker

Run the project's pytest test suite:

```bash
docker run --rm -v "$PWD:/app" dna-accessibility pytest
```

### 8. Open an Interactive Container Shell

To open a shell inside the container:

```bash
docker run --rm -it -v "$PWD:/app" dna-accessibility bash
```

### 9. Stop and Remove Docker Resources

Containers started with `--rm` are automatically removed when they finish.

To remove the built image:

```bash
docker rmi dna-accessibility
```

To view existing images:

```bash
docker images
```

**Docker Notes:**

- Run Docker commands from the project root directory.
- The project directory is mounted at `/app` inside the container.
- Reference genome and BED files are excluded from the Docker build context and must be available in the mounted project directory.
- Generated files and experiment results are saved to the mounted project directory.
- The Docker container uses the device support available inside its environment. A standard Linux container on macOS does not directly access Apple's MPS GPU backend.

## Configuration

Experiment settings are centralized in `config.py`. The project supports default configurations and optional JSON configuration files.

### Configuration Options

| Setting | Default | Description |
|---|---|---|
| `seed` | `None` | Random seed for reproducibility. |
| `num_workers` | `4` | Number of data-loading workers. |
| `beds` | 4 BED files | BED files used for standard experiments. |
| `cross_tissue_beds` | 2 BED files | Training and testing BED files for the cross-tissue experiment. |

### Preprocessing Settings

Defined in `PreprocessingConfig`.

| Setting | Default | Description |
|---|---:|---|
| `reference_genome` | `reference/hg38.fa` | Reference genome FASTA file. |
| `max_positives` | `6250` | Maximum positive sequences per experiment. |
| `max_negatives` | `6250` | Maximum negative windows per experiment. |
| `balance_count` | `6250` | Maximum samples retained per class when balancing. |
| `final_pos_total` | `25000` | Maximum combined positive sequences for experiments 1–4. |
| `final_neg_total` | `25000` | Maximum combined negative sequences for experiments 1–4. |

### Dataset Split Settings

Defined in `SplitConfig`.

The project uses chromosome-based dataset splitting to reduce genomic data leakage between training, validation, and test datasets. All sequences from a given chromosome are assigned to the same dataset split rather than randomly distributing individual sequences.

| Setting | Default | Description |
|---|---|---|
| `val_chroms` | `["chr11", "chr12", "chr13"]` | Chromosomes reserved for validation. |
| `test_chroms` | `["chr8", "chr9", "chr10"]` | Chromosomes reserved for testing. |

Training data consists of sequences from all chromosomes not assigned to validation or testing.

For Experiments 1–4, the validation and test datasets are separated from the training dataset using the configured chromosome assignments. Experiment 5 also uses a chromosome-based validation split from its training dataset, while its separate test dataset is reserved for final evaluation.

Both chromosome lists must be nonempty and cannot contain overlapping chromosomes. The pipeline also verifies that no chromosomes overlap between the resulting training, validation, and test datasets.

The configuration can be customized through `config.json`:

```json
{
  "split": {
    "val_chroms": ["chr11", "chr12", "chr13"],
    "test_chroms": ["chr8", "chr9", "chr10"]
  }
}
```

### Model Settings

Defined in `ModelConfig`. Each experiment has its own configuration.

| Setting | Default | Description |
|---|---:|---|
| `kernel_size` | `5` | CNN convolution kernel size. |
| `learning_rate` | `0.001` | Optimizer learning rate. |
| `batch_size` | `64` | Number of samples per batch. |
| `epochs` | `5` | Number of training epochs. |

The default experiment configurations are:

| Experiment | Kernel Size | Learning Rate | Batch Size |
|---|---:|---:|---:|
| 1 | 5 | 0.001 | 64 |
| 2 | 11 | 0.001 | 64 |
| 3 | 5 | 0.01 | 64 |
| 4 | 5 | 0.001 | 16 |
| 5 (Cross-tissue) | 5 | 0.001 | 64 |

### Frozen Backbone Settings

Defined in `FrozenBackboneConfig`.

| Setting | Default | Description |
|---|---|---|
| `bed_file` | `ENCFF791XKF.bed` | BED file used for the frozen-backbone experiment. |
| `exp_name` | `FrozenBackbone` | Experiment name. |
| `pretrained_exp_name` | `Experiment_1` | Experiment checkpoint used to initialize convolution weights. |
| `kernel_size` | `5` | Kernel size, which must match the pretrained model. |
| `learning_rate` | `0.001` | Optimizer learning rate. |
| `batch_size` | `64` | Batch size. |
| `epochs` | `5` | Number of training epochs. |

### Loading Configuration

The pipeline loads its configuration through `load_config()` in `config.py`.

By default, the project uses the settings defined in `config.py`:

```python
from config import load_config

cfg = load_config()
```

To load settings from a custom JSON configuration file:

```python
from config import load_config

cfg = load_config("config.json")
```

JSON files can specify only the settings that need to change. Unspecified settings retain their defaults. Invalid or unknown configuration keys raise an error.

To run the pipeline from the command line:

```bash
# Run with defaults from config.py
python main.py

# Run with settings from config.json
python main.py --config config.json
```

The configuration loaded for each pipeline run is saved to the `runs/` directory.

### Reproducibility with Random Seeds

The configuration supports an optional `seed` value to control randomness during dataset sampling, splitting, and model initialization.

Set the seed in your JSON configuration:

```json
{
  "seed": 1
}
```

- An integer (e.g., `1`) sets a fixed random seed for reproducible runs.
- `null` or omitting the field leaves the seed unset, so results may vary between runs.

The seed is applied to Python, NumPy, and PyTorch random number generators. Exact reproducibility may still depend on the hardware and operations used.

### Saving Configuration and Experiment Results

The configuration can be saved as JSON:

```python
from config import save_config

save_config(cfg, "runs/config.json")
```

Individual experiment results can also be recorded using `save_run_record()`. Run records include experiment settings, per-epoch metrics, a timestamp, and the Git commit hash.

## Testing

The project includes an automated test suite built with `pytest`. Tests cover configuration management, genomic preprocessing, chromosome-based dataset splitting, sequence processing, model architecture, training and evaluation, experiment workflows, device selection, and cross-platform PyTorch compatibility.

### Running Tests

Run the complete test suite from the project root:

```bash
pytest
```

Run tests with line coverage reporting:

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

The terminal report displays the coverage percentage and any uncovered lines for each module. The HTML report provides a more detailed, line-by-line view and is saved in `htmlcov/`.

Open the HTML report locally with:

```bash
open htmlcov/index.html
```

To run the tests inside Docker:

```bash
docker run --rm -v "$PWD:/app" dna-accessibility pytest
```

### Test Files

All automated tests are located in the `tests/` directory.

| Test File | Description |
|---|---|
| `test_checkpoints.py` | Tests checkpoint saving, loading, metadata, optimizer state, manifests, and best/last checkpoint behavior. |
| `test_config.py` | Tests configuration defaults, validation, chromosome split settings, loading nested settings from JSON, and saving configuration and experiment run records. |
| `test_device.py` | Tests automatic device selection across NVIDIA CUDA, Apple MPS, and CPU, including device-selection priority. |
| `test_evaluate.py` | Tests independent checkpoint evaluation, evaluation metrics including specificity and MCC, chromosome-based split selection, and evaluation report output. |
| `test_evaluation_metrics.py` | Tests training and validation loss, accuracy, precision, recall, specificity, F1-score, MCC, checkpoint saving, and metric plotting. |
| `test_experiment_pipeline.py` | Tests standard and cross-tissue experiment workflows, including sequence processing, negative sample generation, and output paths. |
| `test_frozen_backbone.py` | Tests pretrained checkpoint selection, random seed handling, chromosome-based dataset splitting, and the frozen-backbone training workflow. |
| `test_genomic_preprocessing.py` | Tests genomic preprocessing, BED filtering, genome setup, sequence extraction, and negative sample generation. |
| `test_grid_search.py` | Tests grid-search dataset splitting by chromosome, expected dataset assignments, hyperparameter combinations, training epochs, metric logging, and resource setup. |
| `test_main.py` | Tests main pipeline helper functions, chromosome-based dataset splitting, and the complete standard and cross-tissue experiment workflows. |
| `test_model.py` | Tests CNN architecture, model initialization, forward passes, and input/output dimensions. |
| `test_paths.py` | Tests project-relative path resolution and path handling. |
| `test_sequence_processing.py` | Tests FASTA parsing, sequence filtering and trimming, dataset creation, label assignment, and one-hot encoding. |
| `test_splits.py` | Tests chromosome extraction from FASTA headers, chromosome-based dataset assignment, and verification that training, validation, and test datasets contain no overlapping chromosomes. |
| `test_torch_compatability.py` | Tests PyTorch compatibility across supported environments. |

### Latest Test Results

The complete automated test suite was run inside Docker using pytest and coverage reporting.

- **190 tests passed**
- **0 tests failed**
- **96% overall line coverage**

Coverage by module:

| Module | Line Coverage |
|---|---:|
| `config.py` | 99% |
| `experiment_pipeline.py` | 100% |
| `frozen_backbone.py` | 95% |
| `grid_search.py` | 96% |
| `main.py` | 96% |
| `modeling/__init__.py` | 100% |
| `modeling/checkpoints.py` | 98% |
| `modeling/custom_dataloader.py` | 100% |
| `modeling/device.py` | 100% |
| `modeling/evaluate.py` | 83% |
| `modeling/model.py` | 100% |
| `modeling/train.py` | 97% |
| `paths.py` | 100% |
| `preprocessing/__init__.py` | 100% |
| `preprocessing/genomic_preprocessor.py` | 100% |
| `preprocessing/sequence_processor.py` | 100% |
| `splits.py` | 94% |
| **Overall** | **96%** |

Coverage represents the percentage of executable source lines exercised by the tests. It does not independently guarantee correctness or prove that every possible execution path has been tested.

The HTML coverage report provides line-by-line details and is generated in `htmlcov/`.
## Repository Structure

```text
dna-accessibility-prediction/
├── .github/
│   └── workflows/
│       ├── build-and-test.yml
│       └── publish.yml
├── preprocessing/
│   ├── __init__.py
│   ├── genomic_preprocessor.py
│   └── sequence_processor.py
├── modeling/
│   ├── __init__.py
│   ├── custom_dataloader.py
│   ├── device.py
│   ├── model.py
│   └── train.py
├── reference/
│   └── .gitkeep
├── runs/
│   └── .gitkeep
├── tests/
│   ├── test_config.py
│   ├── test_device.py
│   ├── test_evaluation_metrics.py
│   ├── test_experiment_pipeline.py
│   ├── test_frozen_backbone.py
│   ├── test_genomic_preprocessing.py
│   ├── test_grid_search.py
│   ├── test_main.py
│   ├── test_model.py
│   ├── test_paths.py
│   ├── test_sequence_processing.py
│   ├── test_splits.py
│   └── test_torch_compatability.py
├── paths.py
├── main.py
├── experiment_pipeline.py
├── grid_search.py
├── frozen_backbone.py
├── splits.py
├── config.py
├── config.json
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── Makefile
├── pytest.ini
├── .gitignore
└── README.md
```

The `preprocessing/` package contains genomic interval processing and DNA sequence preparation. The `modeling/` package contains the CNN, dataset implementation, training logic, and device selection.

The `splits.py` module handles chromosome extraction from FASTA headers, chromosome-based assignment of sequences to training, validation, and test datasets, and checks for chromosome overlap between splits.

The `tests/` directory contains automated unit and integration tests for the project's modules and experiment workflows, including dedicated tests for chromosome-based dataset splitting in `test_splits.py`.

The `reference/` directory is used for the hg38 reference genome. The `runs/` directory stores generated datasets, model checkpoints, plots, configuration snapshots, and experiment records. These generated files are excluded from version control.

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

**Note:** `make clean-all` removes generated contents of `runs/` while preserving its `.gitkeep` placeholder. Original input data and the reference genome are preserved.

## Current Development Status

The project has completed its initial implementation, including genomic preprocessing, CNN model training, multiple experiment workflows, Docker support, and automated testing.

### Completed

- Genomic preprocessing and negative sample generation.
- DNA sequence extraction, filtering, trimming, and one-hot encoding.
- 1D CNN model implementation using PyTorch.
- Standard, cross-tissue, grid-search, and frozen-backbone experiments.
- Configurable experiment settings and JSON configuration support.
- Project-relative path configuration.
- Random seed control for reproducibility.
- Automatic device selection for CPU, NVIDIA CUDA, and Apple MPS.
- Docker environment configuration for running experiments and tests.
- GitHub Actions workflows for automated testing across Linux and macOS.
- Multi-architecture Docker image publishing for Linux AMD64 and ARM64.
- Automated unit and integration tests covering the project's major modules and workflows.
- **96% overall line coverage across 190 passing tests.**
- Chromosome-based dataset splitting to prevent genomic data leakage between training, validation, and test datasets.
- Validation of chromosome assignments to ensure no overlap between dataset splits.
- Automated tests covering chromosome extraction, dataset assignment, and split-overlap detection.
- Model checkpoint saving and loading, including best and last checkpoints.
- Checkpoint metadata and manifest management.
- Independent evaluation of saved model checkpoints.
- JSON evaluation reports containing loss, accuracy, precision, recall, specificity, F1-score, MCC, and confusion matrices.
- Validation-based model checkpoint selection using validation accuracy.
- Held-out test evaluation after training using the selected best checkpoint.
- Chromosome-based validation splitting for the cross-tissue Experiment 5.
- Updated standard, grid-search, and frozen-backbone workflows to keep test performance out of checkpoint selection.
- Specificity calculation to measure the model's ability to correctly identify inaccessible genomic regions.

## Notes

- Generated genomic files, model checkpoints, training logs, and experiment outputs are excluded from version control.
- BEDTools must be installed separately when running locally; Docker installs it inside the container.
- The reference genome and BED input files must be downloaded separately.
- Reproducibility and cross-platform compatibility remain ongoing development goals.
- Dataset splitting is performed by chromosome rather than randomly assigning individual genomic sequences. Validation and test chromosomes are configurable through `config.json`.