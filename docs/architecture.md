# System Architecture

```mermaid
flowchart TD
    A[main.py] --> B[ExperimentPipeline]
    B --> C[GenomicPreprocessor]
    C --> D[Positive and Negative FASTA]
    D --> E[SequenceProcessor]
    E --> F[Trim and Filter Sequences]
    F --> G[SequenceDataset]
    G --> H[One-Hot Encoding]
    H --> I[Chromosome-Based Splitting]
    I --> J[DataLoaders]
    J --> K[1D CNN]
    K --> L[Training and Validation]
    L --> M[Checkpoints]
    L --> N[TensorBoard Logs]
    M --> O[Test Evaluation]
    O --> P[Evaluation Metrics]
    O --> Q[Plots and Result Reports]
```

## Main Components

| Component | Responsibility |
|---|---|
| `main.py` | Entry point for standard experiments |
| `ExperimentPipeline` | Coordinates data preparation and experiment execution |
| `GenomicPreprocessor` | Extracts positive sequences and generates negative sequences |
| `SequenceProcessor` | Trims and filters DNA sequences |
| `SequenceDataset` | Provides encoded sequence samples and labels |
| `splits.py` | Creates chromosome-based data splits |
| `Net` | Defines the 1D CNN architecture |
| `Train` | Handles training, validation, and test evaluation |
| `checkpoints.py` | Saves and loads model checkpoints |
| `modeling/evaluate.py` | Supports independent evaluation of saved checkpoints |

## Experiment Workflows

```mermaid
flowchart TD
    A[Configuration] --> B{Experiment Type}
    B --> C[Standard Training]
    B --> D[Frozen-Backbone Training]
    B --> E[Grid Search]
    C --> F[Prepare Data]
    D --> F
    E --> F
    F --> G[Train and Validate]
    G --> H[Save Checkpoints and Logs]
    H --> I[Evaluate Best Checkpoint]
    I --> J[Save Metrics and Plots]
```

The project supports standard training, frozen-backbone training, and grid search.

In the frozen-backbone workflow, a pretrained checkpoint is loaded and the backbone parameters are frozen according to the configured workflow.

## Training Behavior

The best checkpoint is selected based on validation accuracy. Early stopping independently monitors validation loss and the configured patience.

The selected checkpoint is used for final test evaluation.