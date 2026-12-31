# Configuration

The project supports configuration through `config.json`, allowing experiment settings to be adjusted without modifying the training code.

The configuration loader validates supplied fields against the corresponding configuration dataclasses.

## Configuration Sections

| Section | Purpose |
|---|---|
| General | Random seed and data-loader worker count |
| Input datasets | BED files for standard and cross-cell-type experiments |
| Preprocessing | Reference genome, sequence limits, and balancing settings |
| Data splitting | Chromosomes assigned to validation and test sets |
| Model | CNN kernel size, learning rate, batch size, epochs, and patience |
| Frozen backbone | Pretrained experiment and frozen-workflow settings |

Configuration defaults are defined by the Python dataclasses. Values supplied in `config.json` override those defaults where supported.

## Input Data and Preprocessing

The configuration includes:

- Reference genome path, typically `reference/hg38.fa`.
- BED files identifying genomic regions.
- Limits for positive and negative sequence extraction.
- Dataset balancing settings.
- Separate BED inputs for the cross-cell-type workflow.

The reference genome and BED files must be downloaded separately. They are not included in the repository.

## Data Splitting

The standard workflow uses chromosome-based splitting to reduce overlap between training, validation, and test datasets.

The current configuration uses:

| Dataset | Chromosomes |
|---|---|
| Validation | `chr11`, `chr12`, `chr13` |
| Test | `chr8`, `chr9`, `chr10` |
| Training | Remaining eligible chromosomes |

The cross-cell-type workflow uses a separate held-out dataset for evaluation.

Always check the active configuration when reproducing an experiment.

## Model Configuration

`ModelConfig` includes:

| Parameter | Description |
|---|---|
| `kernel_size` | Width of the 1D convolution kernel |
| `learning_rate` | Optimizer learning rate |
| `batch_size` | Number of samples per batch |
| `epochs` | Maximum number of training epochs |
| `patience` | Early-stopping patience |

## Frozen-Backbone Configuration

The frozen-backbone configuration identifies:

- The pretrained experiment.
- The checkpoint used to initialize the model.
- The kernel size.
- The learning rate.
- The batch size.
- The maximum number of epochs.

`FrozenBackboneConfig` does not define a `patience` field. Patience belongs to `ModelConfig`.

## Reproducibility

The configuration supports a random seed to help make experiments reproducible.

Exact reproducibility may depend on the hardware and operations used.

Experiment outputs are saved under `runs/`, including checkpoints, TensorBoard logs, plots, and JSON result records.

For the complete list of accepted fields and exact defaults, refer to the configuration dataclasses and the checked-in `config.json`.