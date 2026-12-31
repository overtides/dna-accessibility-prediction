# Class Diagram

The class diagram shows the main classes and their relationships. Checkpoint handling, evaluation, and device selection are represented as utility modules.

```mermaid
classDiagram
    class ExperimentPipeline {
        +prepare_data()
    }

    class GenomicPreprocessor {
        +extract_positive_sequences()
        +generate_negative_sequences()
    }

    class SequenceProcessor {
        +trim_and_filter()
    }

    class SequenceDataset {
        +__len__()
        +__getitem__()
    }

    class DataLoader {
        +batch_size
    }

    class Net {
        +forward()
    }

    class Train {
        +compute_epoch()
        +test_model()
        +plot_confusion_matrix()
        +plot_best_confusion_matrix()
    }

    class Config {
        +preprocessing
        +split
        +experiments
        +frozen
    }

    class PreprocessingConfig {
    }

    class SplitConfig {
    }

    class ModelConfig {
        +kernel_size
        +learning_rate
        +batch_size
        +epochs
        +patience
    }

    class FrozenBackboneConfig {
        +kernel_size
        +learning_rate
        +batch_size
        +epochs
    }

    class CheckpointUtilities {
        +save_checkpoint()
        +load_checkpoint()
    }

    class EvaluationUtilities {
        +calculate_metrics()
        +save_metrics()
    }

    class DeviceUtilities {
        +get_device()
    }

    ExperimentPipeline --> GenomicPreprocessor
    ExperimentPipeline --> SequenceProcessor
    ExperimentPipeline --> SequenceDataset

    SequenceDataset --> DataLoader : loaded by
    DataLoader --> Train : supplies batches

    Train --> Net : trains and evaluates
    Train --> CheckpointUtilities : saves and loads
    Train --> EvaluationUtilities : calculates metrics
    Train --> DeviceUtilities : selects device

    Config *-- PreprocessingConfig
    Config *-- SplitConfig
    Config *-- ModelConfig
    Config *-- FrozenBackboneConfig
```
