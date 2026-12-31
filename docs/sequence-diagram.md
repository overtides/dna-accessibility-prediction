# Sequence Diagram

The sequence diagram illustrates the training workflow, from configuration loading and genomic preprocessing through dataset preparation, model training, checkpoint saving, and final evaluation. It also shows the independent checkpoint evaluation path.

```mermaid
sequenceDiagram
    actor User
    participant Main as main.py
    participant Config
    participant Pipeline as ExperimentPipeline
    participant Pre as GenomicPreprocessor
    participant Seq as SequenceProcessor
    participant Dataset as SequenceDataset
    participant Split as splits.py
    participant Model as Net
    participant Trainer as Train
    participant Checkpoint as Checkpoint Utilities
    participant Eval as Evaluation

    User->>Main: Run training pipeline
    Main->>Config: Load configuration
    Config-->>Main: Return experiment settings

    Main->>Pipeline: Prepare experiment data
    Pipeline->>Pre: Generate positive and negative sequences
    Pre-->>Pipeline: Return FASTA sequences

    Pipeline->>Seq: trim_and_filter()
    Seq-->>Pipeline: Return processed sequences

    Pipeline->>Dataset: Create datasets
    Dataset-->>Pipeline: Return encoded samples

    Pipeline->>Split: Split by chromosome
    Split-->>Pipeline: Return train, validation and test sets
    Pipeline-->>Main: Return DataLoaders

    Main->>Model: Initialize CNN
    Main->>Trainer: Initialize trainer

    loop Each training epoch
        Trainer->>Model: Forward pass on training batches
        Trainer->>Trainer: compute_epoch(train_loader, train=True)
        Trainer->>Model: Forward pass on validation batches
        Trainer->>Trainer: compute_epoch(val_loader, train=False)

        alt Validation accuracy improves
            Trainer->>Checkpoint: Save best checkpoint
        end

        Trainer->>Trainer: Check validation loss and patience
        alt No validation loss improvement exceeds patience
            Trainer->>Trainer: Stop training early
        end
    end

    Trainer->>Checkpoint: Save last checkpoint
    Main->>Checkpoint: Load best checkpoint
    Main->>Eval: Evaluate best checkpoint on test set
    Eval->>Eval: Calculate loss and accuracy
    Main->>Eval: Generate confusion matrix and classification metrics
    Eval->>Eval: Save evaluation_metrics.json
    Main->>Main: Save results.json and plots

    opt Independent checkpoint evaluation
        User->>Eval: Run modeling/evaluate.py
        Eval->>Checkpoint: Load selected checkpoint
        Checkpoint-->>Eval: Return model state
        Eval->>Eval: Evaluate requested dataset split
    end
```
