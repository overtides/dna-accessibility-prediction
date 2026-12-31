# grid_search.py
# Run a grid search over CNN hyperparameters.

import torch
from torch.utils.data import DataLoader

from modeling.model import Net
from modeling.train import Train
from modeling.custom_dataloader import SequenceDataset

import argparse
import random
import numpy as np

from modeling.device import get_device
from config import save_config, save_run_record
from paths import RUNS_DIR

from preprocessing.sequence_processor import SequenceProcessor

from config import load_config
from splits import get_chromosomes, split_by_chromosome, check_no_chromosome_overlap
from paths import resolve_path

def set_seed(seed):
    if seed is None:
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

def grid_search(pos_file="runs/final_pos.fa", neg_file="runs/final_neg.fa", config_path=None):
    cfg = load_config(config_path)

    base_exp = cfg.experiments[0]
    epochs = base_exp.epochs
    patience = base_exp.patience

    output_dir = RUNS_DIR / "grid_search"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output_dir / "config_used.json")
    pos_file = resolve_path(pos_file)
    neg_file = resolve_path(neg_file)

    seq_processor = SequenceProcessor()
    seq_len = seq_processor.calculate_length([pos_file, neg_file])

    # Grid for hyperparameters
    learning_rates = [0.001, 0.003]
    batch_sizes = [32, 64]
    kernel_sizes = [3, 5, 7]

    dataset = SequenceDataset(pos_file=pos_file, neg_file=neg_file)

    chroms = get_chromosomes(pos_file) + get_chromosomes(neg_file)

    if len(chroms) != len(dataset):
        raise ValueError(f"Chromosome list ({len(chroms)}) does not match dataset size ({len(dataset)})")

    train_dataset, validation_dataset, test_dataset = split_by_chromosome(dataset, chroms, set(cfg.split.val_chroms), set(cfg.split.test_chroms))

    check_no_chromosome_overlap(chroms, train_dataset, validation_dataset, test_dataset)
    device = get_device()
    set_seed(cfg.seed)

    run_index = 0

    best_val_acc = float("-inf")
    best_trainer = None
    best_config = None

    best_history = None
    best_run_index = None

    for lr in learning_rates:
        for bs in batch_sizes:
            for ks in kernel_sizes:
                set_seed(cfg.seed)

                generator = torch.Generator()

                if cfg.seed is not None:
                    generator.manual_seed(cfg.seed)

                else:
                    generator.seed()

                run_name = f"lr_{lr}_bs_{bs}_ks_{ks}"
                print(f"\n * * * * Grid Search Run: {run_name} * * * *")

                train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, num_workers=4, generator=generator)
                validation_loader = DataLoader(validation_dataset, batch_size=bs, shuffle=False, num_workers=4)

                model = Net(seq_len=seq_len, kernel_size=ks)
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                exp_name = f"grid_search/{run_name}"

                trainer = Train(model=model, train_loader=train_loader, val_loader=validation_loader, optimizer=optimizer, num_epochs=epochs, device=device, exp_name=exp_name, patience=patience,)
                
                example_input = torch.zeros(1, 4, seq_len).to(device)
                trainer.writer.add_graph(trainer.model, example_input)

                history = []

                for epoch in range(trainer.num_epochs):
                    train_loss, train_acc = trainer.train_epoch(epoch)
                    val_loss, val_acc = trainer.val_epoch(epoch)

                    history.append({
                        "epoch": epoch + 1,
                        "train_loss": train_loss,
                        "train_acc": train_acc,
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                    })

                    trainer.save_best_model(
                        val_acc,
                        epoch,
                        exp_name=exp_name,
                        metrics={
                            "train_loss": train_loss,
                            "train_acc": train_acc,
                            "val_loss": val_loss,
                            "val_acc": val_acc,
                        },
                    )

                    print(
                        f"Epoch {epoch + 1}/{trainer.num_epochs}: "
                        f"Train loss: {train_loss:.4f}, "
                        f"Train acc: {train_acc:.4f} | "
                        f"Validation loss: {val_loss:.4f}, "
                        f"Validation acc: {val_acc:.4f}"
                    )

                    if trainer.early_stopping(val_loss):
                        break

                # Generate training and validation graphs.
                trainer.graph_metrics(exp_name=run_name)
                trainer.graph_f1(exp_name=run_name)

                test_loader = DataLoader(
                    test_dataset,
                    batch_size=bs,
                    shuffle=False,
                    num_workers=4,
                )

                trainer.plot_best_confusion_matrix(
                    test_loader,
                    exp_name=exp_name,
                )

                # Save this configuration's training results.
                run_index += 1

                save_run_record(
                    trainer.exp_dir / "results.json",
                    cfg,
                    run_index,
                    exp_name,
                    history,
                    extra={
                        "learning_rate": lr,
                        "batch_size": bs,
                        "kernel_size": ks,
                        "seq_len": seq_len,
                        "grid_search": True,
                    },
                )

                # Select the best configuration using validation accuracy.
                if trainer.best_acc > best_val_acc:
                    if best_trainer is not None:
                        best_trainer.writer.close()

                    best_val_acc = trainer.best_acc
                    best_trainer = trainer

                    best_config = {
                        "name": run_name,
                        "learning_rate": lr,
                        "batch_size": bs,
                        "kernel_size": ks,
                    }

                    best_history = history.copy()
                    best_run_index = run_index

                else:
                    trainer.writer.close()

    # Evaluate only the best configuration on the held-out test set.
    if best_trainer is None:
        raise RuntimeError("Grid search did not produce a valid model.")

    print("\n========== Best Grid Search Configuration ==========")
    print(best_config)
    print(f"Best validation accuracy: {best_val_acc:.4f}")

    test_loader = DataLoader(
        test_dataset,
        batch_size=best_config["batch_size"],
        shuffle=False,
        num_workers=4,
    )

    # Load and evaluate the best checkpoint.
    best_trainer.plot_best_confusion_matrix(
        test_loader,
        exp_name=f"grid_search/{best_config['name']}",
    )

    test_loss, test_acc = best_trainer.test_model(test_loader)

    print(f"Final test loss: {test_loss:.4f}")
    print(f"Final test accuracy: {test_acc:.4f}")

    save_run_record(
        best_trainer.exp_dir / "results.json",
        cfg,
        best_run_index,
        f"grid_search/{best_config['name']}",
        best_history,
        extra={
            **best_config,
            "seq_len": seq_len,
            "grid_search": True,
            "selected_by": "validation_accuracy",
            "final_test_loss": test_loss,
            "final_test_acc": test_acc,
        },
    )

    best_trainer.writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    grid_search(config_path=args.config)