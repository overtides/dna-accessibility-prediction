# grid_search.py
# Run a grid search over CNN hyperparameters.

import torch

from torch.utils.data import DataLoader, random_split

from modeling.model import Net
from modeling.train import Train
from modeling.custom_dataloader import SequenceDataset

from preprocessing.sequence_processor import SequenceProcessor

from paths import resolve_path


def grid_search(pos_file="runs/final_pos.fa", neg_file="runs/final_neg.fa"):
    pos_file = resolve_path(pos_file)
    neg_file = resolve_path(neg_file)

    seq_processor = SequenceProcessor()
    seq_len = seq_processor.calculate_length([pos_file, neg_file])

    # Grid for hyperparameters
    learning_rates = [0.001, 0.01]
    batch_sizes = [32, 64]
    kernel_sizes = [5, 8]

    # Load dataset.
    dataset = SequenceDataset(pos_file=pos_file, neg_file=neg_file)
    total_length = len(dataset)

    # Split dataset: 70/15/15
    train_length = int(0.7 * total_length)
    validation_length = int(0.15 * total_length)
    test_length = total_length - train_length - validation_length

    split_sizes = [train_length, validation_length, test_length]

    # Randomly shuffle and split non-overlapping training subsets
    splits = random_split(dataset, split_sizes)
    train_dataset = splits[0]
    validation_dataset = splits[1]
    test_dataset = splits[2]

    device = torch.device("cpu")

    # Iterate through different combinations
    for lr in learning_rates:
        for bs in batch_sizes:
            for ks in kernel_sizes:
                run_name = f"lr_{lr}_bs_{bs}_ks_{ks}"
                print(f"\n * * * * Grid Search Run: {run_name} * * * *")

                # Create dataloaders
                train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, num_workers=4)
                validation_loader = DataLoader(validation_dataset, batch_size=bs, shuffle=False, num_workers=4)
                test_loader = DataLoader(test_dataset, batch_size=bs, shuffle=False, num_workers=4)

                # Build model
                model = Net(seq_len=seq_len, kernel_size=ks)

                optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                # Store TensorBoard logs under the project runs directory.
                exp_name = f"grid_search/{run_name}"

                trainer = Train(model=model, train_loader=train_loader, val_loader=validation_loader, optimizer=optimizer, num_epochs=5, device=device, exp_name=exp_name)
                
                # Log model graph
                example_input = torch.zeros(1, 4, seq_len).to(device)
                trainer.writer.add_graph(trainer.model, example_input)

                # Training loop
                for epoch in range(trainer.num_epochs):
                    train_loss, train_acc = trainer.train_epoch(epoch)
                    val_loss, val_acc = trainer.val_epoch(epoch)
                    test_loss, test_acc = trainer.test_model(test_loader)

                    trainer.writer.add_scalar("Loss/test", test_loss, epoch)
                    trainer.writer.add_scalar("Acc/test", test_acc, epoch)

                    trainer.save_best_model(test_acc, epoch, exp_name=run_name)

                    trainer.plot_confusion_matrix(test_loader, exp_name=run_name, epoch=epoch)

                    print(f"Epoch {epoch + 1}/{trainer.num_epochs}:"
                          f"Train loss: {train_loss:.4f}, Train acc: {train_acc:.4f} | "
                          f"Validation loss: {val_loss:.4f}, Validation acc: {val_acc:.4f} | "
                          f"Test loss: {test_loss:.4f}, Test acc: {test_acc:.4f}")
                
                trainer.graph_metrics()
                    
                # Log final metrics to HParams
                hparam_dict = {"learning_rate": lr, "batch_size": bs, "kernel_size": ks}
                metric_dict = {"hparam/final_test_acc": test_acc, "hparam/final_test_loss": test_loss, "hparam/final_val_acc": val_acc}

                trainer.writer.add_hparams(hparam_dict, metric_dict)
                trainer.writer.close()

                print(f"Run {run_name} complete. Final test accuracy: {test_acc:.4f}")

if __name__ == "__main__":
    grid_search()