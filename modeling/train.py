# train.py
# Trains and evaluates the CNN model, logs performance metrics, generates plots, and saves model checkpoints.

import torch
import torch.nn as nn

import json

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_score, recall_score, f1_score, matthews_corrcoef

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.tensorboard import SummaryWriter

from modeling.checkpoints import BEST_NAME, LAST_NAME, load_checkpoint, save_checkpoint, update_manifest
from modeling.device import get_device
from paths import RUNS_DIR, resolve_path


class Train:
    def __init__(self, model, train_loader, val_loader, optimizer, num_epochs, device=None, exp_name="Experiment", patience=5):
        if device is None:
            device = get_device()

        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.num_epochs = num_epochs
        self.device = device

        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        self.val_f1_scores = []

        # Reuse the experiment directory for all outputs.
        self.exp_name = exp_name
        self.exp_dir = resolve_path(RUNS_DIR / exp_name)
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        # Store TensorBoard logs in the experiment directory.
        self.writer = SummaryWriter(log_dir=str(self.exp_dir))

        # Checkpoint tracking.
        self.checkpoint_dir = self.exp_dir / "checkpoints"
        self.best_acc = float("-inf")
        self.best_model = None
        self.last_model = None

        # Early stopping
        self.patience = patience
        self.epochs_without_improvement = 0
        self.min_delta = 0.001
        self.best_val_loss = float("inf")

    # Compute loss and accuracy for a single epoch
    def compute_epoch(self, data_loader, train=True):
        if train:
            self.model.train()
        else:
            self.model.eval()

        loss_fn = nn.BCEWithLogitsLoss()

        running_loss = 0.0
        correct = 0
        total = 0

        with torch.set_grad_enabled(train):
            for seq, labels in data_loader:
                seq = seq.float().to(self.device)
                labels = labels.float().to(self.device)

                output = self.model(seq)
                output = output.squeeze(1)
                loss = loss_fn(output, labels)

                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                running_loss += loss.item() * seq.size(0)

                probabilities = torch.sigmoid(output)
                predictions = (probabilities >= 0.5).float()
                correct += (predictions == labels).sum().item()
                total += labels.size(0)

        epoch_loss = running_loss / total
        epoch_accuracy = correct / total

        return epoch_loss, epoch_accuracy

    def compute_f1(self, data_loader):
        all_labels = []
        all_preds = []

        self.model.eval()

        with torch.no_grad():
            for seq, labels in data_loader:
                seq = seq.float().to(self.device)
                output = self.model(seq).squeeze(1)

                preds = (output >= 0).int()

                all_labels.extend(labels.int().tolist())
                all_preds.extend(preds.cpu().tolist())

        return f1_score(all_labels, all_preds, zero_division=0)

    # Trains an epoch and stores its metrics
    def train_epoch(self, epoch):
        loss, acc = self.compute_epoch(self.train_loader, train=True)

        self.train_losses.append(loss)
        self.train_accuracies.append(acc)

        self.writer.add_scalar("Loss/train", loss, epoch)

        return loss, acc
    
    # Evaluate model on validation data.
    def val_epoch(self, epoch):
        if self.val_loader is None:
            return None, None
        
        loss, acc = self.compute_epoch(self.val_loader, train=False)
        f1 = self.compute_f1(self.val_loader)
        self.val_f1_scores.append(f1)

        self.val_losses.append(loss)
        self.val_accuracies.append(acc)

        self.writer.add_scalar("Loss/val", loss, epoch)
        self.writer.add_scalar("Accuracy/val", acc, epoch)
        self.writer.add_scalar("F1/val", f1, epoch)

        return loss, acc

    # Evaluate model on test data.
    def test_model(self, test_loader):
        return self.compute_epoch(test_loader, train=False)

    # Plot and save training and validation metrics.
    def graph_metrics(self, exp_name="Experiment", epoch=None):
        num_epochs = len(self.train_losses)
        epochs = range(1, num_epochs + 1)

        plt.figure(figsize=(12,5))

        plt.subplot(1,2,1)
        plt.plot(epochs, self.train_losses, label="Train Loss", marker='o')

        if self.val_losses:
            plt.plot(epochs, self.val_losses, label="Val Loss", marker='o')

        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"{exp_name} - Loss")
        plt.legend()
        plt.grid(True)

        plt.subplot(1,2,2)
        plt.plot(epochs, self.train_accuracies, label="Train Acc", marker='o')

        if self.val_accuracies:
            plt.plot(epochs, self.val_accuracies, label="Val Acc", marker='o')

        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title(f"{exp_name} - Accuracy")
        plt.legend()
        plt.grid(True)

        plt.tight_layout()

        output_file = self.exp_dir / "metrics.png"
        plt.savefig(output_file)
        plt.close()

    # Plot and save validation F1 score across epochs.
    def graph_f1(self, exp_name="Experiment", epoch=None):
        if not self.val_f1_scores:
            return

        epochs = range(1, len(self.val_f1_scores) + 1)

        plt.figure(figsize=(8, 5))
        plt.plot(epochs, self.val_f1_scores, label="Validation F1", marker="o")

        plt.ylim(0, 1)
        plt.xticks(list(epochs))
        plt.xlabel("Epoch")
        plt.ylabel("F1 Score")
        plt.title(f"{exp_name} - Validation F1 Score")
        plt.legend()
        plt.grid(True)

        output_file = self.exp_dir / "f1_score.png"
        plt.savefig(output_file)
        plt.close()

    # Compute and plot the confusion matrix.
    def plot_confusion_matrix(self, test_loader, exp_name="Experiment", epoch=0):
        all_labels = []
        all_preds = []

        self.model.eval()

        with torch.no_grad():
            for seq, labels in test_loader:
                seq = seq.float().to(self.device)
                labels = labels.to(self.device)

                output = self.model(seq).squeeze(1)

                # Converts probabilities to binary predictions
                preds = (output >= 0).int()

                all_labels.extend(labels.int().tolist())
                all_preds.extend(preds.tolist())

        cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0,1])

        fig, ax = plt.subplots()
        disp.plot(cmap=plt.cm.Blues, ax=ax)
        ax.set_title(f"{exp_name} Confusion Matrix")

        # Save confusion matrix in the experiment directory.
        output_file = self.exp_dir / "confusion_matrix.png"

        fig.savefig(output_file)

        self.writer.add_figure("Confusion Matrix", fig, global_step=epoch)

        plt.close(fig)

        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)


        if tn + fp:
            specificity = tn / (tn + fp)
        else:
            specificity = 0.0

        mcc = matthews_corrcoef(all_labels, all_preds)
        evaluation_metrics = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "confusion_matrix": cm.tolist(),
            "specificity": specificity,
        }

        metrics_file = self.exp_dir / "evaluation_metrics.json"

        with metrics_file.open("w") as f:
            json.dump(evaluation_metrics, f, indent=4)

        print(f"Precision: {precision:.4f} || Recall: {recall:.4f} || F1: {f1:.4f} || Specificity: {specificity:.4f} || MCC: {mcc:.4f}")

        # Log TensorBoard scalars
        self.writer.add_scalar("Metrics/Precision", precision, epoch)
        self.writer.add_scalar("Metric/Recall", recall, epoch)
        self.writer.add_scalar("Metrics/F1", f1, epoch)
        self.writer.add_scalar("Metrics/MCC", mcc, epoch)
        self.writer.add_scalar("Metrics/Specificity", specificity, epoch)

        return precision, recall, f1, mcc

        # Plot the confusion matrix using the best saved checkpoint.
    def plot_best_confusion_matrix(self, test_loader, exp_name="Experiment"):
        checkpoint = load_checkpoint(self.checkpoint_dir / BEST_NAME,device=self.device,)

        self.model.load_state_dict(checkpoint["model_state_dict"])

        return self.plot_confusion_matrix(
            test_loader,
            exp_name=exp_name,
            epoch=checkpoint["epoch"],
        )
    
    # Save the best-performing model checkpoint.
    def save_best_model(self, val_acc, epoch, exp_name="Experiment", metrics=None):
        checkpoint_metrics = {"val_acc": val_acc}

        if metrics is not None:
            checkpoint_metrics.update(metrics)

        metrics = checkpoint_metrics

        self.last_model = save_checkpoint(
            self.checkpoint_dir / LAST_NAME, self.model, epoch + 1,
            metrics=metrics, optimizer=self.optimizer, exp_name=self.exp_name,)

        update_manifest(self.checkpoint_dir, "last", self.last_model, epoch + 1, metrics)

        if val_acc > self.best_acc:
            self.best_acc = val_acc

            self.best_model = save_checkpoint(
                self.checkpoint_dir / BEST_NAME, self.model, epoch + 1,
                metrics=metrics, exp_name=self.exp_name,
            )
            update_manifest(self.checkpoint_dir, "best", self.best_model, epoch + 1, metrics)

            print(f"New best model saved: {self.best_model} (epoch {epoch + 1}, val_acc: {val_acc:.4f})")

    def early_stopping(self, val_loss):
        if not hasattr(self, "best_val_loss"):
            self.best_val_loss = float("inf")

        if val_loss < self.best_val_loss - self.min_delta:
            self.best_val_loss = val_loss
            self.epochs_without_improvement = 0
            return False

        self.epochs_without_improvement += 1

        print(
            f"No validation loss improvement: "
            f"{self.epochs_without_improvement}/{self.patience}"
        )

        if self.epochs_without_improvement >= self.patience:
            print("Early stopping triggered!")
            return True

        return False