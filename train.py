import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_score, recall_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
import os

# Trains, evaluates, and saves metrics for the CNN model
class Train:
    def __init__(self, model, train_loader, val_loader, optimizer, num_epochs, device=torch.device("cpu"), exp_name="Experiment"):
        # NN model
        self.model = model.to(device)

        # Dataloader for training data
        self.train_loader = train_loader

        # Dataloader for validation data
        self.val_loader = val_loader

        # Optimizer for training
        self.optimizer = optimizer

        # Number of epochs to train
        self.num_epochs = num_epochs

        # Uses CPU version of Torch
        self.device = device

        # Metric trackers for loss and accuracy per epoch
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []

        self.writer = SummaryWriter(log_dir=f"runs/{exp_name}")
        self.exp_name = exp_name

        # Checkpoint
        self.best_acc = 0.0
        self.best_model = None

    # Compute loss and accuracy for a single epoch
    def compute_epoch(self, data_loader, train=True):
        if train:
            # Sets model to training mode
            self.model.train()
        else:
            # Sets model to evaluation mode
            self.model.eval()

        # Uses BCE loss for binary classification
        loss_fn = nn.BCELoss()

        # Initializes metric variables
        running_loss = 0.0
        correct = 0
        total = 0

        # Enables (or disables) gradient computation based on training (or evaluation) mode
        with torch.set_grad_enabled(train):
            for seq, labels in data_loader:
                # Moves the batch to device
                seq = seq.float().to(self.device)
                labels = labels.float().to(self.device)

                # Forward pass
                output = self.model(seq)

                # Removes the extra dimension
                output = output.squeeze(1)
                loss = loss_fn(output, labels)

                # Backpropagation only happens during training mode
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                # Accumulates loss and computes accuracy
                running_loss += loss.item() * seq.size(0)

                # Outputs for binary classification
                predicted = (output >= 0.5).float()
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        # Computes average loss and accuracy for epoch
        epoch_loss = running_loss / total
        epoch_accuracy = correct / total
        return epoch_loss, epoch_accuracy

    # Trains an epoch and stores its metrics
    def train_epoch(self, epoch):
        loss, acc = self.compute_epoch(self.train_loader, train=True)
        self.train_losses.append(loss)
        self.train_accuracies.append(acc)

        # Log train loss
        self.writer.add_scalar("Loss/train", loss, epoch)
        return loss, acc
    
    # Evaluate model on validation data and stores its metrics
    def val_epoch(self, epoch):
        if self.val_loader is None:
            return None, None
        loss, acc = self.compute_epoch(self.val_loader, train=False)
        self.val_losses.append(loss)
        self.val_accuracies.append(acc)

        # Log value accuracy and loss
        self.writer.add_scalar("Loss/val", loss, epoch)
        self.writer.add_scalar("Accuracy/val", acc, epoch)
        return loss, acc

    # Evaluates model on test data
    def test_model(self, test_loader):
        # Computes test data's loss and accuracy
        return self.compute_epoch(test_loader, train=False)

    # Plots and saves training and validation loss and accuracy graphs
    def graph_metrics(self, exp_name="Experiment"):
        # Determines how many epochs have ran
        num_epochs = len(self.train_losses)

        # Creates list for x-axis labels
        epochs = range(1, num_epochs + 1)

        # Places two plots side-by-side
        plt.figure(figsize=(12,5))

        # Plots the training loss 
        plt.subplot(1,2,1)
        plt.plot(epochs, self.train_losses, label="Train Loss", marker='o')

        # Plots the validation loss
        if self.val_losses:
            # Checks if validation loss values are stored
            plt.plot(epochs, self.val_losses, label="Val Loss", marker='o')

        # X-axis: epochs
        plt.xlabel("Epoch")

        # Y-axis: losses
        plt.ylabel("Loss")

        # Sets graph title
        plt.title(f"{exp_name} - Loss")

        # Shows which line corresponds to training loss and validation loss
        plt.legend()

        # Adds a grid, to make it easier to read
        plt.grid(True)

        # Plots the accuracy
        plt.subplot(1,2,2)

        # Plots training accuracies
        plt.plot(epochs, self.train_accuracies, label="Train Acc", marker='o')

        # Plots validation accuracies
        if self.val_accuracies:
            plt.plot(epochs, self.val_accuracies, label="Val Acc", marker='o')

        # X-axis: epochs
        plt.xlabel("Epoch")

        # Y-axis: accuracy
        plt.ylabel("Accuracy")
        
        # Sets graph title
        plt.title(f"{exp_name} - Accuracy")

        # Shows which line corresponds to training loss and validation loss
        plt.legend()

        # Adds a grid, to make it easier to read
        plt.grid(True)

        # Adjusts spacing between subplots automatically
        plt.tight_layout()

        # Saves chart
        plt.savefig(f"{exp_name}_metrics.png")

        # Releases memory
        plt.close()

    # Computes and plots the confusion matrix for the model on test data
    def plot_confusion_matrix(self, test_loader, exp_name="Experiment", epoch=0):
        # Lists to store all the true and predicted labels for the entire test set
        all_labels = []
        all_preds = []

        # Sets model to evaluation mode, disabling dropout
        self.model.eval()

        # Disables gradient calculations, saving memory and speeds up computation
        with torch.no_grad():
            # Converts inputs to float 
            for seq, labels in test_loader:
                seq = seq.float().to(self.device)
                labels = labels.to(self.device)

                # Forward pass: computes model predictions
                output = self.model(seq).squeeze(1)

                # Converts probabilities to binary predictions
                # If output >= 0.5, predict class 1
                # If output  < 0.5, predict class 0
                preds = (output >= 0.5).int()

                # Stores predictions and true labels
                all_labels.extend(labels.int().tolist())
                all_preds.extend(preds.tolist())

        # Computes confusion matrix (2x2)
        cm = confusion_matrix(all_labels, all_preds)

        # Visualizes confusion matrix, setting class labels on axes
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0,1])

        # Plot confusion matrix
        fig, ax = plt.subplots()
        disp.plot(cmap=plt.cm.Blues, ax=ax)

        # Set confusion matrix's title
        ax.set_title(f"{exp_name} Confusion Matrix")

        # Saves matrix to file
        plt.savefig(f"{exp_name}_confusion_matrix.png")

        # Log figure to TensorBoard
        self.writer.add_figure("Confusion Matrix", fig, global_step=epoch)

        # Closes matrix to free memory
        plt.close()

        # Compute and log Precision and Recall
        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)

        print(f"Precision: {precision:.4f} || Recall: {recall:.4f}")

        # Log TensorBoard scalars
        self.writer.add_scalar("Metrics/Precision", precision, epoch)
        self.writer.add_scalar("Metric/Recall", recall, epoch)

        return precision, recall
    
    # "Save Best Model" feature
    def save_best_model(self, test_acc, epoch, exp_name="Experiment"):
        if test_acc > self.best_acc:
            # Better accuracy detected
            self.best_acc = test_acc

            # Delete old model
            if self.best_model and os.path.exists(self.best_model):
                os.remove(self.best_model)

            # Save new best model
            self.best_model = f"best_{exp_name}_epoch{epoch + 1}.pth"
            torch.save(self.model.state_dict(), self.best_model)
            print(f"New best model saved: {self.best_model} (acc: {test_acc:.4f})")