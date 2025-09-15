#!/usr/bin/env python3
import argparse  # For parsing command-line arguments
from pathlib import Path

import numpy as pd  # alias typo fix: pandas imported as pd below
import pandas as pd  # For handling CSV datasets
import numpy as np
import torch  # PyTorch main package
import torch.nn as nn  # Neural network modules
from torch.utils.data import DataLoader, TensorDataset  # For batching dataset
from torch.optim.adam import Adam  # Optimizer (Adam)

# For metrics & plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    accuracy_score,
)


# -------------------------------
# Model Definition: SensorFireClassifier
# -------------------------------
class SensorFireClassifier(nn.Module):
    def __init__(
        self, input_dim: int = 17, num_classes: int = 2, hidden_dims: list = [64, 32]
    ):
        """
        A simple feedforward neural network (MLP) for wildfire classification
        using sensor/tabular data (17 features → Fire/No Fire).
        """
        super(SensorFireClassifier, self).__init__()

        layers = []
        prev_dim = input_dim

        # Hidden layers (Linear → ReLU → Dropout)
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim

        # Final output layer → maps hidden features to class logits
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass: takes input features and produces logits."""
        return self.network(x)


# -------------------------------
# Dataset Loading Helper
# -------------------------------
def load_dataset(csv_path):
    """
    Loads a CSV file and prepares it as a PyTorch TensorDataset.
    """
    df = pd.read_csv(csv_path)
    features = df.drop(columns=["occured"]).values.astype("float32")
    labels = df["occured"].values.astype("int64")
    return TensorDataset(torch.tensor(features), torch.tensor(labels))


# -------------------------------
# Main Training & Evaluation Loop
# -------------------------------
def main(train_path, val_path, test_path, batch_size=16, epochs=5):
    # Load datasets
    train_dataset = load_dataset(train_path)
    val_dataset = load_dataset(val_path)
    test_dataset = load_dataset(test_path)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    # Build model
    input_dim = train_dataset.tensors[0].shape[1]
    model = SensorFireClassifier(input_dim=input_dim, num_classes=2)

    optimizer = Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # Class labels for readability
    class_names = ["No Fire", "Fire"]

    print("Starting training...\n")

    # -------------------------------
    # Training + Validation
    # -------------------------------
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / max(1, len(train_loader))

        # Validation accuracy each epoch
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                logits = model(batch_x)
                preds = torch.argmax(logits, dim=1)
                correct += (preds == batch_y).sum().item()
                total += batch_y.size(0)
        val_acc = correct / max(1, total)

        print(
            f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Validation Accuracy: {val_acc:.2f}"
        )

    # -------------------------------
    # Final Test Predictions + Metrics & Plots
    # -------------------------------
    print("\nEvaluating on test set...")
    model.eval()

    y_true, y_pred, y_prob = [], [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            logits = model(batch_x)  # [B, 2]
            probs = torch.softmax(logits, dim=1)[:, 1]  # P(class=1 = Fire)
            preds = torch.argmax(logits, dim=1)

            y_true.extend(batch_y.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            y_prob.extend(probs.cpu().numpy().tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)

    # Scalar metrics
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    print(f"\n=== Test Metrics (Sensor) ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"ROC-AUC : {auc:.4f}")
    print(
        "\nClassification report:\n",
        classification_report(y_true, y_pred, target_names=class_names),
    )

    # Ensure reports dir
    reports_dir = Path("./reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Sensor Model - Confusion Matrix")
    cm_path = reports_dir / "sensor_confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved: {cm_path}")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Sensor Model - ROC Curve")
    plt.legend(loc="lower right")
    roc_path = reports_dir / "sensor_roc_curve.png"
    plt.tight_layout()
    plt.savefig(roc_path, dpi=150)
    plt.close()
    print(f"Saved: {roc_path}")

    # Also print a compact summary of predictions
    readable_preds = [class_names[int(p)] for p in y_pred]
    fire_count = readable_preds.count("Fire")
    nofire_count = readable_preds.count("No Fire")
    print(
        f"\nTest Results: {len(readable_preds)} samples → Fire: {fire_count}, No Fire: {nofire_count}"
    )
    print("First 20 Predictions:", readable_preds[:20])


# -------------------------------
# Entry Point
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sensor Model Training/Testing")
    parser.add_argument(
        "--train",
        type=str,
        default="./preprocessed/train.csv",
        help="Path to train.csv",
    )
    parser.add_argument(
        "--val",
        type=str,
        default="./preprocessed/val.csv",
        help="Path to val.csv",
    )
    parser.add_argument(
        "--test",
        type=str,
        default="./preprocessed/test.csv",
        help="Path to test.csv",
    )
    parser.add_argument(
        "--epochs", type=int, default=5, help="Number of training epochs"
    )
    args = parser.parse_args()

    main(args.train, args.val, args.test, epochs=args.epochs)
