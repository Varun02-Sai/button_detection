"""
Training pipeline for the Button Defect Classifier.

Advanced features:
    - Hybrid model (CNN + geometric features)
    - Label smoothing for better calibration
    - Class-weighted CrossEntropy for imbalance handling
    - Gradient clipping for stability
    - ReduceLROnPlateau + early stopping
    - Comprehensive test evaluation with confusion matrix
    - Saves best model by validation accuracy

Usage:
    python -m src.train
"""
import os
import sys
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR, MODEL_DIR,
    BEST_MODEL_PATH, TRAINING_LOG_PATH,
    DEVICE, BATCH_SIZE, NUM_EPOCHS,
    LEARNING_RATE, WEIGHT_DECAY,
    EARLY_STOP_PATIENCE, LR_SCHEDULER_PATIENCE, LR_SCHEDULER_FACTOR,
    LABEL_SMOOTHING, CLASS_NAMES,
)
from src.model import ButtonClassifier
from src.dataset import ButtonDataset, get_train_transforms, get_eval_transforms


def compute_class_weights(dataset: ButtonDataset, device) -> torch.Tensor:
    """Computes inverse-frequency class weights."""
    dist = dataset.get_class_distribution()
    total = sum(dist.values())
    weights = []
    for class_name in CLASS_NAMES:
        count = dist[class_name]
        weight = total / (len(CLASS_NAMES) * count) if count > 0 else 1.0
        weights.append(weight)
    return torch.tensor(weights, dtype=torch.float32).to(device)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Trains one epoch. Returns (loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        images, geo_features, labels = batch
        images = images.to(device)
        geo_features = geo_features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images, geo_features)
        loss = criterion(outputs, labels)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluates model. Returns (loss, accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        images, geo_features, labels = batch
        images = images.to(device)
        geo_features = geo_features.to(device)
        labels = labels.to(device)

        outputs = model(images, geo_features)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, 100.0 * correct / total


def main():
    print("=" * 70)
    print("  Button Defect Detection - Advanced Training Pipeline")
    print("=" * 70)
    print(f"  Device: {DEVICE}")
    print(f"  Epochs: {NUM_EPOCHS} | Batch: {BATCH_SIZE} | LR: {LEARNING_RATE}")
    print(f"  Label Smoothing: {LABEL_SMOOTHING}")
    print("=" * 70)

    # -- Datasets --
    print("\nLoading datasets...")
    train_dataset = ButtonDataset(
        TRAIN_DIR, transform=get_train_transforms(),
        apply_crop=True, return_features=True
    )
    val_dataset = ButtonDataset(
        VAL_DIR, transform=get_eval_transforms(),
        apply_crop=True, return_features=True
    )

    print(f"  Train: {train_dataset.get_class_distribution()}")
    print(f"  Val:   {val_dataset.get_class_distribution()}")

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=(DEVICE.type == 'cuda'), drop_last=False
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=(DEVICE.type == 'cuda')
    )

    # -- Model --
    print("\nBuilding hybrid model...")
    model = ButtonClassifier(pretrained=True).to(DEVICE)
    total_params, trainable_params = model.count_parameters()
    print(f"  Total params:     {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    print(f"  Frozen params:    {total_params - trainable_params:,}")

    # -- Loss + Optimizer --
    class_weights = compute_class_weights(train_dataset, DEVICE)
    print(f"  Class weights:    {class_weights.cpu().tolist()}")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=LABEL_SMOOTHING
    )
    optimizer = AdamW(
        model.get_trainable_params(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', patience=LR_SCHEDULER_PATIENCE,
        factor=LR_SCHEDULER_FACTOR
    )

    # -- Training Loop --
    os.makedirs(MODEL_DIR, exist_ok=True)

    best_val_acc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}

    print(f"\nTraining started...\n")
    header = f"{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>10} | {'Val Acc':>9} | {'LR':>10} | {'Status':>8}"
    print(header)
    print("-" * len(header))

    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        current_lr = optimizer.param_groups[0]['lr']
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        status = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            status = "BEST"
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                status = "STOP"
            elif patience_counter >= EARLY_STOP_PATIENCE - 2:
                status = "WARN"

        print(
            f"  {epoch:>4} | {train_loss:>10.4f} | {train_acc:>8.2f}% | "
            f"{val_loss:>10.4f} | {val_acc:>8.2f}% | {current_lr:>10.6f} | {status}"
        )

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed:.1f}s")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {BEST_MODEL_PATH}")

    with open(TRAINING_LOG_PATH, "w") as f:
        json.dump(history, f, indent=2)

    # -- Test Evaluation --
    print("\n" + "=" * 70)
    print("  Final Test Set Evaluation")
    print("=" * 70)

    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=True))

    test_dataset = ButtonDataset(
        TEST_DIR, transform=get_eval_transforms(),
        apply_crop=True, return_features=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=(DEVICE.type == 'cuda')
    )
    print(f"  Test: {test_dataset.get_class_distribution()}")

    test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)
    print(f"\n  Test Loss:     {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.2f}%")

    print_detailed_metrics(model, test_loader, DEVICE)


@torch.no_grad()
def print_detailed_metrics(model, loader, device):
    """Prints confusion matrix, precision, recall, F1."""
    model.eval()
    all_preds = []
    all_labels = []

    for batch in loader:
        images, geo_features, labels = batch
        images = images.to(device)
        geo_features = geo_features.to(device)
        outputs = model(images, geo_features)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().tolist())
        all_labels.extend(labels.tolist())

    from sklearn.metrics import classification_report, confusion_matrix

    print("\n  Classification Report:")
    report = classification_report(
        all_labels, all_preds,
        target_names=CLASS_NAMES, digits=4
    )
    for line in report.split('\n'):
        print(f"  {line}")

    print("\n  Confusion Matrix:")
    cm = confusion_matrix(all_labels, all_preds)
    print(f"  {'':>15} {'Pred Defect':>12} {'Pred Good':>12}")
    print(f"  {'True Defect':>15} {cm[0][0]:>12} {cm[0][1]:>12}")
    print(f"  {'True Good':>15} {cm[1][0]:>12} {cm[1][1]:>12}")


if __name__ == "__main__":
    main()
