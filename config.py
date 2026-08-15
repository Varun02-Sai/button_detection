"""
Central configuration for the Button Defect Detection system.
All paths, hyperparameters, and constants in one place.
"""
import os
import torch

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Raw data (mentor's labeled folders)
RAW_GOOD_DIR = os.path.join(PROJECT_ROOT, "good")
RAW_DEFECT_DIR = os.path.join(PROJECT_ROOT, "defect")

# Processed dataset (created by prepare_data.py)
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")
TEST_DIR = os.path.join(DATASET_DIR, "test")

# Model outputs
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "button_classifier_best.pth")
TRAINING_LOG_PATH = os.path.join(MODEL_DIR, "training_log.json")

# ──────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ──────────────────────────────────────────────
# Image
# ──────────────────────────────────────────────
IMAGE_SIZE = 224  # ResNet18 input size
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ──────────────────────────────────────────────
# Data Split
# ──────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# ──────────────────────────────────────────────
# Training Hyperparameters
# ──────────────────────────────────────────────
BATCH_SIZE = 16
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 100
LR_SCHEDULER_PATIENCE = 4
LR_SCHEDULER_FACTOR = 0.5
LABEL_SMOOTHING = 0.1  # Smoothed labels for better calibration

# Fine-tune layer3, layer4 + classifier head
# Freeze: conv1(0), bn1(1), relu(2), maxpool(3), layer1(4), layer2(5)
FREEZE_UNTIL_LAYER = 6

# ──────────────────────────────────────────────
# Class Labels
# ──────────────────────────────────────────────
CLASS_NAMES = ["defect", "good"]  # Index 0 = defect, Index 1 = good
NUM_CLASSES = 2

# ──────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.5
TTA_ENABLED = True  # Test-Time Augmentation
TTA_NUM_AUGMENTS = 5  # Number of augmented versions to average
