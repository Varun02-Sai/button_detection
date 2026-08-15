"""
PyTorch Dataset for button defect detection — V2 (FIXED).

Previous version's mistake: BackgroundRandomize assumed gray background
from circular mask, which we removed.

This version:
- Heavy augmentation WITHOUT background masking dependency
- Strong color/lighting augmentation for generalization
- Geometric features extraction (no mask needed)
"""
import os
import random
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import torch

from config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, CLASS_NAMES
from src.crop import auto_crop_button, compute_shape_features


def get_train_transforms():
    """
    Heavy augmentation pipeline for training.
    Focuses on making the model robust to lighting, orientation, scale changes.
    No background randomization needed — we crop tightly around button now.
    """
    return T.Compose([
        T.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
        T.RandomCrop(IMAGE_SIZE),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=180),  # Buttons can be in any orientation
        T.RandomAffine(
            degrees=15,
            translate=(0.08, 0.08),
            scale=(0.85, 1.15),
            shear=8,
        ),
        T.RandomPerspective(distortion_scale=0.15, p=0.3),
        # Strong color augmentation (handles lighting/material variations)
        T.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.3,
            hue=0.1,
        ),
        T.RandomGrayscale(p=0.15),
        T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        T.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ])


def get_eval_transforms():
    """Clean transforms for validation and test."""
    return T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_tta_transforms():
    """
    Test-Time Augmentation transforms.
    Multiple views of the same image — predictions are averaged.
    """
    base = [
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    return [
        T.Compose(base),  # Original
        T.Compose([T.RandomHorizontalFlip(p=1.0)] + base),
        T.Compose([T.RandomVerticalFlip(p=1.0)] + base),
        T.Compose([T.RandomRotation(degrees=(90, 90))] + base),
        T.Compose([T.RandomRotation(degrees=(180, 180))] + base),
    ]


class ButtonDataset(Dataset):
    """
    Dataset that loads button images from:
        root/good/*.jpeg
        root/defect/*.jpeg

    Each image is auto-cropped (NO masking — edges preserved),
    then augmented (training) or cleanly transformed (eval).
    Also extracts geometric shape features for the hybrid model.
    """

    def __init__(self, root_dir: str, transform=None, apply_crop: bool = True,
                 return_features: bool = True):
        self.root_dir = root_dir
        self.transform = transform
        self.apply_crop = apply_crop
        self.return_features = return_features
        self.samples = []

        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in sorted(os.listdir(class_dir)):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    self.samples.append((os.path.join(class_dir, fname), class_idx))

        if len(self.samples) == 0:
            raise ValueError(
                f"No images found in {root_dir}. Expected subdirectories: {CLASS_NAMES}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filepath, label = self.samples[idx]
        img = Image.open(filepath).convert("RGB")

        if self.apply_crop:
            img = auto_crop_button(img)

        # Extract geometric features BEFORE augmentation
        geo_features = torch.zeros(5)
        if self.return_features:
            feat_dict = compute_shape_features(img)
            geo_features = torch.tensor([
                feat_dict['circularity'],
                feat_dict['solidity'],
                feat_dict['aspect_ratio'],
                feat_dict['extent'],
                feat_dict['edge_roughness'],
            ], dtype=torch.float32)

        if self.transform:
            img = self.transform(img)

        if self.return_features:
            return img, geo_features, label
        return img, label

    def get_class_distribution(self):
        """Returns a dict mapping class names to their sample counts."""
        counts = {name: 0 for name in CLASS_NAMES}
        for _, label in self.samples:
            counts[CLASS_NAMES[label]] += 1
        return counts
