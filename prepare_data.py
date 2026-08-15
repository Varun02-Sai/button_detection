"""
Data preparation script.

Splits good/ and defect/ into train (70%) / val (15%) / test (15%)
with stratified sampling for balanced class representation.

Usage:
    python prepare_data.py
"""
import os
import shutil
import random
from PIL import Image
from tqdm import tqdm

from config import (
    RAW_GOOD_DIR, RAW_DEFECT_DIR,
    DATASET_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR,
    TRAIN_RATIO, VAL_RATIO, RANDOM_SEED,
    CLASS_NAMES,
)


def collect_image_paths(directory):
    """Collects all image file paths from a directory."""
    extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    paths = []
    if not os.path.isdir(directory):
        return paths
    for fname in sorted(os.listdir(directory)):
        if fname.lower().endswith(extensions):
            paths.append(os.path.join(directory, fname))
    return paths


def split_data(paths, train_ratio, val_ratio, seed):
    """Stratified split into train/val/test."""
    random.seed(seed)
    shuffled = paths.copy()
    random.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return shuffled[:n_train], shuffled[n_train:n_train + n_val], shuffled[n_train + n_val:]


def save_images(paths, output_dir, class_name):
    """Copies images to output directory as JPEG."""
    class_dir = os.path.join(output_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)
    for path in tqdm(paths, desc=f"  {class_name}", unit="img"):
        fname = os.path.splitext(os.path.basename(path))[0] + ".jpeg"
        output_path = os.path.join(class_dir, fname)
        try:
            img = Image.open(path).convert("RGB")
            img.save(output_path, "JPEG", quality=95)
        except Exception as e:
            print(f"  WARNING: Skipping {path}: {e}")


def main():
    print("=" * 60)
    print("  Button Defect Detection - Data Preparation")
    print("=" * 60)

    good_paths = collect_image_paths(RAW_GOOD_DIR)
    defect_paths = collect_image_paths(RAW_DEFECT_DIR)

    print(f"\n  Source data:")
    print(f"    Good:   {len(good_paths)} images")
    print(f"    Defect: {len(defect_paths)} images")
    print(f"    Total:  {len(good_paths) + len(defect_paths)} images")

    good_train, good_val, good_test = split_data(good_paths, TRAIN_RATIO, VAL_RATIO, RANDOM_SEED)
    defect_train, defect_val, defect_test = split_data(defect_paths, TRAIN_RATIO, VAL_RATIO, RANDOM_SEED + 1)

    print(f"\n  Split (seed={RANDOM_SEED}):")
    print(f"    Train: {len(good_train)} good + {len(defect_train)} defect = {len(good_train) + len(defect_train)}")
    print(f"    Val:   {len(good_val)} good + {len(defect_val)} defect = {len(good_val) + len(defect_val)}")
    print(f"    Test:  {len(good_test)} good + {len(defect_test)} defect = {len(good_test) + len(defect_test)}")

    if os.path.exists(DATASET_DIR):
        shutil.rmtree(DATASET_DIR)

    print(f"\n  Saving to {DATASET_DIR}...")
    for split_dir, good_split, defect_split in [
        (TRAIN_DIR, good_train, defect_train),
        (VAL_DIR, good_val, defect_val),
        (TEST_DIR, good_test, defect_test),
    ]:
        split_name = os.path.basename(split_dir)
        print(f"\n  [{split_name.upper()}]")
        save_images(good_split, split_dir, "good")
        save_images(defect_split, split_dir, "defect")

    print(f"\n  Data preparation complete!")
    print(f"  Dataset saved to: {DATASET_DIR}")


if __name__ == "__main__":
    main()
