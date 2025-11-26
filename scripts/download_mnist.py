#!/usr/bin/env python3
"""Download MNIST dataset and save as NumPy files for C++ loading."""

import argparse
from pathlib import Path

import numpy as np
from torchvision.datasets import MNIST


def main() -> None:
    """Download MNIST and save as NumPy files for C++ loading.

    NumPy .npy format is easy to read in C++ and avoids PyTorch pickle issues.
    """
    parser = argparse.ArgumentParser(description="Download MNIST dataset")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent.parent / "data",
        help="Output directory for data files",
    )
    args = parser.parse_args()

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading MNIST dataset...")

    # Download datasets (raw data, no transforms)
    train_set = MNIST(str(args.output_dir), train=True, download=True)
    test_set = MNIST(str(args.output_dir), train=False, download=True)

    # Extract numpy arrays
    # data is uint8 [N, 28, 28], targets is int64 [N]
    train_images = train_set.data.numpy()  # np.ndarray
    train_labels = train_set.targets.numpy()
    test_images = test_set.data.numpy()
    test_labels = test_set.targets.numpy()

    print(f"Train images: {train_images.shape}, dtype: {train_images.dtype}")
    print(f"Train labels: {train_labels.shape}, dtype: {train_labels.dtype}")
    print(f"Test images: {test_images.shape}, dtype: {test_images.dtype}")
    print(f"Test labels: {test_labels.shape}, dtype: {test_labels.dtype}")

    # Save as raw binary files (simple format for C++)
    train_images_path = args.output_dir / "train_images.bin"
    train_labels_path = args.output_dir / "train_labels.bin"
    test_images_path = args.output_dir / "test_images.bin"
    test_labels_path = args.output_dir / "test_labels.bin"
    metadata_path = args.output_dir / "metadata.txt"

    # Save raw binary data
    train_images.astype(np.uint8).tofile(train_images_path)
    train_labels.astype(np.int64).tofile(train_labels_path)
    test_images.astype(np.uint8).tofile(test_images_path)
    test_labels.astype(np.int64).tofile(test_labels_path)

    # Save metadata
    with open(metadata_path, "w") as f:
        f.write(f"train_images_shape: {train_images.shape[0]} {train_images.shape[1]} {train_images.shape[2]}\n")
        f.write(f"train_labels_shape: {train_labels.shape[0]}\n")
        f.write(f"test_images_shape: {test_images.shape[0]} {test_images.shape[1]} {test_images.shape[2]}\n")
        f.write(f"test_labels_shape: {test_labels.shape[0]}\n")

    total_size = sum(p.stat().st_size for p in [train_images_path, train_labels_path, test_images_path, test_labels_path])

    print(f"\nSaved to: {args.output_dir}")
    print(f"Total size: {total_size / 1024 / 1024:.2f} MB")
    print("\nFiles created:")
    print(f"  {train_images_path}")
    print(f"  {train_labels_path}")
    print(f"  {test_images_path}")
    print(f"  {test_labels_path}")
    print(f"  {metadata_path}")


if __name__ == "__main__":
    main()
