
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# Configuration
ROOT = Path(__file__).resolve().parent
MANIFESTS = ROOT / "manifests"

SEED = 42
IMAGE_SIZE = 256
BATCH_SIZE = 32
NUM_WORKERS = 2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASS_NAMES = {
    0: "Real",
    1: "AI-generated"
}

EXPECTED_COUNTS = {
    "train": 7632,
    "val": 1635,
    "test": 1636
}

EXPECTED_CLASS_COUNTS = {
    "train": {0: 4132, 1: 3500},
    "val": {0: 885, 1: 750},
    "test": {0: 886, 1: 750}
}


# Step 1: Set random seeds
def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Step 2: Define image transformations
def get_transform():

    return transforms.Compose([

        # Convert PIL image to tensor
        transforms.ToTensor(),

        # ImageNet normalization
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )

    ])


# Step 3: Custom PyTorch Dataset
class GenImageDataset(Dataset):

    def __init__(self, manifest_path, transform=None):

        self.df = pd.read_csv(manifest_path)
        self.transform = transform

        # Verify manifest integrity
        assert self.df["source_path"].is_unique
        assert self.df["standardized_path"].is_unique

        assert self.df["label"].isin([0, 1]).all()
        assert self.df["status"].eq("verified").all()

        # Verify standardized image configuration
        assert self.df["width"].eq(IMAGE_SIZE).all()
        assert self.df["height"].eq(IMAGE_SIZE).all()
        assert self.df["mode"].eq("RGB").all()
        assert self.df["format"].eq("JPEG").all()
        assert self.df["jpeg_quality"].eq(96).all()
        assert self.df["subsampling"].eq("4:4:4").all()

        assert self.df["resize_method"].eq(
            "direct_resize"
        ).all()

        assert self.df["interpolation"].eq(
            "bicubic"
        ).all()

        assert self.df["center_crop"].eq(False).all()
        assert self.df["padding"].eq(False).all()

        self.paths = (
            self.df["standardized_path"].tolist()
        )

        self.labels = (
            self.df["label"].astype(int).tolist()
        )

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        image_path = ROOT / self.paths[index]
        label = self.labels[index]

        # Load standardized reference image
        with Image.open(image_path) as img:

            # Verify image properties
            assert img.format == "JPEG", image_path

            assert img.size == (
                IMAGE_SIZE,
                IMAGE_SIZE
            ), image_path

            assert img.mode == "RGB", image_path

            image = img.copy()

        # Apply tensor conversion and normalization
        # No resizing, compression or augmentation
        if self.transform is not None:

            image = self.transform(image)

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return image, label


# Step 4: Reproducible worker initialization
def seed_worker(worker_id):

    worker_seed = torch.initial_seed() % 2**32

    np.random.seed(worker_seed)
    random.seed(worker_seed)


# Step 5: Create Dataset and DataLoader
def create_dataloaders():

    set_seed()

    transform = get_transform()

    datasets = {}
    loaders = {}

    for split in ["train", "val", "test"]:

        manifest = (
            MANIFESTS
            / f"standardized_{split}.csv"
        )

        dataset = GenImageDataset(
            manifest_path=manifest,
            transform=transform
        )

        # Verify dataset size and class distribution
        assert len(dataset) == EXPECTED_COUNTS[split]

        assert dataset.df["split"].eq(split).all()

        assert (
            dataset.df["label"]
            .value_counts()
            .to_dict()
            == EXPECTED_CLASS_COUNTS[split]
        )

        # Reproducible shuffling
        generator = torch.Generator()
        generator.manual_seed(SEED)

        loader = DataLoader(

            dataset,

            batch_size=BATCH_SIZE,

            shuffle=(split == "train"),

            num_workers=NUM_WORKERS,

            pin_memory=torch.cuda.is_available(),

            drop_last=False,

            worker_init_fn=seed_worker,

            generator=generator

        )

        datasets[split] = dataset
        loaders[split] = loader

    return datasets, loaders


# Step 6: Verify datasets and loaders
def verify_dataloaders():

    datasets, loaders = create_dataloaders()

    print("=" * 60)
    print("DATASET AND DATALOADER VERIFICATION")
    print("=" * 60)

    print("\nConfiguration:")

    print("Random seed:", SEED)
    print("Batch size:", BATCH_SIZE)
    print("Input resolution:", IMAGE_SIZE)
    print("DataLoader workers:", NUM_WORKERS)
    print("Pin memory:", torch.cuda.is_available())

    print("\nPreprocessing:")

    print("Additional resizing: No")
    print("Additional JPEG compression: No")
    print("Center cropping: No")
    print("Padding: No")
    print("Data augmentation: No")
    print("Tensor conversion: Yes")
    print("ImageNet normalization: Yes")

    print("\nClass mapping:")
    print("0: Real")
    print("1: AI-generated")

    for split in ["train", "val", "test"]:

        dataset = datasets[split]
        loader = loaders[split]

        print("\n" + "-" * 50)
        print(split.upper())
        print("-" * 50)

        print("Total images:", len(dataset))
        print("Total batches:", len(loader))
        print("Shuffle:", split == "train")

        print("\nClass distribution:")

        print(
            dataset.df["label"]
            .value_counts()
            .sort_index()
        )

        # Inspect a single batch
        images, labels = next(iter(loader))

        print("\nBatch image shape:", images.shape)
        print("Batch label shape:", labels.shape)

        print("Image dtype:", images.dtype)
        print("Label dtype:", labels.dtype)

        print(
            "Minimum tensor value:",
            images.min().item()
        )

        print(
            "Maximum tensor value:",
            images.max().item()
        )

        print("Batch labels:", labels.tolist())

        # Verify tensor properties
        assert images.shape == (
            BATCH_SIZE,
            3,
            IMAGE_SIZE,
            IMAGE_SIZE
        )

        assert labels.shape == (BATCH_SIZE,)

        assert images.dtype == torch.float32
        assert labels.dtype == torch.long

        assert torch.isfinite(images).all()

        assert torch.all(
            (labels == 0) | (labels == 1)
        )

        print("Tensor verification: PASSED")

        # Verify GPU transfer
        if torch.cuda.is_available():

            images = images.to(
                "cuda",
                non_blocking=True
            )

            labels = labels.to(
                "cuda",
                non_blocking=True
            )

            torch.cuda.synchronize()

            print("Image device:", images.device)
            print("Label device:", labels.device)

            assert images.is_cuda
            assert labels.is_cuda

            print("GPU transfer: PASSED")

        else:

            print("GPU transfer: NOT TESTED")

    print("\n" + "=" * 60)
    print("ALL DATASET AND DATALOADER CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":

    verify_dataloaders()
