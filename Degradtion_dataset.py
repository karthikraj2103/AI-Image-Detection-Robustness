
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import DataLoader, SequentialSampler

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)

from data_loader import (
    GenImageDataset,
    get_transform,
    seed_worker,
    SEED,
    IMAGE_SIZE,
    BATCH_SIZE,
    NUM_WORKERS
)

from Degradtion import (
    verify_image,
    jpeg_compression
)


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

MANIFEST_PATH = (
    ROOT / "manifests" / "standardized_test.csv"
)

HASH_PATH = (
    ROOT / "results" / "test_manifest_sha256.txt"
)

BASELINE_PATH = (
    ROOT / "results" / "baseline_predictions_indexed.csv"
)


# =========================================================
# Step 1: Verify frozen test manifest
# =========================================================

def verify_manifest():

    expected_hash = HASH_PATH.read_text().strip()

    actual_hash = hashlib.sha256(
        MANIFEST_PATH.read_bytes()
    ).hexdigest()

    if actual_hash != expected_hash:

        raise RuntimeError(
            "Test manifest SHA-256 mismatch"
        )

    print("Test manifest identity verified.")


# =========================================================
# Step 2: Calculate image quality metrics
# =========================================================

def calculate_image_quality(reference, degraded):

    reference_array = np.asarray(
        reference,
        dtype=np.uint8
    )

    degraded_array = np.asarray(
        degraded,
        dtype=np.uint8
    )

    assert reference_array.shape == (
        IMAGE_SIZE,
        IMAGE_SIZE,
        3
    )

    assert degraded_array.shape == (
        reference_array.shape
    )

    # Identical images have infinite PSNR
    if np.array_equal(
        reference_array,
        degraded_array
    ):

        return float("inf"), 1.0

    psnr = peak_signal_noise_ratio(
        reference_array,
        degraded_array,
        data_range=255
    )

    ssim = structural_similarity(
        reference_array,
        degraded_array,
        channel_axis=2,
        data_range=255,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False
    )

    return float(psnr), float(ssim)


# =========================================================
# Step 3: Custom degradation dataset
# =========================================================

class DegradationDataset(GenImageDataset):

    def __init__(
        self,
        degradation,
        condition_name,
        calculate_quality=True
    ):

        verify_manifest()

        super().__init__(
            manifest_path=MANIFEST_PATH,
            transform=None
        )

        self.degradation = degradation

        self.condition_name = condition_name

        self.calculate_quality = calculate_quality

        self.normalization = get_transform()

        assert len(self.df) == 1636

        assert self.df["split"].eq("test").all()

        assert (
            self.df["label"]
            .value_counts()
            .to_dict()
            == {0: 886, 1: 750}
        )

        # Verify image-level baseline alignment
        baseline = pd.read_csv(BASELINE_PATH)

        assert len(baseline) == len(self.df)

        assert np.array_equal(
            baseline["sample_index"].to_numpy(),
            np.arange(len(self.df))
        )

        for column in [
            "source_path",
            "standardized_path",
            "label"
        ]:

            assert np.array_equal(
                baseline[column].to_numpy(),
                self.df[column].to_numpy()
            ), f"Alignment mismatch: {column}"


    def __getitem__(self, index):

        # Load reference PIL image using existing Dataset
        reference, label = super().__getitem__(index)

        verify_image(reference)

        # Apply degradation to a separate image copy
        degraded = self.degradation(
            reference.copy()
        )

        verify_image(degraded)

        # Image quality before normalization
        if self.calculate_quality:

            psnr, ssim = calculate_image_quality(
                reference,
                degraded
            )

        else:

            psnr = float("nan")
            ssim = float("nan")

        # Original ImageNet preprocessing
        tensor = self.normalization(degraded)

        assert tensor.shape == (
            3,
            IMAGE_SIZE,
            IMAGE_SIZE
        )

        assert tensor.dtype == torch.float32

        assert torch.isfinite(tensor).all()

        return {

            "image": tensor,

            "label": label,

            "sample_index": index,

            "standardized_path": self.paths[index],

            "psnr": psnr,

            "ssim": ssim

        }


# =========================================================
# Step 4: Create degradation DataLoader
# =========================================================

def create_degradation_loader(
    degradation,
    condition_name,
    calculate_quality=True
):

    dataset = DegradationDataset(
        degradation=degradation,
        condition_name=condition_name,
        calculate_quality=calculate_quality
    )

    generator = torch.Generator()

    generator.manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=generator
    )

    assert isinstance(
        loader.sampler,
        SequentialSampler
    )

    return dataset, loader


# =========================================================
# Step 5: JPEG Q70 verification function
# =========================================================

def jpeg_q70(image):

    return jpeg_compression(
        image,
        quality=70
    )


# =========================================================
# Step 6: Verify degradation DataLoader
# =========================================================

def verify_degradation_loader():

    print("=" * 65)
    print("DEGRADATION DATALOADER VERIFICATION")
    print("=" * 65)

    dataset, loader = create_degradation_loader(
        degradation=jpeg_q70,
        condition_name="jpeg_q70",
        calculate_quality=True
    )

    print("\nCondition:", dataset.condition_name)
    print("Total images:", len(dataset))
    print("Total batches:", len(loader))

    print("\nClass distribution:")

    print(
        dataset.df["label"]
        .value_counts()
        .sort_index()
    )

    batch = next(iter(loader))

    images = batch["image"]

    labels = batch["label"]

    indices = batch["sample_index"]

    paths = batch["standardized_path"]

    psnr = batch["psnr"]

    ssim = batch["ssim"]

    print("\nImage tensor shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Image dtype:", images.dtype)
    print("Label dtype:", labels.dtype)

    print("\nFirst five sample indices:")

    print(indices[:5].tolist())

    print("\nFirst five standardized paths:")

    for path in paths[:5]:

        print(path)

    print("\nFirst five PSNR values:")

    print(psnr[:5].tolist())

    print("\nFirst five SSIM values:")

    print(ssim[:5].tolist())

    # Verify batch size and tensor properties
    assert images.shape == (
        BATCH_SIZE,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    assert labels.dtype == torch.long

    assert torch.isfinite(images).all()

    assert torch.all(
        (labels == 0) | (labels == 1)
    )

    # Verify deterministic order
    assert torch.equal(
        indices,
        torch.arange(BATCH_SIZE)
    )

    assert list(paths) == (
        dataset.paths[:BATCH_SIZE]
    )

    assert labels.tolist() == (
        dataset.labels[:BATCH_SIZE]
    )

    # Verify image quality values
    assert not torch.isnan(psnr).any()

    assert torch.all(psnr >= 0)

    assert torch.isfinite(ssim).all()

    assert torch.all(
        (ssim >= -1.0)
        & (ssim <= 1.0)
    )

    # Verify GPU transfer
    if torch.cuda.is_available():

        images = images.to(
            "cuda",
            non_blocking=True
        )

        torch.cuda.synchronize()

        assert images.is_cuda

        print("\nGPU transfer: PASSED")

    print("\nImage identity alignment: PASSED")

    print("Deterministic ordering: PASSED")

    print("Tensor properties: PASSED")

    print("Image quality metrics: PASSED")

    print("\n" + "=" * 65)

    print("DEGRADATION DATALOADER CHECKS PASSED")

    print("=" * 65)

    print("No model inference performed.")
    print("Reference dataset unchanged.")
    print("No degraded images saved.")


if __name__ == "__main__":

    verify_degradation_loader()
