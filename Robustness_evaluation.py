
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch

from data_loader import set_seed, SEED

from Res_model import create_model

from Degradtion_dataset import (
    create_degradation_loader
)

from Threshold_selection import calculate_metrics


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

RESULTS_DIR = ROOT / "results"

CHECKPOINT_PATH = (
    ROOT / "checkpoints" / "best_model.pth"
)

THRESHOLD_PATH = (
    RESULTS_DIR / "selected_threshold.json"
)

BASELINE_METRICS_PATH = (
    RESULTS_DIR / "baseline_metrics.json"
)

BASELINE_PREDICTIONS_PATH = (
    RESULTS_DIR / "baseline_predictions_indexed.csv"
)

MANIFEST_PATH = (
    ROOT / "manifests" / "standardized_test.csv"
)

MANIFEST_HASH_PATH = (
    RESULTS_DIR / "test_manifest_sha256.txt"
)

ROBUSTNESS_DIR = RESULTS_DIR / "robustness"

PREDICTIONS_DIR = ROBUSTNESS_DIR / "predictions"

METRICS_DIR = ROBUSTNESS_DIR / "metrics"

PREDICTIONS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# Step 1: Calculate file fingerprint
# =========================================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


# =========================================================
# Step 2: Load frozen experimental configuration
# =========================================================

def load_frozen_experiment():

    set_seed(SEED)

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False

    # Load threshold
    with open(THRESHOLD_PATH, "r") as file:

        threshold_config = json.load(file)

    threshold = float(
        threshold_config["selected_threshold"]
    )

    assert 0 <= threshold <= 1

    assert (
        threshold_config["selection_dataset"]
        == "validation"
    )

    # Verify checkpoint identity
    checkpoint_hash = calculate_sha256(
        CHECKPOINT_PATH
    )

    assert checkpoint_hash == (
        threshold_config["checkpoint_sha256"]
    ), "Checkpoint identity mismatch"

    # Verify manifest identity
    manifest_hash = calculate_sha256(
        MANIFEST_PATH
    )

    expected_manifest_hash = (
        MANIFEST_HASH_PATH.read_text().strip()
    )

    assert manifest_hash == (
        expected_manifest_hash
    ), "Test manifest identity mismatch"

    # Load frozen checkpoint
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["epoch"] == (
        threshold_config["best_epoch"]
    )

    model = create_model()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    # Freeze model
    model.requires_grad_(False)

    model = model.to(device)

    model.eval()

    assert not model.training

    assert not any(
        p.requires_grad
        for p in model.parameters()
    )

    # Check model parameters and buffers
    for name, tensor in model.state_dict().items():

        if tensor.is_floating_point():

            assert torch.isfinite(
                tensor
            ).all().item(), name

    # Load baseline metrics
    with open(BASELINE_METRICS_PATH, "r") as file:

        baseline_metrics = json.load(file)

    assert baseline_metrics[
        "checkpoint_sha256"
    ] == checkpoint_hash

    assert baseline_metrics[
        "threshold"
    ] == threshold

    # Load baseline image-level predictions
    baseline_predictions = pd.read_csv(
        BASELINE_PREDICTIONS_PATH
    )

    manifest = pd.read_csv(MANIFEST_PATH)

    assert len(baseline_predictions) == 1636
    assert len(manifest) == 1636

    assert np.array_equal(
        baseline_predictions["sample_index"].to_numpy(),
        np.arange(1636)
    )

    for column in [
        "source_path",
        "standardized_path",
        "label"
    ]:

        assert np.array_equal(
            baseline_predictions[column].to_numpy(),
            manifest[column].to_numpy()
        ), f"Baseline alignment mismatch: {column}"

    baseline_probabilities = (
        baseline_predictions["ai_probability"]
        .to_numpy(dtype=np.float64)
    )

    assert np.isfinite(
        baseline_probabilities
    ).all()

    assert (
        (baseline_probabilities >= 0)
        & (baseline_probabilities <= 1)
    ).all()

    assert np.array_equal(
        (baseline_probabilities >= threshold)
        .astype(int),
        baseline_predictions["prediction"].to_numpy()
    )

    print("=" * 65)
    print("FROZEN EXPERIMENT CONFIGURATION")
    print("=" * 65)

    print("GPU:", torch.cuda.get_device_name(0))

    print("Best epoch:", checkpoint["epoch"])

    print(f"Threshold: {threshold:.10f}")

    print(
        "Baseline ROC-AUC:",
        baseline_metrics["roc_auc"]
    )

    print(
        "Baseline accuracy:",
        baseline_metrics["accuracy"]
    )

    print("Checkpoint identity: VERIFIED")

    print("Manifest identity: VERIFIED")

    print("Model frozen: YES")

    return {
        "model": model,
        "device": device,
        "threshold": threshold,
        "checkpoint_hash": checkpoint_hash,
        "manifest_hash": manifest_hash,
        "best_epoch": checkpoint["epoch"],
        "baseline_metrics": baseline_metrics,
        "baseline_predictions": baseline_predictions
    }


# =========================================================
# Step 3: Evaluate one degradation condition
# =========================================================

@torch.inference_mode()
def evaluate_condition(
    experiment,
    condition_name,
    degradation,
    condition_parameters,
    calculate_quality=True
):

    model = experiment["model"]

    device = experiment["device"]

    threshold = experiment["threshold"]

    baseline = experiment["baseline_predictions"]

    baseline_metrics = experiment["baseline_metrics"]

    assert not model.training

    print("\n" + "=" * 65)
    print("CONDITION:", condition_name)
    print("=" * 65)

    print("Parameters:", condition_parameters)

    dataset, loader = create_degradation_loader(
        degradation=degradation,
        condition_name=condition_name,
        calculate_quality=calculate_quality
    )

    records = []

    start_time = time.monotonic()

    torch.cuda.reset_peak_memory_stats()

    # -----------------------------------------------------
    # Frozen-model inference
    # -----------------------------------------------------

    for batch_idx, batch in enumerate(
        loader,
        start=1
    ):

        images = batch["image"].to(
            device,
            non_blocking=True
        )

        labels = batch["label"]

        if not torch.isfinite(images).all().item():

            raise RuntimeError(
                f"Non-finite inputs at batch {batch_idx}"
            )

        logits = model(images)

        if not torch.isfinite(logits).all().item():

            raise RuntimeError(
                f"Non-finite logits at batch {batch_idx}"
            )

        probabilities = torch.softmax(
            logits,
            dim=1
        )[:, 1].cpu().numpy()

        assert np.isfinite(probabilities).all()

        indices = batch["sample_index"].tolist()

        paths = batch["standardized_path"]

        psnr_values = batch["psnr"].tolist()

        ssim_values = batch["ssim"].tolist()

        for i in range(len(indices)):

            records.append({
                "sample_index": indices[i],

                "standardized_path": paths[i],

                "label": int(labels[i].item()),

                "ai_probability": float(
                    probabilities[i]
                ),

                "psnr": float(psnr_values[i]),

                "ssim": float(ssim_values[i])
            })

        if (
            batch_idx % 10 == 0
            or batch_idx == len(loader)
        ):

            elapsed = (
                time.monotonic() - start_time
            )

            print(
                f"Batch {batch_idx}/{len(loader)} | "
                f"Elapsed: {elapsed:.1f}s",
                flush=True
            )

    predictions = pd.DataFrame(records)

    # -----------------------------------------------------
    # Verify complete test coverage and image identity
    # -----------------------------------------------------

    assert len(predictions) == 1636

    assert predictions["sample_index"].is_unique

    assert np.array_equal(
        predictions["sample_index"].to_numpy(),
        baseline["sample_index"].to_numpy()
    )

    assert np.array_equal(
        predictions["standardized_path"].to_numpy(),
        baseline["standardized_path"].to_numpy()
    )

    assert np.array_equal(
        predictions["label"].to_numpy(),
        baseline["label"].to_numpy()
    )

    assert predictions[
        "label"
    ].value_counts().to_dict() == {
        0: 886,
        1: 750
    }

    # -----------------------------------------------------
    # Calculate classification metrics
    # -----------------------------------------------------

    labels = predictions[
        "label"
    ].to_numpy()

    probabilities = predictions[
        "ai_probability"
    ].to_numpy()

    metrics = calculate_metrics(
        labels,
        probabilities,
        threshold
    )

    predictions["prediction"] = (
        probabilities >= threshold
    ).astype(int)

    predictions["correct"] = (
        predictions["prediction"]
        == predictions["label"]
    )

    # -----------------------------------------------------
    # Calculate paired prediction changes
    # -----------------------------------------------------

    predictions["source_path"] = (
        baseline["source_path"].to_numpy()
    )

    predictions["baseline_probability"] = (
        baseline["ai_probability"].to_numpy()
    )

    predictions["baseline_prediction"] = (
        baseline["prediction"].to_numpy()
    )

    baseline_correct = (
        baseline["prediction"].to_numpy()
        == labels
    )

    degraded_correct = (
        predictions["correct"].to_numpy()
    )

    predictions["baseline_correct"] = (
        baseline_correct
    )

    predictions["probability_change"] = (
        predictions["ai_probability"]
        - predictions["baseline_probability"]
    )

    # Probability assigned to ground-truth class
    predictions["baseline_true_class_confidence"] = (
        np.where(
            labels == 1,
            predictions["baseline_probability"],
            1 - predictions["baseline_probability"]
        )
    )

    predictions["true_class_confidence"] = (
        np.where(
            labels == 1,
            probabilities,
            1 - probabilities
        )
    )

    predictions["true_class_confidence_change"] = (
        predictions["true_class_confidence"]
        - predictions["baseline_true_class_confidence"]
    )

    predictions["prediction_flip"] = (
        predictions["prediction"]
        != predictions["baseline_prediction"]
    )

    predictions["flip_category"] = np.select(
        [
            baseline_correct & degraded_correct,

            baseline_correct & ~degraded_correct,

            ~baseline_correct & degraded_correct,

            ~baseline_correct & ~degraded_correct
        ],

        [
            "correct_to_correct",

            "correct_to_incorrect",

            "incorrect_to_correct",

            "incorrect_to_incorrect"
        ],

        default="unknown"
    )

    # -----------------------------------------------------
    # Calculate reference performance drops
    # -----------------------------------------------------

    for metric in [
        "roc_auc",
        "accuracy",
        "f1",
        "precision",
        "recall"
    ]:

        metrics[f"baseline_{metric}"] = float(
            baseline_metrics[metric]
        )

        metrics[f"{metric}_drop"] = float(
            baseline_metrics[metric]
            - metrics[metric]
        )

    # -----------------------------------------------------
    # Prediction flip summary
    # -----------------------------------------------------

    for category in [
        "correct_to_correct",
        "correct_to_incorrect",
        "incorrect_to_correct",
        "incorrect_to_incorrect"
    ]:

        metrics[category] = int(
            (
                predictions["flip_category"]
                == category
            ).sum()
        )

    metrics["total_prediction_flips"] = int(
        predictions["prediction_flip"].sum()
    )

    metrics["prediction_flip_rate"] = float(
        predictions["prediction_flip"].mean()
    )

    metrics["mean_true_class_confidence_change"] = (
        float(
            predictions[
                "true_class_confidence_change"
            ].mean()
        )
    )

    assert sum(
        metrics[key]
        for key in [
            "correct_to_correct",
            "correct_to_incorrect",
            "incorrect_to_correct",
            "incorrect_to_incorrect"
        ]
    ) == 1636

    assert metrics["total_prediction_flips"] == (
        metrics["correct_to_incorrect"]
        + metrics["incorrect_to_correct"]
    )

    # -----------------------------------------------------
    # Image quality summary
    # -----------------------------------------------------

    metrics["quality_metrics_enabled"] = (
        calculate_quality
    )

    if calculate_quality:

        psnr = predictions[
            "psnr"
        ].to_numpy()

        ssim = predictions[
            "ssim"
        ].to_numpy()

        assert not np.isnan(psnr).any()

        assert (psnr >= 0).all()

        assert np.isfinite(ssim).all()

        assert (
            (ssim >= -1)
            & (ssim <= 1)
        ).all()

        finite_psnr = psnr[np.isfinite(psnr)]

        metrics["mean_finite_psnr"] = (
            float(finite_psnr.mean())
            if len(finite_psnr) > 0
            else None
        )

        metrics["identical_image_count"] = int(
            np.isposinf(psnr).sum()
        )

        metrics["mean_ssim"] = float(
            ssim.mean()
        )

    else:

        metrics["mean_finite_psnr"] = None

        metrics["mean_ssim"] = None

        metrics["identical_image_count"] = None

    # -----------------------------------------------------
    # Record reproducibility information
    # -----------------------------------------------------

    metrics["condition"] = condition_name

    metrics["parameters"] = condition_parameters

    metrics["test_images"] = len(predictions)

    metrics["best_epoch"] = int(
        experiment["best_epoch"]
    )

    metrics["checkpoint_sha256"] = (
        experiment["checkpoint_hash"]
    )

    metrics["manifest_sha256"] = (
        experiment["manifest_hash"]
    )

    metrics["elapsed_seconds"] = float(
        time.monotonic() - start_time
    )

    metrics["peak_gpu_memory_gib"] = float(
        torch.cuda.max_memory_allocated()
        / 1024 ** 3
    )

    predictions["condition"] = condition_name

    # -----------------------------------------------------
    # Save condition results
    # -----------------------------------------------------

    prediction_path = (
        PREDICTIONS_DIR
        / f"{condition_name}.csv"
    )

    metrics_path = (
        METRICS_DIR
        / f"{condition_name}.json"
    )

    predictions.to_csv(
        prediction_path,
        index=False
    )

    with open(metrics_path, "w") as file:

        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False
        )

    # -----------------------------------------------------
    # Display condition summary
    # -----------------------------------------------------

    print("\nCONDITION RESULTS")

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "specificity",
        "fpr",
        "fnr",
        "roc_auc_drop",
        "accuracy_drop",
        "f1_drop"
    ]:

        print(
            f"{metric:28s}: "
            f"{metrics[metric]:.6f}"
        )

    print("\nImage quality:")

    print(
        "Mean finite PSNR:",
        metrics["mean_finite_psnr"]
    )

    print(
        "Mean SSIM:",
        metrics["mean_ssim"]
    )

    print("\nPrediction flip analysis:")

    for category in [
        "correct_to_correct",
        "correct_to_incorrect",
        "incorrect_to_correct",
        "incorrect_to_incorrect"
    ]:

        print(
            f"{category:28s}: "
            f"{metrics[category]}"
        )

    print("\nSaved files:")

    print(prediction_path)

    print(metrics_path)

    print(
        f"\nCondition completed in "
        f"{metrics['elapsed_seconds']:.2f}s"
    )

    return metrics


# =========================================================
# Step 4: Verify frozen experiment loading only
# =========================================================

if __name__ == "__main__":

    experiment = load_frozen_experiment()

    print("\n" + "=" * 65)

    print("ROBUSTNESS EVALUATION ENGINE READY")

    print("=" * 65)

    print("Model and threshold verified.")

    print("No degradation inference performed.")
