
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
import torch

from data_loader import create_dataloaders, set_seed, SEED
from Res_model import create_model

from Threshold_selection import (
    collect_predictions,
    calculate_metrics
)


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

CHECKPOINT = ROOT / "checkpoints" / "best_model.pth"

RESULTS_DIR = ROOT / "results"

THRESHOLD_PATH = RESULTS_DIR / "selected_threshold.json"


# =========================================================
# Step 1: Verify checkpoint identity
# =========================================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# =========================================================
# Step 2: Main evaluation
# =========================================================

def main():

    set_seed(SEED)

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print("=" * 65)
    print("BASELINE TEST EVALUATION")
    print("=" * 65)

    # -----------------------------------------------------
    # Load frozen threshold
    # -----------------------------------------------------

    with open(THRESHOLD_PATH, "r") as file:

        threshold_config = json.load(file)

    threshold = float(
        threshold_config["selected_threshold"]
    )

    assert 0.0 <= threshold <= 1.0

    assert (
        threshold_config["selection_dataset"]
        == "validation"
    )

    # -----------------------------------------------------
    # Verify checkpoint identity
    # -----------------------------------------------------

    actual_hash = calculate_sha256(CHECKPOINT)

    expected_hash = threshold_config[
        "checkpoint_sha256"
    ]

    if actual_hash != expected_hash:

        raise RuntimeError(
            "Checkpoint SHA-256 mismatch"
        )

    print("Checkpoint identity verified.")

    # -----------------------------------------------------
    # Load trained model
    # -----------------------------------------------------

    checkpoint = torch.load(
        CHECKPOINT,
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

    model = model.to(device)

    model.eval()

    model.requires_grad_(False)

    print("Best epoch:", checkpoint["epoch"])

    print(
        "Validation ROC-AUC:",
        checkpoint["validation_roc_auc"]
    )

    print(
        f"Frozen threshold: {threshold:.10f}"
    )

    print("GPU:", torch.cuda.get_device_name(0))

    assert not model.training

    assert not any(
        p.requires_grad for p in model.parameters()
    )

    # -----------------------------------------------------
    # Load test dataset
    # -----------------------------------------------------

    _, loaders = create_dataloaders()

    test_loader = loaders["test"]

    assert len(test_loader.dataset) == 1636

    print(
        "\nTest images:",
        len(test_loader.dataset)
    )

    # -----------------------------------------------------
    # Collect test predictions
    # -----------------------------------------------------

    labels, probabilities = collect_predictions(
        model,
        test_loader,
        device
    )

    assert np.sum(labels == 0) == 886

    assert np.sum(labels == 1) == 750

    # -----------------------------------------------------
    # Evaluate using fixed validation threshold
    # -----------------------------------------------------

    metrics = calculate_metrics(
        labels,
        probabilities,
        threshold
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics["condition"] = "baseline"

    metrics["reference_jpeg_quality"] = 96

    metrics["test_images"] = int(len(labels))

    metrics["best_epoch"] = int(
        checkpoint["epoch"]
    )

    metrics["checkpoint_sha256"] = actual_hash

    metrics["threshold_selection_method"] = (
        threshold_config["selection_method"]
    )

    # -----------------------------------------------------
    # Display results
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("BASELINE TEST RESULTS")
    print("=" * 65)

    for key in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "specificity",
        "fpr",
        "fnr"
    ]:

        print(
            f"{key:15s}: {metrics[key]:.6f}"
        )

    print("\nConfusion matrix:")

    print("                 Predicted")

    print("                 Real       AI")

    print(
        f"Actual Real      "
        f"{metrics['tn']:4d}      "
        f"{metrics['fp']:4d}"
    )

    print(
        f"Actual AI        "
        f"{metrics['fn']:4d}      "
        f"{metrics['tp']:4d}"
    )

    print(
        "\nCorrect predictions:",
        int(np.sum(predictions == labels))
    )

    print(
        "Incorrect predictions:",
        int(np.sum(predictions != labels))
    )

    # -----------------------------------------------------
    # Save baseline metrics
    # -----------------------------------------------------

    pd.DataFrame([metrics]).to_csv(
        RESULTS_DIR / "baseline_metrics.csv",
        index=False
    )

    with open(
        RESULTS_DIR / "baseline_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            allow_nan=False
        )

    # -----------------------------------------------------
    # Save individual predictions
    # -----------------------------------------------------

    pd.DataFrame({

        "sample_index": np.arange(len(labels)),

        "label": labels,

        "ai_probability": probabilities,

        "prediction": predictions,

        "correct": predictions == labels

    }).to_csv(
        RESULTS_DIR / "baseline_predictions.csv",
        index=False
    )

    print("\nSaved files:")

    print("results/baseline_metrics.csv")
    print("results/baseline_metrics.json")
    print("results/baseline_predictions.csv")

    print("\nBASELINE TEST EVALUATION COMPLETED")

    print("Model weights and threshold unchanged.")


if __name__ == "__main__":

    main()
