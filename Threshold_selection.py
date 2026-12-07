
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)

from data_loader import create_dataloaders, set_seed, SEED
from Res_model import create_model


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

CHECKPOINT = ROOT / "checkpoints" / "best_model.pth"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# Step 1: Calculate metrics for a threshold
# =========================================================

def calculate_metrics(labels, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(labels, predictions)
        ),

        "precision": float(
            precision_score(
                labels, predictions, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                labels, predictions, zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                labels, predictions, zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(labels, probabilities)
        ),

        "specificity": float(tn / (tn + fp)),

        "fpr": float(fp / (fp + tn)),

        "fnr": float(fn / (fn + tp)),

        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# =========================================================
# Step 2: Collect validation predictions
# =========================================================

@torch.inference_mode()
def collect_predictions(model, loader, device):

    model.eval()

    all_labels = []
    all_probabilities = []

    for batch_idx, (images, labels) in enumerate(
        loader, start=1
    ):

        images = images.to(device, non_blocking=True)

        logits = model(images)

        if not torch.isfinite(logits).all().item():
            raise RuntimeError(
                f"Non-finite logits at batch {batch_idx}"
            )

        probabilities = torch.softmax(
            logits, dim=1
        )[:, 1]

        all_labels.extend(labels.cpu().tolist())

        all_probabilities.extend(
            probabilities.cpu().tolist()
        )

        if batch_idx % 10 == 0 or batch_idx == len(loader):

            print(
                f"Validation batch "
                f"{batch_idx}/{len(loader)}",
                flush=True
            )

    labels = np.asarray(all_labels, dtype=int)

    probabilities = np.asarray(
        all_probabilities, dtype=np.float64
    )

    assert len(labels) == len(loader.dataset)

    assert set(np.unique(labels)) == {0, 1}

    assert np.isfinite(probabilities).all()

    return labels, probabilities


# =========================================================
# Step 3: Main execution
# =========================================================

def main():

    set_seed(SEED)

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print("=" * 65)
    print("VALIDATION THRESHOLD SELECTION")
    print("=" * 65)

    # Load saved checkpoint
    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model = create_model()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)
    model.eval()

    print("Best epoch:", checkpoint["epoch"])

    print(
        "Saved validation ROC-AUC:",
        checkpoint["validation_roc_auc"]
    )

    # Use validation dataset only
    _, loaders = create_dataloaders()

    val_loader = loaders["val"]

    labels, probabilities = collect_predictions(
        model,
        val_loader,
        device
    )

    print("\nValidation images:", len(labels))
    print("Real images:", np.sum(labels == 0))
    print("AI images:", np.sum(labels == 1))

    # Verify reproduced validation ROC-AUC
    reproduced_auc = roc_auc_score(
        labels, probabilities
    )

    saved_auc = checkpoint["validation_roc_auc"]

    print("\nReproduced ROC-AUC:", reproduced_auc)

    print(
        "ROC-AUC difference:",
        abs(reproduced_auc - saved_auc)
    )

    if not np.isclose(
        reproduced_auc,
        saved_auc,
        atol=1e-4,
        rtol=0
    ):
        raise RuntimeError(
            "Validation ROC-AUC does not match checkpoint"
        )

    # =====================================================
    # Threshold 1: Default threshold
    # =====================================================

    default_threshold = 0.5

    # =====================================================
    # Threshold 2: Youden's J
    # =====================================================

    fpr, tpr, thresholds = roc_curve(
        labels,
        probabilities,
        drop_intermediate=False
    )

    youden_scores = tpr - fpr

    valid_indices = np.flatnonzero(
        np.isfinite(thresholds)
    )

    best_youden_index = valid_indices[
        np.argmax(youden_scores[valid_indices])
    ]

    youden_threshold = float(
        thresholds[best_youden_index]
    )

    # =====================================================
    # Threshold 3: Maximum F1
    # =====================================================

    precision, recall, pr_thresholds = (
        precision_recall_curve(
            labels,
            probabilities
        )
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(
            precision[:-1] + recall[:-1],
            1e-12
        )
    )

    best_f1_index = np.argmax(f1_scores)

    f1_threshold = float(
        pr_thresholds[best_f1_index]
    )

    # =====================================================
    # Step 4: Compare all three thresholds
    # =====================================================

    records = []

    methods = {
        "Default": default_threshold,
        "Youden_J": youden_threshold,
        "Maximum_F1": f1_threshold
    }

    for method, threshold in methods.items():

        metrics = calculate_metrics(
            labels,
            probabilities,
            threshold
        )

        metrics["method"] = method

        records.append(metrics)

    comparison = pd.DataFrame(records)

    columns = [
        "method",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "specificity",
        "fpr",
        "fnr"
    ]

    print("\nTHRESHOLD COMPARISON")

    print(
        comparison[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # =====================================================
    # Step 5: Save validation results
    # =====================================================

    comparison.to_csv(
        RESULTS_DIR / "threshold_comparison.csv",
        index=False
    )

    pd.DataFrame({
        "label": labels,
        "ai_probability": probabilities
    }).to_csv(
        RESULTS_DIR / "validation_predictions.csv",
        index=False
    )

    # Record checkpoint identity
    digest = hashlib.sha256()

    with open(CHECKPOINT, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    # Predefined selection method: Youden's J
    selected_metrics = calculate_metrics(
        labels,
        probabilities,
        youden_threshold
    )

    threshold_config = {
        "selection_dataset": "validation",
        "selection_method": "Youden_J",
        "selected_threshold": youden_threshold,
        "best_epoch": int(checkpoint["epoch"]),
        "checkpoint": "checkpoints/best_model.pth",
        "checkpoint_sha256": digest.hexdigest(),
        "validation_images": int(len(labels)),
        "validation_metrics": selected_metrics
    }

    with open(
        RESULTS_DIR / "selected_threshold.json",
        "w"
    ) as file:

        json.dump(
            threshold_config,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 65)
    print("SELECTED THRESHOLD")
    print("=" * 65)

    print("Method: Youden's J")

    print(
        f"Threshold: {youden_threshold:.10f}"
    )

    print(
        f"Youden J: "
        f"{youden_scores[best_youden_index]:.6f}"
    )

    print("\nSaved files:")
    print("results/threshold_comparison.csv")
    print("results/validation_predictions.csv")
    print("results/selected_threshold.json")

    print("\nTHRESHOLD SELECTION COMPLETED")

    print("Test dataset has not been evaluated.")


if __name__ == "__main__":
    main()
