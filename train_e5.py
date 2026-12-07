from pathlib import Path
import argparse
import json
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from data_loader import (
    create_dataloaders,
    set_seed,
    SEED,
    BATCH_SIZE,
    IMAGE_SIZE,
    NUM_WORKERS
)
from Res_model import create_model
# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

BEST_MODEL = CHECKPOINT_DIR / "best_model.pth"
LATEST_CHECKPOINT = CHECKPOINT_DIR / "latest_checkpoint.pth"

HISTORY_PATH = RESULTS_DIR / "training_history.csv"
CONFIG_PATH = RESULTS_DIR / "training_config.json"

EPOCHS = 5
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 5.0
LOG_INTERVAL = 20

CLASS_NAMES = {
    0: "Real",
    1: "AI-generated"
}


# =========================================================
# Step 1: Calculate evaluation metrics
# =========================================================

def calculate_metrics(labels, probabilities):

    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)

    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("ROC-AUC requires both binary classes.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite prediction probabilities.")

    # Temporary threshold for training monitoring
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),

        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(labels, probabilities)
        )
    }


# =========================================================
# Step 2: Train for one epoch
# =========================================================

@torch.no_grad()
def check_finite(tensor, name, epoch, batch):
    if not torch.isfinite(tensor).all().item():
        raise RuntimeError(
            f"Non-finite {name} | epoch {epoch} | batch {batch} | "
            f"NaN={torch.isnan(tensor).sum().item()} | "
            f"Inf={torch.isinf(tensor).sum().item()}"
        )


@torch.no_grad()
def check_training_state(model, optimizer, epoch, batch):
    for name, param in model.named_parameters():
        check_finite(param, f"parameter {name}", epoch, batch)
        for key, value in optimizer.state.get(param, {}).items():
            if torch.is_tensor(value) and value.is_floating_point():
                check_finite(value, f"AdamW state {name}.{key}", epoch, batch)
    for name, buffer in model.named_buffers():
        if buffer.is_floating_point():
            check_finite(buffer, f"buffer {name}", epoch, batch)


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    epoch
):

    model.train()

    running_loss = 0.0
    total_samples = 0

    all_labels = []
    all_probabilities = []

    start_time = time.time()
    clipped_batches = 0
    max_observed_grad_norm = 0.0
    check_training_state(model, optimizer, epoch, 0)

    for batch_idx, (images, labels) in enumerate(
        loader,
        start=1
    ):

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        check_finite(images, "input images", epoch, batch_idx)
        if labels.dtype != torch.long or not ((labels == 0) | (labels == 1)).all().item():
            raise RuntimeError(f"Invalid labels at epoch {epoch}, batch {batch_idx}")

        # Forward propagation
        logits = model(images)
        check_finite(logits, "logits", epoch, batch_idx)
        for name, buffer in model.named_buffers():
            if buffer.is_floating_point():
                check_finite(buffer, f"forward buffer {name}", epoch, batch_idx)

        # Cross-entropy loss
        loss = criterion(logits, labels)

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Non-finite loss at epoch {epoch}, "
                f"batch {batch_idx}"
            )

        loss.backward()

        # Clip finite gradients; record the norm before clipping.
        for name, param in model.named_parameters():
            if param.grad is not None:
                check_finite(param.grad, f"gradient {name}", epoch, batch_idx)
        try:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=MAX_GRAD_NORM,
                norm_type=2.0, error_if_nonfinite=True, foreach=False
            ).item()
        except RuntimeError as exc:
            raise RuntimeError(f"Gradient clipping failed at epoch {epoch}, batch {batch_idx}: {exc}") from exc
        max_observed_grad_norm = max(max_observed_grad_norm, grad_norm)
        clipped_batches += int(grad_norm > MAX_GRAD_NORM)

        optimizer.step()
        try:
            check_training_state(model, optimizer, epoch, batch_idx)
        except RuntimeError:
            print(f"Before update: gradient norm={grad_norm:.6g}", flush=True)
            raise

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size
        total_samples += batch_size

        # Positive-class probabilities
        with torch.no_grad():

            probabilities = torch.softmax(
                logits.detach(),
                dim=1
            )[:, 1]

        all_labels.extend(
            labels.detach().cpu().tolist()
        )

        all_probabilities.extend(
            probabilities.cpu().tolist()
        )

        if (
            batch_idx % LOG_INTERVAL == 0
            or batch_idx == len(loader)
        ):

            elapsed = time.time() - start_time

            print(
                f"Epoch {epoch} | "
                f"Batch {batch_idx}/{len(loader)} | "
                f"Loss: "
                f"{running_loss / total_samples:.4f} | "
                f"Grad norm: {grad_norm:.4f} | "
                f"Clipped batches: {clipped_batches} | "
                f"Elapsed: {elapsed:.1f}s",
                flush=True
            )

    assert total_samples == len(loader.dataset)

    metrics = calculate_metrics(
        all_labels,
        all_probabilities
    )

    metrics["loss"] = (
        running_loss / total_samples
    )

    metrics["clipped_batches"] = clipped_batches
    metrics["max_grad_norm_before_clip"] = max_observed_grad_norm
    return metrics


# =========================================================
# Step 3: Validation
# =========================================================

@torch.no_grad()
def validate(model, loader, criterion, device):

    model.eval()

    running_loss = 0.0
    total_samples = 0

    all_labels = []
    all_probabilities = []

    for batch_idx, (images, labels) in enumerate(loader, start=1):

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        check_finite(images, "validation input", "validation", batch_idx)
        logits = model(images)
        check_finite(logits, "validation logits", "validation", batch_idx)

        loss = criterion(logits, labels)

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite validation loss"
            )

        probabilities = torch.softmax(
            logits,
            dim=1
        )[:, 1]

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size
        total_samples += batch_size

        all_labels.extend(
            labels.cpu().tolist()
        )

        all_probabilities.extend(
            probabilities.cpu().tolist()
        )

    assert total_samples == len(loader.dataset)

    metrics = calculate_metrics(
        all_labels,
        all_probabilities
    )

    metrics["loss"] = (
        running_loss / total_samples
    )

    return metrics


# =========================================================
# Step 4: Safe checkpoint saving
# =========================================================

def save_checkpoint(state, path):

    temporary_path = path.with_suffix(".tmp")

    torch.save(state, temporary_path)

    # Replace checkpoint only after successful saving
    temporary_path.replace(path)


# =========================================================
# Step 5: Save and restore random states
# =========================================================

def capture_rng_states(loaders):

    return {
        "python": random.getstate(),

        "numpy": np.random.get_state(),

        "torch": torch.get_rng_state(),

        "cuda": torch.cuda.get_rng_state_all(),

        "loader_generators": {
            split: loaders[split].generator.get_state()
            for split in ["train", "val"]
            if loaders[split].generator is not None
        }
    }


def restore_rng_states(states, loaders):

    random.setstate(states["python"])

    np.random.set_state(states["numpy"])

    torch.set_rng_state(states["torch"])

    torch.cuda.set_rng_state_all(states["cuda"])

    for split in ["train", "val"]:
        generator = loaders[split].generator
        saved_state = states["loader_generators"].get(split)
        if (generator is None) != (saved_state is None):
            raise RuntimeError(f"DataLoader generator mismatch for {split}")
        if generator is not None:
            generator.set_state(saved_state)


# =========================================================
# Step 6: Main training function
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    assert args.epochs > 0

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not args.resume and (
        LATEST_CHECKPOINT.exists()
        or BEST_MODEL.exists()
    ):

        raise RuntimeError(
            "Existing checkpoints detected. "
            "Use --resume to continue training."
        )

    set_seed(SEED)

    assert torch.cuda.is_available(), (
        "CUDA is unavailable"
    )

    device = torch.device("cuda:0")

    # Reduce nondeterministic cuDNN behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print("=" * 65)
    print("RESNET-50 BASELINE TRAINING")
    print("=" * 65)

    print("Device:", device)
    print("GPU:", torch.cuda.get_device_name(0))

    # Load datasets
    datasets, loaders = create_dataloaders()

    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # Initialize fresh pretrained model
    model = create_model().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    foreach=False,
    fused=False)

    config = {
        "architecture": "ResNet-50",

        "pretrained_weights": "IMAGENET1K_V2",

        "image_size": IMAGE_SIZE,

        "batch_size": BATCH_SIZE,

        "learning_rate": LEARNING_RATE,

        "weight_decay": WEIGHT_DECAY,

        "optimizer": "AdamW",

        "optimizer_foreach": False,

        "optimizer_fused": False,

        "gradient_clipping": True,
        "gradient_max_norm": MAX_GRAD_NORM,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,

        "loss_function": "CrossEntropyLoss",

        "seed": SEED,

        "num_workers": NUM_WORKERS,

        "precision": "float32",

        "augmentation": False,

        "checkpoint_metric": "validation_roc_auc",

        "train_images": len(datasets["train"]),

        "val_images": len(datasets["val"]),

        "torch_version": str(torch.__version__),

        "torchvision_version":
            str(torchvision.__version__),

        "cuda_version": torch.version.cuda,

        "class_mapping": {
            "0": "Real",
            "1": "AI-generated"
        }
    }

    start_epoch = 1
    best_auc = -1.0
    best_epoch = 0

    history = []

    # Resume training if requested
    if args.resume:

        if not LATEST_CHECKPOINT.exists():

            raise FileNotFoundError(
                LATEST_CHECKPOINT
            )

        checkpoint = torch.load(
            LATEST_CHECKPOINT,
            map_location="cpu",
            weights_only=False
        )

        assert checkpoint["config"] == config, (
            "Training configuration mismatch"
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1

        best_auc = checkpoint["best_auc"]
        best_epoch = checkpoint["best_epoch"]

        history = checkpoint["history"]

        restore_rng_states(
            checkpoint["rng_states"],
            loaders
        )

        # Recover history and best model if a previous
        # session stopped during output-file writing.
        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        if checkpoint["epoch"] == best_epoch:

            save_checkpoint(
                {
                    "epoch": best_epoch,
                    "model_state_dict":
                        model.state_dict(),
                    "validation_roc_auc": best_auc,
                    "config": config
                },
                BEST_MODEL
            )

        print(
            f"\nResuming from epoch {start_epoch}"
        )

        print(
            f"Previous best validation AUC: "
            f"{best_auc:.6f}"
        )

    with open(CONFIG_PATH, "w") as file:

        json.dump(
            config,
            file,
            indent=4
        )

    print("\nConfiguration:")

    print("Training images:", len(datasets["train"]))
    print("Validation images:", len(datasets["val"]))
    print("Input resolution:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Total target epochs:", args.epochs)
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)
    print("Gradient clipping max norm:", MAX_GRAD_NORM)
    print("Random seed:", SEED)

    if start_epoch > args.epochs:

        print(
            "\nRequested number of epochs "
            "already completed."
        )

        return

    # =====================================================
    # Step 7: Training and validation loop
    # =====================================================

    training_start = time.time()

    for epoch in range(
        start_epoch,
        args.epochs + 1
    ):

        epoch_start = time.time()

        torch.cuda.reset_peak_memory_stats()

        print("\n" + "=" * 65)

        print(
            f"EPOCH {epoch}/{args.epochs}"
        )

        print("=" * 65)

        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch
        )

        val_metrics = validate(
            model,
            val_loader,
            criterion,
            device
        )

        epoch_time = (
            time.time() - epoch_start
        )

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**3
        )

        # Record epoch results
        record = {
            "epoch": epoch
        }

        for name, value in train_metrics.items():

            record[f"train_{name}"] = value

        for name, value in val_metrics.items():

            record[f"val_{name}"] = value

        record["epoch_time_seconds"] = epoch_time

        record["peak_gpu_memory_gib"] = peak_memory

        history.append(record)

        print(f"Clipped batches: {train_metrics['clipped_batches']}/{len(train_loader)}")
        print(f"Maximum pre-clipping gradient norm: {train_metrics['max_grad_norm_before_clip']:.6g}")

        # Select best model using validation ROC-AUC
        improved = val_metrics["roc_auc"] > best_auc

        if improved:

            best_auc = val_metrics["roc_auc"]
            best_epoch = epoch

        # Save complete checkpoint for resumption
        save_checkpoint(
            {
                "epoch": epoch,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "best_auc": best_auc,

                "best_epoch": best_epoch,

                "history": history,

                "config": config,

                "rng_states":
                    capture_rng_states(loaders)
            },
            LATEST_CHECKPOINT
        )

        if improved:

            save_checkpoint(
                {
                    "epoch": epoch,

                    "model_state_dict":
                        model.state_dict(),

                    "validation_roc_auc": best_auc,

                    "config": config
                },
                BEST_MODEL
            )

        # Save complete history after every epoch
        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        # Display epoch summary
        print("\nEPOCH SUMMARY")

        print(
            f"{'Metric':<15}"
            f"{'Train':>12}"
            f"{'Validation':>15}"
        )

        print("-" * 42)

        for metric in [
            "loss",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ]:

            print(
                f"{metric:<15}"
                f"{train_metrics[metric]:>12.4f}"
                f"{val_metrics[metric]:>15.4f}"
            )

        print(
            f"\nEpoch duration: "
            f"{epoch_time / 60:.2f} minutes"
        )

        print(
            f"Peak allocated GPU memory: "
            f"{peak_memory:.2f} GiB"
        )

        if improved:

            print("New best model saved.")

        print(
            f"Best validation ROC-AUC: "
            f"{best_auc:.6f}"
        )

        print("Best epoch:", best_epoch)

        print("Latest checkpoint saved.")

    # =====================================================
    # Step 8: Final training summary
    # =====================================================

    total_time = time.time() - training_start

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)

    print("Completed epochs:", args.epochs)
    print("Best epoch:", best_epoch)

    print(
        f"Best validation ROC-AUC: "
        f"{best_auc:.6f}"
    )

    print(
        f"Current session training time: "
        f"{total_time / 60:.2f} minutes"
    )

    print("\nSaved files:")

    print(BEST_MODEL)
    print(LATEST_CHECKPOINT)
    print(HISTORY_PATH)
    print(CONFIG_PATH)

    print("\nTest dataset has not been evaluated.")


if __name__ == "__main__":

    main()
