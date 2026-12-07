
from pathlib import Path
import argparse
import time
import math
import faulthandler

print("Starting numerical debugging script...", flush=True)

faulthandler.enable()

import torch
import torch.nn as nn

from data_loader import (
    create_dataloaders,
    set_seed,
    SEED,
    BATCH_SIZE,
    IMAGE_SIZE
)

from Res_model import create_model


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01


# =========================================================
# Step 1: Check tensors for NaN and Inf
# =========================================================

def check_tensor(tensor, name, batch):

    if not torch.isfinite(tensor).all().item():

        t = tensor.detach()

        raise RuntimeError(
            f"FIRST NON-FINITE DETECTED: {name} | "
            f"batch {batch} | "
            f"shape={tuple(t.shape)} | "
            f"NaN={torch.isnan(t).sum().item()} | "
            f"Inf={torch.isinf(t).sum().item()}"
        )


# =========================================================
# Step 2: Verify model parameters and buffers
# =========================================================

def check_model(model, batch, stage):

    for name, p in model.named_parameters():

        check_tensor(
            p.detach(),
            f"{stage}: parameter {name}",
            batch
        )

    # Check Batch Normalization running statistics
    for name, b in model.named_buffers():

        if b.is_floating_point():

            check_tensor(
                b,
                f"{stage}: buffer {name}",
                batch
            )


# =========================================================
# Step 3: Verify AdamW optimizer states
# =========================================================

def check_optimizer(model, optimizer, batch):

    for name, p in model.named_parameters():

        for key, value in optimizer.state.get(
            p, {}
        ).items():

            if (
                torch.is_tensor(value)
                and value.is_floating_point()
            ):

                check_tensor(
                    value,
                    f"AdamW state {name}.{key}",
                    batch
                )


# =========================================================
# Step 4: Main debugging function
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=1
    )

    parser.add_argument(
        "--hooks",
        action="store_true",
        help=(
            "Check intermediate layer outputs "
            "and backward gradients (slower)."
        )
    )

    args = parser.parse_args()

    if args.epochs < 1:

        parser.error("--epochs must be positive")

    print("Imports completed.", flush=True)

    # Reproducibility
    set_seed(SEED)

    assert torch.cuda.is_available(), (
        "CUDA unavailable"
    )

    device = torch.device("cuda:0")

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(
        "GPU:",
        torch.cuda.get_device_name(0),
        flush=True
    )

    # Load datasets
    print(
        "Loading manifests and DataLoaders...",
        flush=True
    )

    _, loaders = create_dataloaders()

    train_loader = loaders["train"]

    # Initialize fresh pretrained model
    print(
        "Initializing fresh pretrained ResNet-50...",
        flush=True
    )

    model = create_model().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    foreach=False,
    fused=False
)

    current = {"batch": 0}

    handles = []

    # =====================================================
    # Optional intermediate layer diagnostics
    # =====================================================

    if args.hooks:

        def make_forward_hook(name):

            def hook(module, inputs, output):

                if torch.is_tensor(output):

                    check_tensor(
                        output,
                        f"forward layer {name}",
                        current["batch"]
                    )

            return hook

        def make_grad_hook(name):

            def hook(grad):

                check_tensor(
                    grad,
                    f"backward parameter {name}",
                    current["batch"]
                )

                return grad

            return hook

        for name, module in model.named_modules():

            if not any(module.children()):

                handles.append(
                    module.register_forward_hook(
                        make_forward_hook(name)
                    )
                )

        for name, p in model.named_parameters():

            if p.requires_grad:

                handles.append(
                    p.register_hook(
                        make_grad_hook(name)
                    )
                )

    # =====================================================
    # Print configuration
    # =====================================================

    print(
        "\n" + "=" * 60
    )

    print("NUMERICAL DEBUGGING CONFIGURATION")

    print("=" * 60)

    print("Input resolution:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)
    print("Random seed:", SEED)
    print("Epochs:", args.epochs)
    print("Intermediate hooks:", args.hooks)

    print(
        "Diagnostics only: "
        "no checkpoints will be written.",
        flush=True
    )

    # =====================================================
    # Step 5: Debug training loop
    # =====================================================

    try:

        for epoch in range(1, args.epochs + 1):

            model.train()

            total_loss = 0.0
            total_samples = 0

            start = time.monotonic()

            print(
                f"\nEPOCH {epoch}/{args.epochs}",
                flush=True
            )

            for batch, (images, labels) in enumerate(
                train_loader,
                1
            ):

                current["batch"] = batch

                print(
                    f"\nBatch {batch}/{len(train_loader)}: "
                    f"starting",
                    flush=True
                )

                images = images.to(
                    device,
                    non_blocking=True
                )

                labels = labels.to(
                    device,
                    non_blocking=True
                )

                # -----------------------------------------
                # DEBUG 1: Check input tensors
                # -----------------------------------------

                check_tensor(
                    images,
                    "input images",
                    batch
                )

                assert images.shape == (
                    len(labels),
                    3,
                    IMAGE_SIZE,
                    IMAGE_SIZE
                )

                assert labels.dtype == torch.long

                assert (
                    (labels == 0) | (labels == 1)
                ).all().item()

                # -----------------------------------------
                # DEBUG 2: Check model before forward pass
                # -----------------------------------------

                check_model(
                    model,
                    batch,
                    "before forward"
                )

                optimizer.zero_grad(set_to_none=True)

                # -----------------------------------------
                # Forward propagation
                # -----------------------------------------

                logits = model(images)

                # DEBUG 3: Check logits

                check_tensor(
                    logits,
                    "output logits",
                    batch
                )

                # Check Batch Normalization statistics

                check_model(
                    model,
                    batch,
                    "after forward"
                )

                # -----------------------------------------
                # Loss computation
                # -----------------------------------------

                loss = criterion(logits, labels)

                # DEBUG 4: Check loss

                check_tensor(
                    loss,
                    "cross-entropy loss",
                    batch
                )

                # -----------------------------------------
                # Backward propagation
                # -----------------------------------------

                loss.backward()

                # DEBUG 5: Check gradients

                norms = []

                for name, p in model.named_parameters():

                    if p.requires_grad:

                        if p.grad is None:

                            raise RuntimeError(
                                f"Missing gradient: "
                                f"{name}, batch {batch}"
                            )

                        check_tensor(
                            p.grad,
                            f"gradient {name}",
                            batch
                        )

                        norms.append(
                            p.grad.detach().norm().item()
                        )

                grad_norm = math.hypot(*norms)

                # -----------------------------------------
                # Optimizer update
                # -----------------------------------------

                conv1_grad = model.conv1.weight.grad.detach()

                print(
                    f"Before AdamW update | "
                    f"Batch: {batch} | "
                    f"Gradient norm: {grad_norm:.6g} | "
                    f"Conv1 max gradient: "
                    f"{conv1_grad.abs().max().item():.6e}",
                    flush=True
                )

                optimizer.step()

                # DEBUG 6: Check updated model parameters

                check_model(
                    model,
                    batch,
                    "after optimizer step"
                )

                # DEBUG 7: Check AdamW internal state

                check_optimizer(
                    model,
                    optimizer,
                    batch
                )

                # -----------------------------------------
                # Record and display metrics
                # -----------------------------------------

                total_samples += len(labels)

                total_loss += (
                    loss.item() * len(labels)
                )

                print(
                    f"Epoch {epoch} | "
                    f"Batch {batch}/{len(train_loader)} | "
                    f"Loss: {loss.item():.6f} | "
                    f"Average: "
                    f"{total_loss / total_samples:.6f} | "
                    f"Gradient norm: {grad_norm:.6g} | "
                    f"Logits: "
                    f"[{logits.min().item():.4f}, "
                    f"{logits.max().item():.4f}] | "
                    f"Elapsed: "
                    f"{time.monotonic() - start:.1f}s",
                    flush=True
                )

            assert total_samples == len(
                train_loader.dataset
            )

            print(
                f"\nEpoch {epoch} completed: "
                f"{total_samples} images; "
                f"mean loss="
                f"{total_loss / total_samples:.6f}",
                flush=True
            )

        print("\n" + "=" * 60)

        print("ALL TRAINING NUMERICAL CHECKS PASSED")

        print("=" * 60)

        print(
            "No checkpoint saved. "
            "Validation and test not evaluated.",
            flush=True
        )

    finally:

        for handle in handles:

            handle.remove()


# =========================================================
# Execute script
# =========================================================

if __name__ == "__main__":

    main()
