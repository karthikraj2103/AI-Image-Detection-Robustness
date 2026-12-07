
import torch
import torch.nn as nn

from data_loader import (
    create_dataloaders,
    set_seed,
    BATCH_SIZE,
    IMAGE_SIZE
)

from Res_model import create_model


# Configuration
LEARNING_RATE = 1e-4
NUM_CLASSES = 2


def verify_model():

    # Step 1: Reproducibility
    set_seed(42)

    assert torch.cuda.is_available(), (
        "CUDA is unavailable"
    )

    device = torch.device("cuda:0")

    print("=" * 60)
    print("RESNET-50 MODEL VERIFICATION")
    print("=" * 60)

    print("\nDevice:", device)
    print("GPU:", torch.cuda.get_device_name(0))

    # Step 2: Create DataLoader
    datasets, loaders = create_dataloaders()

    train_loader = loaders["train"]

    # Step 3: Initialize model
    print("\nLoading pretrained ResNet-50...")

    model = create_model()

    model = model.to(device)

    model.train()

    print("Pretrained weights: ImageNet V2")
    print("Model initialization: PASSED")
    print("Classification layer:", model.fc)

    # Step 4: Count model parameters
    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        "\nTotal parameters:",
        f"{total_params:,}"
    )

    print(
        "Trainable parameters:",
        f"{trainable_params:,}"
    )

    assert total_params == trainable_params

    # Step 5: Loss function and optimizer
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\nLoss function: CrossEntropyLoss")
    print("Optimizer: AdamW")
    print("Learning rate:", LEARNING_RATE)

    # Step 6: Load one training batch
    images, labels = next(iter(train_loader))

    images = images.to(
        device,
        non_blocking=True
    )

    labels = labels.to(
        device,
        non_blocking=True
    )

    print("\nInput image shape:", images.shape)
    print("Input label shape:", labels.shape)

    assert images.shape == (
        BATCH_SIZE,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    # Reset peak memory statistics
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Step 7: Forward propagation
    optimizer.zero_grad(set_to_none=True)

    logits = model(images)

    print("\nOutput logits shape:", logits.shape)

    assert logits.shape == (
        BATCH_SIZE,
        NUM_CLASSES
    )

    assert torch.isfinite(logits).all()

    print("Forward propagation: PASSED")

    # Step 8: Compute loss
    loss = criterion(logits, labels)

    assert torch.isfinite(loss).item()

    print("\nCross-entropy loss:", loss.item())
    print("Loss computation: PASSED")

    # Step 9: Backward propagation
    loss.backward()

    gradients_checked = 0

    for name, param in model.named_parameters():

        if param.requires_grad:

            assert param.grad is not None, name

            assert torch.isfinite(
                param.grad
            ).all(), name

            gradients_checked += 1

    print("\nBackward propagation: PASSED")

    print(
        "Parameter tensors with valid gradients:",
        gradients_checked
    )

    # Step 10: Verify optimizer update
    weights_before = (
        model.fc.weight.detach().clone()
    )

    optimizer.step()

    weights_after = model.fc.weight.detach()

    assert not torch.equal(
        weights_before,
        weights_after
    )

    print("Optimizer update: PASSED")

    # Step 11: Verify probabilities
    with torch.no_grad():

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        assert torch.allclose(
            probabilities.sum(dim=1),
            torch.ones(
                BATCH_SIZE,
                device=device
            ),
            atol=1e-6
        )

    print("\nProbability shape:", probabilities.shape)
    print("Probability verification: PASSED")

    print(
        "Example AI-generated probabilities:",
        probabilities[:5, 1].cpu().tolist()
    )

    # Step 12: GPU memory verification
    torch.cuda.synchronize()

    allocated = (
        torch.cuda.memory_allocated()
        / 1024**3
    )

    peak_allocated = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved()
        / 1024**3
    )

    total_memory = (
        torch.cuda.get_device_properties(0)
        .total_memory
        / 1024**3
    )

    print("\nGPU MEMORY SUMMARY")

    print(
        f"Current allocated: "
        f"{allocated:.2f} GiB"
    )

    print(
        f"Peak allocated: "
        f"{peak_allocated:.2f} GiB"
    )

    print(
        f"Peak reserved: "
        f"{peak_reserved:.2f} GiB"
    )

    print(
        f"Total GPU memory: "
        f"{total_memory:.2f} GiB"
    )

    print(
        f"Peak allocated memory usage: "
        f"{peak_allocated / total_memory:.2%}"
    )

    print("\n" + "=" * 60)
    print("ALL RESNET-50 VERIFICATION CHECKS PASSED")
    print("=" * 60)

    print("\nModel verification completed.")
    print("No trained checkpoint has been saved.")


if __name__ == "__main__":

    verify_model()
