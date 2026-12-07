
'''from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent

df = pd.read_csv(
    ROOT / "manifests" / "standardized_images.csv"
)

# Original dimensions
width = df["original_width"]
height = df["original_height"]

shorter = df[
    ["original_width", "original_height"]
].min(axis=1)

longer = df[
    ["original_width", "original_height"]
].max(axis=1)

# Aspect ratio (always >= 1)
df["aspect_ratio"] = longer / shorter

# Approximate retained spatial area after center crop
df["retained_area_pct"] = 100.0

crop_mask = df["center_crop"].eq(True)

df.loc[crop_mask, "retained_area_pct"] = (
    shorter[crop_mask] / longer[crop_mask]
) * 100

df["lost_area_pct"] = 100 - df["retained_area_pct"]

print("SPATIAL AREA LOSS ANALYSIS")
print("=" * 60)

for label, name in [
    (0, "Real"),
    (1, "AI-generated")
]:

    subset = df[df["label"] == label]

    print(f"\n{name} images")
    print("-" * 40)

    print("Total images:", len(subset))

    print(
        "Square images:",
        (subset["aspect_ratio"] == 1).sum()
    )

    print(
        "Non-square images:",
        (subset["aspect_ratio"] > 1).sum()
    )

    print(
        "Mean area lost (%):",
        round(subset["lost_area_pct"].mean(), 2)
    )

    print(
        "Median area lost (%):",
        round(subset["lost_area_pct"].median(), 2)
    )

    print(
        "Maximum area lost (%):",
        round(subset["lost_area_pct"].max(), 2)
    )

    for threshold in [10, 25, 40, 50]:

        count = (
            subset["lost_area_pct"] >= threshold
        ).sum()

        print(
            f"Images losing >= {threshold}% area: "
            f"{count} ({count / len(subset):.2%})"
        )

print("\nTop 10 images with maximum area loss:")

print(
    df.nlargest(10, "lost_area_pct")[
        [
            "source_path",
            "original_width",
            "original_height",
            "lost_area_pct"
        ]
    ].to_string(index=False)
)'''


import torch
import torchvision

print("=" * 50)
print("PYTORCH ENVIRONMENT VERIFICATION")
print("=" * 50)

print("PyTorch version:", torch.__version__)
print("Torchvision version:", torchvision.__version__)
print("PyTorch CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

if torch.cuda.is_available():

    device = torch.device("cuda:0")

    print("GPU name:", torch.cuda.get_device_name(0))

    properties = torch.cuda.get_device_properties(0)

    print(
        "GPU memory:",
        round(properties.total_memory / 1024**3, 2),
        "GiB"
    )

    # Test GPU computation
    x = torch.randn(1024, 1024, device=device)
    y = torch.randn(1024, 1024, device=device)

    z = torch.matmul(x, y)

    torch.cuda.synchronize()

    print("Tensor device:", z.device)
    print("GPU computation: PASSED")

else:

    print("GPU computation: NOT TESTED")
    print("Check GPU allocation and CUDA environment.")


