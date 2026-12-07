
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image


# Configuration
ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "Dataset"
OUTPUT = ROOT / "manifests"

OUTPUT.mkdir(parents=True, exist_ok=True)

POOLS = {
    "real_pool": 0,
    "sd_pool": 1
}

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def check_grayscale(img):

    # Native grayscale image
    if img.mode == "L":
        return "grayscale_L"

    # Unexpected color mode
    if img.mode != "RGB":
        return "unexpected_mode"

    # RGB image with identical channels
    arr = np.asarray(img)

    if (
        np.array_equal(arr[:, :, 0], arr[:, :, 1])
        and np.array_equal(arr[:, :, 1], arr[:, :, 2])
    ):
        return "grayscale_RGB"

    return "eligible"


records = []

for pool, label in POOLS.items():

    pool_dir = DATASET / pool

    if not pool_dir.is_dir():
        raise FileNotFoundError(pool_dir)

    paths = sorted(
        p for p in pool_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    counts = Counter()

    print(f"\nScanning {pool}: {len(paths)} images")

    for i, path in enumerate(paths, start=1):

        mode = None

        try:
            with Image.open(path) as img:
                img.load()
                mode = img.mode
                status = check_grayscale(img)

        except Exception as error:
            status = "read_error"
            print(f"Error: {path}: {error}")

        counts[status] += 1

        records.append({
            "path": str(path.relative_to(ROOT)),
            "pool": pool,
            "label": label,
            "mode": mode,
            "status": status
        })

        if i % 500 == 0 or i == len(paths):
            print(f"Processed {i}/{len(paths)}", flush=True)

    print(f"\nSummary: {pool}")
    print(f"Total images:       {len(paths)}")
    print(f"Grayscale L:        {counts['grayscale_L']}")
    print(f"Grayscale RGB:      {counts['grayscale_RGB']}")
    print(f"Unexpected modes:   {counts['unexpected_mode']}")
    print(f"Read errors:        {counts['read_error']}")
    print(f"Eligible images:    {counts['eligible']}")


# Save complete audit report
df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "grayscale_report.csv",
    index=False
)

# Save only eligible images
eligible = df[df["status"] == "eligible"].copy()

eligible.to_csv(
    OUTPUT / "eligible_images.csv",
    index=False
)

print("\n" + "=" * 50)
print("FINAL SUMMARY")
print("=" * 50)

print(pd.crosstab(df["pool"], df["status"]))

print(f"\nTotal inspected: {len(df)}")
print(f"Total excluded or flagged: {len(df) - len(eligible)}")
print(f"Total eligible: {len(eligible)}")

print("\nReports saved to:")
print(OUTPUT / "grayscale_report.csv")
print(OUTPUT / "eligible_images.csv")
