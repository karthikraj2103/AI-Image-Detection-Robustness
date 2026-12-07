
from pathlib import Path
from collections import Counter
from itertools import combinations

import pandas as pd
import imagehash
from PIL import Image


# Configuration
ROOT = Path(__file__).resolve().parent
MANIFESTS = ROOT / "manifests"

INPUT = MANIFESTS / "eligible_images.csv"

HASH_SIZE = 8
THRESHOLD = 5
EXPECTED_IMAGES = 10903


# Load eligible images
df = pd.read_csv(INPUT)

assert len(df) == EXPECTED_IMAGES
assert df["path"].is_unique
assert df["status"].eq("eligible").all()
assert df["mode"].eq("RGB").all()

df = df.sort_values("path").reset_index(drop=True)

print(f"Total eligible images: {len(df)}")


# Step 1: Generate perceptual hashes
print("\nGenerating perceptual hashes...")

hashes = []

for i, row in enumerate(df.itertuples(index=False), start=1):

    path = ROOT / row.path

    try:
        with Image.open(path) as img:
            phash = imagehash.phash(
                img,
                hash_size=HASH_SIZE
            )

        hashes.append(str(phash))

    except Exception as error:
        raise RuntimeError(
            f"Hash generation failed: {path}"
        ) from error

    if i % 500 == 0 or i == len(df):
        print(
            f"Hashed {i}/{len(df)}",
            flush=True
        )


# Save perceptual hashes
df["phash"] = hashes

df.to_csv(
    MANIFESTS / "perceptual_hashes.csv",
    index=False
)

print("\nPerceptual hashes saved successfully.")


# Step 2: Convert hashes to integers
hash_values = [
    int(h, 16) for h in hashes
]

paths = df["path"].tolist()
labels = df["label"].tolist()

n = len(df)

total_pairs = n * (n - 1) // 2

print(f"\nTotal possible pairs: {total_pairs:,}")
print(f"Hamming distance threshold: {THRESHOLD}")


# Step 3: Compare all unique image pairs
print("\nSearching for near-duplicate candidates...")

candidates = []
counts = Counter()

for i in range(n - 1):

    hash_i = hash_values[i]

    for j in range(i + 1, n):

        # XOR followed by counting differing bits
        distance = (
            hash_i ^ hash_values[j]
        ).bit_count()

        if distance <= THRESHOLD:

            if labels[i] != labels[j]:
                pair_type = "cross_class"

            elif labels[i] == 0:
                pair_type = "real_real"

            else:
                pair_type = "ai_ai"

            candidates.append({
                "path_1": paths[i],
                "path_2": paths[j],
                "label_1": labels[i],
                "label_2": labels[j],
                "hamming_distance": distance,
                "pair_type": pair_type
            })

            counts[pair_type] += 1

    if (i + 1) % 500 == 0 or i == n - 2:

        print(
            f"Compared image {i + 1}/{n - 1} "
            f"| Candidates: {len(candidates)}",
            flush=True
        )


# Step 4: Save candidate pairs
columns = [
    "path_1",
    "path_2",
    "label_1",
    "label_2",
    "hamming_distance",
    "pair_type"
]

candidate_df = pd.DataFrame(
    candidates,
    columns=columns
)

candidate_df = candidate_df.sort_values(
    ["hamming_distance", "path_1", "path_2"]
)

candidate_df.to_csv(
    MANIFESTS / "near_duplicate_candidates.csv",
    index=False
)


# Step 5: Final summary
print("\n" + "=" * 50)
print("NEAR-DUPLICATE DETECTION SUMMARY")
print("=" * 50)

print(f"Images hashed: {n}")
print(f"Pairs compared: {total_pairs:,}")
print(f"Hamming threshold: {THRESHOLD}")

print(f"\nTotal candidate pairs: {len(candidate_df)}")

print(f"Real-Real: {counts['real_real']}")
print(f"AI-AI: {counts['ai_ai']}")
print(f"Cross-class: {counts['cross_class']}")

print(
    f"Identical perceptual hashes: "
    f"{(candidate_df['hamming_distance'] == 0).sum()}"
)

unique_flagged = (
    set(candidate_df["path_1"])
    | set(candidate_df["path_2"])
)

print(f"Unique flagged images: {len(unique_flagged)}")

print("\nDistance distribution:")

print(
    candidate_df["hamming_distance"]
    .value_counts()
    .sort_index()
    .reindex(range(THRESHOLD + 1), fill_value=0)
)

print("\nFiles saved:")
print(MANIFESTS / "perceptual_hashes.csv")
print(MANIFESTS / "near_duplicate_candidates.csv")

print("\nNo images have been removed.")
