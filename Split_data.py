
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# Configuration
ROOT = Path(__file__).resolve().parent
MANIFESTS = ROOT / "manifests"

SEED = 42
EXPECTED_IMAGES = 10903


# Step 1: Load and verify cleaned dataset
df = pd.read_csv(
    MANIFESTS / "eligible_images.csv"
)

hash_df = pd.read_csv(
    MANIFESTS / "perceptual_hashes.csv"
)

candidates = pd.read_csv(
    MANIFESTS / "near_duplicate_candidates.csv"
)

assert len(df) == EXPECTED_IMAGES
assert df["path"].is_unique
assert df["status"].eq("eligible").all()
assert df["mode"].eq("RGB").all()

assert len(hash_df) == len(df)
assert hash_df["path"].is_unique
assert set(hash_df["path"]) == set(df["path"])
assert hash_df["phash"].is_unique

assert candidates.empty, "Review duplicate candidates first"

assert df["label"].value_counts().to_dict() == {
    0: 5903,
    1: 5000
}

# Deterministic ordering
df = df.sort_values("path").reset_index(drop=True)

print("Total clean images:", len(df))
print("\nClass distribution:")
print(df["label"].value_counts().sort_index())


# Step 2: Save final clean dataset manifest
df.to_csv(
    MANIFESTS / "clean_images.csv",
    index=False
)


# Step 3: Split into training and temporary data
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=SEED,
    stratify=df["label"]
)


# Step 4: Split temporary data into validation and testing
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_df["label"]
)


# Step 5: Assign split names
train_df = train_df.assign(split="train")
val_df = val_df.assign(split="val")
test_df = test_df.assign(split="test")


# Step 6: Verify dataset integrity
train_paths = set(train_df["path"])
val_paths = set(val_df["path"])
test_paths = set(test_df["path"])

assert train_paths.isdisjoint(val_paths)
assert train_paths.isdisjoint(test_paths)
assert val_paths.isdisjoint(test_paths)

assert (
    train_paths | val_paths | test_paths
) == set(df["path"])

assert (
    len(train_df) + len(val_df) + len(test_df)
) == len(df)

assert len(train_df) == 7632
assert len(val_df) == 1635
assert len(test_df) == 1636

for subset in [train_df, val_df, test_df]:
    assert set(subset["label"]) == {0, 1}

print("\nDataset integrity checks passed.")


# Step 7: Combine all splits
split_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

assert split_df["path"].is_unique


# Step 8: Verify hash separation across splits
split_hashes = split_df.merge(
    hash_df[["path", "phash"]],
    on="path",
    validate="one_to_one"
)

hash_overlap = (
    split_hashes.groupby("phash")["split"]
    .nunique()
    .gt(1)
    .sum()
)

assert hash_overlap == 0


# Step 9: Save manifests
for name, subset in [
    ("train", train_df),
    ("val", val_df),
    ("test", test_df)
]:
    subset.sort_values("path").to_csv(
        MANIFESTS / f"{name}.csv",
        index=False
    )

split_df.sort_values(
    ["split", "path"]
).to_csv(
    MANIFESTS / "dataset_splits.csv",
    index=False
)


# Step 10: Display final distribution
print("\n" + "=" * 60)
print("DATASET SPLITTING SUMMARY")
print("=" * 60)

summary = pd.crosstab(
    split_df["split"],
    split_df["label"]
).rename(
    columns={0: "Real", 1: "AI-generated"}
).reindex(["train", "val", "test"])

summary["Total"] = summary.sum(axis=1)

summary["Dataset %"] = (
    summary["Total"] / len(df) * 100
).round(2)

summary["Real %"] = (
    summary["Real"] / summary["Total"] * 100
).round(2)

summary["AI %"] = (
    summary["AI-generated"] / summary["Total"] * 100
).round(2)

print(summary.to_string())

print("\nTotal images:", len(split_df))
print("Random seed:", SEED)

print("\nPath overlap checks:")
print("Train-Val:", len(train_paths & val_paths))
print("Train-Test:", len(train_paths & test_paths))
print("Val-Test:", len(val_paths & test_paths))

print("Perceptual hash overlap:", hash_overlap)

print("\nFiles saved:")
for filename in [
    "clean_images.csv",
    "train.csv",
    "val.csv",
    "test.csv",
    "dataset_splits.csv"
]:
    print(MANIFESTS / filename)

print("\nOriginal dataset remains unchanged.")
