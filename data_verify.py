
from pathlib import Path
import pandas as pd


# Configuration
ROOT = Path(__file__).resolve().parent
MANIFESTS = ROOT / "manifests"
OUTPUT = ROOT / "Standardized_Dataset"

EXPECTED_IMAGES = 10903

EXPECTED_COUNTS = {
    ("train", 0): 4132,
    ("train", 1): 3500,
    ("val", 0): 885,
    ("val", 1): 750,
    ("test", 0): 886,
    ("test", 1): 750
}

CLASS_NAMES = {
    0: "real",
    1: "ai"
}


# Step 1: Load original and standardized manifests
original = pd.read_csv(
    MANIFESTS / "dataset_splits.csv"
)

standardized = pd.read_csv(
    MANIFESTS / "standardized_images.csv"
)

assert len(original) == EXPECTED_IMAGES
assert len(standardized) == EXPECTED_IMAGES

print("Manifest image counts: PASSED")


# Step 2: Verify source image identities
assert original["path"].is_unique
assert standardized["source_path"].is_unique
assert standardized["standardized_path"].is_unique

assert set(original["path"]) == set(
    standardized["source_path"]
)

print("Source image identity: PASSED")
print("Duplicate manifest paths: 0")


# Step 3: Verify frozen labels and splits
merged = original[
    ["path", "label", "split"]
].merge(
    standardized[
        ["source_path", "label", "split"]
    ],
    left_on="path",
    right_on="source_path",
    suffixes=("_original", "_standardized"),
    validate="one_to_one"
)

assert len(merged) == EXPECTED_IMAGES

assert (
    merged["label_original"]
    == merged["label_standardized"]
).all()

assert (
    merged["split_original"]
    == merged["split_standardized"]
).all()

print("Frozen class labels: PASSED")
print("Frozen dataset splits: PASSED")


# Step 4: Verify preprocessing metadata
assert standardized["width"].eq(256).all()
assert standardized["height"].eq(256).all()
assert standardized["mode"].eq("RGB").all()
assert standardized["format"].eq("JPEG").all()
assert standardized["jpeg_quality"].eq(96).all()
assert standardized["subsampling"].eq("4:4:4").all()

assert standardized["resize_method"].eq(
    "direct_resize"
).all()

assert standardized["interpolation"].eq(
    "bicubic"
).all()

assert standardized["center_crop"].eq(False).all()
assert standardized["padding"].eq(False).all()
assert standardized["status"].eq("verified").all()

print("Preprocessing metadata: PASSED")


# Step 5: Verify output files and directories
for row in standardized.itertuples(index=False):

    path = ROOT / row.standardized_path

    expected_parent = (
        OUTPUT
        / row.split
        / CLASS_NAMES[row.label]
    )

    assert path.parent == expected_parent, path
    assert path.is_file(), path

    assert path.stat().st_size == row.file_size_bytes, path

print("Output file existence: PASSED")
print("Output directory structure: PASSED")
print("Output file sizes: PASSED")


# Step 6: Check missing or unexpected files
expected_files = {
    ROOT / path
    for path in standardized["standardized_path"]
}

actual_files = {
    path
    for path in OUTPUT.rglob("*")
    if path.is_file()
}

assert expected_files == actual_files

print("Missing files: 0")
print("Unexpected files: 0")


# Step 7: Verify individual split manifests
for split in ["train", "val", "test"]:

    split_df = pd.read_csv(
        MANIFESTS / f"standardized_{split}.csv"
    )

    expected = standardized[
        standardized["split"] == split
    ]

    pd.testing.assert_frame_equal(
        split_df.sort_values(
            "source_path"
        ).reset_index(drop=True),

        expected.sort_values(
            "source_path"
        ).reset_index(drop=True)
    )

    print(f"{split} manifest: PASSED")


# Step 8: Verify class distribution
actual_counts = standardized.groupby(
    ["split", "label"]
).size().to_dict()

assert actual_counts == EXPECTED_COUNTS

print("Class distribution: PASSED")


# Step 9: Verify no split overlap
train = set(
    standardized.loc[
        standardized["split"] == "train",
        "source_path"
    ]
)

val = set(
    standardized.loc[
        standardized["split"] == "val",
        "source_path"
    ]
)

test = set(
    standardized.loc[
        standardized["split"] == "test",
        "source_path"
    ]
)

assert train.isdisjoint(val)
assert train.isdisjoint(test)
assert val.isdisjoint(test)

print("Train-Val overlap:", len(train & val))
print("Train-Test overlap:", len(train & test))
print("Val-Test overlap:", len(val & test))


# Final summary
print("\n" + "=" * 60)
print("FINAL DATASET VERIFICATION")
print("=" * 60)

print("Total images:", len(standardized))
print("Training images:", len(train))
print("Validation images:", len(val))
print("Testing images:", len(test))

print("\nALL DATASET INTEGRITY CHECKS PASSED")
print("Dataset ready for model training.")
