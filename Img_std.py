
from pathlib import Path
from io import BytesIO

import pandas as pd
from PIL import Image, JpegImagePlugin


# Configuration
ROOT = Path(__file__).resolve().parent
MANIFESTS = ROOT / "manifests"
OUTPUT = ROOT / "Standardized_Dataset"

INPUT = MANIFESTS / "dataset_splits.csv"

IMAGE_SIZE = 256
JPEG_QUALITY = 96
SUBSAMPLING = 0

CLASS_NAMES = {
    0: "real",
    1: "ai"
}

EXPECTED_IMAGES = 10903

EXPECTED_COUNTS = {
    ("train", 0): 4132,
    ("train", 1): 3500,
    ("val", 0): 885,
    ("val", 1): 750,
    ("test", 0): 886,
    ("test", 1): 750
}


# Step 1: Load and validate frozen splits
df = pd.read_csv(INPUT)

assert len(df) == EXPECTED_IMAGES
assert df["path"].is_unique
assert df["status"].eq("eligible").all()
assert df["mode"].eq("RGB").all()

assert (
    df.groupby(["split", "label"])
    .size()
    .to_dict()
    == EXPECTED_COUNTS
)

df = df.sort_values(
    ["split", "path"]
).reset_index(drop=True)

print(f"Total source images: {len(df)}")


# Step 2: Create standardized directories
for split in ["train", "val", "test"]:

    for class_name in CLASS_NAMES.values():

        (OUTPUT / split / class_name).mkdir(
            parents=True,
            exist_ok=True
        )


# Step 3: Define standardization function
def standardize_image(img):

    # Convert to RGB
    img = img.convert("RGB")

    # Direct bicubic resize
    # No center cropping or padding
    img = img.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        resample=Image.Resampling.BICUBIC
    )

    assert img.size == (IMAGE_SIZE, IMAGE_SIZE)
    assert img.mode == "RGB"

    return img


# Step 4: Generate reference JPEG quantization tables
buffer = BytesIO()

Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE)).save(
    buffer,
    format="JPEG",
    quality=JPEG_QUALITY,
    subsampling=SUBSAMPLING
)

buffer.seek(0)

with Image.open(buffer) as reference:

    expected_quantization = reference.quantization


# Step 5: Plan output paths
output_paths = []

for row in df.itertuples(index=False):

    source_path = Path(row.path)

    class_name = CLASS_NAMES[row.label]

    # Retain original filename and extension
    # before appending the new JPEG extension
    filename = source_path.name + ".jpg"

    destination = (
        OUTPUT
        / row.split
        / class_name
        / filename
    )

    output_paths.append(destination)

assert len(set(output_paths)) == len(df), (
    "Output filename collision detected"
)


# Step 6: Standardize all images
records = []

print("\nStarting image standardization...")
print("Method: Direct bicubic resize")
print("Center cropping: No")
print("Padding: No")

for i, (row, destination) in enumerate(
    zip(
        df.itertuples(index=False),
        output_paths
    ),
    start=1
):

    source = ROOT / row.path

    try:

        with Image.open(source) as img:

            original_width, original_height = img.size

            standardized = standardize_image(img)

            # Avoid copying source metadata
            standardized.info.clear()

            standardized.save(
                destination,
                format="JPEG",
                quality=JPEG_QUALITY,
                subsampling=SUBSAMPLING
            )

        # Verify saved image
        with Image.open(destination) as saved:

            saved.load()

            assert saved.format == "JPEG"
            assert saved.mode == "RGB"

            assert saved.size == (
                IMAGE_SIZE,
                IMAGE_SIZE
            )

            assert (
                JpegImagePlugin.get_sampling(saved)
                == SUBSAMPLING
            )

            assert (
                saved.quantization
                == expected_quantization
            )

        records.append({

            "source_path": row.path,

            "standardized_path": str(
                destination.relative_to(ROOT)
            ),

            "pool": row.pool,
            "label": row.label,
            "split": row.split,

            "original_width": original_width,
            "original_height": original_height,

            "width": IMAGE_SIZE,
            "height": IMAGE_SIZE,

            "mode": "RGB",
            "format": "JPEG",
            "jpeg_quality": JPEG_QUALITY,
            "subsampling": "4:4:4",

            "resize_method": "direct_resize",
            "interpolation": "bicubic",
            "center_crop": False,
            "padding": False,

            "file_size_bytes":
                destination.stat().st_size,

            "status": "verified"
        })

    except Exception as error:

        raise RuntimeError(
            f"Standardization failed: {source}"
        ) from error

    if i % 500 == 0 or i == len(df):

        print(
            f"Processed and verified {i}/{len(df)}",
            flush=True
        )


# Step 7: Verify complete dataset
result = pd.DataFrame(records)

assert len(result) == EXPECTED_IMAGES
assert result["source_path"].is_unique
assert result["standardized_path"].is_unique
assert result["status"].eq("verified").all()

assert (
    result.groupby(["split", "label"])
    .size()
    .to_dict()
    == EXPECTED_COUNTS
)

# Verify recorded preprocessing configuration
assert result["resize_method"].eq("direct_resize").all()
assert result["interpolation"].eq("bicubic").all()
assert result["center_crop"].eq(False).all()
assert result["padding"].eq(False).all()

actual_files = {
    p for p in OUTPUT.rglob("*")
    if p.is_file()
}

assert actual_files == set(output_paths), (
    "Missing or unexpected output files detected"
)


# Step 8: Save standardized manifest
result.to_csv(
    MANIFESTS / "standardized_images.csv",
    index=False
)


# Step 9: Save split-specific manifests
for split in ["train", "val", "test"]:

    subset = result[
        result["split"] == split
    ]

    subset.to_csv(
        MANIFESTS / f"standardized_{split}.csv",
        index=False
    )


# Step 10: Print final summary
print("\n" + "=" * 60)
print("IMAGE STANDARDIZATION SUMMARY")
print("=" * 60)

summary = pd.crosstab(
    result["split"],
    result["label"]
).rename(
    columns={
        0: "Real",
        1: "AI-generated"
    }
).reindex(["train", "val", "test"])

summary["Total"] = summary.sum(axis=1)

print(summary.to_string())

print(f"\nTotal standardized: {len(result)}")
print("Failed images: 0")

print("\nPreprocessing configuration:")
print("Resolution: 256 x 256")
print("Color mode: RGB")
print("Image format: JPEG")
print("JPEG quality: 96")
print("Chroma subsampling: 4:4:4")
print("Interpolation: Bicubic")
print("Resize method: Direct resize")
print("Center cropping: No")
print("Padding: No")

print("\nAll image property checks passed.")
print("All quantization table checks passed.")
print("All dataset split counts verified.")
print("All preprocessing configuration checks passed.")

total_bytes = result["file_size_bytes"].sum()

print(
    f"\nTotal dataset size: "
    f"{total_bytes / (1024 ** 2):.2f} MB"
)

print("\nStandardized dataset:")
print(OUTPUT)

print("\nManifests saved:")

for filename in [
    "standardized_images.csv",
    "standardized_train.csv",
    "standardized_val.csv",
    "standardized_test.csv"
]:

    print(MANIFESTS / filename)

print("\nOriginal dataset remains unchanged.")
