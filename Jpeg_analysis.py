from pathlib import Path
from PIL import Image
from collections import Counter
from io import BytesIO

# Generate reference JPEG quantization tables
reference_tables = {}

sample = Image.new("RGB", (64, 64))

for quality in range(1, 101):
    buffer = BytesIO()
    sample.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)

    with Image.open(buffer) as img:
        table = tuple(img.quantization[0])
        reference_tables.setdefault(table, []).append(quality)

# Inspect real images
quality_counts = Counter()
unknown = 0

for path in Path("Dataset/real_pool").glob("*.JPEG"):
    with Image.open(path) as img:
        table = tuple(img.quantization[0])

        matches = reference_tables.get(table)

        if matches:
            quality_counts[tuple(matches)] += 1
        else:
            unknown += 1

print("=== Estimated JPEG Quality Distribution ===")

for quality, count in sorted(quality_counts.items()):
    print(f"Quality {quality}: {count} images")

print("Unmatched tables:", unknown)
print("Total inspected:", sum(quality_counts.values()) + unknown)