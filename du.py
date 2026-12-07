'''
from pathlib import Path
from collections import defaultdict
import hashlib

root = Path("Dataset")
folders = ["real_pool", "sd_pool"]

hashes = defaultdict(list)

for folder in folders:
    for path in sorted((root / folder).iterdir()):
        if not path.is_file():
            continue

        sha256 = hashlib.sha256()

        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                sha256.update(chunk)

        hashes[sha256.hexdigest()].append(str(path))

duplicates = [
    paths for paths in hashes.values()
    if len(paths) > 1
]

print("Total images:", sum(len(v) for v in hashes.values()))
print("Unique file hashes:", len(hashes))
print("Duplicate groups:", len(duplicates))
print("Extra duplicate copies:",
      sum(len(group) - 1 for group in duplicates))

for group in duplicates[:10]:
    print(group)
'''
from PIL import Image
from pathlib import Path

path = next(Path("Dataset/real_pool").glob("*.JPEG"))

with Image.open(path) as img:
    print("Filename:", path.name)
    print("Dimensions:", img.size)
    print("Quantization tables:", img.quantization)
    print("Metadata:", img.info.keys())