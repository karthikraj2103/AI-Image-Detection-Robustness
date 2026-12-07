from pathlib import Path
from PIL import Image
from collections import Counter

root = Path("Dataset")

for folder_name in ["real_pool", "sd_pool"]:
    folder = root / folder_name

    sizes = Counter()
    modes = Counter()
    formats = Counter()
    errors = []

    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue

        try:
            with Image.open(path) as img:
                sizes[img.size] += 1
                modes[img.mode] += 1
                formats[img.format] += 1
                img.verify()
        except Exception as e:
            errors.append((path.name, str(e)))

    print(f"\n=== {folder_name} ===")
    print("Image dimensions:", sizes.most_common(10))
    print("Color modes:", modes)
    print("Image formats:", formats)
    print("Unreadable images:", len(errors))

    if errors:
        print("Examples:", errors[:5])


