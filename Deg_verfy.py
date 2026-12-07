
import hashlib

import numpy as np

from PIL import Image

from Degradtion import (
    jpeg_compression,
    resize_reconstruct,
    crop_image,
    gaussian_blur,
    jpeg_recompression,
    verify_image
)


def image_hash(image):

    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


def verify_operation(name, operation, reference):

    output = operation(reference)

    verify_image(output)

    reference_array = np.asarray(
        reference,
        dtype=np.float64
    )

    output_array = np.asarray(
        output,
        dtype=np.float64
    )

    assert output_array.shape == (256, 256, 3)

    assert np.isfinite(output_array).all()

    assert output_array.min() >= 0

    assert output_array.max() <= 255

    # Check whether the transformation changed pixels
    changed_pixels = np.any(
        reference_array != output_array,
        axis=2
    )

    changed_percentage = (
        changed_pixels.mean() * 100
    )

    mse = np.mean(
        (reference_array - output_array) ** 2
    )

    assert mse > 0, (
        f"{name}: output identical to reference"
    )

    psnr = 10 * np.log10(
        255.0 ** 2 / mse
    )

    # Check deterministic behavior
    repeated = operation(reference)

    assert image_hash(output) == image_hash(repeated)

    print(
        f"{name:35s} | "
        f"Changed: {changed_percentage:7.2f}% | "
        f"PSNR: {psnr:7.2f} dB | PASSED"
    )


def main():

    print("=" * 85)
    print("IMAGE DEGRADATION VERIFICATION")
    print("=" * 85)

    # Synthetic reference image:
    # contains both smooth and high-frequency features
    y, x = np.indices((256, 256))

    checkerboard = (
        ((x // 8 + y // 8) % 2) * 255
    )

    reference_array = np.stack(
        [
            x,
            y,
            checkerboard
        ],
        axis=-1
    ).astype(np.uint8)

    reference = Image.fromarray(
        reference_array
    )

    original_hash = image_hash(reference)

    conditions = []

    # D1: JPEG compression (4)
    for quality in [90, 70, 50, 30]:

        conditions.append((
            f"JPEG Q{quality}",
            lambda img, q=quality:
                jpeg_compression(img, q)
        ))

    # D2: Resize and interpolation (12)
    for scale in [0.75, 0.50, 0.25]:

        for method in [
            "nearest",
            "bilinear",
            "bicubic",
            "lanczos"
        ]:

            conditions.append((
                f"Resize {scale:.0%} {method}",
                lambda img, s=scale, m=method:
                    resize_reconstruct(img, s, m)
            ))

    # D3: Cropping (3)
    for area in [0.90, 0.75, 0.60]:

        conditions.append((
            f"Crop {area:.0%} retained area",
            lambda img, a=area:
                crop_image(img, a)
        ))

    # D4: Gaussian blur (3)
    for sigma in [0.5, 1.0, 2.0]:

        conditions.append((
            f"Gaussian blur sigma={sigma}",
            lambda img, s=sigma:
                gaussian_blur(img, s)
        ))

    # D5: JPEG recompression (3)
    for first, second in [
        (90, 70),
        (70, 50),
        (50, 30)
    ]:

        conditions.append((
            f"JPEG recompression Q{first}->Q{second}",
            lambda img, f=first, s=second:
                jpeg_recompression(img, f, s)
        ))

    assert len(conditions) == 25

    for name, operation in conditions:

        verify_operation(
            name,
            operation,
            reference
        )

        assert image_hash(reference) == original_hash

    print("\n" + "=" * 85)

    print("Total conditions verified:", len(conditions))

    print("Output resolution: 256 x 256")

    print("Output mode: RGB")

    print("Deterministic transformations: PASSED")

    print("Reference image unchanged: PASSED")

    print("ALL DEGRADATION CHECKS PASSED")

    print("=" * 85)

    print("No model inference performed.")
    print("No dataset images modified.")
    print("No degraded images saved.")


if __name__ == "__main__":

    main()
