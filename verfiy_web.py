
import hashlib

import numpy as np

from PIL import Image, features

from Degradtion import (
    webp_compression,
    verify_image
)

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)


def image_hash(image):

    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


def main():

    print("=" * 85)
    print("WEBP DEGRADATION VERIFICATION")
    print("=" * 85)

    assert features.check("webp")

    print("WebP supported:", features.check("webp"))
    print("WebP version:", features.version("webp"))

    # Same synthetic reference used in previous
    # individual degradation verification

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

    qualities = [90, 70, 50, 30]

    for quality in qualities:

        output = webp_compression(
            reference,
            quality
        )

        verify_image(output)

        output_array = np.asarray(output)

        assert output_array.shape == (
            256, 256, 3
        )

        assert output_array.dtype == np.uint8

        assert np.isfinite(output_array).all()

        # Verify that the transformation changes pixels

        changed_pixels = np.any(
            reference_array != output_array,
            axis=2
        )

        changed_percentage = (
            changed_pixels.mean() * 100
        )

        assert changed_percentage > 0

        # Image quality metrics

        psnr = peak_signal_noise_ratio(
            reference_array,
            output_array,
            data_range=255
        )

        ssim = structural_similarity(
            reference_array,
            output_array,
            channel_axis=2,
            data_range=255,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False
        )

        assert np.isfinite(psnr)

        assert np.isfinite(ssim)

        assert -1 <= ssim <= 1

        # Verify deterministic behavior

        repeated = webp_compression(
            reference,
            quality
        )

        assert image_hash(output) == (
            image_hash(repeated)
        )

        # Verify original image unchanged

        assert image_hash(reference) == (
            original_hash
        )

        print(
            f"WebP Q{quality} | "
            f"Changed: {changed_percentage:.2f}% | "
            f"PSNR: {psnr:.2f} dB | "
            f"SSIM: {ssim:.6f} | PASSED"
        )

    print("\n" + "=" * 85)

    print("Total WebP conditions verified:", 4)

    print("Output resolution: 256 x 256")

    print("Output mode: RGB")

    print("Deterministic transformations: PASSED")

    print("Reference image unchanged: PASSED")

    print("ALL WEBP DEGRADATION CHECKS PASSED")

    print("=" * 85)

    print("No model inference performed.")
    print("No dataset images modified.")
    print("No degraded images saved.")


if __name__ == "__main__":

    main()
