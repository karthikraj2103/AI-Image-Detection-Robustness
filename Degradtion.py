
from io import BytesIO
import math

from PIL import Image
from torchvision.transforms import functional as TF


# =========================================================
# Configuration
# =========================================================

IMAGE_SIZE = 256

INTERPOLATION_METHODS = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS
}


# =========================================================
# Verify image properties
# =========================================================

def verify_image(image):

    if not isinstance(image, Image.Image):

        raise TypeError("Expected a PIL image")

    if image.mode != "RGB":

        raise ValueError(
            f"Expected RGB image, got {image.mode}"
        )

    if image.size != (IMAGE_SIZE, IMAGE_SIZE):

        raise ValueError(
            f"Unexpected image size: {image.size}"
        )


# =========================================================
# D1: JPEG compression
# =========================================================

def jpeg_compression(image, quality):

    verify_image(image)

    if not isinstance(quality, int):

        raise TypeError("JPEG quality must be an integer")

    if not 1 <= quality <= 100:

        raise ValueError("JPEG quality must be in [1, 100]")

    with BytesIO() as buffer:

        image.save(
            buffer,
            format="JPEG",
            quality=quality,
            subsampling=0,
            optimize=False,
            progressive=False
        )

        buffer.seek(0)

        with Image.open(buffer) as compressed:

            output = compressed.convert("RGB")

    verify_image(output)

    return output


# =========================================================
# D2: Resize and reconstruction
# =========================================================

def resize_reconstruct(
    image,
    scale,
    interpolation="bilinear"
):

    verify_image(image)

    if not 0 < scale <= 1:

        raise ValueError("Scale must be in (0, 1]")

    if interpolation not in INTERPOLATION_METHODS:

        raise ValueError(
            f"Unknown interpolation: {interpolation}"
        )

    new_size = max(
        1,
        round(IMAGE_SIZE * scale)
    )

    # Fixed downsampling method
    downsampled = image.resize(
        (new_size, new_size),
        resample=Image.Resampling.BICUBIC
    )

    # Variable reconstruction method
    output = downsampled.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        resample=INTERPOLATION_METHODS[interpolation]
    )

    verify_image(output)

    return output


# =========================================================
# D3: Center cropping
# =========================================================

def crop_image(image, retained_area):

    verify_image(image)

    if not 0 < retained_area <= 1:

        raise ValueError(
            "Retained area must be in (0, 1]"
        )

    # Convert area ratio into linear dimension ratio
    side_ratio = math.sqrt(retained_area)

    crop_size = max(
        1,
        round(IMAGE_SIZE * side_ratio)
    )

    left = (IMAGE_SIZE - crop_size) // 2

    top = (IMAGE_SIZE - crop_size) // 2

    right = left + crop_size

    bottom = top + crop_size

    cropped = image.crop(
        (left, top, right, bottom)
    )

    # Restore original input dimensions
    output = cropped.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        resample=Image.Resampling.BICUBIC
    )

    verify_image(output)

    return output


# =========================================================
# D4: Gaussian blur
# =========================================================

def gaussian_blur(image, sigma):

    verify_image(image)

    if not math.isfinite(sigma) or sigma <= 0:

        raise ValueError(
            "Sigma must be finite and positive"
        )

    # Gaussian support: approximately +/- 3 sigma
    radius = math.ceil(3 * sigma)

    kernel_size = 2 * radius + 1

    output = TF.gaussian_blur(
        image,
        kernel_size=[kernel_size, kernel_size],
        sigma=[sigma, sigma]
    )

    verify_image(output)

    return output


# =========================================================
# D5: JPEG recompression
# =========================================================

def jpeg_recompression(
    image,
    first_quality,
    second_quality
):

    verify_image(image)

    first_compression = jpeg_compression(
        image,
        first_quality
    )

    second_compression = jpeg_compression(
        first_compression,
        second_quality
    )

    verify_image(second_compression)

    return second_compression

# =========================================================
# D6: WebP compression
# =========================================================

def webp_compression(image, quality):

    verify_image(image)

    if not isinstance(quality, int):

        raise TypeError(
            "WebP quality must be an integer"
        )

    if not 0 <= quality <= 100:

        raise ValueError(
            "WebP quality must be in [0, 100]"
        )

    with BytesIO() as buffer:

        image.save(
            buffer,
            format="WEBP",
            quality=quality,
            lossless=False,
            method=4
        )

        buffer.seek(0)

        with Image.open(buffer) as compressed:

            assert compressed.format == "WEBP"

            output = compressed.convert("RGB")

    verify_image(output)

    return output


# =========================================================
# Combined degradation pipeline
# =========================================================

def combined_degradation(image, operations):

    verify_image(image)

    if not operations:

        raise ValueError(
            "At least one degradation operation is required"
        )

    output = image.copy()

    operation_functions = {

        "jpeg": jpeg_compression,

        "webp": webp_compression,

        "resize": resize_reconstruct,

        "crop": crop_image,

        "blur": gaussian_blur
    }

    for operation_name, parameters in operations:

        if operation_name not in operation_functions:

            raise ValueError(
                f"Unknown degradation: {operation_name}"
            )

        function = operation_functions[
            operation_name
        ]

        output = function(
            output,
            **parameters
        )

        verify_image(output)

    return output

