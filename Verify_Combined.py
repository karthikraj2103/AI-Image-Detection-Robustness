
import hashlib

import numpy as np

from PIL import Image, features

from Degradtion import (

    combined_degradation,

    jpeg_compression,

    webp_compression,

    resize_reconstruct,

    crop_image,

    gaussian_blur,

    verify_image
)

from Comibned_config import (
    get_combined_conditions
)


# =========================================================
# Image fingerprint
# =========================================================

def image_hash(image):

    return hashlib.sha256(
        image.tobytes()
    ).hexdigest()


# =========================================================
# Main verification
# =========================================================

def main():

    print("=" * 85)

    print("COMBINED DEGRADATION VERIFICATION")

    print("=" * 85)

    # Verify WebP compatibility

    assert features.check("webp")

    print(
        "WebP version:",
        features.version("webp")
    )

    # -----------------------------------------------------
    # Generate synthetic reference image
    # -----------------------------------------------------

    y, x = np.indices((256, 256))

    checkerboard = (
        ((x // 8 + y // 8) % 2) * 255
    )

    reference_array = np.stack(

        [x, y, checkerboard],

        axis=-1

    ).astype(np.uint8)

    reference = Image.fromarray(
        reference_array
    )

    original_hash = image_hash(reference)

    verify_image(reference)

    # -----------------------------------------------------
    # Load all experimental configurations
    # -----------------------------------------------------

    conditions = get_combined_conditions()

    assert len(conditions) == 27

    operation_functions = {

        "jpeg": jpeg_compression,

        "webp": webp_compression,

        "resize": resize_reconstruct,

        "crop": crop_image,

        "blur": gaussian_blur
    }

    verified = 0

    original_conditions = 0

    webp_conditions = 0

    quality_enabled_count = 0

    quality_disabled_count = 0

    # -----------------------------------------------------
    # Verify each condition
    # -----------------------------------------------------

    for index, condition in enumerate(
        conditions,
        start=1
    ):

        name = condition["condition_name"]

        operations = condition["operations"]

        # Apply combined degradation

        output = combined_degradation(
            reference,
            operations
        )

        verify_image(output)

        output_array = np.asarray(output)

        # Output integrity

        assert output_array.shape == (
            256, 256, 3
        )

        assert output_array.dtype == np.uint8

        assert np.isfinite(output_array).all()

        # Verify pixel changes

        changed_percentage = (

            np.any(
                reference_array != output_array,
                axis=2
            ).mean() * 100
        )

        assert changed_percentage > 0

        # -------------------------------------------------
        # Determinism verification
        # -------------------------------------------------

        repeated = combined_degradation(
            reference,
            operations
        )

        assert image_hash(output) == (
            image_hash(repeated)
        ), f"Non-deterministic output: {name}"

        # -------------------------------------------------
        # Sequential composition verification
        # -------------------------------------------------

        manual_output = reference.copy()

        for operation_name, parameters in (
            operations
        ):

            function = operation_functions[
                operation_name
            ]

            manual_output = function(

                manual_output,

                **parameters
            )

            verify_image(manual_output)

        assert image_hash(output) == (
            image_hash(manual_output)
        ), f"Composition mismatch: {name}"

        # -------------------------------------------------
        # Reference image integrity
        # -------------------------------------------------

        assert image_hash(reference) == (
            original_hash
        ), f"Reference modified: {name}"

        # -------------------------------------------------
        # Image-quality metric policy
        # -------------------------------------------------

        contains_crop = any(

            operation_name == "crop"

            for operation_name, _ in operations
        )

        assert condition["calculate_quality"] == (
            not contains_crop
        )

        if condition["calculate_quality"]:

            quality_enabled_count += 1

        else:

            quality_disabled_count += 1

        # -------------------------------------------------
        # Experimental scope verification
        # -------------------------------------------------

        contains_webp = any(

            operation_name == "webp"

            for operation_name, _ in operations
        )

        if contains_webp:

            assert condition["experimental_scope"] == (
                "supplementary_exploratory"
            )

            webp_conditions += 1

        else:

            assert condition["experimental_scope"] == (
                "original_plan"
            )

            original_conditions += 1

        verified += 1

        # -------------------------------------------------
        # Print condition results
        # -------------------------------------------------

        print(
            f"\nCondition {index}/{len(conditions)}"
        )

        print("Name:", name)

        print(
            "Sequence:",
            condition["operation_sequence"]
        )

        print(
            "Severity:",
            condition["severity"]
        )

        print("Parameters:", operations)

        print(
            f"Changed pixels: "
            f"{changed_percentage:.2f}%"
        )

        print(
            "Quality metrics enabled:",
            condition["calculate_quality"]
        )

        print(
            "Experimental scope:",
            condition["experimental_scope"]
        )

        print("Verification: PASSED")

    # -----------------------------------------------------
    # Verify final counts
    # -----------------------------------------------------

    assert verified == 27

    assert original_conditions == 18

    assert webp_conditions == 9

    assert quality_enabled_count == 18

    assert quality_disabled_count == 9

    # -----------------------------------------------------
    # Final verification summary
    # -----------------------------------------------------

    print("\n" + "=" * 85)

    print("COMBINED DEGRADATION VERIFICATION SUMMARY")

    print("=" * 85)

    print(
        "Total conditions verified:",
        verified
    )

    print(
        "Original conditions:",
        original_conditions
    )

    print(
        "Supplementary WebP conditions:",
        webp_conditions
    )

    print(
        "Quality metrics enabled:",
        quality_enabled_count
    )

    print(
        "Quality metrics disabled:",
        quality_disabled_count
    )

    print("Output resolution: 256 x 256")

    print("Output mode: RGB")

    print("Sequential composition: PASSED")

    print("Deterministic transformations: PASSED")

    print("Quality metric configuration: PASSED")

    print("Reference image unchanged: PASSED")

    print("ALL COMBINED DEGRADATION CHECKS PASSED")

    print("=" * 85)

    print("No model inference performed.")

    print("No dataset images modified.")

    print("No degraded images saved.")


if __name__ == "__main__":

    main()
