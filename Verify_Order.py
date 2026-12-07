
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

from Order_config import (
    get_order_conditions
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

    print("TRANSFORMATION-ORDER VERIFICATION")

    print("=" * 85)

    assert features.check("webp")

    print(
        "WebP version:",
        features.version("webp")
    )

    # -----------------------------------------------------
    # Synthetic reference image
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

    verify_image(reference)

    original_hash = image_hash(reference)

    # -----------------------------------------------------
    # Load forward and reverse configurations
    # -----------------------------------------------------

    forward_conditions = {

        condition["condition_name"]: condition

        for condition in get_combined_conditions()
    }

    conditions = get_order_conditions()

    assert len(conditions) == 21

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

    quality_enabled = 0

    quality_disabled = 0

    different_outputs = 0

    identical_outputs = 0

    # -----------------------------------------------------
    # Verify each transformation-order condition
    # -----------------------------------------------------

    for index, condition in enumerate(
        conditions,
        start=1
    ):

        name = condition["condition_name"]

        forward_name = condition["forward_condition"]

        forward = forward_conditions[
            forward_name
        ]

        forward_operations = (
            forward["operations"]
        )

        reverse_operations = (
            condition["operations"]
        )

        # -------------------------------------------------
        # Verify configuration consistency
        # -------------------------------------------------

        assert condition["forward_operations"] == (
            forward_operations
        )

        assert reverse_operations == (
            forward_operations[::-1]
        )

        assert condition["severity"] == (
            forward["severity"]
        )

        assert condition["calculate_quality"] == (
            forward["calculate_quality"]
        )

        assert condition["experimental_scope"] == (
            forward["experimental_scope"]
        )

        # -------------------------------------------------
        # Generate both transformation outputs
        # -------------------------------------------------

        forward_output = combined_degradation(

            reference,

            forward_operations
        )

        reverse_output = combined_degradation(

            reference,

            reverse_operations
        )

        verify_image(forward_output)

        verify_image(reverse_output)

        forward_array = np.asarray(
            forward_output
        )

        reverse_array = np.asarray(
            reverse_output
        )

        assert reverse_array.shape == (
            256, 256, 3
        )

        assert reverse_array.dtype == np.uint8

        assert np.isfinite(reverse_array).all()

        # -------------------------------------------------
        # Verify deterministic reverse transformation
        # -------------------------------------------------

        repeated = combined_degradation(

            reference,

            reverse_operations
        )

        assert image_hash(reverse_output) == (
            image_hash(repeated)
        )

        # -------------------------------------------------
        # Independently apply reverse operations
        # -------------------------------------------------

        manual_output = reference.copy()

        for operation_name, parameters in (
            reverse_operations
        ):

            function = operation_functions[
                operation_name
            ]

            manual_output = function(

                manual_output,

                **parameters
            )

            verify_image(manual_output)

        assert image_hash(reverse_output) == (
            image_hash(manual_output)
        )

        # -------------------------------------------------
        # Compare forward and reverse pixel outputs
        # -------------------------------------------------

        changed_percentage = (

            np.any(

                forward_array != reverse_array,

                axis=2

            ).mean() * 100
        )

        mean_absolute_difference = np.mean(

            np.abs(

                forward_array.astype(np.float64)

                - reverse_array.astype(np.float64)
            )
        )

        if image_hash(forward_output) != (
            image_hash(reverse_output)
        ):

            different_outputs += 1

        else:

            identical_outputs += 1

        # -------------------------------------------------
        # Reference image integrity
        # -------------------------------------------------

        assert image_hash(reference) == (
            original_hash
        )

        # -------------------------------------------------
        # Image-quality configuration
        # -------------------------------------------------

        contains_crop = any(

            name == "crop"

            for name, _ in reverse_operations
        )

        assert condition["calculate_quality"] == (
            not contains_crop
        )

        if condition["calculate_quality"]:

            quality_enabled += 1

        else:

            quality_disabled += 1

        # -------------------------------------------------
        # Count original and supplementary conditions
        # -------------------------------------------------

        if condition["experimental_scope"] == (
            "supplementary_exploratory"
        ):

            webp_conditions += 1

        else:

            original_conditions += 1

        verified += 1

        # -------------------------------------------------
        # Display verification results
        # -------------------------------------------------

        print(
            f"\nCondition {index}/{len(conditions)}"
        )

        print("Name:", name)

        print("Forward condition:", forward_name)

        print(
            "Forward sequence:",
            condition["forward_sequence"]
        )

        print(
            "Reverse sequence:",
            condition["operation_sequence"]
        )

        print("Severity:", condition["severity"])

        print("Forward parameters:", forward_operations)

        print("Reverse parameters:", reverse_operations)

        print(
            "Forward vs reverse changed pixels:",
            f"{changed_percentage:.2f}%"
        )

        print(
            "Mean absolute pixel difference:",
            f"{mean_absolute_difference:.6f}"
        )

        print(
            "Quality metrics enabled:",
            condition["calculate_quality"]
        )

        print("Verification: PASSED")

    # -----------------------------------------------------
    # Final verification
    # -----------------------------------------------------

    assert verified == 21

    assert original_conditions == 12

    assert webp_conditions == 9

    assert quality_enabled == 15

    assert quality_disabled == 6

    assert (

        different_outputs + identical_outputs

    ) == 21

    print("\n" + "=" * 85)

    print("TRANSFORMATION-ORDER VERIFICATION SUMMARY")

    print("=" * 85)

    print("Total conditions verified:", verified)

    print("Original conditions:", original_conditions)

    print("Supplementary WebP conditions:", webp_conditions)

    print("Quality metrics enabled:", quality_enabled)

    print("Quality metrics disabled:", quality_disabled)

    print("Different forward/reverse outputs:", different_outputs)

    print("Identical forward/reverse outputs:", identical_outputs)

    print("Identical transformation parameters: PASSED")

    print("Reverse operation sequence: PASSED")

    print("Deterministic transformations: PASSED")

    print("Sequential composition: PASSED")

    print("Reference image unchanged: PASSED")

    print("Output resolution: 256 x 256")

    print("Output mode: RGB")

    print("ALL TRANSFORMATION-ORDER CHECKS PASSED")

    print("=" * 85)

    print("No model inference performed.")

    print("No dataset images modified.")

    print("No degraded images saved.")


if __name__ == "__main__":

    main()
