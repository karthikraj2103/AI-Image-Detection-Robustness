
# =========================================================
# Severity configuration
# =========================================================

SEVERITIES = {

    "light": {

        "jpeg_quality": 90,
        "webp_quality": 90,
        "resize_scale": 0.75,
        "crop_area": 0.90,
        "blur_sigma": 0.5
    },

    "moderate": {

        "jpeg_quality": 70,
        "webp_quality": 70,
        "resize_scale": 0.50,
        "crop_area": 0.75,
        "blur_sigma": 1.0
    },

    "severe": {

        "jpeg_quality": 30,
        "webp_quality": 30,
        "resize_scale": 0.25,
        "crop_area": 0.60,
        "blur_sigma": 2.0
    }
}


# =========================================================
# Combined degradation families
# =========================================================

COMBINATIONS = {

    # Original combinations

    "C1": ["resize", "jpeg"],

    "C2": ["crop", "jpeg"],

    "C3": ["blur", "jpeg"],

    "C4": ["resize", "blur"],

    "C5": ["crop", "resize", "jpeg"],

    "C6": ["blur", "resize", "jpeg"],

    # Supplementary WebP combinations

    "C7": ["resize", "webp"],

    "C8": ["crop", "webp"],

    "C9": ["blur", "webp"]
}


# =========================================================
# Generate operation parameters
# =========================================================

def get_operations(operation_names, severity):

    settings = SEVERITIES[severity]

    operations = []

    for name in operation_names:

        if name == "jpeg":

            parameters = {
                "quality": settings["jpeg_quality"]
            }

        elif name == "webp":

            parameters = {
                "quality": settings["webp_quality"]
            }

        elif name == "resize":

            parameters = {
                "scale": settings["resize_scale"],
                "interpolation": "bilinear"
            }

        elif name == "crop":

            parameters = {
                "retained_area": settings["crop_area"]
            }

        elif name == "blur":

            parameters = {
                "sigma": settings["blur_sigma"]
            }

        else:

            raise ValueError(
                f"Unknown operation: {name}"
            )

        operations.append(
            (name, parameters)
        )

    return operations


# =========================================================
# Generate all combined degradation conditions
# =========================================================

def get_combined_conditions():

    conditions = []

    for combination_id, operation_names in (
        COMBINATIONS.items()
    ):

        for severity in SEVERITIES:

            operations = get_operations(
                operation_names,
                severity
            )

            condition_name = (
                f"{combination_id.lower()}_"
                f"{'_'.join(operation_names)}_"
                f"{severity}"
            )

            contains_crop = (
                "crop" in operation_names
            )

            contains_webp = (
                "webp" in operation_names
            )

            conditions.append({

                "condition_name": condition_name,

                "combination_id": combination_id,

                "severity": severity,

                "operations": operations,

                "operation_sequence":
                    " -> ".join(operation_names),

                "calculate_quality":
                    not contains_crop,

                "quality_metrics_reason": (

                    "Disabled due to spatial misalignment"

                    if contains_crop

                    else "Spatially aligned"
                ),

                "experimental_scope": (

                    "supplementary_exploratory"

                    if contains_webp

                    else "original_plan"
                )
            })

    # Verify configuration

    assert len(conditions) == 27

    assert len({
        condition["condition_name"]
        for condition in conditions
    }) == 27

    return conditions
