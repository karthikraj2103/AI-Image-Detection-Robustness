from pathlib import Path
from functools import partial
import math
import time

import pandas as pd

from Degradtion import crop_image

from Robustness_evaluation import (
    load_frozen_experiment,
    evaluate_condition
)
# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

RESULTS_DIR = ROOT / "results" / "robustness"

SUMMARY_PATH = RESULTS_DIR / "cropping_summary.csv"

RETAINED_AREAS = [0.90, 0.75, 0.60]

IMAGE_SIZE = 256
# =========================================================
# Main experiment
# =========================================================

def main():

    print("=" * 65)
    print("D3: CROPPING EXPERIMENTS")
    print("=" * 65)

    start_time = time.monotonic()

    experiment = load_frozen_experiment()

    all_results = []

    # -----------------------------------------------------
    # Evaluate all three cropping conditions
    # -----------------------------------------------------

    for index, retained_area in enumerate(
        RETAINED_AREAS,
        start=1
    ):

        area_percent = round(retained_area * 100)

        condition_name = f"crop_{area_percent}"

        crop_size = round(
            IMAGE_SIZE * math.sqrt(retained_area)
        )

        actual_retained_area = (
            crop_size ** 2 / IMAGE_SIZE ** 2
        )

        print(
            f"\nExperiment {index}/"
            f"{len(RETAINED_AREAS)}"
        )

        degradation = partial(
            crop_image,
            retained_area=retained_area
        )

        condition_parameters = {

            "experiment": "D3",

            "degradation": "center_crop",

            "target_retained_area": retained_area,

            "actual_retained_area": actual_retained_area,

            "crop_position": "center",

            "crop_width": crop_size,

            "crop_height": crop_size,

            "reference_size": IMAGE_SIZE,

            "output_size": IMAGE_SIZE,

            "reconstruction_method": "bicubic",

            "additional_jpeg_compression": False,

            "quality_metrics_reason":
                "Disabled due to spatial misalignment"
        }

        metrics = evaluate_condition(

            experiment=experiment,

            condition_name=condition_name,

            degradation=degradation,

            condition_parameters=condition_parameters,

            calculate_quality=False
        )

        metrics["retained_area_percent"] = (
            area_percent
        )

        metrics["actual_retained_area_percent"] = (
            actual_retained_area * 100
        )

        metrics["crop_size"] = crop_size

        all_results.append(metrics)

        # Save partial summary
        pd.DataFrame(all_results).to_csv(
            SUMMARY_PATH,
            index=False
        )

    # -----------------------------------------------------
    # Verify experimental consistency
    # -----------------------------------------------------

    assert len(all_results) == 3

    assert len({
        result["condition"]
        for result in all_results
    }) == 3

    assert all(
        result["test_images"] == 1636
        for result in all_results
    )

    assert all(
        result["threshold"]
        == experiment["threshold"]
        for result in all_results
    )

    assert all(
        result["checkpoint_sha256"]
        == experiment["checkpoint_hash"]
        for result in all_results
    )

    assert all(
        result["manifest_sha256"]
        == experiment["manifest_hash"]
        for result in all_results
    )

    # -----------------------------------------------------
    # Save final summary
    # -----------------------------------------------------

    summary = pd.DataFrame(all_results)

    summary.to_csv(
        SUMMARY_PATH,
        index=False
    )

    # -----------------------------------------------------
    # Classification performance
    # -----------------------------------------------------

    print("\n" + "=" * 85)
    print("CROPPING: FINAL PERFORMANCE SUMMARY")
    print("=" * 85)

    classification_columns = [

        "retained_area_percent",

        "crop_size",

        "accuracy",

        "precision",

        "recall",

        "f1",

        "roc_auc",

        "fpr",

        "fnr"
    ]

    print(
        summary[classification_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Performance degradation
    # -----------------------------------------------------

    print("\nPERFORMANCE DROP")

    drop_columns = [

        "retained_area_percent",

        "actual_retained_area_percent",

        "roc_auc_drop",

        "accuracy_drop",

        "f1_drop",

        "mean_true_class_confidence_change"
    ]

    print(
        summary[drop_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Prediction flip analysis
    # -----------------------------------------------------

    print("\nPREDICTION FLIP ANALYSIS")

    flip_columns = [

        "retained_area_percent",

        "correct_to_correct",

        "correct_to_incorrect",

        "incorrect_to_correct",

        "incorrect_to_incorrect",

        "total_prediction_flips"
    ]

    print(
        summary[flip_columns].to_string(
            index=False
        )
    )

    # -----------------------------------------------------
    # Final execution summary
    # -----------------------------------------------------

    elapsed = time.monotonic() - start_time

    print("\n" + "=" * 65)
    print("D3 CROPPING EXPERIMENTS COMPLETED")
    print("=" * 65)

    print("Completed conditions:", len(summary))

    print("Images per condition:", 1636)

    print("Total image evaluations:", 3 * 1636)

    print(
        f"Total duration: {elapsed / 60:.2f} minutes"
    )

    print("Model weights unchanged.")

    print("Classification threshold unchanged.")

    print("Reference dataset unchanged.")

    print(
        "PSNR and SSIM disabled for cropping "
        "due to spatial misalignment."
    )
    print("\nSummary saved to:")
    print(SUMMARY_PATH)


if __name__ == "__main__":

    main()
