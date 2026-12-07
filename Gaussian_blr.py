from pathlib import Path
from functools import partial
import math
import time

import pandas as pd

from Degradtion import gaussian_blur

from Robustness_evaluation import (
    load_frozen_experiment,
    evaluate_condition
)


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

RESULTS_DIR = ROOT / "results" / "robustness"

SUMMARY_PATH = (
    RESULTS_DIR / "gaussian_blur_summary.csv"
)

SIGMAS = [0.5, 1.0, 2.0]

IMAGE_SIZE = 256


# =========================================================
# Main experiment
# =========================================================

def main():

    print("=" * 65)
    print("D4: GAUSSIAN BLUR EXPERIMENTS")
    print("=" * 65)

    start_time = time.monotonic()

    experiment = load_frozen_experiment()

    all_results = []

    # -----------------------------------------------------
    # Evaluate three Gaussian blur conditions
    # -----------------------------------------------------

    for index, sigma in enumerate(
        SIGMAS,
        start=1
    ):

        sigma_name = f"{sigma:.1f}".replace(".", "p")

        condition_name = (
            f"blur_sigma_{sigma_name}"
        )

        radius = math.ceil(3 * sigma)

        kernel_size = 2 * radius + 1

        print(
            f"\nExperiment {index}/{len(SIGMAS)}"
        )

        degradation = partial(
            gaussian_blur,
            sigma=sigma
        )

        condition_parameters = {

            "experiment": "D4",

            "degradation": "gaussian_blur",

            "sigma": sigma,

            "kernel_size": kernel_size,

            "kernel_radius": radius,

            "reference_size": IMAGE_SIZE,

            "output_size": IMAGE_SIZE,

            "additional_jpeg_compression": False
        }

        metrics = evaluate_condition(

            experiment=experiment,

            condition_name=condition_name,

            degradation=degradation,

            condition_parameters=condition_parameters,

            calculate_quality=True
        )

        metrics["sigma"] = sigma

        metrics["kernel_size"] = kernel_size

        all_results.append(metrics)

        # Save completed conditions
        pd.DataFrame(all_results).to_csv(
            SUMMARY_PATH,
            index=False
        )

    # -----------------------------------------------------
    # Verify experiment integrity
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
    print("GAUSSIAN BLUR: FINAL PERFORMANCE SUMMARY")
    print("=" * 85)

    classification_columns = [

        "sigma",

        "kernel_size",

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
    # Image quality and performance drop
    # -----------------------------------------------------

    print("\nIMAGE QUALITY AND PERFORMANCE DROP")

    quality_columns = [

        "sigma",

        "mean_finite_psnr",

        "mean_ssim",

        "roc_auc_drop",

        "accuracy_drop",

        "f1_drop",

        "mean_true_class_confidence_change"
    ]

    print(
        summary[quality_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Prediction flip analysis
    # -----------------------------------------------------

    print("\nPREDICTION FLIP ANALYSIS")

    flip_columns = [

        "sigma",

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
    # Execution summary
    # -----------------------------------------------------

    elapsed = time.monotonic() - start_time

    print("\n" + "=" * 65)

    print("D4 GAUSSIAN BLUR EXPERIMENTS COMPLETED")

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

    print("\nSummary saved to:")

    print(SUMMARY_PATH)


if __name__ == "__main__":

    main()
