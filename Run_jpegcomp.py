from pathlib import Path
from functools import partial
import time

import pandas as pd

from Degradtion import jpeg_compression

from Robustness_evaluation import (
    load_frozen_experiment,
    evaluate_condition
)


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

RESULTS_DIR = (
    ROOT / "results" / "robustness"
)

JPEG_QUALITIES = [90, 70, 50, 30]

SUMMARY_PATH = (
    RESULTS_DIR / "jpeg_compression_summary.csv"
)


# =========================================================
# Main experiment
# =========================================================

def main():

    print("=" * 65)
    print("D1: JPEG COMPRESSION EXPERIMENTS")
    print("=" * 65)

    start_time = time.monotonic()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load the frozen model only once
    experiment = load_frozen_experiment()

    all_results = []

    # -----------------------------------------------------
    # Evaluate each JPEG quality independently
    # -----------------------------------------------------

    for index, quality in enumerate(
        JPEG_QUALITIES,
        start=1
    ):

        condition_name = f"jpeg_q{quality}"

        print(
            f"\nExperiment {index}/"
            f"{len(JPEG_QUALITIES)}"
        )

        degradation = partial(
            jpeg_compression,
            quality=quality
        )

        condition_parameters = {

            "experiment": "D1",

            "degradation": "jpeg_compression",

            "reference_quality": 96,

            "jpeg_quality": quality,

            "chroma_subsampling": "4:4:4",

            "image_size": 256,

            "additional_compressions": 1
        }

        metrics = evaluate_condition(

            experiment=experiment,

            condition_name=condition_name,

            degradation=degradation,

            condition_parameters=condition_parameters,

            calculate_quality=True
        )

        # Add quality as a separate column
        metrics["jpeg_quality"] = quality

        all_results.append(metrics)

        # Save partial summary after each condition
        pd.DataFrame(all_results).to_csv(
            SUMMARY_PATH,
            index=False
        )

    # -----------------------------------------------------
    # Verify experiment completion
    # -----------------------------------------------------

    assert len(all_results) == 4

    assert all(
        result["test_images"] == 1636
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

    assert all(
        result["threshold"]
        == experiment["threshold"]
        for result in all_results
    )

    # -----------------------------------------------------
    # Create final summary
    # -----------------------------------------------------

    summary = pd.DataFrame(all_results)

    baseline = experiment["baseline_metrics"]

    baseline_row = {

        "condition": "baseline_q96",

        "jpeg_quality": 96,

        "accuracy": baseline["accuracy"],

        "precision": baseline["precision"],

        "recall": baseline["recall"],

        "f1": baseline["f1"],

        "roc_auc": baseline["roc_auc"],

        "specificity": baseline["specificity"],

        "fpr": baseline["fpr"],

        "fnr": baseline["fnr"],

        "roc_auc_drop": 0.0,

        "accuracy_drop": 0.0,

        "f1_drop": 0.0,

        "mean_finite_psnr": None,

        "mean_ssim": 1.0,

        "test_images": 1636,

        "threshold": experiment["threshold"],

        "best_epoch": experiment["best_epoch"],

        "checkpoint_sha256":
            experiment["checkpoint_hash"],

        "manifest_sha256":
            experiment["manifest_hash"],

        "total_prediction_flips": 0,

        "prediction_flip_rate": 0.0,

        "identical_image_count": 1636,

        "correct_to_correct":
            baseline["tn"] + baseline["tp"],

        "correct_to_incorrect": 0,

        "incorrect_to_correct": 0,

        "incorrect_to_incorrect":
            baseline["fp"] + baseline["fn"],

        "mean_true_class_confidence_change": 0.0
    }

    final_summary = pd.concat(
        [
            pd.DataFrame([baseline_row]),
            summary
        ],
        ignore_index=True
    )

    final_summary.to_csv(
        SUMMARY_PATH,
        index=False
    )

    # -----------------------------------------------------
    # Display classification performance
    # -----------------------------------------------------

    print("\n" + "=" * 85)
    print("JPEG COMPRESSION: FINAL PERFORMANCE SUMMARY")
    print("=" * 85)

    classification_columns = [

        "jpeg_quality",

        "accuracy",

        "precision",

        "recall",

        "f1",

        "roc_auc",

        "fpr",

        "fnr"
    ]

    print(
        final_summary[
            classification_columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Display image quality and performance degradation
    # -----------------------------------------------------

    print("\nIMAGE QUALITY AND PERFORMANCE DROP")

    quality_columns = [

        "jpeg_quality",

        "mean_finite_psnr",

        "mean_ssim",

        "roc_auc_drop",

        "accuracy_drop",

        "f1_drop"
    ]

    print(
        final_summary[
            quality_columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Display prediction flip analysis
    # -----------------------------------------------------

    print("\nPREDICTION FLIP ANALYSIS")

    flip_columns = [

        "jpeg_quality",

        "correct_to_correct",

        "correct_to_incorrect",

        "incorrect_to_correct",

        "incorrect_to_incorrect",

        "total_prediction_flips"
    ]

    print(
        final_summary[
            flip_columns
        ].to_string(index=False)
    )

    elapsed = time.monotonic() - start_time

    print("\n" + "=" * 65)

    print("D1 JPEG COMPRESSION EXPERIMENTS COMPLETED")

    print("=" * 65)

    print("Completed degradation conditions:", 4)

    print("Images evaluated per condition:", 1636)

    print("Total degraded image evaluations:", 6544)

    print(f"Total duration: {elapsed / 60:.2f} minutes")

    print("Model weights unchanged.")

    print("Classification threshold unchanged.")

    print("Reference dataset unchanged.")

    print("\nSummary saved to:")

    print(SUMMARY_PATH)


if __name__ == "__main__":

    main()
