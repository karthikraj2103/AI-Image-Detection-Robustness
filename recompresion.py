
from pathlib import Path
from functools import partial
import json
import time

import pandas as pd

from Degradtion import jpeg_recompression

from Robustness_evaluation import (
    load_frozen_experiment,
    evaluate_condition
)


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

RESULTS_DIR = ROOT / "results" / "robustness"

METRICS_DIR = RESULTS_DIR / "metrics"

SUMMARY_PATH = (
    RESULTS_DIR / "jpeg_recompression_summary.csv"
)

COMPARISON_PATH = (
    RESULTS_DIR / "direct_vs_recompression.csv"
)

QUALITY_PAIRS = [
    (90, 70),
    (70, 50),
    (50, 30)
]


# =========================================================
# Step 1: Load corresponding direct JPEG results
# =========================================================

def load_direct_jpeg_metrics(
    quality,
    experiment
):

    path = (
        METRICS_DIR / f"jpeg_q{quality}.json"
    )

    with open(path, "r") as file:

        metrics = json.load(file)

    assert metrics["condition"] == (
        f"jpeg_q{quality}"
    )

    assert metrics["test_images"] == 1636

    assert metrics["threshold"] == (
        experiment["threshold"]
    )

    assert metrics["checkpoint_sha256"] == (
        experiment["checkpoint_hash"]
    )

    assert metrics["manifest_sha256"] == (
        experiment["manifest_hash"]
    )

    assert metrics["parameters"]["jpeg_quality"] == quality

    return metrics


# =========================================================
# Step 2: Main experiment
# =========================================================

def main():

    print("=" * 65)
    print("D5: JPEG RECOMPRESSION EXPERIMENTS")
    print("=" * 65)

    start_time = time.monotonic()

    experiment = load_frozen_experiment()

    all_results = []

    comparisons = []

    # Verify existing D1 results before starting inference
    direct_results = {

        second: load_direct_jpeg_metrics(
            second,
            experiment
        )

        for _, second in QUALITY_PAIRS
    }

    print(
        "\nDirect JPEG comparison results verified."
    )

    # -----------------------------------------------------
    # Evaluate all three recompression conditions
    # -----------------------------------------------------

    for index, (first, second) in enumerate(
        QUALITY_PAIRS,
        start=1
    ):

        condition_name = (
            f"recompress_q{first}_q{second}"
        )

        print(
            f"\nExperiment {index}/"
            f"{len(QUALITY_PAIRS)}"
        )

        degradation = partial(
            jpeg_recompression,
            first_quality=first,
            second_quality=second
        )

        condition_parameters = {

            "experiment": "D5",

            "degradation": "jpeg_recompression",

            "reference_quality": 96,

            "first_quality": first,

            "second_quality": second,

            "final_quality": second,

            "compression_sequence": [
                96,
                first,
                second
            ],

            "additional_compressions": 2,

            "chroma_subsampling": "4:4:4",

            "image_size": 256
        }

        metrics = evaluate_condition(

            experiment=experiment,

            condition_name=condition_name,

            degradation=degradation,

            condition_parameters=condition_parameters,

            calculate_quality=True
        )

        metrics["first_quality"] = first

        metrics["second_quality"] = second

        metrics["final_quality"] = second

        all_results.append(metrics)

        # -------------------------------------------------
        # Compare direct compression and recompression
        # -------------------------------------------------

        direct = direct_results[second]

        comparison = {

            "condition": condition_name,

            "first_quality": first,

            "final_quality": second,

            "direct_condition": f"jpeg_q{second}"
        }

        for metric in [

            "roc_auc",

            "accuracy",

            "precision",

            "recall",

            "f1",

            "fpr",

            "fnr",

            "mean_finite_psnr",

            "mean_ssim"
        ]:

            direct_value = direct[metric]

            repeated_value = metrics[metric]

            comparison[f"direct_{metric}"] = (
                direct_value
            )

            comparison[f"recompressed_{metric}"] = (
                repeated_value
            )

            comparison[
                f"additional_{metric}_drop"
            ] = (

                direct_value - repeated_value

                if direct_value is not None
                and repeated_value is not None

                else None
            )

        comparisons.append(comparison)

        # Save results after each completed condition
        pd.DataFrame(all_results).to_csv(
            SUMMARY_PATH,
            index=False
        )

        pd.DataFrame(comparisons).to_csv(
            COMPARISON_PATH,
            index=False
        )

    # -----------------------------------------------------
    # Verify experiment integrity
    # -----------------------------------------------------

    assert len(all_results) == 3

    assert len(comparisons) == 3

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
    # Final summaries
    # -----------------------------------------------------

    summary = pd.DataFrame(all_results)

    comparison_df = pd.DataFrame(comparisons)

    summary.to_csv(
        SUMMARY_PATH,
        index=False
    )

    comparison_df.to_csv(
        COMPARISON_PATH,
        index=False
    )

    # -----------------------------------------------------
    # Classification performance
    # -----------------------------------------------------

    print("\n" + "=" * 85)
    print("JPEG RECOMPRESSION: FINAL PERFORMANCE SUMMARY")
    print("=" * 85)

    columns = [

        "first_quality",

        "final_quality",

        "accuracy",

        "precision",

        "recall",

        "f1",

        "roc_auc",

        "fpr",

        "fnr"
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Image quality and baseline performance drop
    # -----------------------------------------------------

    print("\nIMAGE QUALITY AND PERFORMANCE DROP")

    quality_columns = [

        "first_quality",

        "final_quality",

        "mean_finite_psnr",

        "mean_ssim",

        "roc_auc_drop",

        "accuracy_drop",

        "f1_drop"
    ]

    print(
        summary[quality_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Direct vs repeated compression
    # -----------------------------------------------------

    print("\nDIRECT VS REPEATED JPEG COMPRESSION")

    for metric in [

        "roc_auc",

        "accuracy",

        "recall",

        "f1",

        "mean_finite_psnr",

        "mean_ssim"
    ]:

        columns = [

            "first_quality",

            "final_quality",

            f"direct_{metric}",

            f"recompressed_{metric}",

            f"additional_{metric}_drop"
        ]

        print(f"\n{metric.upper()} COMPARISON")

        print(
            comparison_df[columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}"
            )
        )

    # -----------------------------------------------------
    # Prediction flip analysis
    # -----------------------------------------------------

    print("\nPREDICTION FLIP ANALYSIS")

    flip_columns = [

        "first_quality",

        "final_quality",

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

    print("D5 JPEG RECOMPRESSION EXPERIMENTS COMPLETED")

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

    print("\nSaved files:")

    print(SUMMARY_PATH)

    print(COMPARISON_PATH)


if __name__ == "__main__":

    main()
