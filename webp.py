
from pathlib import Path
from functools import partial
import json
import time

import pandas as pd

from PIL import features

from Degradtion import webp_compression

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
    RESULTS_DIR / "webp_compression_summary.csv"
)

COMPARISON_PATH = (
    RESULTS_DIR / "jpeg_vs_webp.csv"
)

QUALITIES = [90, 70, 50, 30]


# =========================================================
# Step 1: Load corresponding JPEG results
# =========================================================

def load_jpeg_metrics(quality, experiment):

    path = METRICS_DIR / f"jpeg_q{quality}.json"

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
    print("D6: WEBP COMPRESSION EXPERIMENTS")
    print("=" * 65)

    start_time = time.monotonic()

    assert features.check("webp")

    webp_version = features.version("webp")

    print("WebP library version:", webp_version)

    # Load frozen experimental configuration

    experiment = load_frozen_experiment()

    all_results = []

    comparisons = []

    # Verify existing JPEG results

    jpeg_results = {

        quality: load_jpeg_metrics(
            quality,
            experiment
        )

        for quality in QUALITIES
    }

    print("\nExisting JPEG results verified.")

    # -----------------------------------------------------
    # Evaluate four WebP compression conditions
    # -----------------------------------------------------

    for index, quality in enumerate(
        QUALITIES,
        start=1
    ):

        condition_name = f"webp_q{quality}"

        print(
            f"\nExperiment {index}/{len(QUALITIES)}"
        )

        degradation = partial(
            webp_compression,
            quality=quality
        )

        condition_parameters = {

            "experiment": "D6",

            "degradation": "webp_compression",

            "experimental_scope":
                "supplementary_exploratory",

            "reference_format": "JPEG",

            "reference_quality": 96,

            "compression_format": "WebP",

            "webp_quality": quality,

            "lossless": False,

            "encoding_method": 4,

            "webp_library_version": webp_version,

            "chroma_subsampling": "4:2:0",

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

        metrics["webp_quality"] = quality

        all_results.append(metrics)

        # -------------------------------------------------
        # Compare JPEG and WebP
        # -------------------------------------------------

        jpeg = jpeg_results[quality]

        comparison = {

            "quality": quality,

            "jpeg_condition": f"jpeg_q{quality}",

            "webp_condition": condition_name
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

            "mean_ssim",

            "total_prediction_flips",

            "mean_true_class_confidence_change"
        ]:

            jpeg_value = jpeg[metric]

            webp_value = metrics[metric]

            comparison[f"jpeg_{metric}"] = (
                jpeg_value
            )

            comparison[f"webp_{metric}"] = (
                webp_value
            )

            comparison[
                f"webp_minus_jpeg_{metric}"
            ] = (

                webp_value - jpeg_value

                if jpeg_value is not None
                and webp_value is not None

                else None
            )

        comparisons.append(comparison)

        # Save partial summaries

        pd.DataFrame(all_results).to_csv(
            SUMMARY_PATH,
            index=False
        )

        pd.DataFrame(comparisons).to_csv(
            COMPARISON_PATH,
            index=False
        )

    # -----------------------------------------------------
    # Verify experimental consistency
    # -----------------------------------------------------

    assert len(all_results) == 4

    assert len(comparisons) == 4

    assert len({
        result["condition"]
        for result in all_results
    }) == 4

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
    # Save final summaries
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

    print("WEBP COMPRESSION: FINAL PERFORMANCE SUMMARY")

    print("=" * 85)

    columns = [

        "webp_quality",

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
    # Image quality and performance drop
    # -----------------------------------------------------

    print("\nIMAGE QUALITY AND PERFORMANCE DROP")

    quality_columns = [

        "webp_quality",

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
    # JPEG versus WebP comparison
    # -----------------------------------------------------

    print("\n" + "=" * 85)

    print("JPEG VS WEBP COMPRESSION")

    print("=" * 85)

    for metric in [

        "roc_auc",

        "accuracy",

        "recall",

        "f1",

        "fpr",

        "fnr",

        "mean_finite_psnr",

        "mean_ssim"
    ]:

        columns = [

            "quality",

            f"jpeg_{metric}",

            f"webp_{metric}",

            f"webp_minus_jpeg_{metric}"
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

        "webp_quality",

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

    print("D6 WEBP COMPRESSION EXPERIMENTS COMPLETED")

    print("=" * 65)

    print("Completed conditions:", len(summary))

    print("Images per condition:", 1636)

    print("Total image evaluations:", 4 * 1636)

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
