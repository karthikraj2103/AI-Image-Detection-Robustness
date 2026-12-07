from pathlib import Path
from functools import partial
import time

import pandas as pd

from Degradtion import resize_reconstruct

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
    RESULTS_DIR / "resize_interpolation_summary.csv"
)

SCALES = [0.75, 0.50, 0.25]

INTERPOLATION_METHODS = [
    "nearest",
    "bilinear",
    "bicubic",
    "lanczos"
]


# =========================================================
# Main experiment
# =========================================================

def main():

    print("=" * 65)
    print("D2: RESIZE AND INTERPOLATION EXPERIMENTS")
    print("=" * 65)

    start_time = time.monotonic()

    experiment = load_frozen_experiment()

    all_results = []

    total_conditions = (
        len(SCALES)
        * len(INTERPOLATION_METHODS)
    )

    condition_index = 0

    # -----------------------------------------------------
    # Execute all 12 conditions
    # -----------------------------------------------------

    for scale in SCALES:

        for method in INTERPOLATION_METHODS:

            condition_index += 1

            scale_percent = int(scale * 100)

            downsampled_size = round(256 * scale)

            condition_name = (
                f"resize_{scale_percent}_{method}"
            )

            print(
                f"\nExperiment {condition_index}/"
                f"{total_conditions}"
            )

            degradation = partial(
                resize_reconstruct,
                scale=scale,
                interpolation=method
            )

            condition_parameters = {

                "experiment": "D2",

                "degradation": "resize_reconstruct",

                "scale": scale,

                "scale_percent": scale_percent,

                "reference_size": 256,

                "downsampled_size": downsampled_size,

                "output_size": 256,

                "downsampling_method": "bicubic",

                "reconstruction_method": method,

                "additional_jpeg_compression": False
            }

            metrics = evaluate_condition(

                experiment=experiment,

                condition_name=condition_name,

                degradation=degradation,

                condition_parameters=condition_parameters,

                calculate_quality=True
            )

            metrics["scale"] = scale

            metrics["scale_percent"] = scale_percent

            metrics["downsampled_size"] = (
                downsampled_size
            )

            metrics["interpolation"] = method

            all_results.append(metrics)

            # Save completed results after each condition
            pd.DataFrame(all_results).to_csv(
                SUMMARY_PATH,
                index=False
            )

    # -----------------------------------------------------
    # Verify experiment integrity
    # -----------------------------------------------------

    assert len(all_results) == 12

    assert len({
        result["condition"]
        for result in all_results
    }) == 12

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

    print("\n" + "=" * 90)
    print("RESIZE AND INTERPOLATION: FINAL SUMMARY")
    print("=" * 90)

    columns = [

        "scale_percent",

        "interpolation",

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
    # Compare interpolation methods
    # -----------------------------------------------------

    for metric in [
        "roc_auc",
        "accuracy",
        "f1",
        "recall",
        "mean_finite_psnr",
        "mean_ssim"
    ]:

        pivot = summary.pivot(
            index="interpolation",
            columns="scale_percent",
            values=metric
        )

        pivot = pivot.reindex(
            index=INTERPOLATION_METHODS,
            columns=[75, 50, 25]
        )

        print(f"\n{metric.upper()} COMPARISON")

        print(
            pivot.to_string(
                float_format=lambda x: f"{x:.6f}"
            )
        )

    # -----------------------------------------------------
    # Performance drop summary
    # -----------------------------------------------------

    print("\nPERFORMANCE DROP")

    drop_columns = [

        "scale_percent",

        "interpolation",

        "roc_auc_drop",

        "accuracy_drop",

        "f1_drop",

        "mean_finite_psnr",

        "mean_ssim"
    ]

    print(
        summary[drop_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Prediction flip summary
    # -----------------------------------------------------

    print("\nPREDICTION FLIP ANALYSIS")

    flip_columns = [

        "scale_percent",

        "interpolation",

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
    # Best and worst interpolation conditions
    # -----------------------------------------------------

    best = summary.loc[
        summary["roc_auc"].idxmax()
    ]

    worst = summary.loc[
        summary["roc_auc"].idxmin()
    ]

    print("\nBEST CONDITION BY ROC-AUC")

    print("Condition:", best["condition"])

    print("ROC-AUC:", best["roc_auc"])

    print("\nWORST CONDITION BY ROC-AUC")

    print("Condition:", worst["condition"])

    print("ROC-AUC:", worst["roc_auc"])

    # -----------------------------------------------------
    # Final verification
    # -----------------------------------------------------

    elapsed = time.monotonic() - start_time

    print("\n" + "=" * 65)

    print("D2 RESIZE AND INTERPOLATION COMPLETED")

    print("=" * 65)

    print("Completed conditions:", len(summary))

    print("Images per condition:", 1636)

    print("Total image evaluations:", 12 * 1636)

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
