
from pathlib import Path
from functools import partial
import argparse
import json
import time

import pandas as pd

from PIL import features

from Degradtion import combined_degradation

from Comibned_config import get_combined_conditions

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

PREDICTIONS_DIR = RESULTS_DIR / "predictions"

SUMMARY_PATH = (
    RESULTS_DIR / "combined_degradation_summary.csv"
)

EXPECTED_IMAGES = 1636

EXPECTED_CONDITIONS = 27


# =========================================================
# Verify saved condition results
# =========================================================

def validate_result(metrics, condition, experiment):

    name = condition["condition_name"]

    assert metrics["condition"] == name

    assert metrics["test_images"] == EXPECTED_IMAGES

    assert metrics["threshold"] == (
        experiment["threshold"]
    )

    assert metrics["checkpoint_sha256"] == (
        experiment["checkpoint_hash"]
    )

    assert metrics["manifest_sha256"] == (
        experiment["manifest_hash"]
    )

    assert metrics["quality_metrics_enabled"] == (
        condition["calculate_quality"]
    )

    if not condition["calculate_quality"]:

        assert metrics["mean_finite_psnr"] is None

        assert metrics["mean_ssim"] is None

    # Verify confusion matrix count

    total = (

        metrics["tn"]

        + metrics["fp"]

        + metrics["fn"]

        + metrics["tp"]
    )

    assert total == EXPECTED_IMAGES

    # Verify prediction flip count

    flip_total = (

        metrics["correct_to_correct"]

        + metrics["correct_to_incorrect"]

        + metrics["incorrect_to_correct"]

        + metrics["incorrect_to_incorrect"]
    )

    assert flip_total == EXPECTED_IMAGES


# =========================================================
# Generate condition metadata
# =========================================================

def get_condition_parameters(condition):

    return {

        "experiment": "combined_degradation",

        "combination_id":
            condition["combination_id"],

        "severity":
            condition["severity"],

        "operation_sequence":
            condition["operation_sequence"],

        "operations":
            condition["operations"],

        "number_of_operations":
            len(condition["operations"]),

        "experimental_scope":
            condition["experimental_scope"],

        "quality_metrics_reason":
            condition["quality_metrics_reason"],

        "reference_format": "JPEG",

        "reference_quality": 96,

        "intermediate_image_size": 256,

        "output_image_size": 256,

        "webp_library_version":
            features.version("webp")
    }


# =========================================================
# Load previously completed condition
# =========================================================

def load_completed_condition(
    condition,
    experiment,
    condition_parameters
):

    name = condition["condition_name"]

    metrics_path = METRICS_DIR / f"{name}.json"

    predictions_path = (
        PREDICTIONS_DIR / f"{name}.csv"
    )

    # Both files must exist

    if not metrics_path.exists():

        return None

    if not predictions_path.exists():

        return None

    with open(metrics_path, "r") as file:

        metrics = json.load(file)

    # Verify the model, manifest and threshold

    validate_result(
        metrics,
        condition,
        experiment
    )

    # Convert tuples to JSON-compatible lists
    # before comparing saved parameters

    expected_parameters = json.loads(
        json.dumps(condition_parameters)
    )

    assert metrics["parameters"] == (
        expected_parameters
    ), f"Configuration mismatch: {name}"

    # Verify saved prediction alignment

    predictions = pd.read_csv(predictions_path)

    baseline = experiment["baseline_predictions"]

    assert len(predictions) == EXPECTED_IMAGES

    assert predictions["sample_index"].tolist() == (
        baseline["sample_index"].tolist()
    )

    assert predictions["label"].tolist() == (
        baseline["label"].tolist()
    )

    assert predictions["standardized_path"].tolist() == (
        baseline["standardized_path"].tolist()
    )

    assert predictions["source_path"].tolist() == (
        baseline["source_path"].tolist()
    )

    assert predictions["condition"].eq(name).all()

    probabilities = predictions["ai_probability"]

    assert probabilities.notna().all()

    assert probabilities.between(0, 1).all()

    expected_predictions = (

        probabilities >= experiment["threshold"]

    ).astype(int)

    assert expected_predictions.tolist() == (
        predictions["prediction"].tolist()
    )

    print(
        f"Previously completed condition verified: {name}"
    )

    return metrics


# =========================================================
# Add metadata for summary CSV
# =========================================================

def add_summary_metadata(metrics, condition):

    metrics = metrics.copy()

    metrics["combination_id"] = (
        condition["combination_id"]
    )

    metrics["severity"] = (
        condition["severity"]
    )

    metrics["operation_sequence"] = (
        condition["operation_sequence"]
    )

    metrics["number_of_operations"] = (
        len(condition["operations"])
    )

    metrics["experimental_scope"] = (
        condition["experimental_scope"]
    )

    return metrics


# =========================================================
# Save summary safely
# =========================================================

def save_summary(all_results):

    summary = pd.DataFrame(all_results)

    temporary_path = SUMMARY_PATH.with_suffix(
        ".tmp"
    )

    summary.to_csv(
        temporary_path,
        index=False
    )

    temporary_path.replace(SUMMARY_PATH)

    return summary


# =========================================================
# Main experiment
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--resume",

        action="store_true",

        help=(
            "Reuse verified completed conditions "
            "and evaluate remaining conditions"
        )
    )

    args = parser.parse_args()

    print("=" * 85)

    print("COMBINED DEGRADATION EXPERIMENTS")

    print("=" * 85)

    print("Resume mode:", args.resume)

    start_time = time.monotonic()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    assert features.check("webp")

    print(
        "WebP library version:",
        features.version("webp")
    )

    # Load verified configurations

    conditions = get_combined_conditions()

    assert len(conditions) == EXPECTED_CONDITIONS

    # Load the frozen model once

    experiment = load_frozen_experiment()

    all_results = []

    newly_evaluated = 0

    resumed_conditions = 0

    # -----------------------------------------------------
    # Evaluate all 27 combined conditions
    # -----------------------------------------------------

    for index, condition in enumerate(
        conditions,
        start=1
    ):

        name = condition["condition_name"]

        operations = condition["operations"]

        print("\n" + "=" * 85)

        print(
            f"Experiment {index}/{len(conditions)}"
        )

        print("Combination:", condition["combination_id"])

        print("Severity:", condition["severity"])

        print("Sequence:", condition["operation_sequence"])

        print("=" * 85)

        condition_parameters = (
            get_condition_parameters(condition)
        )

        metrics = None

        # Resume only if requested

        if args.resume:

            metrics = load_completed_condition(

                condition,

                experiment,

                condition_parameters
            )

        if metrics is not None:

            resumed_conditions += 1

        else:

            degradation = partial(

                combined_degradation,

                operations=operations
            )

            metrics = evaluate_condition(

                experiment=experiment,

                condition_name=name,

                degradation=degradation,

                condition_parameters=condition_parameters,

                calculate_quality=(
                    condition["calculate_quality"]
                )
            )

            newly_evaluated += 1

        # Verify completed condition

        validate_result(

            metrics,

            condition,

            experiment
        )

        metrics = add_summary_metadata(

            metrics,

            condition
        )

        all_results.append(metrics)

        # Save progress after every condition

        save_summary(all_results)

        print(
            f"\nCompleted conditions: "
            f"{len(all_results)}/{EXPECTED_CONDITIONS}"
        )

        print(
            f"Total elapsed time: "
            f"{(time.monotonic() - start_time) / 60:.2f} "
            f"minutes"
        )

    # -----------------------------------------------------
    # Final integrity checks
    # -----------------------------------------------------

    assert len(all_results) == EXPECTED_CONDITIONS

    assert len({

        result["condition"]

        for result in all_results

    }) == EXPECTED_CONDITIONS

    assert sum(

        result["quality_metrics_enabled"]

        for result in all_results

    ) == 18

    assert sum(

        result["experimental_scope"]
        == "original_plan"

        for result in all_results

    ) == 18

    assert sum(

        result["experimental_scope"]
        == "supplementary_exploratory"

        for result in all_results

    ) == 9

    assert (

        newly_evaluated + resumed_conditions

    ) == EXPECTED_CONDITIONS

    # Save complete summary

    summary = save_summary(all_results)

    # -----------------------------------------------------
    # Classification performance
    # -----------------------------------------------------

    print("\n" + "=" * 100)

    print("COMBINED DEGRADATION: PERFORMANCE SUMMARY")

    print("=" * 100)

    performance_columns = [

        "combination_id",

        "severity",

        "operation_sequence",

        "accuracy",

        "precision",

        "recall",

        "f1",

        "roc_auc",

        "fpr",

        "fnr"
    ]

    print(

        summary[performance_columns].to_string(

            index=False,

            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Performance drop
    # -----------------------------------------------------

    print("\nPERFORMANCE DROP RELATIVE TO BASELINE")

    drop_columns = [

        "combination_id",

        "severity",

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
    # Image quality
    # -----------------------------------------------------

    print("\nIMAGE QUALITY ANALYSIS")

    quality_columns = [

        "combination_id",

        "severity",

        "quality_metrics_enabled",

        "mean_finite_psnr",

        "mean_ssim"
    ]

    print(

        summary[quality_columns].to_string(

            index=False,

            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Prediction flips
    # -----------------------------------------------------

    print("\nPREDICTION FLIP ANALYSIS")

    flip_columns = [

        "combination_id",

        "severity",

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
    # Best and worst performing conditions
    # -----------------------------------------------------

    best = summary.loc[
        summary["roc_auc"].idxmax()
    ]

    worst = summary.loc[
        summary["roc_auc"].idxmin()
    ]

    print("\nBEST COMBINED CONDITION BY ROC-AUC")

    print("Condition:", best["condition"])

    print("ROC-AUC:", best["roc_auc"])

    print("Accuracy:", best["accuracy"])

    print("F1:", best["f1"])

    print("\nWORST COMBINED CONDITION BY ROC-AUC")

    print("Condition:", worst["condition"])

    print("ROC-AUC:", worst["roc_auc"])

    print("Accuracy:", worst["accuracy"])

    print("F1:", worst["f1"])

    # -----------------------------------------------------
    # Final execution summary
    # -----------------------------------------------------

    elapsed = time.monotonic() - start_time

    print("\n" + "=" * 85)

    print("COMBINED DEGRADATION EXPERIMENTS COMPLETED")

    print("=" * 85)

    print("Completed conditions:", len(summary))

    print("Newly evaluated conditions:", newly_evaluated)

    print("Resumed conditions:", resumed_conditions)

    print("Images per condition:", EXPECTED_IMAGES)

    print(

        "Total image evaluations represented:",

        len(summary) * EXPECTED_IMAGES
    )

    print(

        "New image evaluations in this run:",

        newly_evaluated * EXPECTED_IMAGES
    )

    print(

        f"Total runtime: {elapsed / 60:.2f} minutes"
    )

    print("Model weights unchanged.")

    print("Classification threshold unchanged.")

    print("Reference dataset unchanged.")

    print("\nSummary saved to:")

    print(SUMMARY_PATH)


if __name__ == "__main__":

    main()
