
from pathlib import Path
from functools import partial
import argparse
import json
import time

import pandas as pd

from PIL import features

from Degradtion import combined_degradation

from Order_config import get_order_conditions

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
    RESULTS_DIR / "transformation_order_summary.csv"
)

COMPARISON_PATH = (
    RESULTS_DIR / "forward_vs_reverse_summary.csv"
)

PAIRED_DIR = (
    RESULTS_DIR / "order_comparisons"
)

EXPECTED_IMAGES = 1636

EXPECTED_CONDITIONS = 21


# =========================================================
# Save CSV safely
# =========================================================

def save_csv(dataframe, path):

    temporary_path = path.with_suffix(".tmp")

    dataframe.to_csv(
        temporary_path,
        index=False
    )

    temporary_path.replace(path)


# =========================================================
# Validate experimental identity
# =========================================================

def validate_metrics(
    metrics,
    condition_name,
    operations,
    calculate_quality,
    experiment
):

    assert metrics["condition"] == condition_name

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

    assert metrics["best_epoch"] == (
        experiment["best_epoch"]
    )

    assert metrics["quality_metrics_enabled"] == (
        calculate_quality
    )

    expected_operations = json.loads(
        json.dumps(operations)
    )

    actual_operations = json.loads(
        json.dumps(metrics["parameters"]["operations"])
    )

    assert actual_operations == expected_operations, (
        f"Operation configuration mismatch: {condition_name}"
    )
    assert (

        metrics["tn"]
        + metrics["fp"]
        + metrics["fn"]
        + metrics["tp"]

    ) == EXPECTED_IMAGES

    assert (

        metrics["correct_to_correct"]
        + metrics["correct_to_incorrect"]
        + metrics["incorrect_to_correct"]
        + metrics["incorrect_to_incorrect"]

    ) == EXPECTED_IMAGES

    if not calculate_quality:

        assert metrics["mean_finite_psnr"] is None

        assert metrics["mean_ssim"] is None


# =========================================================
# Load and verify saved predictions
# =========================================================

def load_predictions(
    condition_name,
    experiment
):

    path = (
        PREDICTIONS_DIR
        / f"{condition_name}.csv"
    )

    predictions = pd.read_csv(path)

    baseline = experiment["baseline_predictions"]

    assert len(predictions) == EXPECTED_IMAGES

    for column in [

        "sample_index",

        "label",

        "standardized_path",

        "source_path"
    ]:

        assert predictions[column].tolist() == (
            baseline[column].tolist()
        ), f"Alignment mismatch: {column}"

    assert predictions["condition"].eq(
        condition_name
    ).all()

    probabilities = predictions["ai_probability"]

    assert probabilities.notna().all()

    assert probabilities.between(0, 1).all()

    expected_predictions = (

        probabilities >= experiment["threshold"]

    ).astype(int)

    assert expected_predictions.tolist() == (
        predictions["prediction"].tolist()
    )

    return predictions


# =========================================================
# Load existing forward-order metrics
# =========================================================

def load_forward_metrics(
    condition,
    experiment
):

    name = condition["forward_condition"]

    path = METRICS_DIR / f"{name}.json"

    with open(path, "r") as file:

        metrics = json.load(file)

    validate_metrics(

        metrics,

        name,

        condition["forward_operations"],

        condition["calculate_quality"],

        experiment
    )

    assert metrics["parameters"]["severity"] == (
        condition["severity"]
    )

    assert metrics["parameters"]["experimental_scope"] == (
        condition["experimental_scope"]
    )

    return metrics


# =========================================================
# Reverse-order condition metadata
# =========================================================

def get_condition_parameters(condition):

    return {

        "experiment": "transformation_order",

        "order_id": condition["order_id"],

        "combination_id":
            condition["combination_id"],

        "severity": condition["severity"],

        "forward_condition":
            condition["forward_condition"],

        "forward_sequence":
            condition["forward_sequence"],

        "operation_sequence":
            condition["operation_sequence"],

        "forward_operations":
            condition["forward_operations"],

        "operations":
            condition["operations"],

        "number_of_operations": 2,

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
# Resume completed reverse conditions
# =========================================================

def load_completed_condition(
    condition,
    parameters,
    experiment
):

    name = condition["condition_name"]

    metrics_path = METRICS_DIR / f"{name}.json"

    predictions_path = (
        PREDICTIONS_DIR / f"{name}.csv"
    )

    if not metrics_path.exists():

        return None

    if not predictions_path.exists():

        return None

    with open(metrics_path, "r") as file:

        metrics = json.load(file)

    validate_metrics(

        metrics,

        name,

        condition["operations"],

        condition["calculate_quality"],

        experiment
    )

    expected_parameters = json.loads(
        json.dumps(parameters)
    )

    assert metrics["parameters"] == (
        expected_parameters
    )

    load_predictions(
        name,
        experiment
    )

    print(
        "Previously completed condition verified:",
        name
    )

    return metrics


# =========================================================
# Direct paired prediction comparison
# =========================================================

def compare_predictions(
    condition,
    experiment
):

    forward_name = condition["forward_condition"]

    reverse_name = condition["condition_name"]

    forward = load_predictions(

        forward_name,

        experiment
    )

    reverse = load_predictions(

        reverse_name,

        experiment
    )

    paired = forward[

        [
            "sample_index",
            "source_path",
            "standardized_path",
            "label"
        ]

    ].copy()

    paired["forward_probability"] = (
        forward["ai_probability"]
    )

    paired["reverse_probability"] = (
        reverse["ai_probability"]
    )

    paired["forward_prediction"] = (
        forward["prediction"]
    )

    paired["reverse_prediction"] = (
        reverse["prediction"]
    )

    paired["forward_correct"] = (

        paired["forward_prediction"]
        == paired["label"]
    )

    paired["reverse_correct"] = (

        paired["reverse_prediction"]
        == paired["label"]
    )

    paired["probability_change"] = (

        paired["reverse_probability"]

        - paired["forward_probability"]
    )

    paired["forward_true_class_confidence"] = (

        paired["forward_probability"].where(

            paired["label"] == 1,

            1 - paired["forward_probability"]
        )
    )

    paired["reverse_true_class_confidence"] = (

        paired["reverse_probability"].where(

            paired["label"] == 1,

            1 - paired["reverse_probability"]
        )
    )

    paired["true_class_confidence_change"] = (

        paired["reverse_true_class_confidence"]

        - paired["forward_true_class_confidence"]
    )

    paired["prediction_flip"] = (

        paired["forward_prediction"]

        != paired["reverse_prediction"]
    )

    # Forward correct -> Reverse correct

    correct_to_correct = (

        paired["forward_correct"]

        & paired["reverse_correct"]
    )

    # Forward correct -> Reverse incorrect

    correct_to_incorrect = (

        paired["forward_correct"]

        & ~paired["reverse_correct"]
    )

    # Forward incorrect -> Reverse correct

    incorrect_to_correct = (

        ~paired["forward_correct"]

        & paired["reverse_correct"]
    )

    # Forward incorrect -> Reverse incorrect

    incorrect_to_incorrect = (

        ~paired["forward_correct"]

        & ~paired["reverse_correct"]
    )

    paired["order_flip_category"] = ""

    paired.loc[

        correct_to_correct,

        "order_flip_category"

    ] = "correct_to_correct"

    paired.loc[

        correct_to_incorrect,

        "order_flip_category"

    ] = "correct_to_incorrect"

    paired.loc[

        incorrect_to_correct,

        "order_flip_category"

    ] = "incorrect_to_correct"

    paired.loc[

        incorrect_to_incorrect,

        "order_flip_category"

    ] = "incorrect_to_incorrect"

    assert paired["order_flip_category"].ne("").all()

    paired["forward_condition"] = forward_name

    paired["reverse_condition"] = reverse_name

    paired["order_id"] = condition["order_id"]

    paired["severity"] = condition["severity"]

    # Save per-image paired comparisons

    paired_path = PAIRED_DIR / f"{reverse_name}.csv"

    save_csv(
        paired,
        paired_path
    )

    statistics = {

        "forward_correct_to_reverse_correct":
            int(correct_to_correct.sum()),

        "forward_correct_to_reverse_incorrect":
            int(correct_to_incorrect.sum()),

        "forward_incorrect_to_reverse_correct":
            int(incorrect_to_correct.sum()),

        "forward_incorrect_to_reverse_incorrect":
            int(incorrect_to_incorrect.sum()),

        "order_prediction_flips":
            int(paired["prediction_flip"].sum()),

        "order_prediction_flip_rate":
            float(paired["prediction_flip"].mean()),

        "mean_absolute_probability_change":
            float(
                paired["probability_change"].abs().mean()
            ),

        "mean_true_class_confidence_change":
            float(
                paired["true_class_confidence_change"].mean()
            )
    }

    assert (

        statistics[
            "forward_correct_to_reverse_correct"
        ]

        + statistics[
            "forward_correct_to_reverse_incorrect"
        ]

        + statistics[
            "forward_incorrect_to_reverse_correct"
        ]

        + statistics[
            "forward_incorrect_to_reverse_incorrect"
        ]

    ) == EXPECTED_IMAGES

    assert statistics["order_prediction_flips"] == (

        statistics[
            "forward_correct_to_reverse_incorrect"
        ]

        + statistics[
            "forward_incorrect_to_reverse_correct"
        ]
    )

    return statistics


# =========================================================
# Compare forward and reverse aggregate metrics
# =========================================================

def compare_metrics(
    forward,
    reverse,
    condition
):

    comparison = {

        "order_id": condition["order_id"],

        "combination_id":
            condition["combination_id"],

        "severity": condition["severity"],

        "forward_condition":
            condition["forward_condition"],

        "reverse_condition":
            condition["condition_name"],

        "forward_sequence":
            condition["forward_sequence"],

        "reverse_sequence":
            condition["operation_sequence"],

        "experimental_scope":
            condition["experimental_scope"]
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

        forward_value = forward[metric]

        reverse_value = reverse[metric]

        comparison[f"forward_{metric}"] = (
            forward_value
        )

        comparison[f"reverse_{metric}"] = (
            reverse_value
        )

        difference = (

            reverse_value - forward_value

            if forward_value is not None
            and reverse_value is not None

            else None
        )

        comparison[
            f"reverse_minus_forward_{metric}"
        ] = difference

        comparison[
            f"absolute_order_difference_{metric}"
        ] = (

            abs(difference)

            if difference is not None

            else None
        )

    return comparison


# =========================================================
# Main experiment
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--resume",

        action="store_true",

        help="Reuse verified completed conditions"
    )

    args = parser.parse_args()

    start_time = time.monotonic()

    print("=" * 85)

    print("TRANSFORMATION-ORDER EXPERIMENTS")

    print("=" * 85)

    print("Resume mode:", args.resume)

    assert features.check("webp")

    print(
        "WebP version:",
        features.version("webp")
    )

    PAIRED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    conditions = get_order_conditions()

    assert len(conditions) == EXPECTED_CONDITIONS

    experiment = load_frozen_experiment()

    all_results = []

    comparisons = []

    newly_evaluated = 0

    resumed_conditions = 0

    # -----------------------------------------------------
    # Verify every forward condition before inference
    # -----------------------------------------------------

    forward_results = {}

    for condition in conditions:

        name = condition["forward_condition"]

        forward_results[name] = (
            load_forward_metrics(
                condition,
                experiment
            )
        )

        load_predictions(
            name,
            experiment
        )

    assert len(forward_results) == 21

    print("\nAll 21 forward conditions verified.")

    # -----------------------------------------------------
    # Evaluate reverse-order conditions
    # -----------------------------------------------------

    for index, condition in enumerate(
        conditions,
        start=1
    ):

        name = condition["condition_name"]

        print("\n" + "=" * 85)

        print(
            f"Experiment {index}/{EXPECTED_CONDITIONS}"
        )

        print("Order ID:", condition["order_id"])

        print("Severity:", condition["severity"])

        print(
            "Forward:",
            condition["forward_sequence"]
        )

        print(
            "Reverse:",
            condition["operation_sequence"]
        )

        print("=" * 85)

        parameters = get_condition_parameters(
            condition
        )

        metrics = None

        if args.resume:

            metrics = load_completed_condition(

                condition,

                parameters,

                experiment
            )

        if metrics is not None:

            resumed_conditions += 1

        else:

            degradation = partial(

                combined_degradation,

                operations=condition["operations"]
            )

            metrics = evaluate_condition(

                experiment=experiment,

                condition_name=name,

                degradation=degradation,

                condition_parameters=parameters,

                calculate_quality=(
                    condition["calculate_quality"]
                )
            )

            newly_evaluated += 1

        # Verify reverse condition

        validate_metrics(

            metrics,

            name,

            condition["operations"],

            condition["calculate_quality"],

            experiment
        )

        # Compare forward and reverse aggregate results

        forward = forward_results[
            condition["forward_condition"]
        ]

        comparison = compare_metrics(

            forward,

            metrics,

            condition
        )

        # Compare paired per-image predictions

        paired_statistics = compare_predictions(

            condition,

            experiment
        )

        comparison.update(
            paired_statistics
        )

        comparisons.append(
            comparison
        )

        # Save reverse condition metadata

        metrics = metrics.copy()

        metrics["order_id"] = (
            condition["order_id"]
        )

        metrics["severity"] = (
            condition["severity"]
        )

        metrics["forward_condition"] = (
            condition["forward_condition"]
        )

        metrics["operation_sequence"] = (
            condition["operation_sequence"]
        )

        metrics["experimental_scope"] = (
            condition["experimental_scope"]
        )

        all_results.append(metrics)

        # Save progress

        save_csv(

            pd.DataFrame(all_results),

            SUMMARY_PATH
        )

        save_csv(

            pd.DataFrame(comparisons),

            COMPARISON_PATH
        )

        print("\nFORWARD VS REVERSE")

        print(
            "Forward ROC-AUC:",
            f"{forward['roc_auc']:.6f}"
        )

        print(
            "Reverse ROC-AUC:",
            f"{metrics['roc_auc']:.6f}"
        )

        print(
            "ROC-AUC difference:",
            f"{comparison['reverse_minus_forward_roc_auc']:+.6f}"
        )

        print(
            "Order prediction flips:",
            comparison["order_prediction_flips"]
        )

        print(
            f"Completed conditions: "
            f"{len(all_results)}/{EXPECTED_CONDITIONS}"
        )

    # -----------------------------------------------------
    # Final integrity checks
    # -----------------------------------------------------

    assert len(all_results) == 21

    assert len(comparisons) == 21

    assert len({

        result["condition"]

        for result in all_results

    }) == 21

    assert sum(

        result["quality_metrics_enabled"]

        for result in all_results

    ) == 15

    assert sum(

        result["experimental_scope"]
        == "original_plan"

        for result in all_results

    ) == 12

    assert sum(

        result["experimental_scope"]
        == "supplementary_exploratory"

        for result in all_results

    ) == 9

    assert (

        newly_evaluated + resumed_conditions

    ) == 21

    summary = pd.DataFrame(all_results)

    comparison_df = pd.DataFrame(comparisons)

    save_csv(
        summary,
        SUMMARY_PATH
    )

    save_csv(
        comparison_df,
        COMPARISON_PATH
    )

    # Read final files back from disk

    saved_summary = pd.read_csv(SUMMARY_PATH)

    saved_comparison = pd.read_csv(COMPARISON_PATH)

    assert len(saved_summary) == 21

    assert len(saved_comparison) == 21

    assert saved_summary["condition"].nunique() == 21

    assert saved_comparison[
        "reverse_condition"
    ].nunique() == 21

    print("\nFinal summary file verification: PASSED")

    # -----------------------------------------------------
    # Reverse-order performance summary
    # -----------------------------------------------------

    print("\n" + "=" * 100)

    print("TRANSFORMATION-ORDER PERFORMANCE SUMMARY")

    print("=" * 100)

    columns = [

        "order_id",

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

        summary[columns].to_string(

            index=False,

            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Forward versus reverse ROC-AUC
    # -----------------------------------------------------

    print("\nFORWARD VS REVERSE ROC-AUC")

    columns = [

        "order_id",

        "severity",

        "forward_roc_auc",

        "reverse_roc_auc",

        "reverse_minus_forward_roc_auc"
    ]

    print(

        comparison_df[columns].to_string(

            index=False,

            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Forward versus reverse recall and F1
    # -----------------------------------------------------

    print("\nFORWARD VS REVERSE RECALL AND F1")

    columns = [

        "order_id",

        "severity",

        "forward_recall",

        "reverse_recall",

        "reverse_minus_forward_recall",

        "forward_f1",

        "reverse_f1",

        "reverse_minus_forward_f1"
    ]

    print(

        comparison_df[columns].to_string(

            index=False,

            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Direct order-related prediction flips
    # -----------------------------------------------------

    print("\nDIRECT ORDER-RELATED PREDICTION FLIPS")

    columns = [

        "order_id",

        "severity",

        "forward_correct_to_reverse_incorrect",

        "forward_incorrect_to_reverse_correct",

        "order_prediction_flips",

        "order_prediction_flip_rate"
    ]

    print(

        comparison_df[columns].to_string(

            index=False,

            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Most order-sensitive condition
    # -----------------------------------------------------

    most_sensitive = comparison_df.loc[

        comparison_df[
            "absolute_order_difference_roc_auc"
        ].idxmax()
    ]

    print("\nMOST ORDER-SENSITIVE CONDITION")

    print("Order ID:", most_sensitive["order_id"])

    print("Severity:", most_sensitive["severity"])

    print(
        "Forward:",
        most_sensitive["forward_sequence"]
    )

    print(
        "Reverse:",
        most_sensitive["reverse_sequence"]
    )

    print(
        "Forward ROC-AUC:",
        most_sensitive["forward_roc_auc"]
    )

    print(
        "Reverse ROC-AUC:",
        most_sensitive["reverse_roc_auc"]
    )

    print(
        "Absolute ROC-AUC difference:",
        most_sensitive[
            "absolute_order_difference_roc_auc"
        ]
    )

    # -----------------------------------------------------
    # Final execution summary
    # -----------------------------------------------------

    elapsed = time.monotonic() - start_time

    print("\n" + "=" * 85)

    print("TRANSFORMATION-ORDER EXPERIMENTS COMPLETED")

    print("=" * 85)

    print("Completed conditions:", len(summary))

    print("Newly evaluated conditions:", newly_evaluated)

    print("Resumed conditions:", resumed_conditions)

    print("Forward conditions reused:", len(forward_results))

    print("Images per condition:", EXPECTED_IMAGES)

    print(
        "Total reverse image evaluations represented:",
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

    print("\nSaved files:")

    print(SUMMARY_PATH)

    print(COMPARISON_PATH)

    print(PAIRED_DIR)


if __name__ == "__main__":

    main()
