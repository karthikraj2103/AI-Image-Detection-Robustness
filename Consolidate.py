
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from Comibned_config import get_combined_conditions
from Order_config import get_order_conditions


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

RESULTS_DIR = ROOT / "results"

ROBUSTNESS_DIR = RESULTS_DIR / "robustness"

METRICS_DIR = ROBUSTNESS_DIR / "metrics"

PREDICTIONS_DIR = ROBUSTNESS_DIR / "predictions"

ANALYSIS_DIR = RESULTS_DIR / "analysis"

ANALYSIS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXPECTED_IMAGES = 1636

EXPECTED_REAL = 886

EXPECTED_AI = 750

EXPECTED_CONDITIONS = 78

TOLERANCE = 1e-8


# =========================================================
# Load JSON
# =========================================================

def load_json(path):

    with open(path, "r") as file:

        return json.load(file)


# =========================================================
# Numerical verification
# =========================================================

def verify_value(actual, expected, name):

    assert np.isclose(
        actual,
        expected,
        atol=TOLERANCE,
        rtol=0
    ), (
        f"{name}: "
        f"actual={actual}, expected={expected}"
    )


# =========================================================
# Recalculate classification metrics
# =========================================================

def calculate_metrics(labels, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {

        "accuracy": accuracy_score(
            labels, predictions
        ),

        "precision": precision_score(
            labels, predictions,
            zero_division=0
        ),

        "recall": recall_score(
            labels, predictions,
            zero_division=0
        ),

        "f1": f1_score(
            labels, predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            labels, probabilities
        ),

        "specificity": tn / (tn + fp),

        "fpr": fp / (tn + fp),

        "fnr": fn / (fn + tp),

        "tn": int(tn),

        "fp": int(fp),

        "fn": int(fn),

        "tp": int(tp)
    }


# =========================================================
# Verify saved classification metrics
# =========================================================

def verify_metrics(stored, recalculated, condition):

    for metric, value in recalculated.items():

        assert metric in stored, (
            f"{condition}: Missing metric {metric}"
        )

        verify_value(
            stored[metric],
            value,
            f"{condition}: {metric}"
        )


# =========================================================
# Verify prediction file
# =========================================================

def verify_predictions(
    predictions,
    baseline,
    threshold,
    condition
):

    assert len(predictions) == EXPECTED_IMAGES

    assert predictions["sample_index"].is_unique

    for column in [

        "sample_index",
        "label",
        "source_path",
        "standardized_path"
    ]:

        assert predictions[column].tolist() == (
            baseline[column].tolist()
        ), (
            f"{condition}: "
            f"Alignment mismatch in {column}"
        )

    probabilities = predictions[
        "ai_probability"
    ].to_numpy()

    labels = predictions["label"].to_numpy()

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    predicted = (
        probabilities >= threshold
    ).astype(int)

    assert np.array_equal(

        predicted,

        predictions["prediction"].to_numpy()

    ), f"{condition}: Prediction mismatch"

    return calculate_metrics(

        labels,
        probabilities,
        threshold
    )


# =========================================================
# Individual degradation classification
# =========================================================

def get_individual_family(condition):

    prefixes = {

        "jpeg_": ("D1", "JPEG compression"),

        "resize_": ("D2", "Resize and interpolation"),

        "crop_": ("D3", "Cropping"),

        "blur_": ("D4", "Gaussian blur"),

        "recompress_": ("D5", "JPEG recompression"),

        "webp_": ("D6", "WebP compression")
    }

    for prefix, family in prefixes.items():

        if condition.startswith(prefix):

            return family

    raise ValueError(
        f"Unknown individual condition: {condition}"
    )


# =========================================================
# Main
# =========================================================

def main():

    print("=" * 85)

    print("CONSOLIDATED RESULTS VERIFICATION")

    print("=" * 85)

    # -----------------------------------------------------
    # Load baseline
    # -----------------------------------------------------

    baseline_metrics = load_json(

        RESULTS_DIR / "baseline_metrics.json"
    )

    threshold_info = load_json(

        RESULTS_DIR / "selected_threshold.json"
    )

    baseline = pd.read_csv(

        RESULTS_DIR / "baseline_predictions_indexed.csv"
    )

    threshold = float(
        baseline_metrics["threshold"]
    )

    assert len(baseline) == EXPECTED_IMAGES

    assert baseline["sample_index"].is_unique

    assert np.array_equal(

        baseline["sample_index"].to_numpy(),

        np.arange(EXPECTED_IMAGES)
    )

    assert (
        baseline["label"] == 0
    ).sum() == EXPECTED_REAL

    assert (
        baseline["label"] == 1
    ).sum() == EXPECTED_AI

    # Check threshold metadata when available

    for key in ["selected_threshold", "threshold"]:

        if key in threshold_info:

            verify_value(

                float(threshold_info[key]),

                threshold,

                "Selected classification threshold"
            )

    recalculated_baseline = verify_predictions(

        baseline,

        baseline,

        threshold,

        "baseline"
    )

    verify_metrics(

        baseline_metrics,

        recalculated_baseline,

        "baseline"
    )

    print("Baseline verification: PASSED")

    print("Threshold:", threshold)

    print("Baseline ROC-AUC:", baseline_metrics["roc_auc"])

    # -----------------------------------------------------
    # Load experimental configurations
    # -----------------------------------------------------

    combined_conditions = {

        condition["condition_name"]: condition

        for condition in get_combined_conditions()
    }

    order_conditions = {

        condition["condition_name"]: condition

        for condition in get_order_conditions()
    }

    assert len(combined_conditions) == 27

    assert len(order_conditions) == 21

    # -----------------------------------------------------
    # Verify available files
    # -----------------------------------------------------

    metric_files = {

        path.stem: path

        for path in METRICS_DIR.glob("*.json")
    }

    prediction_files = {

        path.stem: path

        for path in PREDICTIONS_DIR.glob("*.csv")
    }

    assert len(metric_files) == 77

    assert len(prediction_files) == 77

    assert set(metric_files) == set(prediction_files)

    assert set(combined_conditions).issubset(metric_files)

    assert set(order_conditions).issubset(metric_files)

    individual_conditions = (

        set(metric_files)

        - set(combined_conditions)

        - set(order_conditions)
    )

    assert len(individual_conditions) == 29

    # -----------------------------------------------------
    # Verify individual family counts
    # -----------------------------------------------------

    expected_counts = {

        "D1": 4,

        "D2": 12,

        "D3": 3,

        "D4": 3,

        "D5": 3,

        "D6": 4
    }

    actual_counts = {

        family: 0

        for family in expected_counts
    }

    for condition in individual_conditions:

        family, _ = get_individual_family(condition)

        actual_counts[family] += 1

    assert actual_counts == expected_counts

    # -----------------------------------------------------
    # Initialize master results
    # -----------------------------------------------------

    baseline_row = baseline_metrics.copy()

    baseline_row.update({

        "condition": "baseline",

        "experiment_group": "baseline",

        "family_id": "B0",

        "family_name": "Baseline",

        "severity": "reference",

        "test_images": EXPECTED_IMAGES,

        "quality_metrics_enabled": True,

        "mean_finite_psnr": None,

        "mean_ssim": 1.0,

        "roc_auc_drop": 0.0,

        "accuracy_drop": 0.0,

        "f1_drop": 0.0,

        "recall_drop": 0.0,

        "precision_drop": 0.0,

        "correct_to_correct":
            int(baseline_metrics["tn"]
                + baseline_metrics["tp"]),

        "correct_to_incorrect": 0,

        "incorrect_to_correct": 0,

        "incorrect_to_incorrect":
            int(baseline_metrics["fp"]
                + baseline_metrics["fn"]),

        "total_prediction_flips": 0,

        "prediction_flip_rate": 0.0,

        "mean_true_class_confidence_change": 0.0,

        "experimental_scope": "original_plan"
    })

    all_results = [baseline_row]

    checkpoint_hashes = set()

    manifest_hashes = set()

    epochs = set()

    verification_records = []

    baseline_predictions = baseline[
        "prediction"
    ].to_numpy()

    baseline_labels = baseline[
        "label"
    ].to_numpy()

    baseline_correct = (

        baseline_predictions == baseline_labels
    )

    # -----------------------------------------------------
    # Process all degradation conditions
    # -----------------------------------------------------

    for index, condition in enumerate(

        sorted(metric_files),

        start=1
    ):

        metrics = load_json(

            metric_files[condition]
        )

        predictions = pd.read_csv(

            prediction_files[condition]
        )

        assert metrics["condition"] == condition

        assert metrics["test_images"] == EXPECTED_IMAGES

        assert predictions["condition"].eq(condition).all()

        verify_value(

            metrics["threshold"],

            threshold,

            f"{condition}: Threshold"
        )

        recalculated = verify_predictions(

            predictions,

            baseline,

            threshold,

            condition
        )

        verify_metrics(

            metrics,

            recalculated,

            condition
        )

        checkpoint_hashes.add(

            metrics["checkpoint_sha256"]
        )

        manifest_hashes.add(

            metrics["manifest_sha256"]
        )

        epochs.add(

            metrics["best_epoch"]
        )

        # -------------------------------------------------
        # Verify baseline-relative performance drops
        # -------------------------------------------------

        for metric in [

            "roc_auc",
            "accuracy",
            "f1",
            "precision",
            "recall"
        ]:

            expected_drop = (

                baseline_metrics[metric]

                - recalculated[metric]
            )

            verify_value(

                metrics[f"{metric}_drop"],

                expected_drop,

                f"{condition}: {metric}_drop"
            )

        # -------------------------------------------------
        # Verify prediction transitions
        # -------------------------------------------------

        current_predictions = predictions[
            "prediction"
        ].to_numpy()

        current_correct = (

            current_predictions == baseline_labels
        )

        transitions = {

            "correct_to_correct":

                int(
                    (baseline_correct
                     & current_correct).sum()
                ),

            "correct_to_incorrect":

                int(
                    (baseline_correct
                     & ~current_correct).sum()
                ),

            "incorrect_to_correct":

                int(
                    (~baseline_correct
                     & current_correct).sum()
                ),

            "incorrect_to_incorrect":

                int(
                    (~baseline_correct
                     & ~current_correct).sum()
                )
        }

        for name, count in transitions.items():

            assert metrics[name] == count

        total_flips = int(

            (baseline_predictions
             != current_predictions).sum()
        )

        assert metrics["total_prediction_flips"] == (

            total_flips
        )

        verify_value(

            metrics["prediction_flip_rate"],

            total_flips / EXPECTED_IMAGES,

            f"{condition}: Prediction flip rate"
        )

        # -------------------------------------------------
        # Classify experimental condition
        # -------------------------------------------------

        row = metrics.copy()

        parameters = metrics.get("parameters", {})

        if condition in combined_conditions:

            config = combined_conditions[condition]

            group = "combined"

            family_id = config["combination_id"]

            family_name = config["operation_sequence"]

            severity = config["severity"]

            scope = config["experimental_scope"]

            expected_quality = config[
                "calculate_quality"
            ]

        elif condition in order_conditions:

            config = order_conditions[condition]

            group = "transformation_order"

            family_id = config["order_id"]

            family_name = config["operation_sequence"]

            severity = config["severity"]

            scope = config["experimental_scope"]

            expected_quality = config[
                "calculate_quality"
            ]

        else:

            group = "individual"

            family_id, family_name = (

                get_individual_family(condition)
            )

            severity = parameters.get(

                "severity",

                "parameter_specific"
            )

            scope = (

                "supplementary_exploratory"

                if family_id == "D6"

                else "original_plan"
            )

            expected_quality = (

                family_id != "D3"
            )

        # -------------------------------------------------
        # Verify image quality policy
        # -------------------------------------------------

        assert metrics["quality_metrics_enabled"] == (

            expected_quality
        )

        if not expected_quality:

            assert metrics["mean_finite_psnr"] is None

            assert metrics["mean_ssim"] is None

        else:

            assert metrics["mean_ssim"] is not None

            assert np.isfinite(

                metrics["mean_ssim"]
            )

        # -------------------------------------------------
        # Add consolidated metadata
        # -------------------------------------------------

        row.update({

            "experiment_group": group,

            "family_id": family_id,

            "family_name": family_name,

            "severity": severity,

            "experimental_scope": scope,

            "parameters": json.dumps(

                parameters,

                sort_keys=True
            )
        })

        all_results.append(row)

        verification_records.append({

            "condition": condition,

            "experiment_group": group,

            "test_images": len(predictions),

            "prediction_alignment": "PASSED",

            "classification_metrics": "PASSED",

            "prediction_flips": "PASSED",

            "quality_policy": "PASSED",

            "verification": "PASSED"
        })

        print(

            f"[{index:02d}/77] "

            f"{condition}: PASSED"
        )

    # -----------------------------------------------------
    # Verify experimental identities
    # -----------------------------------------------------

    assert len(checkpoint_hashes) == 1

    assert len(manifest_hashes) == 1

    assert epochs == {5}

    checkpoint_hash = next(

        iter(checkpoint_hashes)
    )

    manifest_hash = next(

        iter(manifest_hashes)
    )

    baseline_row["checkpoint_sha256"] = (

        checkpoint_hash
    )

    baseline_row["manifest_sha256"] = (

        manifest_hash
    )

    baseline_row["best_epoch"] = 5

    # Verify threshold checkpoint identity if available

    if "checkpoint_sha256" in threshold_info:

        assert threshold_info["checkpoint_sha256"] == (

            checkpoint_hash
        )

    # -----------------------------------------------------
    # Verify transformation-order comparison coverage
    # -----------------------------------------------------

    order_comparison = pd.read_csv(

        ROBUSTNESS_DIR
        / "forward_vs_reverse_summary.csv"
    )

    assert len(order_comparison) == 21

    assert order_comparison[
        "reverse_condition"
    ].is_unique

    assert set(

        order_comparison["reverse_condition"]

    ) == set(order_conditions)

    for _, comparison in order_comparison.iterrows():

        reverse_name = comparison[
            "reverse_condition"
        ]

        config = order_conditions[reverse_name]

        forward_name = config["forward_condition"]

        assert comparison["forward_condition"] == (

            forward_name
        )

        forward = load_json(

            metric_files[forward_name]
        )

        reverse = load_json(

            metric_files[reverse_name]
        )

        for metric in [

            "roc_auc",

            "accuracy",

            "precision",

            "recall",

            "f1",

            "fpr",

            "fnr"
        ]:

            verify_value(

                comparison[f"forward_{metric}"],

                forward[metric],

                f"{forward_name}: {metric}"
            )

            verify_value(

                comparison[f"reverse_{metric}"],

                reverse[metric],

                f"{reverse_name}: {metric}"
            )

            verify_value(

                comparison[
                    f"reverse_minus_forward_{metric}"
                ],

                reverse[metric] - forward[metric],

                f"{reverse_name}: Order difference {metric}"
            )

    # -----------------------------------------------------
    # Create master dataframe
    # -----------------------------------------------------

    master = pd.DataFrame(all_results)

    assert len(master) == EXPECTED_CONDITIONS

    assert master["condition"].is_unique

    assert master["experiment_group"].value_counts(
    ).to_dict() == {

        "baseline": 1,

        "individual": 29,

        "combined": 27,

        "transformation_order": 21
    }

    group_order = {

        "baseline": 0,

        "individual": 1,

        "combined": 2,

        "transformation_order": 3
    }

    master["_group_order"] = master[
        "experiment_group"
    ].map(group_order)

    master = master.sort_values(

        [
            "_group_order",
            "family_id",
            "condition"
        ]

    ).drop(

        columns="_group_order"

    ).reset_index(drop=True)

    # Put important columns first

    preferred_columns = [

        "condition",

        "experiment_group",

        "family_id",

        "family_name",

        "severity",

        "experimental_scope",

        "accuracy",

        "precision",

        "recall",

        "f1",

        "roc_auc",

        "specificity",

        "fpr",

        "fnr",

        "roc_auc_drop",

        "accuracy_drop",

        "f1_drop",

        "recall_drop"
    ]

    remaining_columns = [

        column

        for column in master.columns

        if column not in preferred_columns
    ]

    master = master[

        preferred_columns + remaining_columns
    ]

    # -----------------------------------------------------
    # Save consolidated results
    # -----------------------------------------------------

    master_path = (

        ANALYSIS_DIR / "master_results.csv"
    )

    verification_path = (

        ANALYSIS_DIR
        / "results_verification.csv"
    )

    temporary_path = master_path.with_suffix(".tmp")

    master.to_csv(

        temporary_path,

        index=False
    )

    temporary_path.replace(master_path)

    pd.DataFrame(

        verification_records

    ).to_csv(

        verification_path,

        index=False
    )

    # Read-back verification

    saved = pd.read_csv(master_path)

    assert len(saved) == 78

    assert saved["condition"].nunique() == 78

    # -----------------------------------------------------
    # Final summary
    # -----------------------------------------------------

    print("\n" + "=" * 85)

    print("CONSOLIDATED RESULTS SUMMARY")

    print("=" * 85)

    print(

        master.groupby(

            "experiment_group"

        ).size().to_string()
    )

    print("\nTotal conditions:", len(master))

    print("Unique conditions:", master["condition"].nunique())

    print("Images per condition:", EXPECTED_IMAGES)

    print(

        "Total image evaluations:",

        master["test_images"].sum()
    )

    print("Unique checkpoint identities:", len(checkpoint_hashes))

    print("Unique manifest identities:", len(manifest_hashes))

    print("Unique training epochs:", len(epochs))

    print("Classification threshold:", threshold)

    print("Classification metric verification: PASSED")

    print("Prediction alignment verification: PASSED")

    print("Prediction flip verification: PASSED")

    print("Image quality policy verification: PASSED")

    print("Transformation-order metrics verification: PASSED")

    print("Master CSV read-back verification: PASSED")

    print("\nSaved files:")

    print(master_path)

    print(verification_path)

    print("\nALL CONSOLIDATION CHECKS PASSED")

    print("No model inference performed.")


if __name__ == "__main__":

    main()