
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from scipy.stats import binomtest

from sklearn.metrics import roc_auc_score

from Order_config import get_order_conditions


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

RESULTS_DIR = ROOT / "results"

ANALYSIS_DIR = RESULTS_DIR / "analysis"

PREDICTIONS_DIR = (
    RESULTS_DIR / "robustness" / "predictions"
)

N_BOOTSTRAP = 2000

SEED = 42

ALPHA = 0.05

EXPECTED_IMAGES = 1636

METRICS = [
    "roc_auc",
    "accuracy",
    "recall",
    "f1"
]

ANALYSIS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# Save CSV
# =========================================================

def save_csv(df, path):

    temporary = path.with_suffix(".tmp")

    df.to_csv(
        temporary,
        index=False
    )

    temporary.replace(path)


# =========================================================
# Confidence interval
# =========================================================

def confidence_interval(values):

    lower, upper = np.percentile(
        values,
        [2.5, 97.5]
    )

    return float(lower), float(upper)


# =========================================================
# Stratified bootstrap weights
# =========================================================

def create_bootstrap_weights(labels):

    rng = np.random.default_rng(SEED)

    real_indices = np.flatnonzero(labels == 0)

    ai_indices = np.flatnonzero(labels == 1)

    weights = np.zeros(

        (N_BOOTSTRAP, len(labels)),

        dtype=np.int32
    )

    for indices in [real_indices, ai_indices]:

        n = len(indices)

        weights[:, indices] = rng.multinomial(

            n,

            np.full(n, 1.0 / n),

            size=N_BOOTSTRAP
        )

    assert np.all(

        weights.sum(axis=1) == len(labels)
    )

    assert np.all(

        weights[:, real_indices].sum(axis=1)
        == len(real_indices)
    )

    assert np.all(

        weights[:, ai_indices].sum(axis=1)
        == len(ai_indices)
    )

    return weights


# =========================================================
# Weighted ROC-AUC
#
# Handles tied probability scores correctly.
# =========================================================

def weighted_auc(labels, probabilities, weights):

    order = np.argsort(
        probabilities,
        kind="stable"
    )

    sorted_scores = probabilities[order]

    sorted_labels = labels[order]

    sorted_weights = weights[:, order]

    # Find groups of identical probability scores

    starts = np.r_[

        0,

        np.flatnonzero(

            np.diff(sorted_scores) != 0

        ) + 1
    ]

    positive_weights = np.add.reduceat(

        sorted_weights * sorted_labels,

        starts,

        axis=1
    )

    negative_weights = np.add.reduceat(

        sorted_weights * (1 - sorted_labels),

        starts,

        axis=1
    )

    negative_before = (

        np.cumsum(
            negative_weights,
            axis=1
        )

        - negative_weights
    )

    numerator = np.sum(

        positive_weights

        * (

            negative_before

            + 0.5 * negative_weights
        ),

        axis=1
    )

    denominator = (

        positive_weights.sum(axis=1)

        * negative_weights.sum(axis=1)
    )

    return numerator / denominator


# =========================================================
# Bootstrap metric calculation
# =========================================================

def bootstrap_metrics(
    labels,
    probabilities,
    predictions,
    weights
):

    tp = weights @ (

        (labels == 1)
        & (predictions == 1)

    ).astype(np.int32)

    tn = weights @ (

        (labels == 0)
        & (predictions == 0)

    ).astype(np.int32)

    fp = weights @ (

        (labels == 0)
        & (predictions == 1)

    ).astype(np.int32)

    fn = weights @ (

        (labels == 1)
        & (predictions == 0)

    ).astype(np.int32)

    accuracy = (

        (tp + tn)

        / (tp + tn + fp + fn)
    )

    recall = tp / (tp + fn)

    f1_denominator = 2 * tp + fp + fn

    f1 = np.divide(

        2 * tp,

        f1_denominator,

        out=np.zeros_like(
            tp,
            dtype=float
        ),

        where=f1_denominator != 0
    )

    auc = weighted_auc(

        labels,

        probabilities,

        weights
    )

    return {

        "roc_auc": auc,

        "accuracy": accuracy,

        "recall": recall,

        "f1": f1
    }


# =========================================================
# Holm-Bonferroni correction
# =========================================================

def holm_correction(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    assert np.isfinite(p_values).all()

    assert np.all(
        (p_values >= 0)
        & (p_values <= 1)
    )

    n = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted_sorted = np.maximum.accumulate(

        sorted_p

        * (n - np.arange(n))
    )

    adjusted_sorted = np.minimum(

        adjusted_sorted,

        1.0
    )

    adjusted = np.empty(n)

    adjusted[order] = adjusted_sorted

    return adjusted


# =========================================================
# Load and verify prediction file
# =========================================================

def load_predictions(
    condition,
    baseline,
    threshold
):

    if condition == "baseline":

        df = baseline.copy()

    else:

        df = pd.read_csv(

            PREDICTIONS_DIR
            / f"{condition}.csv"
        )

        assert df["condition"].eq(
            condition
        ).all()

    assert len(df) == EXPECTED_IMAGES

    for column in [

        "sample_index",

        "label",

        "source_path",

        "standardized_path"
    ]:

        assert df[column].tolist() == (

            baseline[column].tolist()

        ), f"{condition}: {column} mismatch"

    probabilities = df[
        "ai_probability"
    ].to_numpy(dtype=float)

    predictions = df[
        "prediction"
    ].to_numpy(dtype=int)

    assert np.isfinite(probabilities).all()

    assert np.all(

        (probabilities >= 0)

        & (probabilities <= 1)
    )

    expected_predictions = (

        probabilities >= threshold

    ).astype(int)

    assert np.array_equal(

        predictions,

        expected_predictions
    )

    return probabilities, predictions


# =========================================================
# Compare two paired conditions
# =========================================================

def compare_conditions(

    reference_name,

    comparison_name,

    comparison_type,

    master,

    bootstrap_results,

    prediction_results,

    labels
):

    reference = master.loc[
        reference_name
    ]

    comparison = master.loc[
        comparison_name
    ]

    result = {

        "comparison_type":
            comparison_type,

        "reference_condition":
            reference_name,

        "comparison_condition":
            comparison_name,

        "family_id":
            comparison["family_id"],

        "severity":
            comparison["severity"],

        "experimental_scope":
            comparison["experimental_scope"]
    }

    # -----------------------------------------------------
    # Paired bootstrap differences
    # -----------------------------------------------------

    for metric in METRICS:

        observed_difference = (

            comparison[metric]

            - reference[metric]
        )

        bootstrap_difference = (

            bootstrap_results[
                comparison_name
            ][metric]

            - bootstrap_results[
                reference_name
            ][metric]
        )

        lower, upper = confidence_interval(

            bootstrap_difference
        )

        result[f"reference_{metric}"] = (

            reference[metric]
        )

        result[f"comparison_{metric}"] = (

            comparison[metric]
        )

        result[f"delta_{metric}"] = (

            observed_difference
        )

        result[f"delta_{metric}_ci_lower"] = lower

        result[f"delta_{metric}_ci_upper"] = upper

        result[f"delta_{metric}_ci_excludes_zero"] = (

            lower > 0 or upper < 0
        )

    # -----------------------------------------------------
    # Paired classification transitions
    # -----------------------------------------------------

    reference_correct = (

        prediction_results[reference_name]
        == labels
    )

    comparison_correct = (

        prediction_results[comparison_name]
        == labels
    )

    a = int(

        (reference_correct
         & comparison_correct).sum()
    )

    b = int(

        (reference_correct
         & ~comparison_correct).sum()
    )

    c = int(

        (~reference_correct
         & comparison_correct).sum()
    )

    d = int(

        (~reference_correct
         & ~comparison_correct).sum()
    )

    assert a + b + c + d == len(labels)

    # Accuracy difference must match transitions

    assert np.isclose(

        (c - b) / len(labels),

        result["delta_accuracy"],

        atol=1e-8,

        rtol=0
    )

    result.update({

        "correct_to_correct": a,

        "correct_to_incorrect": b,

        "incorrect_to_correct": c,

        "incorrect_to_incorrect": d,

        "prediction_flips": b + c,

        "prediction_flip_rate":
            (b + c) / len(labels),

        "net_correct_change": c - b
    })

    # -----------------------------------------------------
    # Exact McNemar test
    # -----------------------------------------------------

    if b + c == 0:

        p_value = 1.0

    else:

        p_value = binomtest(

            k=b,

            n=b + c,

            p=0.5,

            alternative="two-sided"

        ).pvalue

    result["mcnemar_p_value"] = float(
        p_value
    )

    return result


# =========================================================
# Main
# =========================================================

def main():

    start_time = time.monotonic()

    print("=" * 85)

    print("STATISTICAL SIGNIFICANCE ANALYSIS")

    print("=" * 85)

    print("Bootstrap iterations:", N_BOOTSTRAP)

    print("Random seed:", SEED)

    print("Confidence level: 95%")

    print("Significance level:", ALPHA)

    # -----------------------------------------------------
    # Load consolidated results
    # -----------------------------------------------------

    master = pd.read_csv(

        ANALYSIS_DIR / "master_results.csv"
    )

    assert len(master) == 78

    assert master["condition"].is_unique

    assert master["threshold"].nunique() == 1

    threshold = float(

        master["threshold"].iloc[0]
    )

    master = master.set_index("condition")

    baseline = pd.read_csv(

        RESULTS_DIR
        / "baseline_predictions_indexed.csv"
    )

    labels = baseline["label"].to_numpy(
        dtype=int
    )

    assert len(labels) == EXPECTED_IMAGES

    assert baseline["sample_index"].is_unique

    assert (labels == 0).sum() == 886

    assert (labels == 1).sum() == 750

    # -----------------------------------------------------
    # Generate shared bootstrap samples
    # -----------------------------------------------------

    weights = create_bootstrap_weights(
        labels
    )

    print("\nBootstrap weights created.")

    print("Weight matrix shape:", weights.shape)

    # -----------------------------------------------------
    # Calculate bootstrap metrics for all conditions
    # -----------------------------------------------------

    bootstrap_results = {}

    prediction_results = {}

    condition_intervals = []

    for index, condition in enumerate(

        master.index,

        start=1
    ):

        probabilities, predictions = (

            load_predictions(

                condition,

                baseline,

                threshold
            )
        )

        prediction_results[condition] = (
            predictions
        )

        # Verify optimized weighted AUC implementation

        unit_weights = np.ones(

            (1, EXPECTED_IMAGES),

            dtype=np.int32
        )

        point_auc = weighted_auc(

            labels,

            probabilities,

            unit_weights

        )[0]

        sklearn_auc = roc_auc_score(

            labels,

            probabilities
        )

        assert np.isclose(

            point_auc,

            sklearn_auc,

            atol=1e-10,

            rtol=0
        )

        assert np.isclose(

            point_auc,

            master.loc[condition, "roc_auc"],

            atol=1e-8,

            rtol=0
        )

        # Verify weighted implementation using
        # the first actual bootstrap sample

        sampled_indices = np.repeat(

            np.arange(EXPECTED_IMAGES),

            weights[0]
        )

        sampled_auc = roc_auc_score(

            labels[sampled_indices],

            probabilities[sampled_indices]
        )

        distributions = bootstrap_metrics(

            labels,

            probabilities,

            predictions,

            weights
        )

        assert np.isclose(

            distributions["roc_auc"][0],

            sampled_auc,

            atol=1e-10,

            rtol=0
        )

        bootstrap_results[condition] = (

            distributions
        )

        row = {

            "condition": condition,

            "experiment_group":

                master.loc[
                    condition,
                    "experiment_group"
                ],

            "family_id":

                master.loc[
                    condition,
                    "family_id"
                ],

            "severity":

                master.loc[
                    condition,
                    "severity"
                ]
        }

        for metric in METRICS:

            values = distributions[metric]

            assert len(values) == N_BOOTSTRAP

            assert np.isfinite(values).all()

            assert np.all(

                (values >= 0)

                & (values <= 1)
            )

            lower, upper = confidence_interval(

                values
            )

            row[metric] = master.loc[

                condition,

                metric
            ]

            row[f"{metric}_ci_lower"] = lower

            row[f"{metric}_ci_upper"] = upper

        condition_intervals.append(row)

        elapsed = time.monotonic() - start_time

        print(

            f"[{index:02d}/78] "

            f"{condition}: PASSED | "

            f"Elapsed: {elapsed:.1f}s"
        )

    assert len(bootstrap_results) == 78

    # -----------------------------------------------------
    # Baseline versus degradation comparisons
    # -----------------------------------------------------

    comparison_results = []

    for condition in master.index:

        if condition == "baseline":

            continue

        result = compare_conditions(

            reference_name="baseline",

            comparison_name=condition,

            comparison_type="baseline_vs_degradation",

            master=master,

            bootstrap_results=bootstrap_results,

            prediction_results=prediction_results,

            labels=labels
        )

        comparison_results.append(result)

    assert len(comparison_results) == 77

    # -----------------------------------------------------
    # Forward versus reverse order comparisons
    # -----------------------------------------------------

    order_conditions = get_order_conditions()

    assert len(order_conditions) == 21

    for condition in order_conditions:

        result = compare_conditions(

            reference_name=condition[
                "forward_condition"
            ],

            comparison_name=condition[
                "condition_name"
            ],

            comparison_type="forward_vs_reverse",

            master=master,

            bootstrap_results=bootstrap_results,

            prediction_results=prediction_results,

            labels=labels
        )

        comparison_results.append(result)

    assert len(comparison_results) == 98

    # -----------------------------------------------------
    # Multiple-comparison correction
    # -----------------------------------------------------

    comparisons = pd.DataFrame(

        comparison_results
    )

    comparisons["mcnemar_p_holm"] = (

        holm_correction(

            comparisons[
                "mcnemar_p_value"
            ].to_numpy()
        )
    )

    comparisons["mcnemar_significant_raw"] = (

        comparisons["mcnemar_p_value"] < ALPHA
    )

    comparisons["mcnemar_significant_holm"] = (

        comparisons["mcnemar_p_holm"] < ALPHA
    )

    assert (

        comparisons["mcnemar_p_holm"]

        >= comparisons["mcnemar_p_value"]

    ).all()

    # -----------------------------------------------------
    # Verify comparison coverage
    # -----------------------------------------------------

    baseline_comparisons = comparisons[

        comparisons["comparison_type"]

        == "baseline_vs_degradation"
    ].copy()

    order_comparisons = comparisons[

        comparisons["comparison_type"]

        == "forward_vs_reverse"
    ].copy()

    assert len(baseline_comparisons) == 77

    assert len(order_comparisons) == 21

    assert not comparisons.duplicated(

        subset=[

            "reference_condition",

            "comparison_condition"
        ]

    ).any()

    # -----------------------------------------------------
    # Save results
    # -----------------------------------------------------

    intervals = pd.DataFrame(

        condition_intervals
    )

    save_csv(

        intervals,

        ANALYSIS_DIR
        / "bootstrap_condition_intervals.csv"
    )

    save_csv(

        comparisons,

        ANALYSIS_DIR
        / "paired_statistical_comparisons.csv"
    )

    save_csv(

        baseline_comparisons,

        ANALYSIS_DIR
        / "baseline_statistical_comparisons.csv"
    )

    save_csv(

        order_comparisons,

        ANALYSIS_DIR
        / "order_statistical_comparisons.csv"
    )

    # Save bootstrap distributions for future
    # interaction analysis without recomputation

    names = list(bootstrap_results)

    arrays = {

        "condition_names": np.asarray(
            names
        )
    }

    for metric in METRICS:

        arrays[metric] = np.stack([

            bootstrap_results[name][metric]

            for name in names
        ])

    np.savez_compressed(

        ANALYSIS_DIR
        / "bootstrap_distributions.npz",

        **arrays
    )

    config = {

        "bootstrap_iterations": N_BOOTSTRAP,

        "seed": SEED,

        "confidence_level": 0.95,

        "confidence_interval_method":

            "percentile_pointwise",

        "resampling":

            "stratified_paired_bootstrap",

        "real_images": 886,

        "ai_images": 750,

        "alpha": ALPHA,

        "classification_threshold": threshold,

        "mcnemar_test":

            "exact_two_sided",

        "multiple_comparison_correction":

            "Holm-Bonferroni",

        "holm_test_family":

            "all_98_mcnemar_comparisons",

        "total_comparisons": 98,

        "metrics": METRICS
    }

    with open(

        ANALYSIS_DIR
        / "statistical_config.json",

        "w"

    ) as file:

        json.dump(

            config,

            file,

            indent=4
        )

    # -----------------------------------------------------
    # Final CSV read-back checks
    # -----------------------------------------------------

    expected_files = {

        "bootstrap_condition_intervals.csv": 78,

        "paired_statistical_comparisons.csv": 98,

        "baseline_statistical_comparisons.csv": 77,

        "order_statistical_comparisons.csv": 21
    }

    for filename, expected in expected_files.items():

        saved = pd.read_csv(

            ANALYSIS_DIR / filename
        )

        assert len(saved) == expected

        print(

            f"{filename}: "

            f"{len(saved)} rows VERIFIED"
        )

    # -----------------------------------------------------
    # Statistical result summaries
    # -----------------------------------------------------

    print("\n" + "=" * 85)

    print("BASELINE VS DEGRADATION")

    print("=" * 85)

    print(

        "Total comparisons:",

        len(baseline_comparisons)
    )

    print(

        "Significant McNemar tests before correction:",

        int(

            baseline_comparisons[

                "mcnemar_significant_raw"

            ].sum()
        )
    )

    print(

        "Significant McNemar tests after correction:",

        int(

            baseline_comparisons[

                "mcnemar_significant_holm"

            ].sum()
        )
    )

    print(

        "ROC-AUC difference CIs excluding zero:",

        int(

            baseline_comparisons[

                "delta_roc_auc_ci_excludes_zero"

            ].sum()
        )
    )

    # -----------------------------------------------------
    # Order comparison summary
    # -----------------------------------------------------

    print("\n" + "=" * 85)

    print("FORWARD VS REVERSE ORDER")

    print("=" * 85)

    columns = [

        "family_id",

        "severity",

        "delta_roc_auc",

        "delta_roc_auc_ci_lower",

        "delta_roc_auc_ci_upper",

        "delta_accuracy",

        "mcnemar_p_holm",

        "mcnemar_significant_holm"
    ]

    print(

        order_comparisons[columns].to_string(

            index=False,

            float_format=lambda x: f"{x:.6g}"
        )
    )

    print(

        "\nSignificant order comparisons after correction:",

        int(

            order_comparisons[

                "mcnemar_significant_holm"

            ].sum()
        )
    )

    print(

        "Order ROC-AUC difference CIs excluding zero:",

        int(

            order_comparisons[

                "delta_roc_auc_ci_excludes_zero"

            ].sum()
        )
    )

    # -----------------------------------------------------
    # Final summary
    # -----------------------------------------------------

    elapsed = time.monotonic() - start_time

    print("\n" + "=" * 85)

    print("STATISTICAL ANALYSIS COMPLETED")

    print("=" * 85)

    print("Verified conditions:", len(intervals))

    print("Bootstrap iterations:", N_BOOTSTRAP)

    print("Total paired comparisons:", len(comparisons))

    print("Baseline comparisons:", len(baseline_comparisons))

    print("Order comparisons:", len(order_comparisons))

    print("Holm correction: COMPLETED")

    print("Weighted ROC-AUC verification: PASSED")

    print("Prediction alignment: PASSED")

    print("CSV read-back verification: PASSED")

    print(

        f"Total runtime: {elapsed / 60:.2f} minutes"
    )

    print("\nResults directory:", ANALYSIS_DIR)

    print("No model inference performed.")


if __name__ == "__main__":

    main()
