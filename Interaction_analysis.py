from pathlib import Path
import json
import numpy as np
import pandas as pd
from Comibned_config import get_combined_conditions
from Order_config import get_order_conditions
# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

ANALYSIS_DIR = ROOT / "results" / "analysis"

METRICS = [
    "roc_auc",
    "accuracy",
    "recall",
    "f1"
]

SEVERITY_ORDER = [
    "light",
    "moderate",
    "severe"
]

EXPECTED_BOOTSTRAP = 2000

TOLERANCE = 1e-8


# =========================================================
# Save CSV
# =========================================================

def save_csv(df, filename):

    path = ANALYSIS_DIR / filename

    temporary = path.with_suffix(".tmp")

    df.to_csv(temporary, index=False)

    temporary.replace(path)


# =========================================================
# Bootstrap confidence interval
# =========================================================

def confidence_interval(values):

    lower, upper = np.percentile(
        values,
        [2.5, 97.5]
    )

    return float(lower), float(upper)


# =========================================================
# Map operation to matching individual condition
# =========================================================

def get_individual_condition(operation, parameters):

    if operation == "jpeg":

        quality = parameters["quality"]

        return f"jpeg_q{quality}"

    if operation == "webp":

        quality = parameters["quality"]

        return f"webp_q{quality}"

    if operation == "resize":

        scale = int(round(parameters["scale"] * 100))

        interpolation = parameters["interpolation"]

        return f"resize_{scale}_{interpolation}"

    if operation == "crop":

        area = int(
            round(parameters["retained_area"] * 100)
        )

        return f"crop_{area}"

    if operation == "blur":

        sigma = float(parameters["sigma"])

        sigma_name = str(sigma).replace(".", "p")

        return f"blur_sigma_{sigma_name}"

    raise ValueError(
        f"Unknown operation: {operation}"
    )


# =========================================================
# Load bootstrap distributions
# =========================================================

def load_bootstrap(master):

    path = (
        ANALYSIS_DIR
        / "bootstrap_distributions.npz"
    )

    with np.load(
        path,
        allow_pickle=False
    ) as data:

        names = data["condition_names"].tolist()

        assert len(names) == 78

        assert len(set(names)) == 78

        assert set(names) == set(master.index)

        distributions = {}

        for metric in METRICS:

            values = data[metric]

            assert values.shape == (
                78,
                EXPECTED_BOOTSTRAP
            )

            assert np.isfinite(values).all()

            distributions[metric] = {

                name: values[index].copy()

                for index, name in enumerate(names)
            }

    return distributions


# =========================================================
# Classify interaction based on bootstrap CI
# =========================================================

def classify_interaction(lower, upper, infeasible):

    if infeasible:

        return "bounded_metric_limitation"

    if lower > 0:

        return "amplification"

    if upper < 0:

        return "attenuation"

    return "inconclusive"


# =========================================================
# Combined degradation interaction analysis
# =========================================================

def analyze_interactions(master, bootstrap):

    records = []

    conditions = get_combined_conditions()

    assert len(conditions) == 27

    for condition in conditions:

        combined_name = condition["condition_name"]

        individual_names = [

            get_individual_condition(
                operation,
                parameters
            )

            for operation, parameters
            in condition["operations"]
        ]

        assert combined_name in master.index

        assert all(

            name in master.index

            for name in individual_names
        )

        assert all(

            master.loc[name, "experiment_group"]
            == "individual"

            for name in individual_names
        )

        n_components = len(individual_names)

        assert n_components in [2, 3]

        print(
            combined_name,
            "<-",
            individual_names
        )

        for metric in METRICS:

            baseline = float(
                master.loc["baseline", metric]
            )

            combined = float(
                master.loc[combined_name, metric]
            )

            individual_values = np.array([

                master.loc[name, metric]

                for name in individual_names

            ], dtype=float)

            individual_losses = (

                baseline - individual_values
            )

            expected_additive_loss = float(
                individual_losses.sum()
            )

            observed_combined_loss = (

                baseline - combined
            )

            interaction = (

                observed_combined_loss

                - expected_additive_loss
            )

            # Equivalent algebraic formulation

            direct_interaction = (

                individual_values.sum()

                - combined

                - (n_components - 1) * baseline
            )

            assert np.isclose(

                interaction,

                direct_interaction,

                atol=TOLERANCE,

                rtol=0
            )

            # -------------------------------------------------
            # Check whether additive prediction is feasible
            # -------------------------------------------------

            expected_metric = (

                baseline - expected_additive_loss
            )

            additive_infeasible = (

                expected_metric < -TOLERANCE

                or expected_metric > 1 + TOLERANCE
            )

            # -------------------------------------------------
            # Paired bootstrap interaction
            # -------------------------------------------------

            baseline_boot = bootstrap[
                metric
            ]["baseline"]

            combined_boot = bootstrap[
                metric
            ][combined_name]

            individual_boot = np.stack([

                bootstrap[metric][name]

                for name in individual_names
            ])

            interaction_boot = (

                individual_boot.sum(axis=0)

                - combined_boot

                - (n_components - 1) * baseline_boot
            )

            assert len(interaction_boot) == (
                EXPECTED_BOOTSTRAP
            )

            assert np.isfinite(
                interaction_boot
            ).all()

            lower, upper = confidence_interval(
                interaction_boot
            )

            additive_prediction_boot = (

                individual_boot.sum(axis=0)

                - (n_components - 1) * baseline_boot
            )

            infeasible_bootstrap_fraction = float(

                np.mean(

                    (additive_prediction_boot < 0)

                    | (additive_prediction_boot > 1)
                )
            )

            classification = classify_interaction(

                lower,

                upper,

                additive_infeasible
            )

            records.append({

                "condition": combined_name,

                "combination_id":
                    condition["combination_id"],

                "severity": condition["severity"],

                "operation_sequence":
                    condition["operation_sequence"],

                "experimental_scope":
                    condition["experimental_scope"],

                "metric": metric,

                "number_of_components": n_components,

                "individual_conditions":
                    " + ".join(individual_names),

                "individual_metric_values":
                    json.dumps(
                        individual_values.tolist()
                    ),

                "individual_losses":
                    json.dumps(
                        individual_losses.tolist()
                    ),

                "baseline_metric": baseline,

                "combined_metric": combined,

                "expected_additive_loss":
                    expected_additive_loss,

                "observed_combined_loss":
                    observed_combined_loss,

                "expected_additive_metric":
                    expected_metric,

                "interaction_score": interaction,

                "interaction_ci_lower": lower,

                "interaction_ci_upper": upper,

                "ci_excludes_zero":
                    lower > 0 or upper < 0,

                "additive_prediction_infeasible":
                    additive_infeasible,

                "bootstrap_infeasible_fraction":
                    infeasible_bootstrap_fraction,

                "interaction_classification":
                    classification
            })

    interactions = pd.DataFrame(records)

    assert len(interactions) == 27 * len(METRICS)

    assert not interactions.duplicated(

        subset=["condition", "metric"]

    ).any()

    return interactions


# =========================================================
# Transformation-order sensitivity analysis
# =========================================================

def analyze_order_sensitivity(master):

    order = pd.read_csv(

        ANALYSIS_DIR
        / "order_statistical_comparisons.csv"
    )

    assert len(order) == 21

    assert order["comparison_condition"].is_unique

    configs = {

        condition["condition_name"]: condition

        for condition in get_order_conditions()
    }

    records = []

    for _, row in order.iterrows():

        reverse_name = row["comparison_condition"]

        forward_name = row["reference_condition"]

        config = configs[reverse_name]

        assert forward_name == (
            config["forward_condition"]
        )

        for metric in METRICS:

            forward = float(
                master.loc[forward_name, metric]
            )

            reverse = float(
                master.loc[reverse_name, metric]
            )

            delta = reverse - forward

            assert np.isclose(

                delta,

                row[f"delta_{metric}"],

                atol=TOLERANCE,

                rtol=0
            )

            lower = row[
                f"delta_{metric}_ci_lower"
            ]

            upper = row[
                f"delta_{metric}_ci_upper"
            ]

            if lower > 0:

                direction = "reverse_better"

            elif upper < 0:

                direction = "forward_better"

            else:

                direction = "inconclusive"

            records.append({

                "order_id": config["order_id"],

                "severity": config["severity"],

                "forward_condition": forward_name,

                "reverse_condition": reverse_name,

                "forward_sequence":
                    config["forward_sequence"],

                "reverse_sequence":
                    config["operation_sequence"],

                "experimental_scope":
                    config["experimental_scope"],

                "metric": metric,

                "forward_metric": forward,

                "reverse_metric": reverse,

                "signed_order_difference": delta,

                "absolute_order_difference":
                    abs(delta),

                "delta_ci_lower": lower,

                "delta_ci_upper": upper,

                "ci_excludes_zero":
                    lower > 0 or upper < 0,

                "pointwise_ci_direction": direction,

                "prediction_flips":
                    row["prediction_flips"],

                "prediction_flip_rate":
                    row["prediction_flip_rate"],

                "mcnemar_p_holm":
                    row["mcnemar_p_holm"],

                "mcnemar_significant_holm":
                    row["mcnemar_significant_holm"]
            })

    sensitivity = pd.DataFrame(records)

    assert len(sensitivity) == 21 * len(METRICS)

    assert not sensitivity.duplicated(

        subset=["reverse_condition", "metric"]

    ).any()

    return sensitivity


# =========================================================
# Main
# =========================================================

def main():

    print("=" * 85)

    print("DEGRADATION INTERACTION AND ORDER ANALYSIS")

    print("=" * 85)

    master = pd.read_csv(

        ANALYSIS_DIR / "master_results.csv"

    ).set_index("condition")

    assert len(master) == 78

    assert master.index.is_unique

    bootstrap = load_bootstrap(master)

    print("Master results verified: 78 conditions")

    print("Bootstrap distributions verified")

    # -----------------------------------------------------
    # Combined degradation interactions
    # -----------------------------------------------------

    print("\nCOMBINED DEGRADATION INTERACTIONS")

    interactions = analyze_interactions(

        master,

        bootstrap
    )

    save_csv(

        interactions,

        "combined_interaction_analysis.csv"
    )

    # Summaries by metric and classification

    interaction_summary = (

        interactions.groupby(

            [

                "metric",

                "interaction_classification"
            ]

        ).size().reset_index(name="conditions")
    )

    save_csv(

        interaction_summary,

        "interaction_classification_summary.csv"
    )

    # -----------------------------------------------------
    # ROC-AUC interaction summary
    # -----------------------------------------------------

    auc_interactions = interactions[

        interactions["metric"] == "roc_auc"

    ].copy()

    columns = [

        "combination_id",

        "severity",

        "expected_additive_loss",

        "observed_combined_loss",

        "interaction_score",

        "interaction_ci_lower",

        "interaction_ci_upper",

        "interaction_classification"
    ]

    print("\nROC-AUC INTERACTION ANALYSIS")

    print(

        auc_interactions[columns].to_string(

            index=False,

            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nINTERACTION CLASSIFICATION COUNTS")

    print(
        interaction_summary.to_string(index=False)
    )

    valid_auc = auc_interactions[

        ~auc_interactions[
            "additive_prediction_infeasible"
        ]
    ]

    strongest = valid_auc.loc[

        valid_auc["interaction_score"].idxmax()
    ]

    print("\nLARGEST FEASIBLE ROC-AUC INTERACTION")

    print("Condition:", strongest["condition"])

    print(

        "Interaction score:",

        strongest["interaction_score"]
    )

    print(

        "95% confidence interval:",

        [

            strongest["interaction_ci_lower"],

            strongest["interaction_ci_upper"]
        ]
    )

    print(

        "Classification:",

        strongest["interaction_classification"]
    )

    # -----------------------------------------------------
    # Transformation-order sensitivity
    # -----------------------------------------------------

    sensitivity = analyze_order_sensitivity(master)

    save_csv(

        sensitivity,

        "order_sensitivity_analysis.csv"
    )

    # Aggregate by family

    family_summary = (

        sensitivity.groupby(

            ["metric", "order_id"]

        ).agg(

            mean_absolute_difference=(

                "absolute_order_difference",

                "mean"
            ),

            mean_signed_difference=(

                "signed_order_difference",

                "mean"
            ),

            max_absolute_difference=(

                "absolute_order_difference",

                "max"
            ),

            pointwise_ci_excludes_zero_count=(

                "ci_excludes_zero",

                "sum"
            ),

            comparisons=(

                "order_id",

                "size"
            )

        ).reset_index()
    )

    save_csv(

        family_summary,

        "order_sensitivity_by_family.csv"
    )

    # Aggregate by severity

    severity_summary = (

        sensitivity.groupby(

            ["metric", "severity"]

        ).agg(

            mean_absolute_difference=(

                "absolute_order_difference",

                "mean"
            ),

            mean_signed_difference=(

                "signed_order_difference",

                "mean"
            ),

            max_absolute_difference=(

                "absolute_order_difference",

                "max"
            ),

            pointwise_ci_excludes_zero_count=(

                "ci_excludes_zero",

                "sum"
            ),

            comparisons=(

                "severity",

                "size"
            )

        ).reset_index()
    )

    severity_summary["severity"] = pd.Categorical(

        severity_summary["severity"],

        categories=SEVERITY_ORDER,

        ordered=True
    )

    severity_summary = severity_summary.sort_values(

        ["metric", "severity"]
    )

    save_csv(

        severity_summary,

        "order_sensitivity_by_severity.csv"
    )

    print("\nROC-AUC ORDER SENSITIVITY BY FAMILY")

    print(

        family_summary[

            family_summary["metric"] == "roc_auc"

        ].sort_values(

            "mean_absolute_difference",

            ascending=False

        ).to_string(

            index=False,

            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nROC-AUC ORDER SENSITIVITY BY SEVERITY")

    print(

        severity_summary[

            severity_summary["metric"] == "roc_auc"

        ].to_string(

            index=False,

            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Save methodology
    # -----------------------------------------------------

    config = {

        "interaction_definition":

            "sum(individual_metrics) - combined_metric "
            "- (number_of_components - 1) * baseline_metric",

        "interpretation":

            "positive = amplification; "
            "negative = attenuation relative to "
            "an additive performance-loss reference",

        "bootstrap_iterations": EXPECTED_BOOTSTRAP,

        "confidence_level": 0.95,

        "confidence_interval_method":
            "paired_percentile_pointwise",

        "metrics": METRICS,

        "combined_conditions": 27,

        "order_comparisons": 21,

        "bounded_metric_policy":

            "Flag additive metric predictions outside "
            "the valid [0,1] metric range",

        "multiple_comparison_note":

            "Bootstrap confidence intervals are pointwise "
            "and not adjusted for multiplicity"
    }

    with open(

        ANALYSIS_DIR / "interaction_analysis_config.json",

        "w"

    ) as file:

        json.dump(config, file, indent=4)

    # -----------------------------------------------------
    # Final verification
    # -----------------------------------------------------

    expected_files = {

        "combined_interaction_analysis.csv": 108,

        "order_sensitivity_analysis.csv": 84,

        "order_sensitivity_by_family.csv": 28,

        "order_sensitivity_by_severity.csv": 12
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

    print("\n" + "=" * 85)

    print("INTERACTION AND ORDER ANALYSIS COMPLETED")

    print("=" * 85)

    print("Combined conditions analyzed: 27")

    print("Interaction records:", len(interactions))

    print("Order comparisons analyzed: 21")

    print("Order sensitivity records:", len(sensitivity))

    print("Existing bootstrap distributions reused.")

    print("Individual condition mapping: PASSED")

    print("Bounded metric feasibility: CHECKED")

    print("CSV read-back verification: PASSED")

    print("No model inference performed.")


if __name__ == "__main__":

    main()
