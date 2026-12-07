
from pathlib import Path
import json

import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parent

RESULTS_DIR = ROOT / "results"

ANALYSIS_DIR = RESULTS_DIR / "analysis"

PREDICTIONS_DIR = (
    RESULTS_DIR / "robustness" / "predictions"
)

EXPECTED_IMAGES = 1636

METRICS = [
    "roc_auc",
    "accuracy",
    "recall",
    "f1"
]

QUALITY_METRICS = [
    "mean_finite_psnr",
    "mean_ssim"
]


# =========================================================
# Save results
# =========================================================

def save_csv(df, filename):

    path = ANALYSIS_DIR / filename

    temporary = path.with_suffix(".tmp")

    df.to_csv(temporary, index=False)

    temporary.replace(path)


# =========================================================
# Load predictions
# =========================================================

def load_predictions(condition, baseline, threshold):

    if condition == "baseline":

        df = baseline.copy()

    else:

        df = pd.read_csv(

            PREDICTIONS_DIR / f"{condition}.csv"
        )

        assert df["condition"].eq(condition).all()

    assert len(df) == EXPECTED_IMAGES

    for column in [

        "sample_index",
        "label",
        "source_path",
        "standardized_path"
    ]:

        assert df[column].tolist() == (

            baseline[column].tolist()
        )

    probabilities = df["ai_probability"].to_numpy(
        dtype=float
    )

    predictions = df["prediction"].to_numpy(
        dtype=int
    )

    assert np.isfinite(probabilities).all()

    assert np.all(

        (probabilities >= 0)
        & (probabilities <= 1)
    )

    assert np.array_equal(

        predictions,

        (probabilities >= threshold).astype(int)
    )

    return probabilities, predictions


# =========================================================
# Confidence distribution analysis
# =========================================================

def analyze_confidence(master, baseline, threshold):

    labels = baseline["label"].to_numpy(dtype=int)

    baseline_probabilities = baseline[
        "ai_probability"
    ].to_numpy(dtype=float)

    records = []

    histogram_records = []

    bins = np.linspace(0, 1, 51)

    for condition, metadata in master.iterrows():

        probabilities, predictions = load_predictions(

            condition,

            baseline,

            threshold
        )

        for label in [0, 1]:

            mask = labels == label

            values = probabilities[mask]

            reference = baseline_probabilities[mask]

            true_confidence = (

                values if label == 1

                else 1 - values
            )

            reference_confidence = (

                reference if label == 1

                else 1 - reference
            )

            confidence_change = (

                true_confidence

                - reference_confidence
            )

            quantiles = np.percentile(

                values,

                [5, 25, 50, 75, 95]
            )

            records.append({

                "condition": condition,

                "experiment_group":
                    metadata["experiment_group"],

                "family_id": metadata["family_id"],

                "severity": metadata["severity"],

                "label": label,

                "class_name":
                    "AI" if label == 1 else "Real",

                "images": int(mask.sum()),

                "mean_ai_probability":
                    float(values.mean()),

                "std_ai_probability":
                    float(values.std(ddof=1)),

                "median_ai_probability":
                    float(quantiles[2]),

                "p05": float(quantiles[0]),

                "p25": float(quantiles[1]),

                "p75": float(quantiles[3]),

                "p95": float(quantiles[4]),

                "mean_probability_change":

                    float(
                        (values - reference).mean()
                    ),

                "mean_true_class_confidence":

                    float(true_confidence.mean()),

                "mean_true_class_confidence_change":

                    float(confidence_change.mean()),

                "fraction_above_threshold":

                    float(
                        (values >= threshold).mean()
                    ),

                "fraction_below_threshold":

                    float(
                        (values < threshold).mean()
                    ),

                "class_accuracy":

                    float(
                        (predictions[mask] == label).mean()
                    )
            })

            # Save histogram data for later figures

            counts, edges = np.histogram(

                values,

                bins=bins
            )

            assert counts.sum() == mask.sum()

            for i, count in enumerate(counts):

                histogram_records.append({

                    "condition": condition,

                    "label": label,

                    "class_name":
                        "AI" if label == 1 else "Real",

                    "bin_left": edges[i],

                    "bin_right": edges[i + 1],

                    "count": int(count),

                    "fraction":

                        float(count / mask.sum())
                })

        print(f"{condition}: confidence analysis PASSED")

    confidence = pd.DataFrame(records)

    histograms = pd.DataFrame(histogram_records)

    assert len(confidence) == 156

    assert len(histograms) == 7800

    # Verify class accuracy against master metrics

    for condition, metadata in master.iterrows():

        subset = confidence[

            confidence["condition"] == condition
        ]

        real = subset.loc[
            subset["label"] == 0
        ].iloc[0]

        ai = subset.loc[
            subset["label"] == 1
        ].iloc[0]

        assert np.isclose(

            ai["class_accuracy"],

            metadata["recall"],

            atol=1e-8,

            rtol=0
        )

        assert np.isclose(

            real["class_accuracy"],

            metadata["specificity"],

            atol=1e-8,

            rtol=0
        )

    return confidence, histograms


# =========================================================
# Image quality correlation analysis
# =========================================================

def analyze_quality(master):

    eligible = master[

        (master["experiment_group"] != "baseline")

        & master["quality_metrics_enabled"].eq(True)

    ].copy()

    assert len(eligible) == 59

    # Exclude conditions with nonfinite quality metrics

    quality_values = eligible[
        QUALITY_METRICS
    ].to_numpy(dtype=float)

    quality = eligible.loc[

        np.isfinite(quality_values).all(axis=1)

    ].copy()

    excluded_nonfinite = len(eligible) - len(quality)

    print(
        "Eligible quality conditions:",
        len(eligible)
    )

    print(
        "Excluded nonfinite quality conditions:",
        excluded_nonfinite
    )

    # Calculate correlations across all eligible conditions
    # and separately for the three experiment groups

    groups = {

        "all_degradations": quality
    }

    for group in [

        "individual",

        "combined",

        "transformation_order"
    ]:

        groups[group] = quality[

            quality["experiment_group"] == group
        ]

    records = []

    for group_name, subset in groups.items():

        for quality_metric in QUALITY_METRICS:

            for performance_metric in METRICS:

                x = subset[
                    quality_metric
                ].to_numpy(dtype=float)

                y = subset[
                    performance_metric
                ].to_numpy(dtype=float)

                if (

                    len(x) < 3

                    or np.std(x) == 0

                    or np.std(y) == 0
                ):

                    pearson = np.nan

                    spearman = np.nan

                else:

                    pearson = float(
                        pearsonr(x, y).statistic
                    )

                    spearman = float(
                        spearmanr(x, y).statistic
                    )

                records.append({

                    "experiment_group": group_name,

                    "quality_metric": quality_metric,

                    "performance_metric":
                        performance_metric,

                    "conditions": len(subset),

                    "pearson_r": pearson,

                    "spearman_rho": spearman,

                    "interpretation":
                        "descriptive_condition_level"
                })

    correlations = pd.DataFrame(records)

    assert len(correlations) == 32

    return quality.reset_index(), correlations


# =========================================================
# Main
# =========================================================

def main():

    print("=" * 85)

    print("CONFIDENCE AND IMAGE QUALITY ANALYSIS")

    print("=" * 85)

    master = pd.read_csv(

        ANALYSIS_DIR / "master_results.csv"

    ).set_index("condition")

    baseline = pd.read_csv(

        RESULTS_DIR / "baseline_predictions_indexed.csv"
    )

    assert len(master) == 78

    assert master.index.is_unique

    assert len(baseline) == EXPECTED_IMAGES

    assert master["threshold"].nunique() == 1

    threshold = float(
        master["threshold"].iloc[0]
    )

    labels = baseline["label"].to_numpy()

    assert (labels == 0).sum() == 886

    assert (labels == 1).sum() == 750

    # -----------------------------------------------------
    # Confidence analysis
    # -----------------------------------------------------

    confidence, histograms = analyze_confidence(

        master,

        baseline,

        threshold
    )

    save_csv(

        confidence,

        "confidence_distribution_summary.csv"
    )

    save_csv(

        histograms,

        "confidence_histograms.csv"
    )

    # -----------------------------------------------------
    # Quality analysis
    # -----------------------------------------------------

    quality, correlations = analyze_quality(master)

    save_csv(

        quality,

        "quality_performance_data.csv"
    )

    save_csv(

        correlations,

        "quality_performance_correlations.csv"
    )

    # -----------------------------------------------------
    # Selected confidence results
    # -----------------------------------------------------

    selected = [

        "baseline",

        "jpeg_q30",

        "webp_q30",

        "resize_25_nearest",

        "c6_blur_resize_jpeg_severe",

        "c3_blur_jpeg_moderate",

        "t3_jpeg_blur_moderate"
    ]

    columns = [

        "condition",

        "class_name",

        "mean_ai_probability",

        "median_ai_probability",

        "mean_probability_change",

        "fraction_above_threshold"
    ]

    print("\nSELECTED CONFIDENCE DISTRIBUTIONS")

    print(

        confidence.loc[

            confidence["condition"].isin(selected),

            columns

        ].to_string(

            index=False,

            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Overall quality correlations
    # -----------------------------------------------------

    print("\nIMAGE QUALITY CORRELATIONS")

    overall = correlations[

        correlations["experiment_group"]
        == "all_degradations"
    ]

    print(

        overall.to_string(

            index=False,

            float_format=lambda x: f"{x:.6f}"
        )
    )

    # -----------------------------------------------------
    # Save configuration
    # -----------------------------------------------------

    config = {

        "conditions": 78,

        "test_images": EXPECTED_IMAGES,

        "real_images": 886,

        "ai_images": 750,

        "threshold": threshold,

        "histogram_bins": 50,

        "histogram_range": [0, 1],

        "quality_metrics": QUALITY_METRICS,

        "performance_metrics": METRICS,

        "quality_conditions": len(quality),

        "baseline_excluded_from_correlations": True,

        "crop_conditions_excluded": True,

        "correlation_methods": [

            "Pearson",

            "Spearman"
        ],

        "correlations_are_descriptive": True,

        "independent_observations_assumed": False
    }

    with open(

        ANALYSIS_DIR / "confidence_quality_config.json",

        "w"

    ) as file:

        json.dump(config, file, indent=4)

    # -----------------------------------------------------
    # Read-back verification
    # -----------------------------------------------------

    expected_files = {

        "confidence_distribution_summary.csv": 156,

        "confidence_histograms.csv": 7800,

        "quality_performance_data.csv": len(quality),

        "quality_performance_correlations.csv": 32
    }

    for filename, expected in expected_files.items():

        saved = pd.read_csv(

            ANALYSIS_DIR / filename
        )

        assert len(saved) == expected

        print(f"{filename}: {len(saved)} rows VERIFIED")

    print("\n" + "=" * 85)

    print("CONFIDENCE AND QUALITY ANALYSIS COMPLETED")

    print("=" * 85)

    print("Conditions analyzed:", len(master))

    print("Confidence records:", len(confidence))

    print("Histogram records:", len(histograms))

    print("Quality conditions:", len(quality))

    print("Correlation records:", len(correlations))

    print("Prediction alignment: PASSED")

    print("Class accuracy verification: PASSED")

    print("CSV read-back verification: PASSED")

    print("No model inference performed.")


if __name__ == "__main__":

    main()
