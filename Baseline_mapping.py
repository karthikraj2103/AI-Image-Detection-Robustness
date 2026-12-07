
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd


# Configuration
ROOT = Path(__file__).resolve().parent

MANIFEST_PATH = (
    ROOT / "manifests" / "standardized_test.csv"
)

BASELINE_PATH = (
    ROOT / "results" / "baseline_predictions.csv"
)

OUTPUT_PATH = (
    ROOT / "results" / "baseline_predictions_indexed.csv"
)


def main():

    print("=" * 65)
    print("BASELINE PREDICTION MAPPING")
    print("=" * 65)

    # Step 1: Load manifest and baseline predictions
    manifest = pd.read_csv(MANIFEST_PATH)
    baseline = pd.read_csv(BASELINE_PATH)

    print("\nManifest images:", len(manifest))
    print("Baseline predictions:", len(baseline))

    # Step 2: Verify sample counts
    assert len(manifest) == 1636
    assert len(baseline) == 1636

    # Step 3: Verify unique identifiers
    assert manifest["source_path"].is_unique
    assert manifest["standardized_path"].is_unique
    assert baseline["sample_index"].is_unique

    # Step 4: Verify sample ordering
    expected_indices = np.arange(len(manifest))

    assert np.array_equal(
        baseline["sample_index"].to_numpy(),
        expected_indices
    ), "Sample index mismatch"

    # Step 5: Verify ground-truth label alignment
    assert np.array_equal(
        manifest["label"].to_numpy(),
        baseline["label"].to_numpy()
    ), "Ground-truth label mismatch"

    # Step 6: Verify baseline probabilities
    probabilities = baseline[
        "ai_probability"
    ].to_numpy()

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    # Step 7: Map image identifiers
    indexed = baseline.copy()

    indexed.insert(
        1,
        "source_path",
        manifest["source_path"].to_numpy()
    )

    indexed.insert(
        2,
        "standardized_path",
        manifest["standardized_path"].to_numpy()
    )

    # Step 8: Verify prediction correctness
    calculated_correct = (
        indexed["label"]
        == indexed["prediction"]
    )

    assert np.array_equal(
        calculated_correct.to_numpy(),
        indexed["correct"].to_numpy()
    )

    # Step 9: Verify class distribution
    assert (indexed["label"] == 0).sum() == 886
    assert (indexed["label"] == 1).sum() == 750

    # Step 10: Verify baseline results
    correct = int(calculated_correct.sum())
    incorrect = len(indexed) - correct

    assert correct == 1597
    assert incorrect == 39

    # Step 11: Save indexed predictions
    indexed.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # Step 12: Record manifest fingerprint
    manifest_hash = hashlib.sha256(
        MANIFEST_PATH.read_bytes()
    ).hexdigest()

    hash_path = (
        ROOT / "results" / "test_manifest_sha256.txt"
    )

    hash_path.write_text(
        manifest_hash + "\n"
    )

    # Display results
    print("\nSample index alignment: PASSED")
    print("Ground-truth alignment: PASSED")
    print("Unique image paths: PASSED")
    print("Probability verification: PASSED")

    print("\nReal images:", 886)
    print("AI-generated images:", 750)

    print("\nCorrect predictions:", correct)
    print("Incorrect predictions:", incorrect)

    print("\nManifest SHA-256:")
    print(manifest_hash)

    print("\nFirst five mapped predictions:")

    print(
        indexed.head().to_string(index=False)
    )

    print("\nSaved files:")
    print(OUTPUT_PATH)
    print(hash_path)

    print("\n" + "=" * 65)
    print("BASELINE MAPPING CHECKS PASSED")
    print("=" * 65)

    print("No model inference performed.")
    print("Original files unchanged.")


if __name__ == "__main__":

    main()
