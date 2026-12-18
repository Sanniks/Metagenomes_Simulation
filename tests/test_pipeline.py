"""Tests for the metagenomics simulation pipeline."""

import numpy as np
import pandas as pd
import pytest

from metagenomes_simulation.network import (
    average_clustering,
    create_network_from_correlation_matrix,
)
from metagenomes_simulation.pipeline import (
    analyze_metagenomes_pipeline,
    simulate_metagenomes_pipeline,
)

parameters = {
    # Ground truth parameters
    "community_blocks": [5, 5],
    "n_factors": 3,
    "within_factor_density": 0.5,
    "between_factor_density": 0.02,
    "between_factor_strength": 0.3,
    "factor_strength_range": (0.5, 0.9),
    "negative_fraction": 0.2,
    "ensure_internal_factor": True,
    # Abundance parameters
    "n_sample": 50,
    "mean_abundance": 1.0,
    "var_abundance": 0.1,
    "taxa_var_abundance": 0.5,
    # Sequencing parameters
    "sequencing_depth": 1000,
    "sequencing_depth_log_variance": 0.3,
    # SparCC parameters
    "sparcc_threshold": 0.1,
    "sparcc_x_iter": 20,
    "sparcc_n_iter": 20,
    # Analysis parameters
    "thresholds": np.array([0.1, 0.3, 0.5]),
    "threshold_mode": "positive",
    "binary_network": True,
    "community_algorithms": ("louvain", "leiden", "infomap", "walktrap"),
    # Computational parameters
    "random_seed": 1234,
}


# Execute pipeline only once
@pytest.fixture(scope="module")
def pipeline_result():
    """Run a simulation only once so that other test may use it."""
    return simulate_metagenomes_pipeline(**parameters)


# -----------------------------------------
# TEST simulate_metagenomes_pipeline
# -----------------------------------------


def test_simulate_metagenomes_pipeline_expected_keys(pipeline_result):
    """This tests the structure of the pipeline results.

    GIVEN: a valid set of simulation parameters
    WHEN: I execute the simulation pipeline
    THEN: all expected results are returned
    """
    expected_keys = {
        "correlation_ground_truth",
        "true_membership",
        "absolute_abundances_ground_truth",
        "otus_raw_counts",
        "otus_relative",
        "otus_clr",
        "correlations",
        "sparcc_fallback_count",
        "sparcc_n_iter",
        "n_eff_ground_truth",
        "n_eff_observed",
        "error_values",
        "ground_truth_network",
        "networks",
        "network_metrics",
        "communities",
        "community_metrics",
    }

    assert set(pipeline_result.keys()) == expected_keys


def test_simulate_metagenomes_pipeline_expected_dimensions(pipeline_result):
    """This tests the dimensions of the simulated data.

    GIVEN: a specified number of taxa and samples
    WHEN: I execute the simulation pipeline
    THEN: the simulated matrices have the expected dimensions
    """
    n_taxa = sum(parameters["community_blocks"])
    n_sample = parameters["n_sample"]

    assert pipeline_result["correlation_ground_truth"].shape == (
        n_taxa,
        n_taxa,
    )
    assert pipeline_result["true_membership"].shape == (n_taxa,)
    assert pipeline_result["absolute_abundances_ground_truth"].shape == (
        n_sample,
        n_taxa,
    )
    assert pipeline_result["otus_raw_counts"].shape == (n_sample, n_taxa)
    assert pipeline_result["otus_relative"].shape == (n_sample, n_taxa)


def test_simulate_metagenomes_pipeline_expected_normalizations(
    pipeline_result,
):
    """This tests that all abundance representations are analyzed.

    GIVEN: a valid set of simulation parameters
    WHEN: I execute the simulation pipeline
    THEN: correlations are returned for all abundance representations
    """
    expected = {"Raw counts", "Relative", "CLR"}

    assert set(pipeline_result["correlations"].keys()) == expected


def test_simulate_metagenomes_pipeline_expected_methods(pipeline_result):
    """This tests that all expected correlation methods are evaluated.

    GIVEN: a valid set of simulation parameters
    WHEN: I execute the simulation pipeline
    THEN: all expected correlation methods are returned
    """
    expected = {
        "Raw counts": {"Pearson", "Spearman", "Kendall", "SparCC"},
        "Relative": {"Pearson", "Spearman", "Kendall"},
        "CLR": {"Pearson", "Spearman", "Kendall"},
    }

    for normalization, methods in expected.items():
        assert set(pipeline_result["correlations"][normalization]) == methods


def test_simulate_metagenomes_pipeline_effective_otus(pipeline_result):
    """This tests the validity of the effective number of OTUs.

    GIVEN: simulated abundances and sequencing counts
    WHEN: I execute the simulation pipeline
    THEN: each sample has a valid effective number of OTUs
    """
    n_taxa = sum(parameters["community_blocks"])
    n_sample = parameters["n_sample"]

    for key in ["n_eff_ground_truth", "n_eff_observed"]:
        values = pipeline_result[key]

        assert values.shape == (n_sample,)
        assert np.isfinite(values).all()
        assert np.all(values >= 1 - 1e-10)
        assert np.all(values <= n_taxa + 1e-10)


def test_simulate_metagenomes_pipeline_expected_thresholds(pipeline_result):
    """This tests that all requested thresholds are evaluated.

    GIVEN: a set of correlation thresholds
    WHEN: I execute the simulation pipeline
    THEN: networks and comparison metrics are returned for every threshold
    """
    expected = set(parameters["thresholds"])

    assert set(pipeline_result["networks"]) == expected
    assert set(pipeline_result["network_metrics"]["threshold"]) == expected
    assert set(pipeline_result["communities"]) == expected
    assert set(pipeline_result["community_metrics"]["threshold"]) == expected


def test_simulate_metagenomes_pipeline_network_node_order(pipeline_result):
    """This tests that reconstructed networks preserve the node ordering.

    GIVEN: a ground-truth network and reconstructed networks
    WHEN: I execute the simulation pipeline
    THEN: every network contains the same ordered taxa
        as the ground-truth network
    """
    expected = pipeline_result["ground_truth_network"].vs["name"]

    for normalizations in pipeline_result["networks"].values():
        for methods in normalizations.values():
            for network in methods.values():
                assert network.vs["name"] == expected


def test_simulate_metagenomes_pipeline_expected_algorithms(pipeline_result):
    """This tests that all requested community algorithms are evaluated.

    GIVEN: a set of community detection algorithms
    WHEN: I execute the simulation pipeline
    THEN: community comparison metrics are returned for every algorithm
    """
    expected = set(parameters["community_algorithms"])

    assert set(pipeline_result["community_metrics"]["algorithm"]) == expected


def test_simulate_metagenomes_pipeline_valid_network_metrics(pipeline_result):
    """This tests the validity of network reconstruction metrics.

    GIVEN: reconstructed networks and a ground-truth network
    WHEN: I execute the simulation pipeline
    THEN: all edge counts are non-negative and all scores
        are between zero and one
    """
    network_metrics = pipeline_result["network_metrics"]
    for metric in ["f1", "jaccard", "precision", "recall"]:
        assert network_metrics[metric].between(0, 1).all()

    for metric in ["tp", "fp", "fn"]:
        assert (network_metrics[metric] >= 0).all()


def test_simulate_metagenomes_pipeline_metrics_dimensions(pipeline_result):
    """This tests the completeness of the comparison metrics.

    GIVEN: correlation methods, thresholds and community algorithms
    WHEN: I execute the simulation pipeline
    THEN: metrics are returned for every expected combination
    """
    n_methods = 10
    n_thresholds = len(parameters["thresholds"])
    n_algorithms = len(parameters["community_algorithms"])

    assert len(pipeline_result["error_values"]) == n_methods

    assert len(pipeline_result["network_metrics"]) == (
        n_methods * n_thresholds
    )

    assert len(pipeline_result["community_metrics"]) == (
        n_methods * n_thresholds * n_algorithms
    )


def test_simulate_metagenomes_pipeline_delta_f1(pipeline_result):
    """Test the improvement over the complete network baseline.

    GIVEN: network reconstruction scores and their baseline
    WHEN: I retrieve the F1 improvement
    THEN: it equals the difference between F1 and baseline
    """
    metrics = pipeline_result["network_metrics"]

    np.testing.assert_allclose(
        metrics["delta_f1"], metrics["f1"] - metrics["f1_baseline"]
    )


# -----------------------------------------
# TEST analyze_metagenomes_pipeline
# -----------------------------------------


def test_analyze_metagenomes_pipeline_returns_network_comparisons():
    """Test subject selection and the two network comparisons.

    GIVEN: Four OTUs measured in two subjects with unequal sample counts.
    WHEN: The pipeline runs with one threshold and one requested density.
    THEN: The larger subject is selected and the reference matches itself.
    """
    otu_df = pd.DataFrame(
        {
            "OTU_1": [2, 4, 7, 9, 12, 16, 5, 6],
            "OTU_2": [3, 5, 6, 11, 13, 15, 4, 8],
            "OTU_3": [12, 8, 11, 5, 4, 2, 9, 7],
            "OTU_4": [3, 7, 4, 10, 4, 8, 2, 6],
        },
        index=[f"Sample_{i}" for i in range(8)],
    )
    meta_df = pd.DataFrame(
        {"SubjectID": ["S1"] * 6 + ["S2"] * 2},
        index=otu_df.index,
    )
    reference = "Raw counts - Pearson"

    result = analyze_metagenomes_pipeline(
        otu_df,
        meta_df,
        n_otu="all",
        thresholds=[0.2],
        densities=[0.34],
        threshold_mode="absolute",
        reference=reference,
        random_seed=1234,
    )

    assert result["subject"] == "S1"
    assert result["otu_subject"].index.tolist() == otu_df.index[:6].tolist()
    assert "SparCC" in result["matrices"]

    at_threshold = result["jaccard_metrics"].set_index("method")
    assert at_threshold.loc[reference, "jaccard"] == pytest.approx(1.0)

    at_density = result["density_jaccard"].set_index("method")
    assert at_density.loc[reference, "density"] == pytest.approx(1 / 3)
    assert at_density.loc[reference, "jaccard"] == pytest.approx(1.0)


def test_analyze_metagenomes_pipeline_binary_network_false():
    """Test pipeline with binary network=False.

    GIVEN: OTUs that have different network for weighted and unweighted.
    WHEN: The pipeline runs with binary_network=False.
    THEN: The clustering matches the weighted result.
    """
    otu_df = pd.DataFrame(
        {
            "OTU_1": [2, 4, 7, 9, 12, 16, 5, 6],
            "OTU_2": [3, 5, 6, 11, 13, 15, 4, 8],
            "OTU_3": [12, 8, 11, 5, 4, 2, 9, 7],
            "OTU_4": [3, 7, 4, 10, 4, 8, 2, 6],
        },
        index=[f"Sample_{i}" for i in range(8)],
    )
    meta_df = pd.DataFrame(
        {"SubjectID": ["S1"] * 6 + ["S2"] * 2},
        index=otu_df.index,
    )
    threshold = 0.45
    reference = "Raw counts - Pearson"

    result = analyze_metagenomes_pipeline(
        otu_df,
        meta_df,
        n_otu="all",
        thresholds=[threshold],
        densities=[0.34],
        threshold_mode="absolute",
        binary_network=False,
        reference=reference,
        random_seed=1234,
    )

    # Build the expected weighted network directly from S1's counts.
    network = create_network_from_correlation_matrix(
        otu_df.iloc[:6].corr(),
        threshold=threshold,
        threshold_mode="absolute",
        binary_network=False,
        remove_isolated=False,
    )
    expected = average_clustering(network, weight_enabled=True)
    unweighted = average_clustering(network, weight_enabled=False)

    assert expected != pytest.approx(unweighted)

    metrics = result["network_metrics"].set_index("method")
    assert metrics.loc[reference, "average_clustering"] == pytest.approx(
        expected
    )
