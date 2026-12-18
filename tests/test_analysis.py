"""Tests for statistical analysis of simulation results."""

import numpy as np
import pandas as pd
import pytest

from metagenomes_simulation.analysis import (
    align_paired_metrics,
    compare_community_stability,
    compare_network_configurations,
    compute_community_stability,
    compute_estimator_agreement,
    filter_metrics,
    filter_simulation_results,
    find_optimal_ari,
    find_optimal_f1,
    mean_pairwise_agreement,
    merge_sweep_metrics,
    summarize_agreement,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def results():
    """Provide concatenated results with two community sizes."""
    return {
        "simulation_metrics": pd.DataFrame(
            {
                "simulation_id": [0, 1, 2],
                "n_otu": [6, 6, 12],
                "community_blocks": [[1, 2, 3], [1, 2, 3], [2, 4, 6]],
                "random_seed": [1, 2, 1],
            }
        ),
        "community_metrics": pd.DataFrame(
            {
                "simulation_id": [0, 1, 2],
                "normalization": ["CLR"] * 3,
                "method": ["Pearson"] * 3,
                "algorithm": ["louvain"] * 3,
                "threshold": [0.2] * 3,
                "ari": [0.4, 0.6, 0.8],
            }
        ),
    }


@pytest.fixture
def correlation_matrix():
    """Provide two disconnected pairs of correlated OTUs."""
    return pd.DataFrame(
        [
            [1.0, 0.8, 0.0, 0.0],
            [0.8, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.7],
            [0.0, 0.0, 0.7, 1.0],
        ],
        index=list("ABCD"),
        columns=list("ABCD"),
    )


# ---------------------------------------------------------------------------
# merge_sweep_metrics()
# ---------------------------------------------------------------------------


def test_merge_sweep_metrics(results):
    """Test the association of metrics and experimental parameters.

    GIVEN: results from a community size sweep
    WHEN: I merge the community metrics with community_blocks
    THEN: the total OTU counts are associated with the metrics
    """
    merged = merge_sweep_metrics(
        results, "community_metrics", "community_blocks"
    )
    assert merged["n_otu"].tolist() == [6, 6, 12]


# ---------------------------------------------------------------------------
# filter_simulation_results()
# ---------------------------------------------------------------------------


def test_filter_simulation_results(results):
    """Test consistent filtering across result tables.

    GIVEN: simulations with different community sizes
    WHEN: I select one community structure
    THEN: every table contains only the matching simulation IDs
    """
    filtered = filter_simulation_results(
        results, {"community_blocks": [1, 2, 3]}
    )
    for data in filtered.values():
        assert data["simulation_id"].tolist() == [0, 1]


def test_filter_simulation_results_empty(results):
    """Test filtering when no simulations match.

    GIVEN: two successive parameter filters with no matching simulations
    WHEN: I filter the results
    THEN: empty tables retain their original columns
    """
    filtered = filter_simulation_results(
        results, {"n_otu": 99, "random_seed": 1}
    )
    for name, data in filtered.items():
        assert data.empty
        assert data.columns.equals(results[name].columns)


# ---------------------------------------------------------------------------
# filter_metrics()
# ---------------------------------------------------------------------------


def test_filter_metrics(results):
    """Test filtering a single metric table.

    GIVEN: community reconstruction metrics
    WHEN: I select a simulation and algorithm
    THEN: only the matching metric row is returned
    """
    data = results["community_metrics"]
    filtered = filter_metrics(
        data, {"simulation_id": 1, "algorithm": "louvain"}
    )
    assert filtered["ari"].tolist() == [0.6]
    assert len(data) == 3


# ---------------------------------------------------------------------------
# align_paired_metrics()
# ---------------------------------------------------------------------------


def test_align_paired_metrics():
    """Test matching paired observations.

    GIVEN: reordered observations with missing and unmatched values
    WHEN: I align the metrics
    THEN: only valid pairs with matching seeds remain
    """
    reference = pd.DataFrame(
        {
            "n_sample": [100] * 3,
            "random_seed": [1, 2, 3],
            "ari": [0.4, np.nan, 0.7],
        }
    )
    comparison = pd.DataFrame(
        {
            "n_sample": [100] * 3,
            "random_seed": [4, 2, 1],
            "ari": [0.9, 0.5, 0.6],
        }
    )
    paired = align_paired_metrics(reference, comparison, "ari", "n_sample")
    assert paired["random_seed"].tolist() == [1]
    assert paired["ari_reference"].tolist() == [0.4]
    assert paired["ari_comparison"].tolist() == [0.6]


def test_align_paired_metrics_duplicate():
    """Test rejection of ambiguous observation pairs.

    GIVEN: duplicate parameter and seed combinations
    WHEN: I align the metrics
    THEN: a merge error is raised
    """
    data = pd.DataFrame(
        {"n_sample": [100, 100], "random_seed": [1, 1], "ari": [0.4, 0.5]}
    )
    with pytest.raises(pd.errors.MergeError):
        align_paired_metrics(data, data, "ari", "n_sample")


# ---------------------------------------------------------------------------
# find_optimal_f1()
# ---------------------------------------------------------------------------


def test_find_optimal_f1():
    """Test optimal F1 threshold selection.

    GIVEN: network metrics for different thresholds and replicates
    WHEN: I find the threshold maximizing the mean F1
    THEN: the correct threshold and mean scores are returned
    """
    metrics = pd.DataFrame(
        {
            "n_sample": [100] * 6,
            "normalization": ["CLR"] * 6,
            "method": ["Spearman"] * 6,
            "threshold": [0.1, 0.1, 0.2, 0.2, 0.3, 0.3],
            "f1": [0.9, 0.3, 0.7, 0.9, 0.4, 0.6],
            "f1_baseline": [0.4] * 6,
        }
    )
    metrics["delta_f1"] = metrics["f1"] - metrics["f1_baseline"]
    result = find_optimal_f1(metrics, "n_sample")
    assert len(result) == 1
    assert result.iloc[0]["threshold"] == pytest.approx(0.2)
    assert result.iloc[0]["f1"] == pytest.approx(0.8)
    assert result.iloc[0]["delta_f1"] == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# find_optimal_ari()
# ---------------------------------------------------------------------------


def test_find_optimal_ari():
    """Test selection of the threshold maximizing mean ARI.

    GIVEN: ARI values at three thresholds, including an undefined threshold
    WHEN: I select the optimal threshold
    THEN: the maximum mean ARI is returned, not the maximum individual ARI
    """
    metrics = pd.DataFrame(
        {
            "n_sample": [100] * 6,
            "normalization": ["CLR"] * 6,
            "method": ["Pearson"] * 6,
            "algorithm": ["louvain"] * 6,
            "threshold": [0.1, 0.1, 0.2, 0.2, 0.3, 0.3],
            "ari": [1.0, 0.0, 0.7, 0.9, np.nan, np.nan],
        }
    )
    optimal = find_optimal_ari(metrics, "n_sample")
    assert len(optimal) == 1
    assert optimal.iloc[0]["threshold"] == pytest.approx(0.2)
    assert optimal.iloc[0]["ari"] == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# compare_network_configurations()
# ---------------------------------------------------------------------------


def test_compare_network_configurations(results):
    """Test comparison of network configurations.

    GIVEN: two sets of community reconstruction results
    WHEN: I compare their optimal ARI across community sizes
    THEN: both configurations retain their labels and OTU counts
    """
    compared = compare_network_configurations(
        {"binary": results, "weighted": results}, "community_blocks"
    )
    assert len(compared) == 4
    assert set(compared["configuration"]) == {"binary", "weighted"}
    assert set(compared["n_otu"]) == {6, 12}
    assert compared.loc[compared["n_otu"] == 6, "ari"].tolist() == [0.5, 0.5]


# ---------------------------------------------------------------------------
# compute_estimator_agreement()
# ---------------------------------------------------------------------------


def test_compute_estimator_agreement(correlation_matrix):
    """Test agreement between identical correlation matrices.

    GIVEN: two estimators reconstructing the same disconnected pairs
    WHEN: I compare their networks and partitions
    THEN: Jaccard and ARI are one
    """
    matrices = {"A": correlation_matrix, "B": correlation_matrix.copy()}
    agreement = compute_estimator_agreement(
        matrices, density=0.4, n_repetitions=3
    )
    np.testing.assert_allclose(agreement["jaccard"], 1.0)
    np.testing.assert_allclose(agreement["ari"], 1.0)
    np.testing.assert_allclose(agreement["ari_std"], 0.0)


# ---------------------------------------------------------------------------
# summarize_agreement()
# ---------------------------------------------------------------------------


def test_summarize_agreement():
    """Test aggregation of aligned agreement matrices.

    GIVEN: two agreement matrices with different estimator orders
    WHEN: I aggregate their results
    THEN: corresponding entries are averaged correctly
    """
    first = pd.DataFrame(
        [[1.0, 0.2], [0.2, 1.0]], index=["A", "B"], columns=["A", "B"]
    )
    second = pd.DataFrame(
        [[1.0, 0.6], [0.6, 1.0]], index=["B", "A"], columns=["B", "A"]
    )
    mean, std = summarize_agreement(
        {
            "first": {"ari": first, "jaccard": first},
            "second": {"ari": second, "jaccard": second},
        }
    )
    assert mean["ari"].loc["A", "B"] == pytest.approx(0.4)
    assert std["jaccard"].loc["A", "B"] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# mean_pairwise_agreement()
# ---------------------------------------------------------------------------


def test_mean_pairwise_agreement():
    """Test averaging agreement between distinct estimators.

    GIVEN: a symmetric agreement matrix
    WHEN: I compute the mean pairwise agreement
    THEN: diagonal entries are excluded
    """
    matrix = pd.DataFrame([[1.0, 0.2, 0.4], [0.2, 1.0, 0.6], [0.4, 0.6, 1.0]])
    mean = mean_pairwise_agreement({"ari": matrix, "jaccard": matrix})
    assert mean["ari"] == pytest.approx(0.4)
    assert mean["jaccard"] == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# compute_community_stability()
# ---------------------------------------------------------------------------


def test_compute_community_stability(correlation_matrix):
    """Test co-assignment across thresholds.

    GIVEN: two correlated pairs and two thresholds
    WHEN: I calculate community stability
    THEN: isolated pairs do not contribute and the diagonal is zero
    """
    stability = compute_community_stability(correlation_matrix, [0.5, 0.75])
    assert stability.loc["A", "B"] == pytest.approx(1.0)
    assert stability.loc["C", "D"] == pytest.approx(0.5)
    assert stability.loc["A", "C"] == 0.0
    np.testing.assert_allclose(np.diag(stability), 0.0)


# ---------------------------------------------------------------------------
# compare_community_stability()
# ---------------------------------------------------------------------------


def test_compare_community_stability(correlation_matrix):
    """Test within-method and between-method community agreement.

    GIVEN: identical matrices with reordered OTUs
    WHEN: I compare their community stability
    THEN: all comparisons have ARI one at the realized density
    """
    reordered = correlation_matrix.loc[list("DCBA"), list("DCBA")]
    matrices = {"A": correlation_matrix, "B": reordered}
    comparison = compare_community_stability(
        matrices, [0.4], "A", "B", n_repetitions=3
    )
    assert len(comparison) == 9
    assert set(comparison["comparison"]) == {"A", "B", "Between methods"}
    np.testing.assert_allclose(comparison["ari"], 1.0)
    np.testing.assert_allclose(comparison["density"], 2 / 6)
