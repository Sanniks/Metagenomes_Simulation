"""Tests for simulation result visualization."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

from metagenomes_simulation.analysis import find_optimal_f1
from metagenomes_simulation.plot import (
    method_label,
    plot_abundance_matrix,
    plot_agreement_matrix,
    plot_community_algorithms,
    plot_correlation_matrix,
    plot_density_jaccard,
    plot_experiment,
    plot_metric_by_method,
    plot_metric_map,
    plot_optimal_network_metric,
    plot_simulation_metric,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def error_values():
    """Provide correlation reconstruction metrics."""
    return pd.DataFrame(
        {
            "simulation_id": [0, 1, 2, 3],
            "n_sample": [20, 20, 30, 30],
            "normalization": ["CLR"] * 4,
            "method": ["Spearman"] * 4,
            "rmse": [0.2, 0.3, 0.1, 0.2],
            "mae": [0.1, 0.2, 0.05, 0.1],
            "bias": [0.01, -0.02, 0.02, -0.01],
            "rms": [0.3] * 4,
            "nrmse": [2 / 3, 1.0, 1 / 3, 2 / 3],
        }
    )


@pytest.fixture
def simulation_metrics(error_values):
    """Provide simulation summary metrics."""
    metrics = error_values[["simulation_id", "n_sample"]].copy()
    metrics["ground_truth_correlation_rms"] = 0.3
    metrics["ground_truth_correlation_mean"] = 0.1
    metrics["ground_truth_correlation_mean_absolute"] = 0.2
    metrics["ground_truth_network_density"] = 0.4
    metrics["ground_truth_negative_fraction"] = 0.2
    metrics["n_eff_ground_truth_mean"] = 25.0
    metrics["n_eff_observed_mean"] = 22.0
    return metrics


@pytest.fixture
def network_metrics(error_values):
    """Provide network reconstruction metrics."""
    density = 0.4
    metrics = error_values[
        ["simulation_id", "n_sample", "normalization", "method"]
    ].copy()
    metrics["threshold"] = 0.2
    metrics["f1"] = 0.6
    metrics["precision"] = 0.7
    metrics["recall"] = 0.5
    metrics["jaccard"] = 0.4
    metrics["f1_baseline"] = 2 * density / (1 + density)
    metrics["delta_f1"] = metrics["f1"] - metrics["f1_baseline"]
    return metrics


@pytest.fixture
def community_metrics(network_metrics):
    """Provide community reconstruction metrics."""
    metrics = network_metrics[
        ["simulation_id", "n_sample", "normalization", "method", "threshold"]
    ].copy()
    metrics["algorithm"] = "louvain"
    metrics["ari"] = 0.5
    metrics["nmi"] = 0.6
    metrics["vi"] = 0.8
    return metrics


@pytest.fixture
def results(
    simulation_metrics, error_values, network_metrics, community_metrics
):
    """Provide concatenated simulation results."""
    return {
        "simulation_metrics": simulation_metrics,
        "error_values": error_values.drop(columns="n_sample"),
        "network_metrics": network_metrics.drop(columns="n_sample"),
        "community_metrics": community_metrics.drop(columns="n_sample"),
    }


# ---------------------------------------------------------------------------
# method_label()
# ---------------------------------------------------------------------------


def test_method_label():
    """Test labels for standard correlation estimators and SparCC.

    GIVEN: normalization and correlation method names
    WHEN: I generate their display labels
    THEN: SparCC has no normalization prefix
    """
    assert method_label("CLR", "Pearson") == "CLR - Pearson"
    assert method_label("Raw counts", "SparCC") == "SparCC"


# ---------------------------------------------------------------------------
# plot_metric_by_method()
# ---------------------------------------------------------------------------


def test_plot_metric_by_method(error_values):
    """Test mean correlation metric visualization.

    GIVEN: correlation metrics from repeated simulations
    WHEN: I plot RMSE across sample sizes
    THEN: a Matplotlib figure is returned
    """
    fig, ax = plt.subplots()
    returned_ax = plot_metric_by_method(
        error_values, x="n_sample", metric="rmse", ax=ax
    )
    assert isinstance(returned_ax.figure, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_abundance_matrix()
# ---------------------------------------------------------------------------


def test_plot_abundance_matrix():
    """Test abundance visualization.

    GIVEN: abundances for two samples and two OTUs
    WHEN: I plot the abundance matrix
    THEN: a Matplotlib figure is returned
    """
    abundances = pd.DataFrame({"OTU1": [2, 3], "OTU2": [4, 5]})
    ax = plot_abundance_matrix(abundances)
    assert isinstance(ax.figure, Figure)
    plt.close(ax.figure)


# ---------------------------------------------------------------------------
# plot_correlation_matrix()
# ---------------------------------------------------------------------------


def test_plot_correlation_matrix():
    """Test correlation matrix visualization.

    GIVEN: a two-OTU correlation matrix
    WHEN: I plot the correlation matrix
    THEN: a Matplotlib figure is returned
    """
    matrix = pd.DataFrame([[1.0, -0.5], [-0.5, 1.0]])
    heatmap = plot_correlation_matrix(matrix, colorbar=False)
    assert isinstance(heatmap.axes.figure, Figure)
    plt.close(heatmap.axes.figure)


# ---------------------------------------------------------------------------
# plot_simulation_metric()
# ---------------------------------------------------------------------------


def test_plot_simulation_metric():
    """Test simulation metric visualization.

    GIVEN: simulation metrics across experimental parameter values
    WHEN: I plot a simulation metric
    THEN: a Matplotlib figure is returned
    """
    metrics = pd.DataFrame(
        {"n_factors": [1, 1, 2, 2], "rms": [0.3, 0.5, 0.1, 0.3]}
    )
    fig = plot_simulation_metric(metrics, "n_factors", "rms")
    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_metric_map()
# ---------------------------------------------------------------------------


def test_plot_metric_map_network(network_metrics):
    """Test network metric heatmap visualization.

    GIVEN: network reconstruction metrics
    WHEN: I plot the F1-score heatmap
    THEN: a Matplotlib figure is returned
    """
    fig = plot_metric_map(network_metrics, "n_sample", metric="f1")
    assert isinstance(fig, Figure)
    plt.close(fig)


def test_plot_metric_map_community(community_metrics):
    """Test community metric heatmap visualization.

    GIVEN: community reconstruction metrics
    WHEN: I plot the ARI heatmap for Louvain
    THEN: a Matplotlib figure is returned
    """
    fig = plot_metric_map(
        community_metrics, "n_sample", metric="ari", algorithm="louvain"
    )
    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_optimal_network_metric()
# ---------------------------------------------------------------------------


def test_plot_optimal_network_metric(network_metrics):
    """Test visualization of optimal F1 scores.

    GIVEN: network metrics at optimal thresholds
    WHEN: I plot the maximum mean F1
    THEN: a Matplotlib figure is returned
    """
    optimal = find_optimal_f1(network_metrics, "n_sample")
    fig = plot_optimal_network_metric(optimal, "n_sample")
    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_community_algorithms()
# ---------------------------------------------------------------------------


def test_plot_community_algorithms(community_metrics):
    """Test comparison of community detection algorithms.

    GIVEN: community metrics for CLR and Spearman
    WHEN: I plot ARI across thresholds
    THEN: a Matplotlib figure is returned
    """
    ax = plot_community_algorithms(community_metrics, method="Spearman")
    assert isinstance(ax.figure, Figure)
    plt.close(ax.figure)


# ---------------------------------------------------------------------------
# plot_density_jaccard()
# ---------------------------------------------------------------------------


def test_plot_density_jaccard():
    """Test Jaccard similarity visualization at matched densities.

    GIVEN: stored Jaccard results for a selected estimator
    WHEN: I plot Jaccard similarity across densities
    THEN: a Matplotlib figure is returned
    """
    matrix = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]])
    results = {
        2: {
            "matrices": {"CLR - Pearson": matrix},
            "density_jaccard": pd.DataFrame(
                {
                    "method": ["CLR - Pearson", "CLR - Pearson", "SparCC"],
                    "density": [0.2, 0.1, 0.1],
                    "jaccard": [0.6, 0.4, 1.0],
                }
            ),
        }
    }
    ax = plot_density_jaccard(results)
    assert isinstance(ax.figure, Figure)
    plt.close(ax.figure)


# ---------------------------------------------------------------------------
# plot_agreement_matrix()
# ---------------------------------------------------------------------------


def test_plot_agreement_matrix():
    """Test pairwise agreement heatmap visualization.

    GIVEN: a pairwise agreement matrix
    WHEN: I plot the agreement matrix
    THEN: a Matplotlib figure is returned
    """
    matrix = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]])
    ax = plot_agreement_matrix(matrix, colorbar=False)
    assert isinstance(ax.figure, Figure)
    plt.close(ax.figure)


# ---------------------------------------------------------------------------
# plot_experiment()
# ---------------------------------------------------------------------------


def test_plot_experiment(tmp_path, results):
    """Test experiment figure generation.

    GIVEN: concatenated simulation results
    WHEN: I generate experiment figures
    THEN: all expected PNG files are saved in the output directory
    """
    plot_experiment(results, "n_sample", tmp_path, dpi=50)

    for metric in ["correlation_rms", "network_density", "negative_fraction"]:
        assert (tmp_path / "ground_truth" / f"{metric}.png").is_file()

    for metric in ["rmse", "mae", "bias", "nrmse"]:
        assert (tmp_path / "correlation" / f"{metric}.png").is_file()

    for metric in ["f1", "precision", "recall", "jaccard"]:
        assert (tmp_path / "network" / f"{metric}_map.png").is_file()
        for value in [20, 30]:
            assert (tmp_path / "network" / f"{metric}_{value}.png").is_file()

    for filename in ["maximum_f1", "optimal_f1_threshold", "delta_f1"]:
        assert (tmp_path / "network" / f"{filename}.png").is_file()

    community_path = tmp_path / "community" / "louvain"
    for metric in ["ari", "nmi", "vi"]:
        assert (community_path / f"{metric}_map.png").is_file()
        for value in [20, 30]:
            assert (community_path / f"{metric}_{value}.png").is_file()


def test_plot_experiment_dimensionality(tmp_path, results):
    """Test figure generation for a dimensionality sweep.

    GIVEN: simulation results with different numbers of OTUs
    WHEN: I plot an experiment varying community_blocks
    THEN: figures are generated using the total number of OTUs
    """
    metrics = results["simulation_metrics"].drop(columns="n_sample").copy()
    metrics["community_blocks"] = [
        [5, 10, 15],
        [5, 10, 15],
        [10, 20, 30],
        [10, 20, 30],
    ]
    metrics["n_otu"] = [30, 30, 60, 60]
    results["simulation_metrics"] = metrics

    plot_experiment(results, "community_blocks", tmp_path, dpi=50)

    assert (tmp_path / "correlation" / "rmse.png").is_file()
    assert (tmp_path / "network" / "f1_30.png").is_file()
    assert (tmp_path / "network" / "f1_60.png").is_file()
    assert (tmp_path / "network" / "f1_map.png").is_file()
