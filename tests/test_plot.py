"""Tests for simulation result visualization."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

from metagenomes_simulation.plot import (
    find_optimal_f1,
    plot_community_metric,
    plot_community_metric_map,
    plot_correlation_metric,
    plot_experiment,
    plot_network_metric,
    plot_network_metric_map,
    plot_simulation_metric,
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
            "rms": [0.3, 0.3, 0.3, 0.3],
            "nrmse": [2 / 3, 1.0, 1 / 3, 2 / 3],
        }
    )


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


def test_plot_simulation_metric():
    """Test the visualization of simulation summary metrics.

    GIVEN: simulation metrics across experimental parameter values
    WHEN: I plot a simulation metric
    THEN: a figure containing the expected mean values is returned
    """
    simulation_metrics = pd.DataFrame(
        {
            "n_factors": [1, 1, 2, 2],
            "rms": [0.3, 0.5, 0.1, 0.3],
        }
    )

    fig = plot_simulation_metric(
        simulation_metrics, parameter_name="n_factors", metric="rms"
    )

    assert isinstance(fig, Figure)
    plt.close(fig)


def test_plot_correlation_metric(error_values):
    """Test correlation metric visualization.

    GIVEN: correlation reconstruction metrics
    WHEN: I plot the RMSE
    THEN: a Matplotlib figure is returned
    """
    fig = plot_correlation_metric(error_values, "n_sample", metric="rmse")

    assert isinstance(fig, Figure)
    plt.close(fig)


def test_plot_network_metric(network_metrics):
    """Test network metric visualization.

    GIVEN: network reconstruction metrics
    WHEN: I plot the F1-score
    THEN: a non-empty dictionary of Matplotlib figures is returned
    """
    figures = plot_network_metric(network_metrics, "n_sample", metric="f1")

    assert isinstance(figures, dict)
    assert len(figures) > 0
    for fig in figures.values():
        assert isinstance(fig, Figure)
        plt.close(fig)


def test_plot_network_metric_map(network_metrics):
    """Test network metric heatmap visualization.

    GIVEN: network reconstruction metrics
    WHEN: I plot the F1-score heatmap
    THEN: a Matplotlib figure is returned
    """
    fig = plot_network_metric_map(network_metrics, "n_sample", metric="f1")

    assert isinstance(fig, Figure)
    plt.close(fig)


def test_plot_community_metric(community_metrics):
    """Test community metric visualization.

    GIVEN: community reconstruction metrics
    WHEN: I plot the ARI
    THEN: a non-empty dictionary of Matplotlib figures is returned
    """
    figures = plot_community_metric(
        community_metrics, "n_sample", algorithm="louvain", metric="ari"
    )

    assert isinstance(figures, dict)
    assert len(figures) > 0
    for fig in figures.values():
        assert isinstance(fig, Figure)
        plt.close(fig)


def test_plot_community_metric_map(community_metrics):
    """Test community metric heatmap visualization.

    GIVEN: community reconstruction metrics
    WHEN: I plot the ARI heatmap
    THEN: a Matplotlib figure is returned
    """
    fig = plot_community_metric_map(
        community_metrics, "n_sample", algorithm="louvain", metric="ari"
    )

    assert isinstance(fig, Figure)
    plt.close(fig)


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


def test_plot_experiment(
    tmp_path,
    simulation_metrics,
    error_values,
    network_metrics,
    community_metrics,
):
    """Test experiment figure generation.

    GIVEN: concatenated simulation results
    WHEN: I generate experiment figures
    THEN: PNG files are saved in the output directory
    """
    results = {
        "simulation_metrics": simulation_metrics,
        "error_values": error_values.drop(columns="n_sample"),
        "network_metrics": network_metrics.drop(columns="n_sample"),
        "community_metrics": community_metrics.drop(columns="n_sample"),
    }

    plot_experiment(results, "n_sample", tmp_path, dpi=50)

    assert (tmp_path / "correlation" / "rmse.png").is_file()
    assert (tmp_path / "correlation" / "mae.png").is_file()
    assert (tmp_path / "correlation" / "bias.png").is_file()

    for filename in [
        "f1_map.png",
        "maximum_f1.png",
        "optimal_f1_threshold.png",
        "delta_f1.png",
    ]:
        assert (tmp_path / "network" / filename).exists()

    assert (tmp_path / "community" / "louvain" / "ari_map.png").is_file()


def test_plot_experiment_dimensionality(
    tmp_path,
    simulation_metrics,
    error_values,
    network_metrics,
    community_metrics,
):
    """Test figure generation for a dimensionality sweep.

    GIVEN: simulation results with different numbers of OTUs
    WHEN: I plot an experiment varying community_blocks
    THEN: figures are generated using the total number of OTUs
    """
    simulation_metrics = simulation_metrics.drop(columns="n_sample").copy()

    simulation_metrics["community_blocks"] = [
        [10, 10, 10],
        [10, 10, 10],
        [20, 20, 20],
        [20, 20, 20],
    ]

    simulation_metrics["n_otu"] = [30, 30, 60, 60]
    results = {
        "simulation_metrics": simulation_metrics,
        "error_values": error_values.drop(columns="n_sample"),
        "network_metrics": network_metrics.drop(columns="n_sample"),
        "community_metrics": community_metrics.drop(columns="n_sample"),
    }

    plot_experiment(results, "community_blocks", tmp_path, dpi=50)

    assert (tmp_path / "correlation" / "rmse.png").is_file()
    assert (tmp_path / "network" / "f1_30.png").is_file()
    assert (tmp_path / "network" / "f1_60.png").is_file()
    assert (tmp_path / "network" / "f1_map.png").is_file()
