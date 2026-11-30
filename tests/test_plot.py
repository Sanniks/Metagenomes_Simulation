"""Tests for simulation result visualization."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

from metagenomes_simulation.plot import (
    plot_community_metric,
    plot_community_metric_map,
    plot_correlation_metric,
    plot_experiment,
    plot_network_metric,
    plot_network_metric_map,
)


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
        }
    )


@pytest.fixture
def network_metrics(error_values):
    """Provide network reconstruction metrics."""
    metrics = error_values[
        ["simulation_id", "n_sample", "normalization", "method"]
    ].copy()
    metrics["threshold"] = 0.2
    metrics["f1"] = 0.6
    metrics["precision"] = 0.7
    metrics["recall"] = 0.5
    metrics["jaccard"] = 0.4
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


def test_plot_experiment(
    tmp_path, error_values, network_metrics, community_metrics
):
    """Test experiment figure generation.

    GIVEN: concatenated simulation results
    WHEN: I generate experiment figures
    THEN: PNG files are saved in the output directory
    """
    results = {
        "simulation_metrics": error_values[["simulation_id", "n_sample"]],
        "error_values": error_values.drop(columns="n_sample"),
        "network_metrics": network_metrics.drop(columns="n_sample"),
        "community_metrics": community_metrics.drop(columns="n_sample"),
    }

    plot_experiment(results, "n_sample", tmp_path, dpi=50)

    assert (tmp_path / "correlation" / "rmse.png").is_file()
    assert (tmp_path / "correlation" / "mae.png").is_file()
    assert (tmp_path / "correlation" / "bias.png").is_file()

    assert (tmp_path / "network" / "f1_map.png").is_file()

    assert (tmp_path / "community" / "louvain" / "ari_map.png").is_file()
