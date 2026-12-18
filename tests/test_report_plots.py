"""Tests for publication figures of the metagenomics report."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure

from metagenomes_simulation.report_plots import (
    plot_abundance_representations,
    plot_agreement_comparison,
    plot_agreement_conditions,
    plot_baseline_community_algorithms,
    plot_baseline_reconstruction,
    plot_community_algorithms_sweeps,
    plot_community_stability_sweeps,
    plot_correlation_error_decomposition,
    plot_edge_community_recovery,
    plot_effective_otus,
    plot_f1_baseline_improvement,
    plot_ground_truth_diagnostics,
    plot_ground_truth_parameters,
    plot_hmp2_jaccard,
    plot_network_configuration_sweeps,
    plot_network_construction_effects,
    plot_nrmse_all_parameters,
    plot_nrmse_sweeps,
    set_report_style,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def results():
    """Provide small concatenated simulation results for plotting tests."""
    simulation_metrics = pd.DataFrame(
        {
            "simulation_id": [0, 1, 2, 3],
            "n_sample": [100, 100, 200, 200],
            "sequencing_depth": [1000, 1000, 2000, 2000],
            "n_factors": [2, 2, 5, 5],
            "n_otu": [30, 30, 60, 60],
            "community_blocks": [[5, 10, 15]] * 2 + [[10, 20, 30]] * 2,
            "within_factor_density": [0.1, 0.1, 0.5, 0.5],
            "between_factor_density": [0.02, 0.02, 0.1, 0.1],
            "taxa_var_abundance": [0.1, 0.1, 0.5, 0.5],
            "n_eff_observed_mean": [20, 21, 30, 31],
            "n_eff_ground_truth_mean": [22, 23, 32, 33],
            "ground_truth_correlation_rms": [0.3, 0.4, 0.3, 0.4],
            "ground_truth_network_density": [0.2, 0.3, 0.2, 0.3],
            "ground_truth_negative_fraction": [0.1, 0.2, 0.1, 0.2],
        }
    )

    error_values = pd.DataFrame(
        {
            "simulation_id": [0, 1, 2, 3],
            "normalization": ["CLR"] * 4,
            "method": ["Pearson"] * 4,
            "rmse": [0.2, 0.3, 0.1, 0.2],
            "nrmse": [0.6, 0.8, 0.4, 0.6],
        }
    )

    network_metrics = error_values[
        ["simulation_id", "normalization", "method"]
    ].copy()
    network_metrics["random_seed"] = [1234, 1235, 1234, 1235]
    network_metrics["threshold"] = 0.2
    network_metrics["f1"] = [0.5, 0.6, 0.7, 0.8]
    network_metrics["f1_baseline"] = 0.4
    network_metrics["delta_f1"] = network_metrics["f1"] - 0.4

    community_metrics = network_metrics[
        [
            "simulation_id",
            "normalization",
            "method",
            "random_seed",
            "threshold",
        ]
    ].copy()
    community_metrics["algorithm"] = "louvain"
    community_metrics["ari"] = [0.4, 0.5, 0.6, 0.7]

    return {
        "simulation_metrics": simulation_metrics,
        "error_values": error_values,
        "network_metrics": network_metrics,
        "community_metrics": community_metrics,
    }


@pytest.fixture
def results_by_parameter(results):
    """Provide small results for several experimental sweeps."""
    return {
        "n_sample": results,
        "n_factors": results,
        "community_blocks": results,
        "taxa_var_abundance": results,
        "within_factor_density": results,
    }


@pytest.fixture
def parameter_labels():
    """Provide display labels for the experimental parameters."""
    return {
        "n_sample": "Number of samples",
        "n_factors": "Number of factors",
        "n_otu": "Number of OTUs",
        "taxa_var_abundance": "Between-taxon variance",
        "within_factor_density": "Within-factor density",
    }


# ---------------------------------------------------------------------------
# set_report_style()
# ---------------------------------------------------------------------------


def test_set_report_style():
    """Test the report style configuration.

    GIVEN: the current Matplotlib configuration
    WHEN: I apply the report style
    THEN: the style is applied without errors
    """
    with plt.rc_context():
        set_report_style()


# ---------------------------------------------------------------------------
# plot_ground_truth_parameters()
# ---------------------------------------------------------------------------


def test_plot_ground_truth_parameters():
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    fig = plot_ground_truth_parameters()

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_abundance_representations()
# ---------------------------------------------------------------------------


def test_plot_abundance_representations():
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    fig = plot_abundance_representations()

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_ground_truth_diagnostics()
# ---------------------------------------------------------------------------


def test_plot_ground_truth_diagnostics(results_by_parameter, parameter_labels):
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    fig = plot_ground_truth_diagnostics(results_by_parameter, parameter_labels)

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_nrmse_sweeps()
# ---------------------------------------------------------------------------


def test_plot_nrmse_sweeps(results):
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    fig = plot_nrmse_sweeps(results, results)

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_effective_otus()
# ---------------------------------------------------------------------------


def test_plot_effective_otus(results):
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    fig = plot_effective_otus(results)

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_nrmse_all_parameters()
# ---------------------------------------------------------------------------


def test_plot_nrmse_all_parameters(results_by_parameter, parameter_labels):
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    fig = plot_nrmse_all_parameters(results_by_parameter, parameter_labels)

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_correlation_error_decomposition()
# ---------------------------------------------------------------------------


def test_plot_correlation_error_decomposition(
    results_by_parameter, parameter_labels
):
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    fig = plot_correlation_error_decomposition(
        results_by_parameter, parameter_labels
    )

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_baseline_reconstruction()
# ---------------------------------------------------------------------------


def test_plot_baseline_reconstruction(results):
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    fig = plot_baseline_reconstruction(results)

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_f1_baseline_improvement()
# ---------------------------------------------------------------------------


def test_plot_f1_baseline_improvement(results):
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    fig = plot_f1_baseline_improvement(results)

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_edge_community_recovery()
# ---------------------------------------------------------------------------


def test_plot_edge_community_recovery(results):
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    fig = plot_edge_community_recovery(results, results)

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_network_construction_effects()
# ---------------------------------------------------------------------------


def test_plot_network_construction_effects(results):
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    fig = plot_network_construction_effects(results, results, results)

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_network_configuration_sweeps()
# ---------------------------------------------------------------------------


def test_plot_network_configuration_sweeps(parameter_labels):
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    data = pd.DataFrame(
        {
            "n_sample": [100, 200],
            "configuration": ["Positive, binary"] * 2,
            "ari": [0.5, 0.7],
        }
    )
    configurations = {"n_sample": data}

    fig = plot_network_configuration_sweeps(
        configurations, ["n_sample"], parameter_labels
    )

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_baseline_community_algorithms()
# ---------------------------------------------------------------------------


def test_plot_baseline_community_algorithms(results):
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    fig = plot_baseline_community_algorithms(results)

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_community_algorithms_sweeps()
# ---------------------------------------------------------------------------


def test_plot_community_algorithms_sweeps(
    results_by_parameter, parameter_labels
):
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    fig = plot_community_algorithms_sweeps(
        results_by_parameter, parameter_labels
    )

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_hmp2_jaccard()
# ---------------------------------------------------------------------------


def test_plot_hmp2_jaccard():
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    results = {
        2: {
            "matrices": {"CLR - Pearson": pd.DataFrame([[1, 0.5], [0.5, 1]])},
            "density_jaccard": pd.DataFrame(
                {
                    "method": ["CLR - Pearson", "CLR - Pearson"],
                    "density": [0.1, 0.2],
                    "jaccard": [0.5, 0.6],
                }
            ),
        }
    }

    fig = plot_hmp2_jaccard(results)

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_agreement_comparison()
# ---------------------------------------------------------------------------


def test_plot_agreement_comparison():
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    methods = ["CLR - Pearson", "SparCC"]
    matrix = pd.DataFrame(
        [[1.0, 0.5], [0.5, 1.0]], index=methods, columns=methods
    )
    datasets = {"Baseline": {"ari": matrix, "jaccard": matrix}}

    fig = plot_agreement_comparison(datasets)

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_agreement_conditions()
# ---------------------------------------------------------------------------


def test_plot_agreement_conditions():
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    data = pd.DataFrame(
        {
            "configuration": ["Baseline", "Baseline"],
            "jaccard": [0.4, 0.6],
            "ari": [0.5, 0.7],
        }
    )

    fig = plot_agreement_conditions(data)

    assert isinstance(fig, Figure)
    plt.close(fig)


# ---------------------------------------------------------------------------
# plot_community_stability_sweeps()
# ---------------------------------------------------------------------------


def test_plot_community_stability_sweeps():
    """Test the generation of the report figure.

    GIVEN: a valid input for the report figure
    WHEN: I generate the figure
    THEN: a Matplotlib figure is returned
    """
    data = pd.DataFrame(
        {
            "n_otu": [100, 100, 100, 100],
            "density": [0.1, 0.1, 0.2, 0.2],
            "comparison": ["Between methods"] * 4,
            "ari": [0.5, 0.6, 0.7, 0.8],
        }
    )

    fig = plot_community_stability_sweeps(data)

    assert isinstance(fig, Figure)
    plt.close(fig)
