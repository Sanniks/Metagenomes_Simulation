"""Generate publication figures for the metagenomics report."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from metagenomes_simulation.analysis import (
    align_paired_metrics,
    filter_metrics,
    filter_simulation_results,
    find_optimal_ari,
    find_optimal_f1,
    merge_sweep_metrics,
)
from metagenomes_simulation.generators import create_latent_factor_correlation
from metagenomes_simulation.normalization import (
    normalize_abundance_all_methods,
)
from metagenomes_simulation.plot import (
    method_label,
    plot_abundance_matrix,
    plot_agreement_matrix,
    plot_community_algorithms,
    plot_correlation_matrix,
    plot_density_jaccard,
    plot_metric_by_method,
)

method_order = [
    "Raw counts - Pearson",
    "Raw counts - Spearman",
    "Raw counts - Kendall",
    "Relative - Pearson",
    "Relative - Spearman",
    "Relative - Kendall",
    "CLR - Pearson",
    "CLR - Spearman",
    "CLR - Kendall",
    "SparCC",
]

method_colors = dict(
    zip(method_order, sns.color_palette("tab10"), strict=True)
)

configuration_styles = {
    "Positive, binary": ("black", "-"),
    "Positive, weighted": ("black", "--"),
    "Absolute, binary": ("blue", "-"),
    "Absolute, weighted": ("blue", "--"),
}


# ---------------------------------------------------------------------------
# Report style
# ---------------------------------------------------------------------------


def set_report_style():
    """Configure the plotting style used in the report."""
    sns.set_theme(style="whitegrid")

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "figure.dpi": 120,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


# ---------------------------------------------------------------------------
# Ground truth and abundance representations
# ---------------------------------------------------------------------------


def plot_ground_truth_parameters():
    """Plot the effect of latent factor parameters on correlations.

    Returns:
        matplotlib.figure.Figure: Ground-truth correlation heatmaps.
    """
    baseline = {
        "community_blocks": [20, 30, 40],
        "n_factors": 5,
        "within_factor_density": 0.5,
        "between_factor_density": 0.02,
        "between_factor_strength": 0.3,
        "negative_fraction": 0.2,
        "random_seed": 1234,
    }

    sweeps = [
        ("within_factor_density", "Within-factor density", [0.1, 0.5, 0.9]),
        (
            "between_factor_density",
            "Between-factor density",
            [0.0, 0.02, 0.30],
        ),
        ("n_factors", "Factors per community", [1, 5, 30]),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(9, 9), layout="constrained")

    for row, (parameter, label, values) in enumerate(sweeps):
        for ax, value in zip(axes[row], values, strict=True):
            parameters = baseline.copy()
            parameters[parameter] = value

            matrix, _ = create_latent_factor_correlation(**parameters)

            heatmap = plot_correlation_matrix(
                matrix, ax=ax, title=f"{label}: {value:g}", colorbar=False
            )

    fig.colorbar(heatmap, ax=axes.ravel(), label="Latent Pearson correlation")

    return fig


def plot_abundance_representations():
    """Plot raw counts, relative abundances and CLR abundances.

    Returns:
        matplotlib.figure.Figure: Comparison of abundance representations.
    """
    counts = pd.DataFrame(
        [
            [100, 100, 60, 40],
            [200, 100, 60, 40],
            [100, 50, 30, 20],
            [60, 80, 120, 40],
        ],
        index=["Sample 1", "Sample 2", "Sample 3", "Sample 4"],
        columns=["OTU 1", "OTU 2", "OTU 3", "OTU 4"],
    )

    normalized = normalize_abundance_all_methods(counts)

    panels = [
        (counts, "A. Raw counts", "Read counts"),
        (normalized["relative"], "B. Relative", "Proportion"),
        (normalized["clr"], "C. CLR", "CLR value"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))

    colors = ["blue", "orange", "green", "purple"]

    for ax, (values, title, ylabel) in zip(axes, panels, strict=True):
        plot_abundance_matrix(
            values,
            ax=ax,
            title=title,
            ylabel=ylabel,
            colors=colors,
            legend=False,
        )

    return fig


def plot_ground_truth_diagnostics(results_by_parameter, parameter_labels):
    """Plot ground-truth properties across latent factor parameters.

    Args:
        results_by_parameter (dict): Concatenated results by parameter.
        parameter_labels (dict): Display labels of experimental parameters.

    Returns:
        matplotlib.figure.Figure: Ground-truth diagnostic comparison.
    """
    parameters = ["within_factor_density", "n_factors"]

    metrics = {
        "ground_truth_correlation_rms": "Ground-truth RMS",
        "ground_truth_network_density": "Network density",
        "ground_truth_negative_fraction": "Negative correlation fraction",
    }

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex="row", sharey="col")

    for i, parameter in enumerate(parameters):
        data = results_by_parameter[parameter]["simulation_metrics"]

        for j, (metric, ylabel) in enumerate(metrics.items()):
            sns.lineplot(
                data=data,
                x=parameter,
                y=metric,
                color="black",
                marker="o",
                errorbar="sd",
                ax=axes[i, j],
            )

            axes[i, j].set_xlabel(parameter_labels[parameter])
            axes[i, j].set_ylabel(ylabel)

    fig.tight_layout()

    return fig


# ---------------------------------------------------------------------------
# Correlation reconstruction and bias
# ---------------------------------------------------------------------------


def plot_nrmse_sweeps(sample_results, depth_results):
    """Compare NRMSE across sample counts and sequencing depths.

    Both panels use a logarithmic x-axis and share a linear y-axis. Lines
    show the mean across replicates; bands show one standard deviation.

    Args:
        sample_results (dict): Concatenated results from the n_sample sweep.
        depth_results (dict): Concatenated results from the sequencing_depth
            sweep.

    Returns:
        matplotlib.figure.Figure: Two-panel NRMSE comparison.
    """
    sweeps = [
        (sample_results, "n_sample", "A. Number of samples"),
        (depth_results, "sequencing_depth", "B. Mean sequencing depth"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    legend_handles = {}

    for ax, (results, parameter, xlabel) in zip(axes, sweeps, strict=True):
        errors = merge_sweep_metrics(results, "error_values", parameter)

        if errors.empty or not errors[parameter].gt(0).all():
            raise ValueError(f"{parameter} must contain positive values.")

        errors["normalization"] = errors["normalization"].replace(
            {"Absolute": "Raw counts", "Raw_counts": "Raw counts"}
        )

        plot_metric_by_method(
            errors,
            x=parameter,
            metric="nrmse",
            ax=ax,
            colors=method_colors,
            method_order=method_order,
        )

        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels, strict=True):
            legend_handles[label] = handle

        if ax.get_legend() is not None:
            ax.get_legend().remove()

        baseline = ax.axhline(1, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel(xlabel)
        ax.set_xscale("log")
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("NRMSE")
    legend_handles["Zero-correlation baseline"] = baseline
    fig.legend(
        handles=list(legend_handles.values()),
        labels=list(legend_handles),
        loc="lower center",
        ncol=4,
        fontsize=8,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.15, 1, 0.95))
    return fig


def plot_effective_otus(results):
    """Compare effective OTU counts and correlation reconstruction errors.

    Args:
        results (dict): Concatenated results from the taxa_var_abundance
            sweep.

    Returns:
        matplotlib.figure.Figure: Effective OTU comparison.
    """
    simulation_metrics = results["simulation_metrics"]

    data = merge_sweep_metrics(results, "error_values", "n_eff_observed_mean")

    data["normalization"] = data["normalization"].replace(
        {"Absolute": "Raw counts", "Raw_counts": "Raw counts"}
    )

    labels = []
    for normalization, method in zip(
        data["normalization"], data["method"], strict=True
    ):
        labels.append(method_label(normalization, method))

    data["label"] = labels

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Effective number of OTUs
    for metric, label in [
        ("n_eff_ground_truth_mean", "Ground truth"),
        ("n_eff_observed_mean", "Observed"),
    ]:
        sns.lineplot(
            data=simulation_metrics,
            x="taxa_var_abundance",
            y=metric,
            label=label,
            marker="o",
            errorbar="sd",
            ax=axes[0],
        )

    axes[0].set_xlabel("Between-taxon variance")
    axes[0].set_ylabel("Effective number of OTUs")

    # Reconstruction errors
    sns.scatterplot(
        data=data,
        x="n_eff_observed_mean",
        y="nrmse",
        hue="label",
        hue_order=method_order,
        palette=method_colors,
        alpha=0.6,
        s=15,
        ax=axes[1],
    )

    axes[1].set_xlabel("Effective number of OTUs")
    axes[1].set_ylabel("NRMSE")

    axes[1].axhline(
        1, color="gray", linestyle="--", label="Zero-correlation baseline"
    )

    handles, labels = axes[1].get_legend_handles_labels()
    if axes[1].get_legend() is not None:
        axes[1].get_legend().remove()

    fig.legend(handles, labels, loc="lower center", ncol=4)

    fig.tight_layout(rect=(0, 0.20, 1, 1))

    return fig


def plot_nrmse_all_parameters(results_by_parameter, parameter_labels, ncols=5):
    """Plot NRMSE across all experimental parameter sweeps.

    Args:
        results_by_parameter (dict): Concatenated results by parameter.
        parameter_labels (dict): Display labels of experimental parameters.
        ncols (int): Number of subplot columns.

    Returns:
        matplotlib.figure.Figure: NRMSE comparison across sweeps.
    """
    nrows = (len(results_by_parameter) + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.4 * ncols, 4 * nrows),
        sharey=True,
        squeeze=False,
    )

    for ax, (parameter, results) in zip(
        axes.flat, results_by_parameter.items(), strict=False
    ):
        if parameter == "community_blocks":
            parameter = "n_otu"

        data = merge_sweep_metrics(results, "error_values", parameter)

        data["normalization"] = data["normalization"].replace(
            {"Absolute": "Raw counts", "Raw_counts": "Raw counts"}
        )

        plot_metric_by_method(
            data,
            x=parameter,
            metric="nrmse",
            ax=ax,
            colors=method_colors,
            method_order=method_order,
        )

        ax.axhline(1, color="gray", linestyle="--", alpha=0.5)

        ax.set_xlabel(parameter_labels[parameter])

        if parameter in ["n_sample", "sequencing_depth", "n_otu"]:
            ax.set_xscale("log")

        ax.set_ylabel("NRMSE")

    handles, labels = axes[0, 0].get_legend_handles_labels()

    for ax in axes.flat[: len(results_by_parameter)]:
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    for ax in axes.flat[len(results_by_parameter) :]:
        ax.set_visible(False)

    fig.legend(handles, labels, loc="lower center", ncol=5)

    fig.tight_layout(rect=(0, 0.1, 1, 1))

    return fig


def plot_correlation_error_decomposition(
    results_by_parameter, parameter_labels
):
    """Compare normalized errors, absolute errors and ground-truth RMS.

    Args:
        results_by_parameter (dict): Concatenated results by parameter.
        parameter_labels (dict): Display labels of experimental parameters.

    Returns:
        matplotlib.figure.Figure: Correlation error decomposition.
    """
    parameters = ["n_factors", "community_blocks", "taxa_var_abundance"]

    fig, axes = plt.subplots(
        3, 3, figsize=(13, 10), sharex="col", sharey="row"
    )

    for i, parameter in enumerate(parameters):
        results = results_by_parameter[parameter]

        if parameter == "community_blocks":
            parameter = "n_otu"

        data = merge_sweep_metrics(results, "error_values", parameter)

        data["normalization"] = data["normalization"].replace(
            {"Absolute": "Raw counts", "Raw_counts": "Raw counts"}
        )

        # Correlation reconstruction errors
        for row, metric in enumerate(["nrmse", "rmse"]):
            plot_metric_by_method(
                data,
                x=parameter,
                metric=metric,
                ax=axes[row, i],
                colors=method_colors,
                method_order=method_order,
            )

        # Ground-truth correlation strength
        sns.lineplot(
            data=results["simulation_metrics"],
            x=parameter,
            y="ground_truth_correlation_rms",
            color="black",
            marker="o",
            errorbar="sd",
            ax=axes[2, i],
        )

        axes[0, i].axhline(1, color="gray", linestyle="--", alpha=0.5)

        axes[0, i].set_title(parameter_labels[parameter])

        axes[0, i].set_ylabel("NRMSE")
        axes[1, i].set_ylabel("RMSE")
        axes[2, i].set_ylabel("Ground-truth RMS")

        axes[0, i].set_xlabel("")
        axes[1, i].set_xlabel("")
        axes[2, i].set_xlabel(parameter_labels[parameter])

        if parameter == "n_otu":
            axes[2, i].set_xscale("log")

    handles, labels = axes[0, 0].get_legend_handles_labels()

    for ax in axes.flat:
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    fig.legend(handles, labels, loc="lower center", ncol=5)

    fig.tight_layout(rect=(0, 0.07, 1, 1))

    return fig


# ---------------------------------------------------------------------------
# Network and community reconstruction
# ---------------------------------------------------------------------------


def plot_baseline_reconstruction(results):
    """Compare edge and community recovery at the baseline configuration.

    Args:
        results (dict): Concatenated results from the n_sample sweep.

    Returns:
        matplotlib.figure.Figure: Edge and community recovery comparison.
    """
    baseline = filter_simulation_results(results, {"n_sample": 100})

    network_metrics = baseline["network_metrics"].copy()
    community_metrics = baseline["community_metrics"].copy()

    community_metrics = community_metrics[
        community_metrics["algorithm"] == "louvain"
    ]

    panels = [
        (network_metrics, "f1", "A. Edge recovery"),
        (community_metrics, "ari", "B. Community recovery (Louvain)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, (data, metric, title) in zip(axes, panels, strict=True):
        data["normalization"] = data["normalization"].replace(
            {"Absolute": "Raw counts", "Raw_counts": "Raw counts"}
        )

        plot_metric_by_method(
            data,
            x="threshold",
            metric=metric,
            ax=ax,
            colors=method_colors,
            method_order=method_order,
        )

        ax.set_title(title)
        ax.set_xlabel("Correlation threshold")

    handles, labels = axes[0].get_legend_handles_labels()

    for ax in axes:
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)

    fig.tight_layout(rect=(0, 0.18, 1, 1))

    return fig


def plot_f1_baseline_improvement(results):
    """Plot optimal F1 and baseline improvement across between-factor density.

    Args:
        results (dict): Concatenated between_factor_density sweep results.

    Returns:
        matplotlib.figure.Figure: F1 and baseline comparison.
    """
    parameter = "between_factor_density"

    data = merge_sweep_metrics(results, "network_metrics", parameter)

    data = data[
        (data["normalization"] == "CLR") & (data["method"] == "Pearson")
    ]

    optimal = find_optimal_f1(data, parameter)
    optimal = optimal.sort_values(parameter)

    fig, ax = plt.subplots(figsize=(7, 4))

    metrics = [
        ("f1", "Maximum F1"),
        ("f1_baseline", "Complete-network baseline"),
        ("delta_f1", "F1 improvement"),
    ]

    for metric, label in metrics:
        x = optimal[parameter].to_numpy()
        mean = optimal[metric].to_numpy()
        std = optimal[f"{metric}_std"].to_numpy()

        (line,) = ax.plot(x, mean, marker="o", label=label)

        ax.fill_between(
            x, mean - std, mean + std, color=line.get_color(), alpha=0.15
        )

    ax.axhline(0, color="gray", linestyle="--")
    ax.set_xlabel("Between-factor density")
    ax.set_ylabel("F1 score")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    return fig


def plot_edge_community_recovery(
    density_results, factors_results, threshold=0.2
):
    """Compare edge and community recovery at a fixed threshold.

    Args:
        density_results (dict): Within-factor density sweep results.
        factors_results (dict): Number of factors sweep results.
        threshold (float): Correlation threshold.

    Returns:
        matplotlib.figure.Figure: Edge and community recovery comparison.
    """
    sweeps = [
        (density_results, "within_factor_density", "Within-factor density"),
        (factors_results, "n_factors", "Factors per community"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey="col")

    for row, (results, parameter, xlabel) in enumerate(sweeps):

        network = merge_sweep_metrics(results, "network_metrics", parameter)

        community = merge_sweep_metrics(
            results, "community_metrics", parameter
        )

        network = network[
            (network["normalization"] == "CLR")
            & (network["method"] == "Pearson")
            & np.isclose(network["threshold"], threshold)
        ]

        community = community[
            (community["normalization"] == "CLR")
            & (community["method"] == "Pearson")
            & (community["algorithm"] == "louvain")
            & np.isclose(community["threshold"], threshold)
        ]

        panels = [
            (network, "f1", "F1 score"),
            (network, "delta_f1", r"$\Delta F_1$"),
            (community, "ari", "Adjusted Rand Index"),
        ]

        for ax, (data, metric, ylabel) in zip(axes[row], panels, strict=True):
            plot_metric_by_method(
                data, x=parameter, metric=metric, ax=ax, legend=False
            )

            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)

        axes[row, 1].axhline(0, color="gray", linestyle="--")

    fig.tight_layout()

    return fig


def plot_network_construction_effects(
    positive_binary,
    positive_weighted,
    absolute_binary,
    n_sample=100,
):
    """Compare the effects of edge weights and threshold mode.

    Args:
        positive_binary (dict): Positive binary sweep results.
        positive_weighted (dict): Positive weighted sweep results.
        absolute_binary (dict): Absolute binary sweep results.
        n_sample (int): Number of samples in the baseline configuration.

    Returns:
        matplotlib.figure.Figure: Network construction comparison.
    """
    configurations = {
        "Positive, binary": positive_binary,
        "Positive, weighted": positive_weighted,
        "Absolute, binary": absolute_binary,
    }

    community_metrics = {}

    for label, results in configurations.items():
        baseline = filter_simulation_results(results, {"n_sample": n_sample})

        community_metrics[label] = filter_metrics(
            baseline["community_metrics"],
            {
                "normalization": "CLR",
                "method": "Pearson",
                "algorithm": "louvain",
            },
        )

    panels = [
        ("Positive, weighted", "Effect of edge weights"),
        ("Absolute, binary", "Effect of threshold mode"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True, sharey=True)

    for ax, (variant, title) in zip(axes, panels, strict=True):

        paired = align_paired_metrics(
            community_metrics["Positive, binary"],
            community_metrics[variant],
            metric="ari",
            parameter="threshold",
        )

        sns.lineplot(
            data=paired,
            x="threshold",
            y="ari_reference",
            label="Positive, binary",
            color="0.25",
            errorbar="sd",
            ax=ax,
        )

        sns.lineplot(
            data=paired,
            x="threshold",
            y="ari_comparison",
            label=variant,
            color="tab:blue",
            errorbar="sd",
            ax=ax,
        )

        ax.set_title(title)
        ax.set_xlabel("Correlation threshold")
        ax.set_ylabel("ARI")
        ax.legend()

    fig.suptitle(f"CLR-Pearson · Louvain · {n_sample} samples")
    fig.tight_layout()

    return fig


def plot_network_configuration_sweeps(
    max_ari_by_configuration,
    parameters,
    parameter_labels,
    ncols=3,
):
    """Plot optimal community recovery across network configurations.

    Args:
        max_ari_by_configuration (dict): Optimal ARI results by parameter.
        parameters (list): Parameters to visualize.
        parameter_labels (dict): Display labels of experimental parameters.
        ncols (int): Number of subplot columns.

    Returns:
        matplotlib.figure.Figure: Network configuration comparison.
    """
    nrows = (len(parameters) + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.3 * ncols, 4 * nrows),
        sharey=True,
        squeeze=False,
    )

    for ax, parameter in zip(axes.flat, parameters, strict=False):
        data = max_ari_by_configuration[parameter]

        for configuration, (color, linestyle) in configuration_styles.items():
            subset = filter_metrics(data, {"configuration": configuration})

            subset = subset.sort_values(parameter)

            ax.plot(
                subset[parameter],
                subset["ari"],
                color=color,
                linestyle=linestyle,
                marker="o",
                label=configuration,
            )

        ax.set_xlabel(parameter_labels[parameter])
        ax.set_ylim(0, 1.05)

        if parameter in ["n_sample", "sequencing_depth", "n_otu"]:
            ax.set_xscale("log")

    for ax in axes.flat[len(parameters) :]:
        ax.set_visible(False)

    for ax in axes[:, 0]:
        ax.set_ylabel("Maximum mean ARI")

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(handles, labels, loc="lower center", ncol=4)

    fig.tight_layout(rect=(0, 0.1, 1, 1))

    return fig


def plot_baseline_community_algorithms(results):
    """Compare community detection algorithms at the baseline configuration."""
    baseline = filter_simulation_results(results, {"n_sample": 100})

    fig, ax = plt.subplots(figsize=(7, 4))

    plot_community_algorithms(
        baseline["community_metrics"],
        normalization="CLR",
        method="Pearson",
        metric="ari",
        ax=ax,
    )

    fig.tight_layout()

    return fig


def plot_community_algorithms_sweeps(
    results_by_parameter,
    parameter_labels,
    ncols=5,
):
    """Compare optimal community recovery across experimental sweeps.

    Args:
        results_by_parameter (dict): Concatenated results by parameter.
        parameter_labels (dict): Display labels of experimental parameters.
        ncols (int): Number of subplot columns.

    Returns:
        matplotlib.figure.Figure: Community algorithm comparison.
    """
    nrows = (len(results_by_parameter) + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.6 * ncols, 3.5 * nrows),
        sharey=True,
        squeeze=False,
    )

    for ax, (parameter, results) in zip(
        axes.flat, results_by_parameter.items(), strict=False
    ):
        if parameter == "community_blocks":
            parameter = "n_otu"

        data = merge_sweep_metrics(results, "community_metrics", parameter)

        data = filter_metrics(
            data,
            {
                "normalization": "CLR",
                "method": "Pearson",
            },
        )

        optimal = find_optimal_ari(data, parameter)

        sns.lineplot(
            data=optimal,
            x=parameter,
            y="ari",
            hue="algorithm",
            marker="o",
            ax=ax,
        )

        ax.set_xlabel(parameter_labels[parameter])
        ax.set_ylabel("Maximum mean ARI")
        ax.set_ylim(0, 1.05)

        if parameter in ["n_sample", "sequencing_depth", "n_otu"]:
            ax.set_xscale("log")

    handles, labels = axes[0, 0].get_legend_handles_labels()

    for ax in axes.flat[: len(results_by_parameter)]:
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    for ax in axes.flat[len(results_by_parameter) :]:
        ax.set_visible(False)

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
    )

    fig.tight_layout(rect=(0, 0.06, 1, 1))

    return fig


# ---------------------------------------------------------------------------
# Real data, estimator agreement and community stability
# ---------------------------------------------------------------------------


def plot_hmp2_jaccard(results_by_n_otu):
    """Plot CLR-Pearson agreement with SparCC on HMP2 data.

    Args:
        results_by_n_otu (dict): HMP2 results by OTU subset.

    Returns:
        matplotlib.figure.Figure: Equal-density Jaccard comparison.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))

    plot_density_jaccard(
        results_by_n_otu,
        method="CLR - Pearson",
        reference="SparCC",
        ax=ax,
    )

    fig.tight_layout()

    return fig


def plot_agreement_comparison(
    datasets,
    methods=None,
    show_xticklabels=True,
    figsize=None,
):
    """Compare edge and community agreement across datasets.

    Args:
        datasets (dict): Agreement matrices by dataset or configuration.
        methods (list, optional): Order of correlation estimators.
        show_xticklabels (bool): Display labels on the bottom row.
        figsize (tuple, optional): Figure dimensions.

    Returns:
        matplotlib.figure.Figure: Pairwise agreement comparison.
    """
    ncols = len(datasets)

    if figsize is None:
        figsize = (5 * ncols, 9)

    fig, axes = plt.subplots(2, ncols, figsize=figsize, squeeze=False)

    for j, (label, results) in enumerate(datasets.items()):

        for i, metric in enumerate(["jaccard", "ari"]):

            matrix = results[metric]

            if methods is not None:
                matrix = matrix.loc[methods, methods]

            plot_agreement_matrix(
                matrix,
                ax=axes[i, j],
                xticklabels=(i == 1 and show_xticklabels),
                yticklabels=(j == 0),
                colorbar=False,
            )

        axes[0, j].set_title(label)

    axes[0, 0].set_ylabel("Edge agreement (Jaccard)")
    axes[1, 0].set_ylabel("Community agreement (ARI)")

    fig.tight_layout(rect=(0, 0, 0.94, 1))

    cbar_ax = fig.add_axes([0.95, 0.15, 0.015, 0.7])

    fig.colorbar(axes[0, 0].collections[0], cax=cbar_ax, label="Agreement")

    return fig


def plot_agreement_conditions(comparison_results):
    """Compare estimator agreement across experimental conditions.

    Args:
        comparison_results (pd.DataFrame): Mean pairwise agreement metrics
            across simulation configurations and real datasets.

    Returns:
        matplotlib.figure.Figure: Agreement comparison.
    """
    order = [
        "Baseline",
        "Low within-factor density",
        "High between-factor density",
        "High between-taxon variance",
        "Few samples",
        "Low sequencing depth",
        "HMP2 (100 OTUs)",
        "HMP2 (all OTUs)",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    metrics = [
        ("jaccard", "Mean pairwise Jaccard"),
        ("ari", "Mean pairwise ARI"),
    ]

    for ax, (metric, xlabel) in zip(axes, metrics, strict=True):
        sns.barplot(
            data=comparison_results,
            y="configuration",
            x=metric,
            order=order,
            errorbar="sd",
            color="steelblue",
            ax=ax,
        )

        ax.set_xlim(0, 1)
        ax.set_ylabel("")
        ax.set_xlabel(xlabel)

    fig.tight_layout()

    return fig


def plot_community_stability_sweeps(
    density_community_results,
    ncols=3,
):
    """Plot community stability and agreement across densities.

    Args:
        density_community_results (pd.DataFrame): Community agreement
            metrics by OTU subset and density.
        ncols (int): Number of subplot columns.

    Returns:
        matplotlib.figure.Figure: Community stability comparison.
    """
    n_otu_values = density_community_results["n_otu"].unique()

    nrows = (len(n_otu_values) + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.3 * ncols, 3.5 * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for ax, n_otu in zip(axes.flat, n_otu_values, strict=False):

        data = filter_metrics(
            density_community_results,
            {"n_otu": n_otu},
        )

        sns.lineplot(
            data=data,
            x="density",
            y="ari",
            hue="comparison",
            errorbar="sd",
            ax=ax,
        )

        ax.set_title(f"{n_otu} OTUs")
        ax.set_xlabel("Network density")
        ax.set_ylabel("Adjusted Rand Index")
        ax.set_ylim(-0.05, 1.05)

        if ax.get_legend() is not None:
            ax.get_legend().remove()

    for ax in axes.flat[len(n_otu_values) :]:
        ax.set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(handles, labels, loc="lower center", ncol=3)

    fig.tight_layout(rect=(0, 0.06, 1, 1))

    return fig
