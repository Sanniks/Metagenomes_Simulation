"""Visualize simulation results and correlation networks."""

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from tqdm.auto import tqdm

from metagenomes_simulation.analysis import (
    find_optimal_f1,
    merge_sweep_metrics,
)

# ---------------------------------------------------------------------------
# General plotting functions
# ---------------------------------------------------------------------------


def method_label(normalization, method):
    """Return the display label of a correlation method.

    Args:
        normalization (str): Data representation used.
        method (str): Correlation estimation method.

    Returns:
        str: Combined normalization and method label, or "SparCC" when the
            method is SparCC.
    """
    if method == "SparCC":
        return "SparCC"

    return f"{normalization} - {method}"


def plot_metric_by_method(
    data,
    x,
    metric,
    ax=None,
    colors=None,
    method_order=None,
    legend=True,
):
    """Plot a metric across values for each correlation estimator.

    Display the mean and standard deviation across simulation repetitions.

    Args:
        data (pd.DataFrame): Reconstruction metrics.
        x (str): Variable displayed on the x-axis.
        metric (str): Metric displayed on the y-axis.
        ax (matplotlib.axes.Axes, optional): Target axes.
        colors (dict, optional): Colors associated with method labels.
        method_order (list, optional): Order of correlation estimators.
        legend (bool): Whether to display the legend.

    Returns:
        matplotlib.axes.Axes: Generated axes.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))

    data = data.copy()

    labels = []
    for normalization, method in zip(
        data["normalization"], data["method"], strict=True
    ):
        labels.append(method_label(normalization, method))

    data["label"] = labels

    sns.lineplot(
        data=data,
        x=x,
        y=metric,
        hue="label",
        hue_order=method_order,
        palette=colors,
        errorbar="sd",
        legend=legend,
        ax=ax,
    )

    ax.set_xlabel(x)
    ax.set_ylabel(metric.upper())
    ax.grid(alpha=0.3)

    return ax


# ---------------------------------------------------------------------------
# Abundance and correlation plots
# ---------------------------------------------------------------------------


def plot_abundance_matrix(
    abundances, ax=None, title=None, ylabel=None, colors=None, legend=True
):
    """Plot an abundance matrix as a grouped bar chart.

    Args:
        abundances (pd.DataFrame): Abundance matrix.
        ax (matplotlib.axes.Axes, optional): Target axes.
        title (str, optional): Plot title.
        ylabel (str, optional): Y-axis label.
        colors (list, optional): Bar colors.
        legend (bool): Whether to display the legend.

    Returns:
        matplotlib.axes.Axes: Generated axes.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    abundances.plot.bar(ax=ax, color=colors, legend=legend, rot=0)

    ax.set_xlabel("")
    ax.axhline(0, color="0.35", linewidth=0.8)

    if title is not None:
        ax.set_title(title)

    if ylabel is not None:
        ax.set_ylabel(ylabel)

    return ax


def plot_correlation_matrix(matrix, ax=None, title=None, colorbar=True):
    """Plot a correlation matrix as a heatmap.

    Args:
        matrix (array-like): Correlation matrix to visualize.
        ax (matplotlib.axes.Axes, optional): Target axes.
        title (str, optional): Plot title.
        colorbar (bool): Whether to display the colorbar.

    Returns:
        matplotlib.image.AxesImage: Generated heatmap.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    heatmap = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks([])
    ax.set_yticks([])

    if title is not None:
        ax.set_title(title)

    if colorbar:
        ax.figure.colorbar(heatmap, ax=ax, label="Correlation")

    return heatmap


# ---------------------------------------------------------------------------
# Simulation diagnostics
# ---------------------------------------------------------------------------


def plot_simulation_metric(
    simulation_metrics,
    parameter_name,
    metric,
):
    """Plot a simulation metric across experimental parameter values.

    Display the mean and standard deviation across simulation replicates.

    Args:
        simulation_metrics (pd.DataFrame): Simulation summary metrics.
        parameter_name (str): Experimental parameter on the x-axis.
        metric (str): Simulation metric to visualize.

    Returns:
        matplotlib.figure.Figure: Generated figure.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    stats = simulation_metrics.groupby(parameter_name)[metric].agg(
        ["mean", "std"]
    )

    (line,) = ax.plot(stats.index, stats["mean"], marker="o")

    ax.fill_between(
        stats.index,
        stats["mean"] - stats["std"],
        stats["mean"] + stats["std"],
        color=line.get_color(),
        alpha=0.15,
    )

    ax.set_xlabel(parameter_name)
    ax.set_ylabel(metric.replace("_", " ").capitalize())
    ax.grid(alpha=0.3)

    fig.tight_layout()

    return fig


# ---------------------------------------------------------------------------
# Network and community reconstruction plots
# ---------------------------------------------------------------------------


def plot_metric_map(
    data,
    parameter_name,
    metric="f1",
    normalization="CLR",
    method="Spearman",
    algorithm=None,
):
    """Plot mean reconstruction performance across thresholds.

    Args:
        data (pd.DataFrame): Network or community reconstruction metrics.
        parameter_name (str): Experimental parameter on the y-axis.
        metric (str): Reconstruction metric.
        normalization (str): Normalization method.
        method (str): Correlation estimator.
        algorithm (str or None): Community algorithm, if applicable.

    Returns:
        matplotlib.figure.Figure: Generated figure.
    """
    subset = data[
        (data["normalization"] == normalization) & (data["method"] == method)
    ]

    if algorithm is not None:
        subset = subset[subset["algorithm"] == algorithm]

    heatmap_data = subset.groupby([parameter_name, "threshold"])[metric]
    heatmap_data = heatmap_data.mean().unstack()

    fig, ax = plt.subplots(figsize=(12, 5))

    cmap = "viridis"
    vmin = 0
    vmax = 1

    if metric == "vi":
        cmap = "viridis_r"
        vmax = None
    elif metric == "ari":
        vmin = -1

    labels = []
    for i, threshold in enumerate(heatmap_data.columns):
        if i % 5 == 0:
            labels.append(f"{threshold:.2f}")
        else:
            labels.append("")

    sns.heatmap(
        heatmap_data,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        cbar_kws={"label": metric.upper()},
        xticklabels=labels,
        ax=ax,
    )

    label = method_label(normalization, method)
    if algorithm is None:
        ax.set_title(f"Network reconstruction - {label}")
    else:
        ax.set_title(f"{algorithm} - {label}")

    ax.tick_params(axis="x", labelrotation=0)
    ax.set_xlabel("Correlation threshold")
    ax.set_ylabel(parameter_name)
    fig.tight_layout()

    return fig


def plot_optimal_network_metric(
    optimal_metrics,
    parameter_name,
    metric="f1",
):
    """Plot network performance at the optimal F1 threshold.

    Args:
        optimal_metrics (pd.DataFrame): Metrics at optimal thresholds.
        parameter_name (str): Experimental parameter on the x-axis.
        metric (str): Metric to visualize.

    Returns:
        matplotlib.figure.Figure: Generated figure.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    # Find all available normalizations
    normalizations = optimal_metrics["normalization"].unique()

    for normalization in normalizations:

        # Select the current normalization
        normalization_data = optimal_metrics[
            optimal_metrics["normalization"] == normalization
        ]

        # Find all available correlation methods
        methods = normalization_data["method"].unique()

        for method in methods:

            # Select the current correlation method
            data = normalization_data[normalization_data["method"] == method]

            # Sort the data by the experimental parameter
            data = data.sort_values(parameter_name)

            x = data[parameter_name]
            y = data[metric]

            # Plot the selected metric
            line = ax.plot(
                x, y, marker="o", label=method_label(normalization, method)
            )[0]

            # Plot the standard deviation
            if metric in ["f1", "delta_f1"]:

                std = data[f"{metric}_std"]

                lower_bound = y - std
                upper_bound = y + std

                ax.fill_between(
                    x,
                    lower_bound,
                    upper_bound,
                    color=line.get_color(),
                    alpha=0.15,
                )

    # Plot the complete network baseline
    if metric == "f1":

        baseline = optimal_metrics.groupby(parameter_name)[
            "f1_baseline"
        ].mean()

        ax.plot(
            baseline.index,
            baseline.values,
            color="black",
            linestyle="--",
            label="Complete network baseline",
        )

        ax.set_ylabel("Maximum mean F1")

    # Plot the zero improvement reference
    elif metric == "delta_f1":

        ax.axhline(0, color="black", linestyle="--")
        ax.set_ylabel("F1 improvement over baseline")

    # Set the label for the optimal threshold
    elif metric == "threshold":

        ax.set_ylabel("Optimal F1 threshold")

    # Configure the figure
    ax.set_xlabel(parameter_name)
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    return fig


def plot_community_algorithms(
    community_metrics,
    normalization="CLR",
    method="Pearson",
    metric="ari",
    ax=None,
):
    """Compare community detection algorithms across thresholds.

    Args:
        community_metrics (pd.DataFrame): Community reconstruction metrics.
        normalization (str): Normalization method.
        method (str): Correlation estimation method.
        metric (str): Community reconstruction metric.
        ax (matplotlib.axes.Axes, optional): Target axes.

    Returns:
        matplotlib.axes.Axes: Generated axes.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    data = community_metrics[
        (community_metrics["normalization"] == normalization)
        & (community_metrics["method"] == method)
    ]

    sns.lineplot(
        data=data,
        x="threshold",
        y=metric,
        hue="algorithm",
        errorbar="sd",
        ax=ax,
    )

    ax.set_xlabel("Correlation threshold")
    ax.set_ylabel(metric.upper())
    ax.grid(alpha=0.3)

    return ax


# ---------------------------------------------------------------------------
# Real data analysis plots
# ---------------------------------------------------------------------------


def plot_density_jaccard(
    results_by_n_otu,
    method="CLR - Pearson",
    reference="SparCC",
    ax=None,
):
    """Plot Jaccard similarity at equal network densities.

    Args:
        results_by_n_otu (dict): Analysis results by OTU subset.
        method (str): Correlation estimator to compare.
        reference (str): Reference estimator used for the stored Jaccard
            results. Used only for the axis label.
        ax (matplotlib.axes.Axes, optional): Target axes.

    Returns:
        matplotlib.axes.Axes: Generated axes.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))

    for n_otu, result in results_by_n_otu.items():

        curve = result["density_jaccard"]

        curve = curve[curve["method"] == method].sort_values("density")

        n_common = len(result["matrices"][method])

        label = (
            f"All OTUs ({n_common})" if n_otu == "all" else f"{n_common} OTUs"
        )

        ax.plot(curve["density"], curve["jaccard"], linewidth=2, label=label)

    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("Network density")
    ax.set_ylabel(f"Jaccard similarity to {reference}")
    ax.set_ylim(0, 1)
    ax.legend(title="OTUs included", frameon=False)

    return ax


def plot_agreement_matrix(
    matrix,
    ax=None,
    xticklabels=True,
    yticklabels=True,
    colorbar=True,
    annot=False,
):
    """Plot a pairwise agreement matrix between correlation estimators.

    Args:
        matrix (pd.DataFrame): Pairwise agreement matrix.
        ax (matplotlib.axes.Axes, optional): Target axes.
        xticklabels (bool): Whether to display x-axis labels.
        yticklabels (bool): Whether to display y-axis labels.
        colorbar (bool): Whether to display the colorbar.
        annot (bool): Whether to annotate matrix values.

    Returns:
        matplotlib.axes.Axes: Generated heatmap.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    sns.heatmap(
        matrix,
        cmap="viridis",
        vmin=0,
        vmax=1,
        square=True,
        xticklabels=xticklabels,
        yticklabels=yticklabels,
        cbar=colorbar,
        annot=annot,
        fmt=".2f",
        ax=ax,
    )

    return ax


# ---------------------------------------------------------------------------
# Experiment plotting pipeline
# ---------------------------------------------------------------------------


def plot_experiment(results, parameter_name, figures_path, dpi=100):
    """Generate and save experiment reconstruction figures.

    Args:
        results (dict): Concatenated simulation results.
        parameter_name (str): Experimental parameter varied in the sweep.
        figures_path (Path): Directory where figures are saved.
        dpi (int): Resolution of the saved figures in dots per inch.
            Defaults to 100.
    """
    simulation_metrics = results["simulation_metrics"]

    if parameter_name == "community_blocks":
        parameter_name = "n_otu"

    error_values = merge_sweep_metrics(results, "error_values", parameter_name)

    network_metrics = merge_sweep_metrics(
        results, "network_metrics", parameter_name
    )

    community_metrics = merge_sweep_metrics(
        results, "community_metrics", parameter_name
    )

    # Create output directories
    ground_truth_path = figures_path / "ground_truth"
    correlation_path = figures_path / "correlation"
    network_path = figures_path / "network"
    community_path = figures_path / "community"

    for path in [
        ground_truth_path,
        correlation_path,
        network_path,
        community_path,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    # Ground truth diagnostics
    ground_truth_metrics = {
        "ground_truth_correlation_rms": "correlation_rms",
        "ground_truth_network_density": "network_density",
        "ground_truth_negative_fraction": "negative_fraction",
    }

    for metric, filename in tqdm(
        ground_truth_metrics.items(),
        desc="Ground truth plots",
    ):
        fig = plot_simulation_metric(
            simulation_metrics,
            parameter_name,
            metric=metric,
        )

        fig.savefig(ground_truth_path / f"{filename}.png", dpi=dpi)
        plt.close(fig)

    # Correlation reconstruction
    for metric in tqdm(
        ["rmse", "mae", "bias", "nrmse"], desc="Reconstruction plots"
    ):
        fig, ax = plt.subplots(figsize=(10, 5))
        plot_metric_by_method(error_values, parameter_name, metric, ax=ax)
        ax.set_title("Correlation reconstruction error")

        if metric == "nrmse":
            ax.axhline(
                1,
                color="black",
                linestyle="--",
                label="Null correlation baseline",
            )
            ax.legend()

        fig.tight_layout()

        fig.savefig(correlation_path / f"{metric}.png", dpi=dpi)
        plt.close(fig)

    # Network reconstruction
    for metric in tqdm(
        ["f1", "precision", "recall", "jaccard"], desc="Network plots"
    ):
        for value in sorted(network_metrics[parameter_name].unique()):
            data = network_metrics[network_metrics[parameter_name] == value]
            fig, ax = plt.subplots(figsize=(10, 5))
            plot_metric_by_method(data, "threshold", metric, ax=ax)
            ax.set_xlabel("Correlation threshold")
            ax.set_title(f"{parameter_name} = {value}")
            fig.tight_layout()

            fig.savefig(
                network_path / f"{metric}_{value}.png",
                dpi=dpi,
            )
            plt.close(fig)

        fig = plot_metric_map(network_metrics, parameter_name, metric=metric)

        fig.savefig(network_path / f"{metric}_map.png", dpi=dpi)
        plt.close(fig)

    # Optimal network reconstruction
    optimal_metrics = find_optimal_f1(network_metrics, parameter_name)

    optimal_plots = {
        "f1": "maximum_f1",
        "threshold": "optimal_f1_threshold",
        "delta_f1": "delta_f1",
    }

    for metric, filename in tqdm(
        optimal_plots.items(), desc="Optimal network plots"
    ):
        fig = plot_optimal_network_metric(
            optimal_metrics, parameter_name, metric=metric
        )

        fig.savefig(network_path / f"{filename}.png", dpi=dpi)
        plt.close(fig)

    # Community reconstruction
    for algorithm in tqdm(
        community_metrics["algorithm"].unique(), desc="Community plots"
    ):
        algorithm_path = community_path / algorithm
        algorithm_path.mkdir(exist_ok=True)

        for metric in ["ari", "nmi", "vi"]:
            algorithm_data = community_metrics[
                community_metrics["algorithm"] == algorithm
            ]

            for value in sorted(algorithm_data[parameter_name].unique()):
                data = algorithm_data[algorithm_data[parameter_name] == value]
                fig, ax = plt.subplots(figsize=(10, 5))
                plot_metric_by_method(data, "threshold", metric, ax=ax)
                ax.set_xlabel("Correlation threshold")
                ax.set_title(f"{algorithm} - {parameter_name} = {value}")

                if metric == "nmi":
                    ax.set_ylim(0, 1.05)
                elif metric == "ari":
                    ax.set_ylim(-1.05, 1.05)

                fig.tight_layout()

                fig.savefig(algorithm_path / f"{metric}_{value}.png", dpi=dpi)
                plt.close(fig)

            fig = plot_metric_map(
                community_metrics,
                parameter_name,
                algorithm=algorithm,
                metric=metric,
            )

            fig.savefig(algorithm_path / f"{metric}_map.png", dpi=dpi)
            plt.close(fig)
