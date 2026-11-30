"""Visualize simulation results and correlation networks."""

import igraph as ig
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm


def plot_network(graph):
    """Plot a network using igraph and Matplotlib.

    An automatic graph layout is used to position vertices.

    Args:
        graph (ig.Graph): Network to visualize.
    """
    layout = graph.layout("auto")
    fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
    visual_style = {
        "vertex_size": 6,
        "vertex_color": "lightblue",
        "edge_width": 1,
        "layout": layout,
    }
    ig.plot(graph, target=ax, **visual_style)


def plot_correlation_metric(
    error_values,
    parameter_name,
    metric="rmse",
):
    """Plot a correlation reconstruction metric across parameter values.

    Display the mean and standard deviation of the selected metric for each
    normalization and correlation method.

    Args:
        error_values (pd.DataFrame): Correlation reconstruction metrics.
        parameter_name (str): Experimental parameter displayed on the
            x-axis.
        metric (str): Correlation reconstruction metric to visualize.

    Returns:
        matplotlib.figure.Figure: Generated figure.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    for (normalization, method), group in error_values.groupby(
        ["normalization", "method"]
    ):
        stats = group.groupby(parameter_name)[metric].agg(["mean", "std"])

        (line,) = ax.plot(
            stats.index,
            stats["mean"],
            marker="o",
            label=f"{normalization} - {method}",
        )

        ax.fill_between(
            stats.index,
            stats["mean"] - stats["std"],
            stats["mean"] + stats["std"],
            color=line.get_color(),
            alpha=0.15,
        )

    ax.set_xlabel(parameter_name)
    ax.set_ylabel(metric.upper())
    ax.set_title("Correlation reconstruction error")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    return fig


def plot_network_metric(
    network_metrics,
    parameter_name,
    metric="f1",
):
    """Plot a network reconstruction metric across correlation thresholds.

    Generate a separate figure for each experimental parameter value,
    displaying the mean and standard deviation of the selected metric for
    each normalization and correlation method.

    Args:
        network_metrics (pd.DataFrame): Network reconstruction metrics.
        parameter_name (str): Experimental parameter used to separate the
            figures.
        metric (str): Network reconstruction metric to visualize.

    Returns:
        dict: Generated figures indexed by experimental parameter value.
    """
    figures = {}

    for value in sorted(network_metrics[parameter_name].unique()):

        fig, ax = plt.subplots(figsize=(10, 5))

        data = network_metrics[network_metrics[parameter_name] == value]

        for (normalization, method), group in data.groupby(
            ["normalization", "method"]
        ):
            stats = group.groupby("threshold")[metric].agg(["mean", "std"])

            (line,) = ax.plot(
                stats.index,
                stats["mean"],
                label=f"{normalization} - {method}",
            )

            ax.fill_between(
                stats.index,
                stats["mean"] - stats["std"],
                stats["mean"] + stats["std"],
                color=line.get_color(),
                alpha=0.15,
            )

        ax.set_xlabel("Correlation threshold")
        ax.set_ylabel(metric.upper())
        ax.set_title(f"Network reconstruction - {parameter_name} = {value}")
        ax.set_ylim(0, 1.05)
        ax.legend()
        ax.grid(alpha=0.3)

        fig.tight_layout()

        figures[value] = fig

    return figures


def plot_network_metric_map(
    network_metrics,
    parameter_name,
    metric="f1",
    normalization="CLR",
    method="Spearman",
):
    """Plot a heatmap of a network reconstruction metric.

    Display the mean reconstruction performance as a function of the
    correlation threshold and experimental parameter for the selected
    normalization and correlation method.

    Args:
        network_metrics (pd.DataFrame): Network reconstruction metrics.
        parameter_name (str): Experimental parameter displayed on the
            y-axis.
        metric (str): Network reconstruction metric to visualize.
        normalization (str): Normalization method to visualize.
        method (str): Correlation method to visualize.

    Returns:
        matplotlib.figure.Figure: Generated figure.
    """
    subset = network_metrics[
        (network_metrics["normalization"] == normalization)
        & (network_metrics["method"] == method)
    ]

    heatmap_data = (
        subset.groupby([parameter_name, "threshold"])[metric].mean().unstack()
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    sns.heatmap(
        heatmap_data,
        cmap="viridis",
        vmin=0,
        vmax=1,
        cbar_kws={"label": metric.upper()},
        xticklabels=[
            f"{x:.2f}" if i % 5 == 0 else ""
            for i, x in enumerate(heatmap_data.columns)
        ],
        ax=ax,
    )

    ax.tick_params(axis="x", labelrotation=0)
    ax.set_xlabel("Correlation threshold")
    ax.set_ylabel(parameter_name)
    ax.set_title(f"Network reconstruction - {normalization} - {method}")

    fig.tight_layout()

    return fig


def plot_community_metric(
    community_metrics,
    parameter_name,
    algorithm,
    metric="ari",
):
    """Plot a community reconstruction metric across thresholds.

    Generate a separate figure for each experimental parameter value using
    the selected community detection algorithm. Display the mean and
    standard deviation for each normalization and correlation method.

    Args:
        community_metrics (pd.DataFrame): Community reconstruction metrics.
        parameter_name (str): Experimental parameter used to separate the
            figures.
        algorithm (str): Community detection algorithm to visualize.
        metric (str): Community reconstruction metric to visualize.

    Returns:
        dict: Generated figures indexed by experimental parameter value.
    """
    figures = {}

    for value in sorted(community_metrics[parameter_name].unique()):

        fig, ax = plt.subplots(figsize=(10, 5))

        data = community_metrics[
            (community_metrics[parameter_name] == value)
            & (community_metrics["algorithm"] == algorithm)
        ]

        for (normalization, method), group in data.groupby(
            ["normalization", "method"]
        ):
            stats = group.groupby("threshold")[metric].agg(["mean", "std"])

            (line,) = ax.plot(
                stats.index,
                stats["mean"],
                label=f"{normalization} - {method}",
            )

            ax.fill_between(
                stats.index,
                stats["mean"] - stats["std"],
                stats["mean"] + stats["std"],
                color=line.get_color(),
                alpha=0.15,
            )

        ax.set_xlabel("Correlation threshold")
        ax.set_ylabel(metric.upper())
        ax.set_title(f"{algorithm} - {parameter_name} = {value}")

        if metric == "nmi":
            ax.set_ylim(0, 1.05)
        elif metric == "ari":
            ax.set_ylim(-1.05, 1.05)

        ax.legend()
        ax.grid(alpha=0.3)

        fig.tight_layout()

        figures[value] = fig

    return figures


def plot_community_metric_map(
    community_metrics,
    parameter_name,
    algorithm,
    metric="ari",
    normalization="CLR",
    method="Spearman",
):
    """Plot a heatmap of a community reconstruction metric.

    Display the mean community reconstruction performance as a function of
    the correlation threshold and experimental parameter.

    Args:
        community_metrics (pd.DataFrame): Community reconstruction metrics.
        parameter_name (str): Experimental parameter displayed on the
            y-axis.
        algorithm (str): Community detection algorithm to visualize.
        metric (str): Community reconstruction metric to visualize.
        normalization (str): Normalization method to visualize.
        method (str): Correlation method to visualize.

    Returns:
        matplotlib.figure.Figure: Generated figure.
    """
    subset = community_metrics[
        (community_metrics["normalization"] == normalization)
        & (community_metrics["method"] == method)
        & (community_metrics["algorithm"] == algorithm)
    ]

    heatmap_data = (
        subset.groupby([parameter_name, "threshold"])[metric].mean().unstack()
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    if metric == "vi":
        cmap = "viridis_r"
        vmin = 0
        vmax = None
    elif metric == "ari":
        cmap = "viridis"
        vmin = -1
        vmax = 1
    else:
        cmap = "viridis"
        vmin = 0
        vmax = 1

    sns.heatmap(
        heatmap_data,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        cbar_kws={"label": metric.upper()},
        xticklabels=[
            f"{x:.2f}" if i % 5 == 0 else ""
            for i, x in enumerate(heatmap_data.columns)
        ],
        ax=ax,
    )

    ax.tick_params(axis="x", labelrotation=0)
    ax.set_xlabel("Correlation threshold")
    ax.set_ylabel(parameter_name)
    ax.set_title(f"{algorithm} - {normalization} - {method}")

    fig.tight_layout()

    return fig


def plot_experiment(results, parameter_name, figures_path, dpi=100):
    """Generate and save experiment reconstruction figures.

    Args:
        results (dict): Concatenated simulation results.
        parameter_name (str): Experimental parameter varied in the sweep.
        figures_path (Path): Directory where figures are saved.
        dpi (int): Resolution of the saved figures in dots per inch.
            Defaults to 300.
    """
    # Extract experimental parameters
    simulation_metrics = results["simulation_metrics"]
    parameters = simulation_metrics[["simulation_id", parameter_name]]

    # Merge daataframe of different simulations
    error_values = results["error_values"].merge(
        parameters, on="simulation_id"
    )
    network_metrics = results["network_metrics"].merge(
        parameters, on="simulation_id"
    )
    community_metrics = results["community_metrics"].merge(
        parameters, on="simulation_id"
    )

    # Create output directories
    correlation_path = figures_path / "correlation"
    network_path = figures_path / "network"
    community_path = figures_path / "community"

    for path in [correlation_path, network_path, community_path]:
        path.mkdir(parents=True, exist_ok=True)

    # Correlation reconstruction
    for metric in tqdm(["rmse", "mae", "bias"], desc="Reconstruction plots"):

        fig = plot_correlation_metric(
            error_values,
            parameter_name,
            metric=metric,
        )

        fig.savefig(correlation_path / f"{metric}.png", dpi=300)
        plt.close(fig)

    # Network reconstruction
    for metric in tqdm(
        ["f1", "precision", "recall", "jaccard"], desc="Network plots"
    ):

        figures = plot_network_metric(
            network_metrics,
            parameter_name,
            metric=metric,
        )

        for value, fig in figures.items():
            fig.savefig(
                network_path / f"{metric}_{value}.png",
                dpi=dpi,
            )
            plt.close(fig)

        fig = plot_network_metric_map(
            network_metrics,
            parameter_name,
            metric=metric,
        )

        fig.savefig(network_path / f"{metric}_map.png", dpi=dpi)
        plt.close(fig)

    # Community reconstruction
    for algorithm in tqdm(
        community_metrics["algorithm"].unique(), desc="Community plots"
    ):

        algorithm_path = community_path / algorithm
        algorithm_path.mkdir(exist_ok=True)

        for metric in ["ari", "nmi", "vi"]:

            figures = plot_community_metric(
                community_metrics,
                parameter_name,
                algorithm=algorithm,
                metric=metric,
            )

            for value, fig in figures.items():
                fig.savefig(
                    algorithm_path / f"{metric}_{value}.png",
                    dpi=dpi,
                )
                plt.close(fig)

            fig = plot_community_metric_map(
                community_metrics,
                parameter_name,
                algorithm=algorithm,
                metric=metric,
            )

            fig.savefig(
                algorithm_path / f"{metric}_map.png",
                dpi=dpi,
            )
            plt.close(fig)
