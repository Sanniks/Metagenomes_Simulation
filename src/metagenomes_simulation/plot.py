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


def _method_label(normalization, method):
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

    (line,) = ax.plot(
        stats.index,
        stats["mean"],
        marker="o",
    )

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
            label=_method_label(normalization, method),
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

    if metric == "nrmse":
        ax.axhline(
            1, color="black", linestyle="--", label="Null correlation baseline"
        )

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
                label=_method_label(normalization, method),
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
        ax.set_title(f"{parameter_name} = {value}")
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
    ax.set_title(
        f"Network reconstruction - {_method_label(normalization, method)}"
    )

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
                label=_method_label(normalization, method),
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
    ax.set_title(f"{algorithm} - {_method_label(normalization, method)}")
    fig.tight_layout()

    return fig


def find_optimal_f1(network_metrics, parameter_name):
    """Find the threshold maximizing the mean F1 score.

    Args:
        network_metrics (pd.DataFrame): Network reconstruction metrics.
        parameter_name (str): Experimental parameter varied in the sweep.

    Returns:
        pd.DataFrame: Optimal F1 scores and corresponding thresholds.
    """
    group_columns = [parameter_name, "normalization", "method"]

    summary = network_metrics.groupby(
        group_columns + ["threshold"], as_index=False
    ).agg(
        f1=("f1", "mean"),
        f1_std=("f1", "std"),
        f1_baseline=("f1_baseline", "mean"),
        f1_baseline_std=("f1_baseline", "std"),
        delta_f1=("delta_f1", "mean"),
        delta_f1_std=("delta_f1", "std"),
    )

    indices = summary.groupby(group_columns)["f1"].idxmax()

    return summary.loc[indices].reset_index(drop=True)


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
                x, y, marker="o", label=_method_label(normalization, method)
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

    # Because community_blocks is a list and not a parameter,
    # I have to change the parameter name to extract the data correctly
    if parameter_name == "community_blocks":
        parameter_name = "n_otu"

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
        fig = plot_correlation_metric(
            error_values, parameter_name, metric=metric
        )

        fig.savefig(correlation_path / f"{metric}.png", dpi=300)
        plt.close(fig)

    # Network reconstruction
    for metric in tqdm(
        ["f1", "precision", "recall", "jaccard"], desc="Network plots"
    ):
        figures = plot_network_metric(
            network_metrics, parameter_name, metric=metric
        )

        for value, fig in figures.items():
            fig.savefig(
                network_path / f"{metric}_{value}.png",
                dpi=dpi,
            )
            plt.close(fig)

        fig = plot_network_metric_map(
            network_metrics, parameter_name, metric=metric
        )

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
            figures = plot_community_metric(
                community_metrics,
                parameter_name,
                algorithm=algorithm,
                metric=metric,
            )

            for value, fig in figures.items():
                fig.savefig(algorithm_path / f"{metric}_{value}.png", dpi=dpi)
                plt.close(fig)

            fig = plot_community_metric_map(
                community_metrics,
                parameter_name,
                algorithm=algorithm,
                metric=metric,
            )

            fig.savefig(algorithm_path / f"{metric}_map.png", dpi=dpi)
            plt.close(fig)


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
    method_columns = ["normalization", "method"]
    methods = sorted(
        {
            (normalization, method)
            for results, _, _ in sweeps
            for normalization, method in results["error_values"][
                method_columns
            ].itertuples(index=False, name=None)
        }
    )
    colors = dict(
        zip(methods, sns.color_palette("tab10", len(methods)), strict=True)
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    legend_handles = {}

    for ax, (results, parameter, xlabel) in zip(axes, sweeps, strict=True):
        values = results["simulation_metrics"][["simulation_id", parameter]]
        errors = results["error_values"].merge(
            values, on="simulation_id", validate="many_to_one"
        )

        if errors.empty or not errors[parameter].gt(0).all():
            raise ValueError(f"{parameter} must contain positive values.")

        for key, group in errors.groupby(method_columns):
            stats = group.groupby(parameter)["nrmse"].agg(["mean", "std"])
            x = stats.index.to_numpy(dtype=float)
            mean = stats["mean"].to_numpy()
            std = stats["std"].to_numpy()

            normalization, method = key
            label = _method_label(normalization, method)
            (line,) = ax.plot(
                x, mean, marker="o", color=colors[key], label=label
            )
            ax.fill_between(
                x, mean - std, mean + std, color=colors[key], alpha=0.15
            )
            legend_handles.setdefault(label, line)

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
