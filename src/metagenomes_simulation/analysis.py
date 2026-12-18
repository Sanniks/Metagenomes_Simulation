"""Statistical analysis of metagenomics simulation results."""

from itertools import combinations

import numpy as np
import pandas as pd

from metagenomes_simulation.communities import (
    compare_communities,
    find_communities,
)
from metagenomes_simulation.network import (
    create_network_from_correlation_matrix,
    network_at_density,
)

# ---------------------------------------------------------------------------
# Simulation results and metric selection
# ---------------------------------------------------------------------------


def merge_sweep_metrics(results, metric_name, parameter_name):
    """Associate simulation metrics with experimental parameter values.

    Args:
        results (dict): Concatenated simulation results.
        metric_name (str): Name of the metric dataframe.
        parameter_name (str): Experimental parameter.

    Returns:
        pd.DataFrame: Metrics with experimental parameter values.
    """
    if parameter_name == "community_blocks":
        parameter_name = "n_otu"

    parameters = results["simulation_metrics"][
        ["simulation_id", parameter_name]
    ]

    results_merged = results[metric_name].merge(
        parameters, on="simulation_id", validate="many_to_one"
    )
    return results_merged


def filter_simulation_results(results, parameters):
    """Filter simulation results by experimental parameter values.

    Args:
        results (dict): Concatenated simulation results.
        parameters (dict): Parameter values used to select simulations.

    Returns:
        dict: Filtered simulation results.
    """
    simulations = results["simulation_metrics"]

    # Select simulations matching the requested parameters
    for parameter, value in parameters.items():
        mask = []

        for observed_value in simulations[parameter]:
            mask.append(observed_value == value)

        simulations = simulations[np.asarray(mask, dtype=bool)]

    simulation_ids = simulations["simulation_id"]

    # Filter all result DataFrames
    filtered_results = {}

    for name, data in results.items():
        mask = data["simulation_id"].isin(simulation_ids)
        filtered_results[name] = data[mask].copy()

    return filtered_results


def filter_metrics(data, parameters):
    """Filter metrics by column values.

    Args:
        data (pd.DataFrame): Metrics to filter.
        parameters (dict): Column names and corresponding values.

    Returns:
        pd.DataFrame: Filtered metrics.
    """
    for parameter, value in parameters.items():
        data = data[data[parameter] == value]

    return data.copy()


def align_paired_metrics(reference, comparison, metric, parameter):
    """Match valid metric observations across two simulation configurations.

    Match observations with the same parameter value and random seed. Remove
    observations where the metric is undefined in either configuration.

    Args:
        reference (pd.DataFrame): Reference configuration metrics.
        comparison (pd.DataFrame): Comparison configuration metrics.
        metric (str): Metric to compare.
        parameter (str): Parameter used to match observations.

    Returns:
        pd.DataFrame: Matched observations with valid metric values for both
            configurations.
    """
    columns = [parameter, "random_seed", metric]

    reference = reference[columns]
    comparison = comparison[columns]

    paired = reference.merge(
        comparison,
        on=[parameter, "random_seed"],
        suffixes=("_reference", "_comparison"),
        validate="one_to_one",
    )

    paired = paired[paired[f"{metric}_reference"].notna()]
    paired = paired[paired[f"{metric}_comparison"].notna()]

    return paired


# ---------------------------------------------------------------------------
# Network and community reconstruction
# ---------------------------------------------------------------------------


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

    summary = summary[summary["f1"].notna()]
    indices = summary.groupby(group_columns)["f1"].idxmax()

    return summary.loc[indices].reset_index(drop=True)


def find_optimal_ari(community_metrics, parameter_name):
    """Find the threshold maximizing the mean ARI.

    Args:
        community_metrics (pd.DataFrame): Community reconstruction metrics.
        parameter_name (str): Experimental parameter varied in the sweep.

    Returns:
        pd.DataFrame: Optimal ARI scores and corresponding thresholds.
    """
    group_columns = [
        parameter_name,
        "normalization",
        "method",
        "algorithm",
    ]

    summary = community_metrics.groupby(
        group_columns + ["threshold"], as_index=False
    ).agg(
        ari=("ari", "mean"),
        ari_std=("ari", "std"),
    )

    summary = summary[summary["ari"].notna()]

    indices = summary.groupby(group_columns)["ari"].idxmax()

    return summary.loc[indices].reset_index(drop=True)


def compare_network_configurations(configurations, parameter_name):
    """Compare optimal ARI across network configurations.

    Args:
        configurations (dict): Concatenated results by network
            configuration.
        parameter_name (str): Experimental parameter varied in the sweep.

    Returns:
        pd.DataFrame: Optimal ARI scores for each network configuration.
    """
    if parameter_name == "community_blocks":
        parameter_name = "n_otu"

    comparisons = []

    for configuration, results in configurations.items():
        data = merge_sweep_metrics(
            results, "community_metrics", parameter_name
        )

        optimal = find_optimal_ari(data, parameter_name)
        optimal["configuration"] = configuration

        comparisons.append(optimal)

    return pd.concat(comparisons, ignore_index=True)


# ---------------------------------------------------------------------------
# Agreement between correlation estimators
# ---------------------------------------------------------------------------


def compute_estimator_agreement(
    matrices,
    density=0.10,
    algorithm="louvain",
    n_repetitions=20,
    seed=1234,
):
    """Compare edge and community agreement between estimators.

    Args:
        matrices (dict): Correlation matrices by estimator.
        density (float): Target network density.
        algorithm (str): Community detection algorithm.
        n_repetitions (int): Number of community detection runs.
        seed (int): Random seed for community detection.

    Returns:
        dict: Pairwise Jaccard, mean ARI and ARI standard deviation
            matrices.
    """
    if n_repetitions < 2:
        raise ValueError("At least two repetitions are required.")

    if not matrices:
        raise ValueError("At least one correlation matrix is required.")

    methods = list(matrices)
    common_otus = matrices[methods[0]].index

    for matrix in matrices.values():
        common_otus = common_otus.intersection(matrix.index)
        common_otus = common_otus.intersection(matrix.columns)

    edges = {}
    memberships = {}

    rng = np.random.default_rng(seed)

    # Reconstruct networks and detect communities
    for method in methods:
        matrix = matrices[method].loc[common_otus, common_otus]

        graph = network_at_density(matrix, density)

        if graph is None:
            raise ValueError(f"Invalid network: {method}, {density}")

        edges[method] = set(graph.get_edgelist())

        memberships[method] = []

        for _ in range(n_repetitions):
            partition = find_communities(
                graph,
                algorithm=algorithm,
                random_seed=int(rng.integers(0, 2**31)),
            )

            memberships[method].append(partition.membership)

    # Initialize agreement matrices
    ari_matrix = pd.DataFrame(np.nan, index=methods, columns=methods)
    jaccard_matrix = ari_matrix.copy()
    ari_std_matrix = ari_matrix.copy()

    # Compare all pairs of estimators
    for i, method_1 in enumerate(methods):
        for method_2 in methods[i:]:

            edges_1 = edges[method_1]
            edges_2 = edges[method_2]

            jaccard = len(edges_1 & edges_2) / len(edges_1 | edges_2)

            if method_1 == method_2:
                pairs = combinations(memberships[method_1], 2)
            else:
                pairs = zip(
                    memberships[method_1], memberships[method_2], strict=True
                )

            ari_values = []

            for c1, c2 in pairs:
                metrics = compare_communities(c1, c2)
                ari_values.append(metrics["ari"])

            ari = np.mean(ari_values)
            ari_std = np.std(ari_values)

            for m1, m2 in [
                (method_1, method_2),
                (method_2, method_1),
            ]:
                ari_matrix.loc[m1, m2] = ari
                ari_std_matrix.loc[m1, m2] = ari_std
                jaccard_matrix.loc[m1, m2] = jaccard

    return {
        "ari": ari_matrix,
        "ari_std": ari_std_matrix,
        "jaccard": jaccard_matrix,
    }


def summarize_agreement(agreement_results):
    """Aggregate agreement matrices across analysis results.

    Args:
        agreement_results (dict): Agreement results by dataset or subset.

    Returns:
        tuple: Mean and standard deviation matrices.
    """
    if not agreement_results:
        raise ValueError("At least one agreement result is required.")

    first = list(agreement_results.values())[0]
    methods = first["ari"].index

    agreement_mean = {}
    agreement_std = {}

    for metric in ["jaccard", "ari"]:
        matrices = []

        for result in agreement_results.values():
            matrix = result[metric].loc[methods, methods]
            matrices.append(matrix.to_numpy())

        agreement_mean[metric] = pd.DataFrame(
            np.mean(matrices, axis=0),
            index=methods,
            columns=methods,
        )

        agreement_std[metric] = pd.DataFrame(
            np.std(matrices, axis=0),
            index=methods,
            columns=methods,
        )

    return agreement_mean, agreement_std


def mean_pairwise_agreement(results):
    """Compute mean agreement between distinct estimators.

    Args:
        results (dict): Pairwise agreement matrices.

    Returns:
        dict: Mean pairwise Jaccard and ARI.
    """
    summary = {}

    for metric in ["jaccard", "ari"]:
        matrix = results[metric].to_numpy()
        indices = np.triu_indices_from(matrix, k=1)

        summary[metric] = matrix[indices].mean()

    return summary


# ---------------------------------------------------------------------------
# Community stability
# ---------------------------------------------------------------------------


def compute_community_stability(
    corr_matrix,
    thresholds,
    algorithm="louvain",
    threshold_mode="absolute",
    seed=1234,
):
    """Compute pairwise community co-assignment across thresholds.

    Args:
        corr_matrix (pd.DataFrame): Correlation matrix.
        thresholds (array-like): Correlation thresholds.
        algorithm (str): Community detection algorithm.
        threshold_mode (str): Network thresholding mode.
        seed (int): Random seed for community detection.

    Returns:
        pd.DataFrame: Fraction of all thresholds at which both OTUs are
            non-isolated and belong to the same community. The diagonal is
            zero.
    """
    thresholds = list(thresholds)

    if not thresholds:
        raise ValueError("At least one threshold is required.")

    n = len(corr_matrix)
    counts = np.zeros((n, n))

    for threshold in thresholds:
        graph = create_network_from_correlation_matrix(
            corr_matrix,
            threshold=threshold,
            threshold_mode=threshold_mode,
            binary_network=True,
            remove_isolated=False,
        )

        partition = find_communities(
            graph,
            algorithm=algorithm,
            random_seed=seed,
        )

        if partition is None:
            continue

        degrees = np.asarray(graph.degree())
        membership = np.asarray(partition.membership)

        same_community = membership[:, None] == membership[None, :]

        non_isolated = degrees > 0
        valid_pairs = non_isolated[:, None] & non_isolated[None, :]

        counts += same_community & valid_pairs

    np.fill_diagonal(counts, 0)

    return pd.DataFrame(
        counts / len(thresholds),
        index=corr_matrix.index,
        columns=corr_matrix.columns,
    )


def compare_community_stability(
    matrices,
    densities,
    method,
    reference,
    algorithm="louvain",
    n_repetitions=20,
    seed=1234,
):
    """Compare community stability and agreement across densities.

    Args:
        matrices (dict): Correlation matrices by estimator.
        densities (array-like): Target network densities.
        method (str): Correlation estimator.
        reference (str): Reference correlation estimator.
        algorithm (str): Community detection algorithm.
        n_repetitions (int): Number of independent comparisons.
        seed (int): Random seed for community detection.

    Returns:
        pd.DataFrame: Community agreement metrics across densities.
    """
    if method == reference:
        raise ValueError("Method and reference must be different.")

    if n_repetitions < 1:
        raise ValueError("At least one repetition is required.")

    matrix_1 = matrices[method]
    matrix_2 = matrices[reference]

    # Align both matrices to the same OTUs in the same order
    common_otus = matrix_1.index.intersection(matrix_1.columns)
    common_otus = common_otus.intersection(matrix_2.index)
    common_otus = common_otus.intersection(matrix_2.columns)

    matrix_1 = matrix_1.loc[common_otus, common_otus]
    matrix_2 = matrix_2.loc[common_otus, common_otus]

    results = []

    rng = np.random.default_rng(seed)

    for density in densities:

        graph_1 = network_at_density(matrix_1, density)
        graph_2 = network_at_density(matrix_2, density)

        if graph_1 is None or graph_2 is None:
            continue

        for repetition in range(n_repetitions):
            memberships = []

            for graph in [graph_1, graph_1, graph_2, graph_2]:
                partition = find_communities(
                    graph,
                    algorithm=algorithm,
                    random_seed=int(rng.integers(0, 2**31)),
                )

                memberships.append(partition.membership)

            c1, c2, c3, c4 = memberships
            comparisons = {
                method: (c1, c2),
                reference: (c3, c4),
                "Between methods": (c1, c3),
            }

            for comparison, (p1, p2) in comparisons.items():

                results.append(
                    {
                        "density": graph_1.density(),
                        "repetition": repetition,
                        "comparison": comparison,
                        **compare_communities(p1, p2),
                    }
                )

    return pd.DataFrame(
        results,
        columns=["density", "repetition", "comparison", "vi", "ari", "nmi"],
    )
