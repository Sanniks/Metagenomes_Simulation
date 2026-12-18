"""Construct and analyze microbial correlation networks."""

import igraph as ig
import numpy as np
import pandas as pd

from metagenomes_simulation.communities import find_communities

# --------------------------------------------------------------
# Correlations network from correlation matrix using igraph
# --------------------------------------------------------------


def create_network_from_correlation_matrix(
    correlation_matrix,
    threshold=0.1,
    remove_isolated=False,
    binary_network=False,
    threshold_mode="absolute",
):
    """Create an igraph network from a correlation matrix.

    It also removes all edges of weigth lower than the threshold, depending
    on the threshold mode.

    Args:
        correlation_matrix (pd.DataFrame): Matrix containing the correlation
            coefficients between OTUs.
        threshold (float, optional): Threshold to cut the smaller edges.
            Defaults to 0.1.
        remove_isolated (bool, optional): Allows to remove any isolated
            nodes. Defaults to False.
        binary_network (bool, optional): All edges above the threshold have
            weigth 1 instead of the correlation coefficient. Defaults to
            False.
        threshold_mode (str, optional): Criterion used to retain edges.
            "absolute" retains correlations with magnitude greater than or
            equal to the threshold. "positive" retains positive correlations
            greater than or equal to the threshold. "negative" retains
            negative correlations smaller than or equal to the negative
            threshold. Defaults to "absolute".

    Returns:
        ig.Graph: igraph network built from the correlation matrix.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    # Copy the input matrix as numpy array
    adjacency_np = correlation_matrix.to_numpy(copy=True)

    # Check symmetry within numerical tolerance
    if not np.allclose(adjacency_np, adjacency_np.T, atol=1e-12, rtol=0):
        raise ValueError("Correlation matrix must be symmetric.")

    # Remove numerical asymmetries
    adjacency_np = (adjacency_np + adjacency_np.T) / 2

    # Removes self-loops
    np.fill_diagonal(adjacency_np, 0)

    # Convert back to a DataFrame
    adjacency = pd.DataFrame(
        adjacency_np,
        index=correlation_matrix.index,
        columns=correlation_matrix.columns,
    )

    # If an edge is lower to the threshold, it removes it
    if threshold_mode == "absolute":
        adjacency[adjacency.abs() < threshold] = 0

    elif threshold_mode == "positive":
        adjacency[adjacency < threshold] = 0

    elif threshold_mode == "negative":
        adjacency[adjacency > -threshold] = 0

    else:
        raise ValueError("Unknown threshold mode.")

    if binary_network:
        # If an edge is higher than the threshold, it makes it 1
        adjacency[adjacency != 0] = 1
    if remove_isolated:
        # Keeps only nodes with edges
        nodes_accepted = adjacency.abs().max(axis=1) > 0
        filtered_correlation_matrix = adjacency.loc[
            nodes_accepted, nodes_accepted
        ]
    else:
        filtered_correlation_matrix = adjacency

    # If every node is removed
    if filtered_correlation_matrix.shape[0] == 0:
        return ig.Graph(n=0)

    # Create a igraph network
    graph_ig = ig.Graph.Weighted_Adjacency(
        matrix=filtered_correlation_matrix.to_numpy(copy=True),
        mode="undirected",
        attr="weight",
        loops=False,
    )

    # Assign a name to each OTU node
    graph_ig.vs["name"] = [
        str(col) for col in filtered_correlation_matrix.columns
    ]
    return graph_ig


# --------------------------------------------------------------
# Network metrics (Using igraph networks)
# --------------------------------------------------------------


def number_of_nodes(graph):
    """Return the number of nodes.

    Args:
        graph (ig.Graph): Input graph

    Returns:
        int: Number of nodes in the graph
    """
    return len(graph.vs)


def number_of_edges(graph):
    """Return the number of edges in the graph.

    Args:
        graph (ig.Graph): Input graph

    Returns:
        int: Number of edges in the graph
    """
    return len(graph.es)


def average_degree(graph):
    """Return the average number of neighbours per node for undirected graph.

    Args:
        graph (ig.Graph): Input graph

    Returns:
        float: Average degree of the graph
    """
    if graph.is_directed():
        raise ValueError("average_degree requires an undirected graph")

    n_nodes = number_of_nodes(graph)
    n_edges = number_of_edges(graph)

    if n_nodes == 0:
        return 0.0
    return 2 * n_edges / n_nodes


def network_density(graph):
    """Return the fraction of possible edges that are present.

    Args:
        graph (ig.Graph): Input graph

    Returns:
        float: Network density
    """
    n_nodes = number_of_nodes(graph)
    n_edges = number_of_edges(graph)
    if n_nodes <= 1:
        return 0.0

    max_possible_edges = n_nodes * (n_nodes - 1) / 2
    return n_edges / max_possible_edges


def average_clustering(graph, weight_enabled=False):
    """Return the mean clustering coefficient of the graph.

    Measures how interconnected a node's neighbors are, on average
    (indicates the tendency of the network to form tightly-knit groups or
    "triangles").

    By default, edge weights are ignored. When weights are considered, the
    absolute value is taken. This is useful for correlation networks because
    their weights can be negative.

    This function uses igraph built-in function for average clustering
    calculation: "transitivity_avglocal_undirected" where mode ="zero" is
    selected. Using mode = "zero" tells to include isolated nodes in the
    calculation, adding 0 to the average sum. The alternative, mode = "nan",
    exclude the isolated nodes, resulting in an higher average. "nan" can
    hide the fact that most of the nodes are isolated, so in this case
    "zero" is more representative.

    Args:
        graph (ig.Graph): Input graph
        weight_enabled (bool): True if edge weights should be used. Default
            is False

    Returns:
        float: Average clustering coefficient
    """
    if number_of_nodes(graph) == 0:
        return 0.0

    if weight_enabled:
        if "weight" not in graph.es.attributes():
            raise ValueError(
                "weight_enabled=True requires an edge attribute named 'weight'"
            )

        # Use weighted clustering if weights are provided
        weights = [abs(weight) for weight in graph.es["weight"]]

        mean_clustering = graph.transitivity_avglocal_undirected(
            weights=weights, mode="zero"
        )
    else:
        mean_clustering = graph.transitivity_avglocal_undirected(mode="zero")

    return mean_clustering


def number_of_connected_components(graph):
    """Return the number of connected components.

    Args:
        graph (ig.Graph): Input graph

    Returns:
        int: Number of connected components
    """
    components = graph.connected_components()
    return len(components)


def largest_connected_component(graph):
    """Return the largest connected component as a new graph.

    Return None if the graph has no nodes.

    Args:
        graph (ig.Graph): Input graph

    Returns:
        ig.Graph or None: Largest connected component as a subgraph, or None
            if the input graph is empty.
    """
    if number_of_nodes(graph) == 0:
        return None

    components = graph.connected_components()

    largest_comp = max(components, key=len)

    return graph.subgraph(largest_comp)


def giant_component_fraction(graph):
    """Return the fraction of nodes in the largest connected component.

    Args:
        graph (ig.Graph): Input graph

    Returns:
        float: Fraction of nodes in the largest connected component
    """
    n_nodes = number_of_nodes(graph)
    if n_nodes == 0:
        return 0.0

    largest_component = largest_connected_component(graph)
    return number_of_nodes(largest_component) / n_nodes


def modularity(
    graph, communities=None, weight_enabled=False, algorithm="louvain"
):
    """Return the modularity of a community partition.

    If no partition is supplied, communities are detected automatically.
    Modularity is defined as zero for graphs without edges.

    Args:
        graph (ig.Graph): Input graph
        communities (ig.VertexClustering): List of communities as sets of
            nodes
        weight_enabled (bool): True if edge weights should be used, False
            otherwise
        algorithm (str): Algorithm for automatic community detection if
            communities=None. Choose between: "louvain", "leiden",
            "infomap", "walktrap".

    Returns:
        float: Modularity value
    """
    if number_of_edges(graph) == 0:
        return 0.0
    # If a community is not in the arguments, compute it
    if communities is None:
        communities = find_communities(
            graph, weight_enabled=weight_enabled, algorithm=algorithm
        )

    # Calculate modularity using igraph
    if weight_enabled:
        edge_weights = [abs(w) for w in graph.es["weight"]]
        return graph.modularity(communities.membership, weights=edge_weights)
    else:
        return graph.modularity(communities.membership)


def compute_network_metrics(
    graph, communities=None, weight_enabled=False, algorithm="louvain"
):
    """Compute the main metrics of a single network.

    Args:
        graph (ig.Graph): Input graph
        communities (ig.VertexClustering, optional): Precomputed community
            partition. If omitted, it is detected using algorithm.
        weight_enabled (bool): True if edge weights should be used, False
            otherwise
        algorithm (str, optional): Algorithm for automatic community
            detection. Choose between "louvain", "leiden", "infomap", and
            "walktrap". Defaults to "louvain".

    Returns:
        dict: Dictionary of network metrics
    """
    if communities is None:
        communities = find_communities(
            graph,
            algorithm=algorithm,
            weight_enabled=weight_enabled,
        )

    n_nodes = number_of_nodes(graph)
    n_communities = len(communities) if communities is not None else 0
    largest_community_fraction = (
        max(len(community) for community in communities) / n_nodes
        if n_communities > 0 and n_nodes > 0
        else 0.0
    )

    metrics = {
        "nodes": n_nodes,
        "edges": number_of_edges(graph),
        "average_degree": average_degree(graph),
        "density": network_density(graph),
        "connected_components": number_of_connected_components(graph),
        "giant_component_fraction": giant_component_fraction(graph),
        "average_clustering": average_clustering(
            graph, weight_enabled=weight_enabled
        ),
        "communities": n_communities,
        "largest_community_fraction": largest_community_fraction,
        "modularity": modularity(
            graph,
            communities=communities,
            weight_enabled=weight_enabled,
            algorithm=algorithm,
        ),
    }
    return metrics


# ---------------------------------------------------------------------------
# Comparison metrics
# --------------------------------------------------------------------------
def rank_correlation_edges(values, threshold_mode="absolute"):
    """Rank correlation edges by decreasing strength.

    Args:
        values (np.ndarray): Correlation coefficients.
        threshold_mode (str): Criterion used to rank correlations.

    Returns:
        np.ndarray: Sorted indices of eligible correlations.
    """
    if threshold_mode == "absolute":
        scores = np.abs(values)

    elif threshold_mode == "positive":
        scores = values

    elif threshold_mode == "negative":
        scores = -values

    else:
        raise ValueError("Unknown threshold mode.")

    # Select finite and positive scores
    indices = np.where(np.isfinite(scores) & (scores > 0))[0]

    # Sort eligible scores in decreasing order
    order = np.argsort(scores[indices])[::-1]

    sorted_indices = indices[order]

    return sorted_indices


def compare_network_edges(network, ground_truth_network):
    """Compare the edges of observed and ground-truth correlation networks.

    Compare two undirected networks by considering the presence or absence
    of edges, independently of their weights and signs.

    Args:
        network (ig.Graph): Reconstructed correlation network.
        ground_truth_network (ig.Graph): Ground-truth correlation network.

    Returns:
        dict: True positives (tp), false positives (fp), false negatives
            (fn), precision, recall, F1 score, and Jaccard similarity.
            Metrics are set to zero when their denominator is zero.

    Raises:
        `ValueError`: If the inputs are not igraph graphs, are directed, are
                not simple graphs, or do not contain the same taxa in the
                same order.
    """
    if not isinstance(network, ig.Graph):
        raise ValueError("network must be an igraph Graph.")

    if not isinstance(ground_truth_network, ig.Graph):
        raise ValueError("ground_truth_network must be an igraph Graph.")

    if network.is_directed() or ground_truth_network.is_directed():
        raise ValueError("Input networks must be undirected.")

    if not network.is_simple() or not ground_truth_network.is_simple():
        raise ValueError("Input networks must be simple graphs.")

    if network.vcount() != ground_truth_network.vcount():
        raise ValueError("Input networks must have the same number of nodes.")

    if (
        "name" not in network.vs.attributes()
        or "name" not in ground_truth_network.vs.attributes()
    ):
        raise ValueError("Network nodes must have names.")

    if network.vs["name"] != ground_truth_network.vs["name"]:
        raise ValueError("Input networks must contain the same ordered taxa.")

    # Count true positives, false positives and false negatives
    tp = (network & ground_truth_network).ecount()
    fp = (network - ground_truth_network).ecount()
    fn = (ground_truth_network - network).ecount()

    # Precision
    if tp + fp:
        precision = tp / (tp + fp)
    else:
        precision = 0

    # Recall
    if tp + fn:
        recall = tp / (tp + fn)
    else:
        recall = 0

    # F1 score
    if 2 * tp + fp + fn:
        f1 = 2 * tp / (2 * tp + fp + fn)
    else:
        f1 = 0

    # Jaccard similarity
    if tp + fp + fn:
        jaccard = tp / (tp + fp + fn)
    else:
        jaccard = 0

    results = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "jaccard": jaccard,
    }

    return results


def compare_jaccard_at_equal_densities(
    correlation_vectors,
    densities,
    reference_method,
    n_otus,
    threshold_mode="positive",
):
    """Compare network edges against a reference at matched densities.

    At each requested density, select the same number of highest-scoring
    admissible edges for each method and the reference. Skip comparisons
    when either method has too few admissible edges.

    Args:
        correlation_vectors (dict[str, np.ndarray]): Off-diagonal upper
            triangle of each correlation matrix, keyed by method name. All
            vectors must use the same OTUs in the same order.
        densities (array-like): Requested fractions of possible edges,
            between 0 and 1. Densities yielding zero edges are skipped.
        reference_method (str): Key of the reference in correlation_vectors.
        n_otus (int): Number of common OTUs used to compute the total number
            of possible undirected edges.
        threshold_mode (str): Rank positive correlations ("positive"),
            negative correlations by magnitude ("negative"), or correlations
            of either sign by magnitude ("absolute").

    Returns:
        pd.DataFrame: One row per valid comparison, with the method,
            realized density, Jaccard similarity, and an approximate
            random-overlap baseline, d / (2 - d).
    """
    if reference_method not in correlation_vectors:
        raise ValueError(f"Unknown reference method: {reference_method!r}")

    densities = np.asarray(densities, dtype=float)
    if not np.all(
        np.isfinite(densities) & (densities >= 0) & (densities <= 1)
    ):
        raise ValueError("Densities must be finite and between 0 and 1.")

    density_jaccard = []

    # Select highest correlations
    sorted_indices = {}

    for name, values in correlation_vectors.items():

        sorted_indices[name] = rank_correlation_edges(
            values,
            threshold_mode=threshold_mode,
        )

    # Count total OTU pairs
    n_possible_edges = n_otus * (n_otus - 1) // 2

    for density in densities:

        n_edges = int(density * n_possible_edges)
        if n_edges == 0:
            continue

        actual_density = n_edges / n_possible_edges

        # Skip this density if the reference has too few eligible edges.
        if len(sorted_indices[reference_method]) < n_edges:
            continue

        reference_edges = set(sorted_indices[reference_method][:n_edges])

        for name, indices in sorted_indices.items():

            if len(indices) < n_edges:
                continue

            edges = set(indices[:n_edges])

            n_shared_edges = len(edges.intersection(reference_edges))
            n_total_edges = len(edges.union(reference_edges))
            jaccard = n_shared_edges / n_total_edges

            density_jaccard.append(
                {
                    "method": name,
                    "density": actual_density,
                    "jaccard": jaccard,
                    "baseline": actual_density / (2 - actual_density),
                }
            )

    density_jaccard = pd.DataFrame(
        density_jaccard, columns=["method", "density", "jaccard", "baseline"]
    )
    return density_jaccard


def network_at_density(corr_matrix, density):
    """Build a binary network at a fixed density.

    Args:
        corr_matrix (pd.DataFrame): Correlation matrix.
        density (float): Target network density.

    Returns:
        igraph.Graph: Reconstructed network, or None if the requested
            density cannot be achieved.
    """
    n = len(corr_matrix)

    rows, cols = np.triu_indices(n, k=1)
    values = corr_matrix.to_numpy()[rows, cols]

    indices = rank_correlation_edges(values)

    n_edges = int(density * len(values))

    if n_edges == 0 or len(indices) < n_edges:
        return None

    selected = indices[:n_edges]

    adjacency = np.zeros((n, n))
    adjacency[rows[selected], cols[selected]] = 1
    adjacency[cols[selected], rows[selected]] = 1

    adjacency = pd.DataFrame(
        adjacency,
        index=corr_matrix.index,
        columns=corr_matrix.columns,
    )

    return create_network_from_correlation_matrix(
        adjacency,
        threshold=0.5,
        binary_network=True,
        remove_isolated=False,
    )
