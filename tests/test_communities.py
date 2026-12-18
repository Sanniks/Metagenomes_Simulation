"""Tests for community detection and comparison."""

import igraph as ig
import pytest

from metagenomes_simulation.communities import (
    community_infomap,
    community_leiden,
    community_louvain,
    community_walktrap,
    compare_communities,
    find_communities,
)


# -----------------------------------------
# TEST community detection algorithms
# -----------------------------------------
@pytest.mark.parametrize(
    "community_function",
    [
        community_louvain,
        community_leiden,
        community_infomap,
        community_walktrap,
    ],
)
def test_community_algorithms_find_two_disconnected_communities(
    community_function,
):
    """Test community detection on disconnected triangles.

    GIVEN: Two disconnected triangles.
    WHEN: A community algorithm is applied.
    THEN: Each triangle forms one community.
    """
    graph = ig.Graph(n=6)
    graph.add_edges([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])

    communities = community_function(graph)
    detected = []
    for community in communities:
        detected.append(sorted(community))

    expected = [
        [0, 1, 2],
        [3, 4, 5],
    ]
    assert sorted(detected) == sorted(expected)


@pytest.mark.parametrize(
    "community_function",
    [
        community_louvain,
        community_leiden,
        community_infomap,
        community_walktrap,
    ],
)
def test_community_algorithms_empty_graph(community_function):
    """Test community detection on an empty graph.

    GIVEN: An empty graph.
    WHEN: A community algorithm is applied.
    THEN: No communities are returned.
    """
    assert community_function(ig.Graph(n=0)) is None


def test_community_louvain_weighted():
    """Test weighted Louvain community detection.

    GIVEN: Two weighted disconnected triangles.
    WHEN: Weighted Louvain is applied.
    THEN: Each triangle forms one community.
    """
    graph = ig.Graph(n=6)
    graph.add_edges([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    graph.es["weight"] = [1, 1, 1, 1, 1, 1]

    communities = community_louvain(graph, weight_enabled=True)
    detected = []
    for community in communities:
        detected.append(sorted(community))

    expected = [
        [0, 1, 2],
        [3, 4, 5],
    ]

    assert sorted(detected) == sorted(expected)


# -----------------------------------------
# TEST find_communities
# -----------------------------------------


@pytest.mark.parametrize(
    "community_function",
    [
        "louvain",
        "leiden",
        "infomap",
        "walktrap",
    ],
)
def test_find_communities_valid_algorithm_with_weights(community_function):
    """Test weighted community detection with a valid algorithm.

    GIVEN: A weighted graph and an algorithm.
    WHEN: Communities are requested.
    THEN: A vertex clustering is returned.
    """
    graph = ig.Graph(n=6)
    graph.add_edges([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    graph.es["weight"] = [1, 2, 3, 4, 5, 6]

    communities = find_communities(
        graph, algorithm=community_function, weight_enabled=True
    )

    assert isinstance(communities, ig.VertexClustering)


def test_find_communities_invalid_algorithm():
    """Test community detection with an invalid algorithm.

    GIVEN: A graph and an unknown algorithm name.
    WHEN: Communities are requested.
    THEN: A value error is raised.
    """
    graph = ig.Graph(n=6)
    graph.add_edges([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])

    with pytest.raises(ValueError):
        find_communities(graph, algorithm="invalid_algorithm")


def test_find_communities_graph_without_edges():
    """Test community detection on a graph without edges.

    GIVEN: A graph containing only isolated nodes.
    WHEN: Communities are requested.
    THEN: No partition is returned.
    """
    assert find_communities(ig.Graph(n=3)) is None


@pytest.mark.parametrize(
    "algorithm", ["louvain", "leiden", "infomap", "walktrap"]
)
def test_find_communities_reproducibility(algorithm):
    """Test community detection reproducibility.

    GIVEN: a graph and a fixed random seed
    WHEN: I detect communities twice
    THEN: equivalent community partitions are returned
    """
    graph = ig.Graph.Famous("Zachary")

    partition_1 = find_communities(
        graph, algorithm=algorithm, random_seed=1234
    )

    partition_2 = find_communities(
        graph, algorithm=algorithm, random_seed=1234
    )

    metrics = compare_communities(
        partition_1.membership,
        partition_2.membership,
    )

    assert metrics["ari"] == pytest.approx(1.0)


# -----------------------------------------
# TEST compare_community
# -----------------------------------------


def test_compare_communities_identical_partitions():
    """This tests the comparison of identical community partitions.

    GIVEN: two identical community partitions
    WHEN: I compare their community memberships
    THEN: VI is zero, while ARI and NMI are equal to one
    """
    memberships = [0, 0, 1, 1, 2, 2]

    results = compare_communities(memberships, memberships)

    assert results["vi"] == pytest.approx(0)
    assert results["ari"] == pytest.approx(1)
    assert results["nmi"] == pytest.approx(1)


def test_compare_communities_permuted_labels():
    """This tests invariance under community label permutation.

    GIVEN: two equivalent partitions with different community labels
    WHEN: I compare their community memberships
    THEN: the partitions are identified as identical
    """
    observed = [0, 0, 1, 1, 2, 2]
    ground_truth = [2, 2, 0, 0, 1, 1]

    results = compare_communities(observed, ground_truth)

    assert results["vi"] == pytest.approx(0)
    assert results["ari"] == pytest.approx(1)
    assert results["nmi"] == pytest.approx(1)


def test_compare_communities_remove_none():
    """This tests the exclusion of missing community memberships.

    GIVEN: two community partitions containing missing memberships
    WHEN: I compare them with remove_none enabled
    THEN: nodes with missing memberships are excluded
    """
    observed = [0, 0, None, 1, 1]
    ground_truth = [0, 0, 2, 1, 1]

    results = compare_communities(observed, ground_truth, remove_none=True)

    assert results["vi"] == pytest.approx(0)
    assert results["ari"] == pytest.approx(1)
    assert results["nmi"] == pytest.approx(1)
