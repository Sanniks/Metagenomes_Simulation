"""Run simulated metagenomics analysis pipelines."""

import numpy as np
import pandas as pd

from metagenomes_simulation.communities import (
    compare_communities,
    find_communities,
)
from metagenomes_simulation.correlation import (
    create_correlation_matrix_all_methods,
    create_sparcc_correlation_matrix,
)
from metagenomes_simulation.generators import (
    create_latent_factor_correlation,
    simulate_absolute_abundances_ground_truth,
    simulate_sequencing,
)
from metagenomes_simulation.network import (
    compare_network_edges,
    create_network_from_correlation_matrix,
    network_density,
)
from metagenomes_simulation.normalization import (
    effective_number_of_otus,
    normalize_abundance_all_methods,
)


def simulate_metagenomes_pipeline(
    community_blocks,
    n_factors=5,
    within_factor_density=0.5,
    factor_strength_range=(0.5, 0.9),
    between_factor_density=0.05,
    between_factor_strength=0.4,
    negative_fraction=0.2,
    ensure_internal_factor=True,
    n_sample=100,
    mean_abundance=100,
    var_abundance=0.1,
    taxa_var_abundance=0.5,
    sequencing_depth=1000,
    thresholds=None,
    threshold_mode="positive",
    sparcc_threshold=0.1,
    sparcc_x_iter=20,
    sparcc_n_iter=20,
    binary_network=True,
    community_algorithms=("louvain", "leiden", "infomap", "walktrap"),
    random_seed=None,
):
    """Run the complete simulated metagenomics analysis pipeline.

    This function generate generates a ground-truth correlation matrix using
    a latent factor model, then produces abundances with a fixed number of
    samples. Then it simulates the sequencing of the abundances with a
    Poisson-distributed sequencing depth.

    The function analyzes the sequencing counts using three representations:
    raw counts (Absolute), relative abundances, and centered log-ratio (CLR)
    transformed abundances. It estimates taxon correlations using Pearson,
    Spearman, and Kendall methods. SparCC correlations are additionally
    estimated from raw sequencing counts.

    From these correlation matrix, networks are built. They are compared
    with the ground truth networks, F1 and jaccard metrics are measured.
    Then it finds the communities using "louvain", "leiden", "infomap" and
    "walktrap" algorithms.

    They are compared with the true communities (used to build the ground
    truth correlation matrices), using Variation of Information (VI),
    Adjusted Rand Index (ARI) and Normalized Mutual Information (NMI).

    Args:
        community_blocks (list[int]): Number of taxa in each ground-truth
            community.
        n_factors (int): Number of latent factors per community. Defaults to
            5.
        within_factor_density (float): Probability of assigning an internal
            factor to an OTU. Defaults to 0.5.
        factor_strength_range (tuple[float, float]): Range of the fraction
            of variance explained by latent factors. Defaults to (0.5, 0.9).
        between_factor_density (float): Probability of assigning an external
            factor to an OTU. Defaults to 0.05.
        between_factor_strength (float): Relative strength of external
            factor loadings before normalization. Defaults to 0.4.
        negative_fraction (float): Probability of assigning a negative sign
            to a factor loading. Defaults to 0.2.
        ensure_internal_factor (bool): Ensure that each OTU is assigned at
            least one internal factor. Defaults to True.
        n_sample (int): Number of simulated metagenomic samples.
        mean_abundance (float): Mean parameter used to generate the absolute
            abundance distribution.
        var_abundance (float): Variance parameter used to generate the
            absolute abundance distribution.
        taxa_var_abundance (float): Variance on the log scale used to
            generate differences in median abundance between taxa. Defaults
            to 0.5.
        sequencing_depth (int): Mean of the Poisson distribution used to
            generate the sequencing depth of each sample.
        thresholds (array-like): Correlation thresholds used to construct
            the inferred networks.
        threshold_mode (str): Criterion used to retain network edges.
            Supported modes are "absolute", "positive" and "negative".
            Defaults to "positive".
        sparcc_threshold (float): Correlation exclusion threshold used by
            SparCC.
        sparcc_x_iter (int): Maximum number of SparCC exclusion iterations
            for each correlation estimate.
        sparcc_n_iter (int): Number of independent SparCC correlation
            estimates aggregated by taking the median.
        binary_network (bool): All edges above the threshold have weigth 1
            instead of the correlation coefficient.
        community_algorithms (tuple[str, ...]): Community detection
            algorithms to evaluate. Defaults to Louvain, Leiden, Infomap,
            and Walktrap.
        random_seed (int or None): Random seed for reproducibility.

    Returns:
        dict: Results of the simulation, including the ground-truth
            correlations and memberships, simulated abundances, sequencing
            counts, estimated correlation matrices, reconstructed networks,
            edge reconstruction metrics, detected communities, and community
            comparison metrics.
    """
    # Create seeds for each random function
    seed_sequence = np.random.SeedSequence(random_seed)
    seeds = []
    for rng in seed_sequence.spawn(4):
        seeds.append(int(rng.generate_state(1)[0]))

    seed_ground_truth, seed_abundances, seed_sequencing, seed_sparcc = seeds

    correlation_ground_truth, true_membership = (
        create_latent_factor_correlation(
            community_blocks=community_blocks,
            n_factors=n_factors,
            within_factor_density=within_factor_density,
            between_factor_density=between_factor_density,
            between_factor_strength=between_factor_strength,
            factor_strength_range=factor_strength_range,
            negative_fraction=negative_fraction,
            ensure_internal_factor=ensure_internal_factor,
            random_seed=seed_ground_truth,
        )
    )
    absolute_abundances_ground_truth = (
        simulate_absolute_abundances_ground_truth(
            correlation_ground_truth,
            n_sample=n_sample,
            mean_abundance=mean_abundance,
            var_abundance=var_abundance,
            taxa_var_abundance=taxa_var_abundance,
            random_state=seed_abundances,
        )
    )
    otus_absolute = simulate_sequencing(
        absolute_abundances_ground_truth,
        sequencing_depth=sequencing_depth,
        random_state=seed_sequencing,
    )

    # Measure effective number of OTUs with Shannon's entropy
    n_eff_ground_truth = effective_number_of_otus(
        absolute_abundances_ground_truth
    )

    n_eff_observed = effective_number_of_otus(otus_absolute)

    # Normalize seqeuncing
    normalized = normalize_abundance_all_methods(otus_absolute)
    otus_relative = normalized["relative"]
    otus_clr = normalized["clr"]

    # Calculate correlation matrices
    absolute_corr = create_correlation_matrix_all_methods(otus_absolute)
    relative_corr = create_correlation_matrix_all_methods(otus_relative)
    clr_corr = create_correlation_matrix_all_methods(otus_clr)

    sparcc_corr = create_sparcc_correlation_matrix(
        otus_absolute,
        threshold=sparcc_threshold,
        x_iter=sparcc_x_iter,
        n_iter=sparcc_n_iter,
        random_seed=seed_sparcc,
    )
    absolute_corr["SparCC"] = sparcc_corr

    correlations = {
        "Absolute": absolute_corr,
        "Relative": relative_corr,
        "CLR": clr_corr,
    }

    # Difference with ground-truth correlation matrix
    error_values = []

    for normalization, methods in correlations.items():
        for method, corr_matrix in methods.items():

            otu_names = corr_matrix.columns

            filtered_ground_truth = correlation_ground_truth.loc[
                otu_names, otu_names
            ]

            errors = corr_matrix - filtered_ground_truth

            error_matrix = errors.to_numpy()
            ground_truth_matrix = filtered_ground_truth.to_numpy()

            indices = np.triu_indices_from(error_matrix, k=1)

            errors_values = error_matrix[indices]
            ground_truth_values = ground_truth_matrix[indices]

            bias = np.mean(errors_values)
            mae = np.mean(np.abs(errors_values))
            rmse = np.sqrt(np.mean(errors_values**2))

            rms = np.sqrt(np.mean(ground_truth_values**2))

            nrmse = rmse / rms if rms > 0 else np.nan

            error_values.append(
                {
                    "normalization": normalization,
                    "method": method,
                    "bias": bias,
                    "mae": mae,
                    "rmse": rmse,
                    "rms": rms,
                    "nrmse": nrmse,
                }
            )

    error_values = pd.DataFrame(error_values)

    error_values = pd.DataFrame(error_values)

    # Create ground truth network
    ground_truth_network = create_network_from_correlation_matrix(
        correlation_ground_truth,
        threshold=1e-10,
        remove_isolated=False,
        binary_network=binary_network,
        threshold_mode=threshold_mode,
    )

    # Create networks with different thresholds
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)
    thresholds = sorted(thresholds)
    networks = {}
    empty_networks = {}
    for threshold in thresholds:
        networks[threshold] = {}

        for normalization, corr in correlations.items():
            networks[threshold][normalization] = {}

            for method, corr_matrix in corr.items():
                key = (normalization, method)

                # Reuse empty network
                if key in empty_networks:
                    networks[threshold][normalization][method] = (
                        empty_networks[key]
                    )
                    continue

                network = create_network_from_correlation_matrix(
                    corr_matrix,
                    threshold,
                    binary_network=binary_network,
                    threshold_mode=threshold_mode,
                )

                # Add missing OTUs
                missing_otus = []

                for otu in correlation_ground_truth.columns:
                    if otu not in network.vs["name"]:
                        missing_otus.append(otu)

                network.add_vertices(missing_otus)

                # Reorder vertices to match the ground truth
                new_order = []

                for otu in correlation_ground_truth.columns:
                    index = network.vs.find(name=otu).index
                    new_order.append(index)

                network = network.permute_vertices(new_order)

                # Cache empty network
                if network.ecount() == 0:
                    empty_networks[key] = network

                networks[threshold][normalization][method] = network

    # Find F1, Jaccard, Recall and Precision
    # Compute network reconstruction metrics
    network_metrics = []
    empty_network_metrics = None

    for threshold, normalizations in networks.items():
        for normalization, methods in normalizations.items():
            for method, network in methods.items():
                if network.ecount() == 0:
                    if empty_network_metrics is None:
                        empty_network_metrics = compare_network_edges(
                            network, ground_truth_network
                        )

                    metrics = empty_network_metrics
                else:
                    metrics = compare_network_edges(
                        network, ground_truth_network
                    )

                network_metrics.append(
                    {
                        "threshold": threshold,
                        "normalization": normalization,
                        "method": method,
                        **metrics,
                    }
                )

    network_metrics = pd.DataFrame(network_metrics)

    # Complete network baseline
    density = network_density(ground_truth_network)
    f1_baseline = 2 * density / (1 + density)

    network_metrics["f1_baseline"] = f1_baseline
    network_metrics["delta_f1"] = network_metrics["f1"] - f1_baseline

    # Compare starting communities with observed ones
    communities = {}
    community_metrics = []
    empty_communities = {}

    for threshold, normalizations in networks.items():
        communities[threshold] = {}

        for normalization, methods in normalizations.items():
            communities[threshold][normalization] = {}

            for method, network in methods.items():
                communities[threshold][normalization][method] = {}

                for algorithm in community_algorithms:
                    key = (normalization, method, algorithm)
                    if network.ecount() == 0 and key in empty_communities:
                        partition, metrics = empty_communities[key]
                    else:
                        # Community detection
                        partition = find_communities(
                            network,
                            weight_enabled=not binary_network,
                            algorithm=algorithm,
                        )

                        # Community comparison
                        if partition is None:
                            metrics = {
                                "vi": np.nan,
                                "ari": np.nan,
                                "nmi": np.nan,
                            }
                        else:
                            metrics = compare_communities(
                                observed_community_memberships=partition.membership,
                                ground_truth_community_memberships=true_membership,
                            )
                        # Cache empty network results
                        if network.ecount() == 0:
                            empty_communities[key] = (partition, metrics)

                    communities[threshold][normalization][method][
                        algorithm
                    ] = partition
                    community_metrics.append(
                        {
                            "threshold": threshold,
                            "normalization": normalization,
                            "method": method,
                            "algorithm": algorithm,
                            **metrics,
                        }
                    )

    community_metrics = pd.DataFrame(community_metrics)
    return {
        "correlation_ground_truth": correlation_ground_truth,
        "true_membership": true_membership,
        "absolute_abundances_ground_truth": absolute_abundances_ground_truth,
        "otus_absolute": otus_absolute,
        "otus_relative": otus_relative,
        "otus_clr": otus_clr,
        "correlations": correlations,
        "sparcc_fallback_count": sparcc_corr.attrs["fallback_count"],
        "sparcc_n_iter": sparcc_corr.attrs["n_iter"],
        "n_eff_ground_truth": n_eff_ground_truth,
        "n_eff_observed": n_eff_observed,
        "error_values": error_values,
        "ground_truth_network": ground_truth_network,
        "networks": networks,
        "network_metrics": network_metrics,
        "communities": communities,
        "community_metrics": community_metrics,
    }
