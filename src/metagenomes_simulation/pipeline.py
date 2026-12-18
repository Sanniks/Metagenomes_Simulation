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
    compare_jaccard_at_equal_densities,
    compare_network_edges,
    compute_network_metrics,
    create_network_from_correlation_matrix,
    network_density,
)
from metagenomes_simulation.normalization import (
    effective_number_of_otus,
    normalize_abundance_all_methods,
    remove_constant_otus,
)
from metagenomes_simulation.raw_processing import (
    group_otu_by_subject,
    select_most_abundant_otus,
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
    sequencing_depth_log_variance=0.0,
):
    """Run the complete simulated metagenomics analysis pipeline.

    This function generate generates a ground-truth correlation matrix using
    a latent factor model, then produces abundances with a fixed number of
    samples. Then it simulates the sequencing of the abundances using a
    Poisson-distributed sequencing depth with optional log-normal
    variability in its rate across samples.

    The function analyzes the sequencing counts using three representations:
    raw counts, relative abundances, and centered log-ratio (CLR)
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
        mean_abundance (float): Mean parameter used to generate the raw
            counts abundance distribution.
        var_abundance (float): Variance parameter used to generate the
            absolute abundance distribution.
        taxa_var_abundance (float): Variance on the log scale used to
            generate differences in median abundance between taxa. Defaults
            to 0.5.
        sequencing_depth (float): Expected sequencing depth per sample.
            Defaults to 1000.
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
        sequencing_depth_log_variance (float): Variance of the
            log-transformed Poisson rate across samples. Defaults to 0.0.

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
    for rng in seed_sequence.spawn(5):
        seeds.append(int(rng.generate_state(1)[0]))

    (
        seed_ground_truth,
        seed_abundances,
        seed_sequencing,
        seed_sparcc,
        seed_communities,
    ) = seeds
    seed_communities = (
        seed_communities % 2**31
    )  # Compatible with leiden library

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
    otus_raw_counts = simulate_sequencing(
        absolute_abundances_ground_truth,
        sequencing_depth=sequencing_depth,
        random_state=seed_sequencing,
        sequencing_depth_log_variance=sequencing_depth_log_variance,
    )

    # Measure effective number of OTUs with Shannon's entropy
    n_eff_ground_truth = effective_number_of_otus(
        absolute_abundances_ground_truth
    )

    n_eff_observed = effective_number_of_otus(otus_raw_counts)

    # Normalize seqeuncing
    normalized = normalize_abundance_all_methods(otus_raw_counts)
    otus_relative = normalized["relative"]
    otus_clr = normalized["clr"]

    # Calculate correlation matrices
    raw_counts_corr = create_correlation_matrix_all_methods(otus_raw_counts)
    relative_corr = create_correlation_matrix_all_methods(otus_relative)
    clr_corr = create_correlation_matrix_all_methods(otus_clr)

    sparcc_corr = create_sparcc_correlation_matrix(
        otus_raw_counts,
        threshold=sparcc_threshold,
        x_iter=sparcc_x_iter,
        n_iter=sparcc_n_iter,
        random_seed=seed_sparcc,
    )
    raw_counts_corr["SparCC"] = sparcc_corr

    correlations = {
        "Raw counts": raw_counts_corr,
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

                corr_matrix = corr_matrix.reindex(
                    index=correlation_ground_truth.index,
                    columns=correlation_ground_truth.columns,
                    fill_value=0,
                )

                network = create_network_from_correlation_matrix(
                    corr_matrix,
                    threshold,
                    binary_network=binary_network,
                    threshold_mode=threshold_mode,
                    remove_isolated=False,
                )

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
                            random_seed=seed_communities,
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
        "otus_raw_counts": otus_raw_counts,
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


def analyze_metagenomes_pipeline(
    otu_df,
    meta_df,
    subject=None,
    n_otu=100,
    thresholds=None,
    threshold_mode="positive",
    binary_network=True,
    densities=None,
    reference="SparCC",
    algorithm="louvain",
    random_seed=None,
):
    """Run the metagenomics analysis pipeline on real sequencing data.

    The function selects a subject from the dataset and filters the OTUs
    based on their abundance. Correlations are estimated using different
    normalization and correlation methods.

    Correlation matrices, networks and community partitions are compared to
    investigate the effects of normalization and correlation estimation on
    the reconstructed microbial networks.

    Networks are compared at equal thresholds and equal densities using the
    Jaccard index. Community partitions are compared using the Adjusted Rand
    Index (ARI).

    Args:
        otu_df (pd.DataFrame): OTU abundance matrix with samples as rows and
            OTUs as columns.
        meta_df (pd.DataFrame): Metadata associated with each sample.
        subject (str or None): Subject to analyze. If None, the subject with
            the largest number of samples is selected.
        n_otu (int or str): Number of most abundant OTUs to retain. Use
            "all" to retain all OTUs. Defaults to 100.
        thresholds (array-like or None): Correlation thresholds used to
            reconstruct networks. Defaults to 99 equally spaced values
            between 0.01 and 0.99.
        threshold_mode (str): Select positive, negative, or absolute
            correlations. Defaults to "positive".
        binary_network (bool): Use unit weights for retained edges if True,
            or keep their signed correlations if False. Defaults to True.
        densities (array-like or None): Network densities used to compare
            networks with the same number of edges. Defaults to 30 equally
            spaced values between 0.01 and 0.30.
        reference (str): Reference correlation method used to compare
            networks and communities. Defaults to "SparCC".
        algorithm (str): Community detection algorithm. Defaults to
            "louvain".
        random_seed (int or None): Random seed used for SparCC correlation
            estimation. Defaults to None.

    Raises:
        `ValueError`: If fewer than two common OTUs are available or the
                reference correlation method is unknown.

    Returns:
        dict: Results of the analysis, including the selected subject,
            filtered abundances, sequencing depths, effective number of
            OTUs, correlation matrices, correlation statistics, pairwise
            RMSE, network metrics, Jaccard indices and community comparison
            metrics.
    """
    seed_sequence = np.random.SeedSequence(random_seed)
    seeds = []
    for rng in seed_sequence.spawn(2):
        seeds.append(int(rng.generate_state(1)[0]))

    seed_sparcc, seed_communities = seeds
    seed_communities = (
        seed_communities % 2**31
    )  # Compatible with leiden library

    rng = np.random.default_rng(random_seed)
    seed_communities = int(
        rng.integers(0, 2**31)
    )  # Compatible with leiden library
    # =========================================================================
    # Initialize parameters
    # =========================================================================

    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    if densities is None:
        densities = np.linspace(0.01, 0.30, 30)

    # =========================================================================
    # Prepare subject data
    # =========================================================================

    otu_by_subject = group_otu_by_subject(otu_df, meta_df)

    # Select the subject with the largest number of samples
    if subject is None:
        max_samples = -1

        for subject_id, otu_data in otu_by_subject.items():
            n_samples = len(otu_data)

            if n_samples > max_samples:
                max_samples = n_samples
                subject = subject_id

    otu_subject = otu_by_subject[subject].copy()
    sequencing_depth = otu_subject.sum(axis=1)

    otu_subject = select_most_abundant_otus(otu_subject, n_otu)

    otu_subject = remove_constant_otus(otu_subject)
    otu_subject = otu_subject.loc[otu_subject.sum(axis=1) > 0]

    # =========================================================================
    # Normalize abundances
    # =========================================================================

    normalized = normalize_abundance_all_methods(otu_subject)

    abundances = {
        "Raw counts": otu_subject,
        "Relative": normalized["relative"],
        "CLR": normalized["clr"],
    }

    n_eff = effective_number_of_otus(otu_subject)

    # =========================================================================
    # Calculate correlation matrices
    # =========================================================================

    correlations = {}

    for normalization, data in abundances.items():
        correlations[normalization] = create_correlation_matrix_all_methods(
            data
        )

    correlations["Raw counts"]["SparCC"] = create_sparcc_correlation_matrix(
        otu_subject,
        random_seed=seed_sparcc,
    )

    # Flatten correlation dictionary
    matrices = {}

    for normalization, methods in correlations.items():
        for method, matrix in methods.items():
            if method == "SparCC":
                matrices["SparCC"] = matrix
            else:
                matrices[f"{normalization} - {method}"] = matrix

    # Select common OTUs
    common_otus = otu_subject.columns

    # Find common OTUs, as normalization
    # may introduce constant taxa
    for matrix in matrices.values():
        common_otus = common_otus.intersection(matrix.columns)

    if len(common_otus) < 2:
        raise ValueError("Not enough common OTUs.")

    # Align all correlation matrices to the
    # same set and order of OTUs
    for name, matrix in matrices.items():
        matrices[name] = matrix.loc[common_otus, common_otus]

    # Extract upper triangular correlations
    indices = np.triu_indices(len(common_otus), k=1)

    # Extract the upper triangular correlation
    # coefficients from each matrix
    vectors = {}

    for name, matrix in matrices.items():
        matrix_np = matrix.to_numpy()
        vectors[name] = matrix_np[indices]

    names = list(matrices)
    if reference not in names:
        raise ValueError("Unknown reference method.")
    # =========================================================================
    # Compare correlation matrices
    # =========================================================================

    rmse_matrix = pd.DataFrame(index=names, columns=names, dtype=float)

    correlation_statistics = []

    for name_a in names:

        values = vectors[name_a]

        correlation_statistics.append(
            {
                "method": name_a,
                "mean": np.mean(values),
                "std": np.std(values),
                "negative_fraction": np.mean(values < 0),
            }
        )

        for name_b in names:

            difference = values - vectors[name_b]

            rmse_matrix.loc[name_a, name_b] = np.sqrt(np.mean(difference**2))

    correlation_statistics = pd.DataFrame(correlation_statistics).set_index(
        "method"
    )

    # =========================================================================
    # Reconstruct networks and detect communities
    # =========================================================================

    networks = {}
    communities = {}
    network_metrics = []

    for name, matrix in matrices.items():

        networks[name] = {}
        communities[name] = {}

        for threshold in thresholds:

            network = create_network_from_correlation_matrix(
                matrix,
                threshold=threshold,
                binary_network=binary_network,
                remove_isolated=False,
                threshold_mode=threshold_mode,
            )

            partition = find_communities(
                network,
                algorithm=algorithm,
                weight_enabled=not binary_network,
                random_seed=seed_communities,
            )

            networks[name][threshold] = network
            communities[name][threshold] = partition

            metrics = compute_network_metrics(
                network,
                communities=partition,
                algorithm=algorithm,
                weight_enabled=not binary_network,
            )

            network_metrics.append(
                {
                    "method": name,
                    "threshold": threshold,
                    "density": metrics["density"],
                    "average_clustering": metrics["average_clustering"],
                    "giant_component_fraction": metrics[
                        "giant_component_fraction"
                    ],
                    "modularity": metrics["modularity"],
                }
            )

    network_metrics = pd.DataFrame(network_metrics)

    # =========================================================================
    # Compare networks and communities at equal thresholds
    # =========================================================================

    jaccard_results = []
    ari_results = []

    for threshold in thresholds:

        reference_network = networks[reference][threshold]
        reference_partition = communities[reference][threshold]

        for name in names:

            network = networks[name][threshold]
            partition = communities[name][threshold]

            # Compare network edges
            if network.ecount() == 0 and reference_network.ecount() == 0:
                jaccard = np.nan
            else:
                jaccard = compare_network_edges(network, reference_network)[
                    "jaccard"
                ]

            jaccard_results.append(
                {
                    "method": name,
                    "threshold": threshold,
                    "jaccard": jaccard,
                }
            )

            # Compare community partitions
            if partition is None or reference_partition is None:
                ari = np.nan
            else:
                metrics = compare_communities(
                    partition.membership,
                    reference_partition.membership,
                )

                ari = metrics["ari"]

            ari_results.append(
                {
                    "method": name,
                    "threshold": threshold,
                    "ari": ari,
                }
            )

    jaccard_results = pd.DataFrame(jaccard_results)
    ari_results = pd.DataFrame(ari_results)

    # =========================================================================
    # Compare network at equal densities
    # =========================================================================

    density_jaccard = compare_jaccard_at_equal_densities(
        correlation_vectors=vectors,
        densities=densities,
        reference_method=reference,
        n_otus=len(common_otus),
        threshold_mode=threshold_mode,
    )
    # =========================================================================
    # Return analysis results
    # =========================================================================

    return {
        "subject": subject,
        "otu_subject": otu_subject,
        "sequencing_depth": sequencing_depth,
        "n_eff": n_eff,
        "matrices": matrices,
        "networks": networks,
        "vectors": vectors,
        "correlation_statistics": correlation_statistics,
        "pairwise_rmse": rmse_matrix,
        "network_metrics": network_metrics,
        "jaccard_metrics": jaccard_results,
        "density_jaccard": density_jaccard,
        "community_metrics": ari_results,
    }
