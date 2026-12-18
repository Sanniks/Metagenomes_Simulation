"""Generate synthetic correlation matrices and metagenomic abundances."""

import numpy as np
import pandas as pd

from metagenomes_simulation.normalization import (
    absolute_to_relative_abundance,
)


def create_block_correlation(
    block_sizes=(15, 20, 15),
    within_correlation=0.5,
    between_correlation=0.1,
):
    """Create a correlation DataFrame used to simulate metagenomic abundances.

    It creates a block matrix made from the argument blocks.

    On the diagonal, every element is 1. In the blocks, the value of every
    element is "within_correlation" Outside the blocks, the value of every
    element is "between_correlation"

    Args:
        block_sizes (list[int]): Number of taxa in each community. Default
            (15, 20, 15).
        within_correlation (float): Correlation between taxa in the same
            community. Default 0.5.
        between_correlation (float): Correlation between taxa in different
            communities. Default 0.1

    Raises:
        `ValueError`: Raises error if a correlation is over 1 or under 0, if
                block_sizes is empty or contains non-positive integers.

    Returns:
        pd.DataFrame: Block correlation matrix with OTUs in rows and
            columns.
    """
    # between_correlation and within_correlation check
    if not 0 <= between_correlation <= within_correlation <= 1:
        raise ValueError(
            "correlations must be between 0 and 1 and 'between_correlation'"
            " must be lower than 'within_correlation'"
        )

    # block_sizes check
    if not isinstance(block_sizes, (list, tuple)) or len(block_sizes) == 0:
        raise ValueError("block_sizes must be a non-empty list.")
    if any(not isinstance(size, int) or size <= 0 for size in block_sizes):
        raise ValueError("block_sizes must contain positive integers.")

    # Create matrix of correlations between communities
    total_taxa = sum(block_sizes)
    correlation_matrix = np.full((total_taxa, total_taxa), between_correlation)

    # Create correlation blocks within communities
    start = 0
    for block_size in block_sizes:
        end = start + block_size
        correlation_matrix[start:end, start:end] = within_correlation
        start = end

    # Insert 1 to every diagonal element
    np.fill_diagonal(correlation_matrix, 1)

    otu_names = [f"OTU_{i + 1}" for i in range(total_taxa)]

    correlation_matrix_df = pd.DataFrame(
        correlation_matrix,
        index=otu_names,
        columns=otu_names,
    )

    return correlation_matrix_df


def create_sparse_correlation(
    n_taxa=100,
    density=0.05,
    correlation_range=(0.2, 0.6),
    negative_fraction=0.2,
    random_state=None,
):
    """Create a sparse positive definite correlation matrix.

    Off-diagonal correlation coefficients are rescaled when necessary to
    ensure positive definiteness.

    Args:
        n_taxa (int): Number of taxa. Default 100.
        density (float): Fraction of possible edges to create. Default 0.05.
        correlation_range (tuple[float, float]): Range from which
            correlation magnitudes are initially sampled, before rescaling.
            Defaults to (0.2, 0.6).
        negative_fraction (float): Fraction of edges with a negative weight.
            Default 0.2.
        random_state (int, optional): Seed used for reproducible random
            generation. If None, fresh entropy is used. Default None.

    Raises:
        `ValueError`: Raises error if n_taxa is not a positive integer, if
                density or negative_fraction is not between 0 and 1, if
                correlation_range is invalid and if random_state is not an
                integer or None

    Returns:
        pd.DataFrame: Sparse positive definite correlation matrix with OTUs
            in rows and columns.
    """
    # n_taxa check
    if not isinstance(n_taxa, int) or n_taxa <= 0:
        raise ValueError("n_taxa must be a positive integer.")

    # density check
    if not isinstance(density, (int, float)) or not 0 <= density <= 1:
        raise ValueError("density must be between 0 and 1.")

    # correlation_range check
    if (
        not isinstance(correlation_range, (list, tuple))
        or len(correlation_range) != 2
        or not isinstance(correlation_range[0], (int, float))
        or not isinstance(correlation_range[1], (int, float))
        or not 0 <= correlation_range[0] <= correlation_range[1] < 1
    ):
        raise ValueError(
            " correlation_range must contain two ordered values"
            " between 0 inclusive and 1 exclusive. Correlation = 1"
            " means that two taxa are perfectly linearly dependent"
            " and it reduces the dimension of the correlation matrix"
        )

    # negative_fraction check
    if (
        not isinstance(negative_fraction, (int, float))
        or not 0 <= negative_fraction <= 1
    ):
        raise ValueError("negative_fraction must be between 0 and 1.")

    # random_state check
    if random_state is not None and not isinstance(random_state, int):
        raise ValueError("random_state must be an integer or None.")

    rng = np.random.default_rng(random_state)
    correlation_matrix = np.eye(n_taxa)

    # Choose random edges
    rows, columns = np.triu_indices(n_taxa, k=1)
    n_edges = round(density * len(rows))
    selected = rng.choice(len(rows), size=n_edges, replace=False)

    # Assign positive and negative weights
    weights = rng.uniform(
        correlation_range[0], correlation_range[1], size=n_edges
    )
    n_negative = round(negative_fraction * n_edges)
    if n_negative != 0:
        negative_edges = rng.choice(n_edges, size=n_negative, replace=False)
        weights[negative_edges] *= -1

    correlation_matrix[rows[selected], columns[selected]] = weights
    correlation_matrix[columns[selected], rows[selected]] = weights

    # Scale off-diagonal values to obtain a
    #  positive definite correlation matrix.
    off_diagonal = correlation_matrix - np.eye(n_taxa)
    minimum_eigenvalue = np.linalg.eigvalsh(off_diagonal).min()
    epsilon = 1e-6
    if minimum_eigenvalue < -(1 - epsilon):
        scale = (1 - epsilon) / abs(minimum_eigenvalue)
        correlation_matrix = np.eye(n_taxa) + scale * off_diagonal

    otu_names = [f"OTU{i + 1}" for i in range(n_taxa)]

    correlation_matrix_df = pd.DataFrame(
        correlation_matrix,
        index=otu_names,
        columns=otu_names,
    )

    return correlation_matrix_df


def create_sparse_block_correlation(
    block_sizes=(15, 20),
    within_density=0.5,
    between_density=0.02,
    correlation_range=(0.2, 0.6),
    random_state=None,
):
    """Create a sparse positive semidefinite block correlation matrix.

    Edges are sampled using different probabilities within and between
    communities. The function also returns the community of each OTU. Off-
    diagonal correlation coefficients are rescaled when necessary to ensure
    that the correlation matrix is positive definite.

    Args:
        block_sizes (list[int]): Number of taxa in each community. Defaults
            to (15, 20).
        within_density (float): Probability of creating an edge between taxa
            belonging to the same community. Defaults to 0.5.
        between_density (float): Probability of creating an edge between
            taxa belonging to different communities. Defaults to 0.02.
        correlation_range (tuple[float, float]): Range from which nonzero
            correlation coefficients are initially sampled, before
            rescaling. Defaults to (0.2, 0.6).
        random_state (int, optional): Seed used for reproducible random
            generation. If None, fresh entropy is used. Defaults to None.

    Raises:
        `ValueError`: If block_sizes, within_density, between_density,
                correlation_range or random_state are invalid.

    Returns:
        tuple[pd.DataFrame, np.ndarray]: Correlation matrix and community
            membership of each OTU.
    """
    # between_density and within_density check
    if not 0 <= between_density <= within_density <= 1:
        raise ValueError(
            "correlations must be between 0 and 1 and 'between_density'"
            " must be lower than 'within_density'"
        )

        # correlation_range check
    if (
        not isinstance(correlation_range, (list, tuple))
        or len(correlation_range) != 2
        or not isinstance(correlation_range[0], (int, float))
        or not isinstance(correlation_range[1], (int, float))
        or not 0 <= correlation_range[0] <= correlation_range[1] < 1
    ):
        raise ValueError(
            " correlation_range must contain two ordered values"
            " between 0 inclusive and 1 exclusive. Correlation = 1"
            " means that two taxa are perfectly linearly dependent"
            " and it reduces the dimension of the correlation matrix"
        )

    # block_sizes check
    if not isinstance(block_sizes, (list, tuple)) or len(block_sizes) == 0:
        raise ValueError("block_sizes must be a non-empty list.")
    if any(not isinstance(size, int) or size <= 0 for size in block_sizes):
        raise ValueError("block_sizes must contain positive integers.")

    # random_state check
    if random_state is not None and not isinstance(random_state, int):
        raise ValueError("random_state must be an integer or None.")

    rng = np.random.default_rng(random_state)

    correlation_memberships = np.repeat(
        np.arange(len(block_sizes)), block_sizes
    )

    n_taxa = sum(block_sizes)
    correlation_matrix = np.eye(n_taxa)

    for i in range(n_taxa):
        for j in range(i + 1, n_taxa):
            same_community = (
                correlation_memberships[i] == correlation_memberships[j]
            )

            if same_community:
                edge_probability = within_density
            else:
                edge_probability = between_density

            if rng.random() < edge_probability:
                weight = rng.uniform(
                    correlation_range[0], correlation_range[1]
                )
                correlation_matrix[i, j] = weight
                correlation_matrix[j, i] = weight

    # Scale off-diagonal values to obtain a
    #  positive definite correlation matrix.
    off_diagonal = correlation_matrix - np.eye(n_taxa)
    minimum_eigenvalue = np.linalg.eigvalsh(off_diagonal).min()
    epsilon = 1e-6
    if minimum_eigenvalue < -(1 - epsilon):
        scale = (1 - epsilon) / abs(minimum_eigenvalue)
        correlation_matrix = np.eye(n_taxa) + scale * off_diagonal

    otu_names = [f"OTU_{i + 1}" for i in range(n_taxa)]
    correlation_matrix_df = pd.DataFrame(
        correlation_matrix,
        index=otu_names,
        columns=otu_names,
    )
    return correlation_matrix_df, correlation_memberships


def create_latent_factor_correlation(
    community_blocks,
    n_factors=5,
    within_factor_density=0.3,
    between_factor_density=0.02,
    between_factor_strength=0.3,
    factor_strength_range=(0.5, 0.9),
    negative_fraction=0.0,
    ensure_internal_factor=True,
    random_seed=None,
):
    """Generate a correlation matrix using a latent factor model.

    The correlation matrix is constructed as C = L @ L.T + D, where L is the
    factor loading matrix and D is the diagonal matrix of independent
    residual variances.

    The resulting correlation matrix has a unit diagonal and is positive
    definite by construction, provided that the variance explained by the
    latent factors is strictly smaller than one.

    Args:
        community_blocks (list of int): Number of OTUs in each community.
        n_factors (int, optional): Number of latent factors per community.
            Defaults to 5.
        within_factor_density (float, optional): Probability of assigning an
            internal factor to an OTU. Defaults to 0.3.
        between_factor_density (float, optional): Probability of assigning
            an external factor to an OTU. Defaults to 0.02.
        between_factor_strength (float, optional): Relative strength of
            external factors compared to internal factors before
            normalization. Defaults to 0.3.
        factor_strength_range (tuple, optional): Range of the fraction of
            variance explained by latent factors. Values must belong to [0,
            1). Defaults to (0.5, 0.9).
        negative_fraction (float, optional): Probability of assigning a
            negative coefficient to a latent factor. Defaults to 0.0.
        ensure_internal_factor (bool, optional): Ensure that each OTU is
            assigned at least one factor from its own community. Defaults to
            True.
        random_seed (int or None, optional): Random seed for
            reproducibility. Defaults to None.

    Returns:
        tuple[pd.DataFrame, np.ndarray]: Correlation matrix with OTUs as
            rows and columns, and community membership of each OTU.
    """
    # Validate input parameters
    if len(community_blocks) == 0:
        raise ValueError("At least one community is required.")

    if any(n <= 0 for n in community_blocks):
        raise ValueError("Community sizes must be positive.")

    if n_factors < 1:
        raise ValueError("n_factors must be positive.")

    if not 0 <= within_factor_density <= 1:
        raise ValueError("within_factor_density must be between 0 and 1.")

    if not 0 <= between_factor_density <= 1:
        raise ValueError("between_factor_density must be between 0 and 1.")

    if not 0 <= between_factor_strength <= 1:
        raise ValueError("between_factor_strength must be between 0 and 1.")

    if not 0 <= negative_fraction <= 1:
        raise ValueError("negative_fraction must be between 0 and 1.")

    if not 0 <= factor_strength_range[0] <= factor_strength_range[1] < 1:
        raise ValueError("Invalid factor_strength_range.")

    rng = np.random.default_rng(random_seed)

    n_otu = sum(community_blocks)
    n_communities = len(community_blocks)

    membership = np.repeat(np.arange(n_communities), community_blocks)

    L = np.zeros((n_otu, n_communities * n_factors))  # noqa: N806

    for i in range(n_otu):
        for community in range(n_communities):
            # Select factor density and strength
            if membership[i] == community:
                density = within_factor_density
                strength = 1.0
            else:
                density = between_factor_density
                strength = between_factor_strength

            # Assign latent factors
            for j in range(n_factors):
                if rng.random() < density:
                    loading = rng.uniform(0.5, 1) * strength

                    if rng.random() < negative_fraction:
                        loading = -loading

                    L[i, community * n_factors + j] = loading

        # Ensure at least one factor from the assigned community
        community = membership[i]

        start = community * n_factors
        end = start + n_factors

        if ensure_internal_factor and not np.any(L[i, start:end]):
            j = rng.integers(start, end)

            loading = rng.uniform(0.5, 1)

            if rng.random() < negative_fraction:
                loading = -loading

            L[i, j] = loading

        # Control the explained variance
        norm = np.linalg.norm(L[i])

        if norm > 0:
            factor_strength = rng.uniform(*factor_strength_range)

            L[i] = L[i] / norm * np.sqrt(factor_strength)

    # Independent variance
    D = np.diag(1 - np.sum(L**2, axis=1))  # noqa: N806

    # Correlation matrix
    C = L @ L.T + D  # noqa: N806
    # Create correlation DataFrame
    otu_names = [f"OTU_{i + 1}" for i in range(n_otu)]

    correlation_matrix_df = pd.DataFrame(C, index=otu_names, columns=otu_names)

    return correlation_matrix_df, membership


def simulate_absolute_abundances_ground_truth(
    correlation_matrix,
    n_sample=10,
    mean_abundance=1e3,
    var_abundance=1,
    taxa_var_abundance=0.5,
    random_state=None,
):
    """Simulate multivariate log-normal absolute abundances.

    The function first generates a fixed median abundance for each taxon
    from a log-normal distribution:

    M_i ~ LogNormal(log(mean_abundance), taxa_var_abundance)

    Where M_i is the baseline abundance of each taxon. taxa_var_abundance
    controls how different is the baseline abundance between different
    taxon.

    Z ~ N(log(M), var_abundance * correlation_matrix)

    Z is the vector of log-abundances. It then transforms every value with
    the exponential function:

    X = exp(Z)

    The first log-normal distribution assigns each taxon a fixed median
    abundance M_i, so some taxa remain systematically more abundant than
    others across all samples, to follow real data behaviour. Setting
    taxa_var_abundance to zero assigns mean_abundance as the median of every
    taxon.

    X follows a multivariate log-normal distribution and contains continuous
    positive abundances. The input correlation dataframe describes the
    dependence between taxa on the normal scale, while var_abundance
    controls the variation of each taxon between samples around its fixed
    median.

    Args:
        correlation_matrix (pd.DataFrame): Correlation matrix with the same
            OTU names in its index and columns.
        n_sample (int): Number of samples to generate.
        mean_abundance (float): Median abundance around which taxon medians
            are generated.
        var_abundance (float): Variance on the latent normal scale.
        random_state (int, optional): Seed used for reproducible random
            generation. If None, fresh entropy is used. Default None.
        taxa_var_abundance (float): Variance on the log scale used to
            generate stable differences in median abundance between taxa.
            Default 0.5.
        ValueError: If correlation_matrix is not a square, symmetric,
            positive semidefinite DataFrame with unit diagonal.

    Returns:
        pd.DataFrame: Float abundance matrix with samples in rows and OTUs
            in columns.
    """
    # correlation_matrix check
    if not isinstance(correlation_matrix, pd.DataFrame):
        raise ValueError("correlation_matrix must be a pandas DataFrame.")
    if (
        correlation_matrix.empty
        or correlation_matrix.shape[0] != correlation_matrix.shape[1]
    ):
        raise ValueError("correlation_matrix must be a square matrix.")
    if not np.allclose(
        correlation_matrix.to_numpy(), correlation_matrix.to_numpy().T
    ):
        raise ValueError("correlation_matrix must be symmetric.")
    if not np.allclose(np.diag(correlation_matrix.to_numpy()), 1):
        raise ValueError("correlation_matrix must have a unit diagonal.")
    eigenvalues = np.linalg.eigvalsh(correlation_matrix.to_numpy())
    if not np.all(eigenvalues >= -1e-12):
        raise ValueError("correlation_matrix must be positive semidefinite.")

    # n_sample check
    if not isinstance(n_sample, int) or n_sample <= 0:
        raise ValueError("n_sample must be a positive integer.")

    # mean_abundance check
    if not isinstance(mean_abundance, (int, float)) or mean_abundance <= 0:
        raise ValueError("mean_abundance must be positive.")

    # var_abundance check
    if not isinstance(var_abundance, (int, float)) or var_abundance < 0:
        raise ValueError("var_abundance must be non-negative.")

    # taxa_var_abundance check
    if (
        not isinstance(taxa_var_abundance, (int, float))
        or taxa_var_abundance < 0
    ):
        raise ValueError("taxa_var_abundance must be non-negative.")

    # random_state check
    if random_state is not None and not isinstance(random_state, int):
        raise ValueError("random_state must be an integer or None.")

    rng = np.random.default_rng(random_state)

    n_taxa = correlation_matrix.shape[0]
    correlation_values = correlation_matrix.to_numpy()

    # Using the correlation coefficient we find
    # the covariance between taxa
    covariance_matrix = correlation_values * var_abundance

    # Create baseline abundances
    if taxa_var_abundance == 0:
        taxa_medians = np.full(n_taxa, mean_abundance)
    else:
        taxa_medians = rng.lognormal(
            mean=np.log(mean_abundance),
            sigma=np.sqrt(taxa_var_abundance),
            size=n_taxa,
        )
    baseline_abundances = np.log(taxa_medians)

    # Create taxa abundances
    if var_abundance == 0:
        latent_abundances = np.tile(baseline_abundances, (n_sample, 1))
    else:
        latent_abundances = rng.multivariate_normal(
            baseline_abundances, covariance_matrix, size=n_sample
        )
    sample_names = [f"Sample{i}" for i in range(n_sample)]

    correlation_matrix_df = pd.DataFrame(
        np.exp(latent_abundances),
        index=sample_names,
        columns=correlation_matrix.columns,
    )
    return correlation_matrix_df


def simulate_sequencing(
    abundance_matrix,
    sequencing_depth=1000,
    random_state=None,
    sequencing_depth_log_variance=0.0,
):
    """Simulate sequencing counts from an absolute abundance matrix.

    Convert absolute abundances into relative abundances and simulate
    sequencing counts for each sample using a multinomial distribution.

    The sequencing depth of each sample is drawn from a Poisson
    distribution. Its rate can vary across samples according to a log-normal
    distribution, while preserving the expected sequencing depth.

    When sequencing_depth_log_variance is zero, all samples share the same
    Poisson rate.

    Args:
        abundance_matrix (pd.DataFrame): Absolute abundances with samples in
            rows and taxa in columns. Values must be non-negative, with a
            positive total abundance for each sample.
        sequencing_depth (int): Mean sequencing depth per sample. Defaults
            to 1000.
        random_state (int or None): Random seed for reproducibility.
            Defaults to None.
        sequencing_depth_log_variance (float): Variance of the
            log-transformed Poisson rate across samples. Defaults to 0.0.

    Returns:
        pd.DataFrame: Integer sequencing counts with samples in rows and
            OTUs in columns.
    """
    if not isinstance(abundance_matrix, pd.DataFrame):
        raise ValueError("abundance_matrix must be a pandas DataFrame.")
    if abundance_matrix.empty:
        raise ValueError("abundance_matrix must be a non-empty DataFrame.")
    if not np.isfinite(abundance_matrix.to_numpy()).all():
        raise ValueError("abundance_matrix must contain finite values.")
    if np.any(abundance_matrix.to_numpy() < 0):
        raise ValueError("abundance_matrix cannot contain negative values.")
    if np.any(abundance_matrix.sum(axis=1) <= 0):
        raise ValueError("Each sample must have positive total abundance.")

    if (
        not isinstance(sequencing_depth, (int, float))
        or not np.isfinite(sequencing_depth)
        or sequencing_depth <= 0
    ):
        raise ValueError("sequencing_depth must be a positive integer.")

    if (
        not isinstance(sequencing_depth_log_variance, (int, float))
        or not np.isfinite(sequencing_depth_log_variance)
        or sequencing_depth_log_variance < 0
    ):
        raise ValueError(
            "sequencing_depth_log_variance must be finite and non-negative."
        )
    if random_state is not None and not isinstance(random_state, int):
        raise ValueError("random_state must be an integer or None.")

    rng = np.random.default_rng(random_state)

    n_sample = abundance_matrix.shape[0]

    if sequencing_depth_log_variance == 0:
        depths = rng.poisson(lam=sequencing_depth, size=n_sample)
    else:
        mean_depths = rng.lognormal(
            mean=np.log(sequencing_depth) - sequencing_depth_log_variance / 2,
            sigma=np.sqrt(sequencing_depth_log_variance),
            size=n_sample,
        )

        depths = rng.poisson(lam=mean_depths)

    relative_abundance_matrix = absolute_to_relative_abundance(
        abundance_matrix
    )

    relative_values = relative_abundance_matrix.to_numpy()

    sequencing_counts = []

    for depth, sample_probabilities in zip(
        depths, relative_values, strict=True
    ):
        counts = rng.multinomial(depth, sample_probabilities)
        sequencing_counts.append(counts)

    sequencing_counts = np.array(sequencing_counts)

    sequencing_df = pd.DataFrame(
        sequencing_counts,
        index=relative_abundance_matrix.index,
        columns=relative_abundance_matrix.columns,
    )

    return sequencing_df


def generate_gaussian_noise(otu_df, mean=0, std=1, seed=None, relative=False):
    """Add Gaussian noise to an OTU dataframe.

    Negative values are clipped to zero. If relative is True, each row is
    normalized so that its total abundance is equal to 1.

    Args:
        otu_df (pd.DataFrame): OTU abundance dataframe.
        mean (float, optional): Mean of the Gaussian noise. Defaults to 0.
        std (float, optional): Standard deviation of the Gaussian noise.
            Defaults to 1.
        seed (int, optional): Seed for reproducible random noise. Defaults
            to None.
        relative (bool, optional): If True, convert noisy abundances to
            relative abundances. Defaults to False.

    Returns:
        pd.DataFrame: OTU dataframe with added Gaussian noise.
    """
    rng = np.random.default_rng(seed)

    noise = rng.normal(mean, std, otu_df.shape)
    otu_noise = otu_df + noise
    otu_noise = otu_noise.clip(lower=0)

    if relative:
        otu_noise = absolute_to_relative_abundance(otu_noise)
    return otu_noise
