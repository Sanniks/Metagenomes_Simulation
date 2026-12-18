"""Estimate correlation matrices from microbial abundance data."""

import warnings

import numpy as np
import pandas as pd
from pynetcor.cor import corrcoef
from sparcc.SparCC import basic_corr, run_clr

from metagenomes_simulation.normalization import remove_constant_otus


def create_sparcc_correlation_matrix(
    otu_df, threshold=0.1, x_iter=20, n_iter=20, random_seed=None
):
    """Estimate basis correlations using the SparCC algorithm.

    Constant OTUs are removed before estimating correlations. Correlations
    are obtained from sampled Dirichlet fractions and aggregated using the
    element-wise median.

    CLR correlations are used as a fallback when SparCC fails or produces
    correlation coefficients outside the accepted bounds.

    Args:
        otu_df (pd.DataFrame): Sequencing counts with samples as rows and
            OTUs as columns.
        threshold (float): Correlation exclusion threshold.
        x_iter (int): Maximum number of exclusion iterations.
        n_iter (int): Number of independent correlation estimates.
        random_seed (int or None): Random seed for reproducibility.

    Returns:
        pd.DataFrame: Median correlation matrix with retained OTUs as rows
            and columns. The attrs dictionary contains "fallback_count", the
            number of CLR fallbacks, and "n_iter", the number of correlation
            estimates.
    """
    otu_df_processed = remove_constant_otus(otu_df)
    otu_names = otu_df_processed.columns
    counts = otu_df_processed.to_numpy(dtype=np.float64)

    if len(otu_names) < 4:
        raise ValueError("SparCC requires at least four OTUs.")

    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("SparCC requires finite non-negative counts.")

    if not 0 < threshold < 1:
        raise ValueError("Invalid exclusion threshold.")

    if n_iter < 1 or x_iter < 0:
        raise ValueError("Invalid number of iterations.")

    rng = np.random.default_rng(random_seed)

    correlations = []
    fallback_count = 0

    for _ in range(n_iter):
        # Estimate component fractions
        fractions = np.array([rng.dirichlet(row + 1) for row in counts])

        # Estimate basis correlations
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            corr, _ = basic_corr(
                fractions, method="sparcc", th=threshold, x_iter=x_iter
            )

        # Detect fallback to CLR
        fallback = any(
            "Returning clr result" in str(w.message) for w in caught
        )

        # Handle invalid correlations missed by SparCC
        if not np.isfinite(corr).all() or np.any(np.abs(corr) > 1 + 1e-3):
            corr, _ = run_clr(fractions)
            fallback = True

        if fallback:
            fallback_count += 1

        correlations.append(corr)

    # Compute median correlations
    correlation_matrix = np.nanmedian(np.stack(correlations), axis=0)

    result = pd.DataFrame(
        correlation_matrix, index=otu_names, columns=otu_names
    )

    result.attrs["fallback_count"] = fallback_count
    result.attrs["n_iter"] = n_iter

    return result


def create_correlation_matrix(otu_df, correlation_method="Pearson"):
    """Compute a correlation matrix from OTU abundances.

    Constant OTUs are removed before computing correlations. If fewer than
    two OTUs remain, an identity matrix of the corresponding dimension is
    returned.

    Args:
        otu_df (pd.DataFrame): Abundance matrix with samples as rows and
            OTUs as columns.
        correlation_method (str, optional): Correlation method. Supported
            methods are Pearson, Spearman and Kendall. Case insensitive.
            Defaults to "Pearson".

    Returns:
        pd.DataFrame: Correlation matrix of nonconstant OTUs.

    Raises:
        `ValueError`: If the correlation method is not supported.
    """
    correlation_method = correlation_method.casefold()

    if correlation_method not in ("pearson", "spearman", "kendall"):
        raise ValueError("Invalid correlation method.")

    # Remove constant OTUs
    otu_df_processed = remove_constant_otus(otu_df)
    otu_names = otu_df_processed.columns

    # Handle fewer than two OTUs
    if len(otu_names) < 2:
        return pd.DataFrame(
            np.eye(len(otu_names)),
            index=otu_names,
            columns=otu_names,
        )

    # Compute correlation matrix
    correlation_matrix = corrcoef(
        otu_df_processed.to_numpy(dtype=np.float64).T,
        method=correlation_method,
    )
    np.fill_diagonal(correlation_matrix, 1.0)
    return pd.DataFrame(
        correlation_matrix,
        index=otu_names,
        columns=otu_names,
    )


def create_correlation_matrix_all_methods(otu_df):
    """Compute correlation matrices using Pearson, Spearman and Kendall.

    Args:
        otu_df (pd.DataFrame): Abundance matrix with samples as rows and
            OTUs as columns.

    Returns:
        dict[str, pd.DataFrame]: Correlation matrices indexed by correlation
            method ("Pearson", "Spearman", "Kendall").
    """
    correlation_methods = ("Pearson", "Spearman", "Kendall")

    correlation_matrix_dict = {}

    for correlation_method in correlation_methods:
        correlation_matrix_dict[correlation_method] = (
            create_correlation_matrix(
                otu_df,
                correlation_method=correlation_method,
            )
        )

    return correlation_matrix_dict
