# Author: Emrullah Erce Dutkan

"""
Multiple testing correction methods.
"""

from typing import Tuple
import numpy as np


def bonferroni_correction(pvalues: np.ndarray, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bonferroni correction for multiple hypothesis testing.

    Controls family-wise error rate (FWER) by dividing alpha by number of tests.
    Conservative but simple.

    Parameters
    ----------
    pvalues : np.ndarray
        Array of p-values from individual tests.
    alpha : float
        Desired family-wise error rate.

    Returns
    -------
    reject : np.ndarray
        Boolean array indicating which hypotheses to reject.
    adjusted_alpha : np.ndarray
        Adjusted alpha threshold per test.
    """
    n_tests = len(pvalues)
    adjusted_alpha = np.full(n_tests, alpha / n_tests)
    reject = pvalues < adjusted_alpha

    return reject, adjusted_alpha


def benjamini_hochberg_correction(
    pvalues: np.ndarray, alpha: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Benjamini-Hochberg correction for multiple hypothesis testing.

    Controls false discovery rate (FDR). Less conservative than Bonferroni.

    Parameters
    ----------
    pvalues : np.ndarray
        Array of p-values from individual tests.
    alpha : float
        Desired false discovery rate.

    Returns
    -------
    reject : np.ndarray
        Boolean array indicating which hypotheses to reject.
    qvalues : np.ndarray
        Adjusted q-values (FDR-adjusted p-values).
    """
    n_tests = len(pvalues)

    # Sort p-values and keep track of original indices
    sorted_idx = np.argsort(pvalues)
    sorted_pvalues = pvalues[sorted_idx]

    # Compute thresholds: (i/m) * alpha
    thresholds = np.arange(1, n_tests + 1) / n_tests * alpha

    # Find largest i where p[i] <= threshold[i]
    comparisons = sorted_pvalues <= thresholds
    if np.any(comparisons):
        max_idx = np.where(comparisons)[0][-1]
        reject_sorted = np.zeros(n_tests, dtype=bool)
        reject_sorted[: max_idx + 1] = True
    else:
        reject_sorted = np.zeros(n_tests, dtype=bool)

    # Restore original order
    reject = np.zeros(n_tests, dtype=bool)
    reject[sorted_idx] = reject_sorted

    # Compute q-values (adjusted p-values)
    qvalues = np.zeros(n_tests)
    qvalues_sorted = np.minimum.accumulate(
        sorted_pvalues[::-1] * n_tests / np.arange(n_tests, 0, -1)
    )[::-1]
    qvalues_sorted = np.minimum(qvalues_sorted, 1.0)
    qvalues[sorted_idx] = qvalues_sorted

    return reject, qvalues


def apply_correction(
    pvalues: np.ndarray, alpha: float, method: str = "bonferroni"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply multiple testing correction.

    Parameters
    ----------
    pvalues : np.ndarray
        Array of p-values from individual tests.
    alpha : float
        Desired error rate (FWER for Bonferroni, FDR for BH).
    method : str
        Correction method: 'bonferroni', 'bh' (Benjamini-Hochberg), or 'none'.

    Returns
    -------
    reject : np.ndarray
        Boolean array indicating which hypotheses to reject.
    adjusted_values : np.ndarray
        Adjusted alpha (Bonferroni) or q-values (BH) or original alpha (none).
    """
    if method == "bonferroni":
        return bonferroni_correction(pvalues, alpha)
    elif method == "bh":
        return benjamini_hochberg_correction(pvalues, alpha)
    elif method == "none":
        reject = pvalues < alpha
        adjusted_values = np.full(len(pvalues), alpha)
        return reject, adjusted_values
    else:
        raise ValueError(f"Unknown correction method: {method}")
