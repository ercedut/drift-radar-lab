# Author: Emrullah Erce Dutkan

"""
Threshold calibration via permutation and null simulation.
"""

from typing import Callable, Dict, Any
import numpy as np


class PermutationCalibrator:
    """
    Calibrate thresholds for multivariate drift detectors using permutation tests.

    Suitable for MMD and embedding drift where we compute a test statistic
    on pooled then permuted samples.
    """

    def __init__(self, n_permutations: int = 500, random_state: int = 42):
        """
        Initialize permutation calibrator.

        Parameters
        ----------
        n_permutations : int
            Number of permutations for null distribution.
        random_state : int
            Random seed for reproducibility.
        """
        self.n_permutations = n_permutations
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)

    def calibrate(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        score_fn: Callable[[np.ndarray, np.ndarray], float],
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Calibrate threshold using permutation test.

        Parameters
        ----------
        reference : np.ndarray
            Reference window.
        current : np.ndarray
            Current window.
        score_fn : callable
            Function that takes (X, Y) and returns a drift score.
        alpha : float
            Significance level (e.g., 0.05 for 95th percentile).

        Returns
        -------
        result : dict
            Dictionary containing:
            - threshold: calibrated threshold
            - null_distribution: array of null scores
            - observed_score: actual score on original data
        """
        # Pool samples
        pooled = np.vstack([reference, current])
        n_ref = len(reference)
        n_total = len(pooled)

        # Compute observed score
        observed_score = score_fn(reference, current)

        # Permutation test
        null_scores = np.zeros(self.n_permutations)

        for i in range(self.n_permutations):
            # Shuffle pooled data
            perm_idx = self.rng.permutation(n_total)
            perm_ref = pooled[perm_idx[:n_ref]]
            perm_curr = pooled[perm_idx[n_ref:]]

            # Compute score under null
            null_scores[i] = score_fn(perm_ref, perm_curr)

        # Threshold is (1 - alpha) quantile of null distribution
        threshold = np.percentile(null_scores, 100 * (1 - alpha))

        return {
            "threshold": float(threshold),
            "null_distribution": null_scores,
            "observed_score": float(observed_score),
        }


class NullSimulationCalibrator:
    """
    Calibrate thresholds for univariate detectors using null simulation.

    Generates multiple pairs of samples from the reference distribution and
    computes the distribution of maximum statistics across features.
    """

    def __init__(self, n_simulations: int = 500, random_state: int = 42):
        """
        Initialize null simulation calibrator.

        Parameters
        ----------
        n_simulations : int
            Number of null simulations.
        random_state : int
            Random seed for reproducibility.
        """
        self.n_simulations = n_simulations
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)

    def calibrate_ks(
        self,
        reference: np.ndarray,
        window_size: int,
        alpha: float = 0.05,
        correction: str = "bonferroni",
    ) -> Dict[str, Any]:
        """
        Calibrate threshold for KS test using null simulation.

        Parameters
        ----------
        reference : np.ndarray
            Reference data of shape (n_samples, n_features).
        window_size : int
            Size of windows to simulate.
        alpha : float
            Target significance level.
        correction : str
            Multiple testing correction method.

        Returns
        -------
        result : dict
            Dictionary containing:
            - threshold: calibrated threshold for max statistic
            - null_max_statistics: array of max statistics under null
        """
        from scipy.stats import ks_2samp

        n_features = reference.shape[1]
        null_max_stats = np.zeros(self.n_simulations)

        for i in range(self.n_simulations):
            # Sample two windows from reference
            idx1 = self.rng.choice(len(reference), size=window_size, replace=True)
            idx2 = self.rng.choice(len(reference), size=window_size, replace=True)

            window1 = reference[idx1]
            window2 = reference[idx2]

            # Compute KS statistics for all features
            stats = np.zeros(n_features)
            for j in range(n_features):
                stat, _ = ks_2samp(window1[:, j], window2[:, j])
                stats[j] = stat

            # Record max statistic
            null_max_stats[i] = np.max(stats)

        # Determine threshold based on correction method
        if correction == "bonferroni":
            # Control FWER
            threshold = np.percentile(null_max_stats, 100 * (1 - alpha))
        elif correction == "bh":
            # For BH, use a more lenient threshold (approximate)
            threshold = np.percentile(null_max_stats, 100 * (1 - alpha * n_features))
        else:
            # No correction
            threshold = np.percentile(null_max_stats, 100 * (1 - alpha))

        return {
            "threshold": float(threshold),
            "null_max_statistics": null_max_stats,
        }

    def calibrate_psi(
        self,
        reference: np.ndarray,
        window_size: int,
        n_bins: int = 10,
        eps: float = 1e-6,
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        """
        Calibrate threshold for PSI using null simulation.

        Parameters
        ----------
        reference : np.ndarray
            Reference data of shape (n_samples, n_features).
        window_size : int
            Size of windows to simulate.
        n_bins : int
            Number of bins for PSI.
        eps : float
            Smoothing constant.
        alpha : float
            Target significance level.

        Returns
        -------
        result : dict
            Dictionary containing:
            - threshold: calibrated threshold for max PSI
            - null_max_psi: array of max PSI values under null
        """
        n_features = reference.shape[1]
        null_max_psi = np.zeros(self.n_simulations)

        for i in range(self.n_simulations):
            # Sample two windows from reference
            idx1 = self.rng.choice(len(reference), size=window_size, replace=True)
            idx2 = self.rng.choice(len(reference), size=window_size, replace=True)

            window1 = reference[idx1]
            window2 = reference[idx2]

            # Compute PSI for all features
            psi_values = np.zeros(n_features)
            for j in range(n_features):
                # Compute bins on window1
                quantiles = np.linspace(0, 100, n_bins + 1)
                edges = np.percentile(window1[:, j], quantiles)
                edges = np.unique(edges)

                if len(edges) < 2:
                    edges = np.array([-np.inf, np.inf])

                # Compute proportions
                counts1, _ = np.histogram(window1[:, j], bins=edges)
                props1 = (counts1 + eps) / (len(window1) + eps * len(counts1))

                counts2, _ = np.histogram(window2[:, j], bins=edges)
                props2 = (counts2 + eps) / (len(window2) + eps * len(counts2))

                # PSI
                psi = np.sum((props2 - props1) * np.log(props2 / props1))
                psi_values[j] = psi

            null_max_psi[i] = np.max(psi_values)

        threshold = np.percentile(null_max_psi, 100 * (1 - alpha))

        return {
            "threshold": float(threshold),
            "null_max_psi": null_max_psi,
        }
