# Author: Emrullah Erce Dutkan

"""
Maximum Mean Discrepancy (MMD) drift detector (multivariate).
"""

from typing import Dict, Any, Optional
import numpy as np


class MMDDriftDetector:
    """
    Maximum Mean Discrepancy with RBF kernel for multivariate drift detection.

    MMD measures the distance between mean embeddings of two distributions
    in a reproducing kernel Hilbert space. It captures multivariate shifts
    that univariate methods may miss.
    """

    def __init__(
        self,
        gamma: Optional[float] = None,
        kernel: str = "rbf",
        random_state: int = 42,
    ):
        """
        Initialize MMD drift detector.

        Parameters
        ----------
        gamma : float, optional
            RBF kernel bandwidth parameter. If None, uses median heuristic.
        kernel : str
            Kernel type (currently only 'rbf' supported).
        random_state : int
            Random seed for permutation tests.
        """
        self.gamma = gamma
        self.kernel = kernel
        self.random_state = random_state
        self.reference = None
        self.n_features = None

    def fit(self, reference: np.ndarray) -> "MMDDriftDetector":
        """
        Fit detector on reference window.

        Parameters
        ----------
        reference : np.ndarray
            Reference data of shape (n_samples, n_features).

        Returns
        -------
        self
        """
        if reference.ndim == 1:
            reference = reference.reshape(-1, 1)

        self.reference = reference
        self.n_features = reference.shape[1]

        # Compute gamma using median heuristic if not provided
        if self.gamma is None:
            self.gamma = self._compute_median_gamma(reference)

        return self

    def _compute_median_gamma(self, X: np.ndarray) -> float:
        """
        Compute gamma using median heuristic.

        Parameters
        ----------
        X : np.ndarray
            Data of shape (n_samples, n_features).

        Returns
        -------
        gamma : float
            Bandwidth parameter.
        """
        # Subsample for efficiency if data is large
        if len(X) > 1000:
            rng = np.random.RandomState(self.random_state)
            idx = rng.choice(len(X), size=1000, replace=False)
            X = X[idx]

        # Compute pairwise squared distances
        dists = self._pairwise_squared_distances(X, X)

        # Median of pairwise distances (excluding diagonal)
        mask = ~np.eye(len(dists), dtype=bool)
        median_dist = np.median(dists[mask])

        # gamma = 1 / (2 * median^2)
        if median_dist > 0:
            gamma = 1.0 / (2 * median_dist)
        else:
            gamma = 1.0

        return gamma

    def _pairwise_squared_distances(
        self, X: np.ndarray, Y: np.ndarray
    ) -> np.ndarray:
        """
        Compute pairwise squared Euclidean distances.

        Parameters
        ----------
        X : np.ndarray
            Shape (n, d).
        Y : np.ndarray
            Shape (m, d).

        Returns
        -------
        dists : np.ndarray
            Shape (n, m).
        """
        X_sq = np.sum(X**2, axis=1, keepdims=True)
        Y_sq = np.sum(Y**2, axis=1, keepdims=True)
        XY = X @ Y.T
        dists = X_sq + Y_sq.T - 2 * XY
        dists = np.maximum(dists, 0)  # Numerical stability
        return dists

    def _rbf_kernel(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """
        Compute RBF kernel matrix.

        Parameters
        ----------
        X : np.ndarray
            Shape (n, d).
        Y : np.ndarray
            Shape (m, d).

        Returns
        -------
        K : np.ndarray
            Kernel matrix of shape (n, m).
        """
        dists = self._pairwise_squared_distances(X, Y)
        return np.exp(-self.gamma * dists)

    def _compute_mmd2(self, X: np.ndarray, Y: np.ndarray) -> float:
        """
        Compute MMD^2 (squared MMD) between X and Y.

        Parameters
        ----------
        X : np.ndarray
            Shape (n, d).
        Y : np.ndarray
            Shape (m, d).

        Returns
        -------
        mmd2 : float
            Squared MMD value.
        """
        m, n = len(X), len(Y)

        K_XX = self._rbf_kernel(X, X)
        K_YY = self._rbf_kernel(Y, Y)
        K_XY = self._rbf_kernel(X, Y)

        # Unbiased estimate: exclude diagonal terms
        np.fill_diagonal(K_XX, 0)
        np.fill_diagonal(K_YY, 0)

        term1 = np.sum(K_XX) / (m * (m - 1)) if m > 1 else 0
        term2 = np.sum(K_YY) / (n * (n - 1)) if n > 1 else 0
        term3 = 2 * np.sum(K_XY) / (m * n)

        mmd2 = term1 + term2 - term3

        return mmd2

    def score(self, current: np.ndarray) -> Dict[str, Any]:
        """
        Compute MMD^2 between reference and current window.

        Parameters
        ----------
        current : np.ndarray
            Current data of shape (n_samples, n_features).

        Returns
        -------
        result : dict
            Dictionary containing:
            - mmd2: squared MMD value
            - gamma: bandwidth parameter used
        """
        if self.reference is None:
            raise ValueError("Detector must be fitted before scoring.")

        if current.ndim == 1:
            current = current.reshape(-1, 1)

        if current.shape[1] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features, got {current.shape[1]}"
            )

        mmd2 = self._compute_mmd2(self.reference, current)

        return {
            "mmd2": float(mmd2),
            "gamma": self.gamma,
        }

    def decide(
        self, score: Dict[str, Any], threshold: float
    ) -> Dict[str, Any]:
        """
        Make drift decision based on threshold.

        Parameters
        ----------
        score : dict
            Output from score method.
        threshold : float
            MMD^2 threshold (typically from permutation test).

        Returns
        -------
        decision : dict
            Dictionary containing:
            - alarm: bool, alarm status
        """
        mmd2 = score["mmd2"]
        alarm = mmd2 > threshold

        return {
            "alarm": bool(alarm),
        }
