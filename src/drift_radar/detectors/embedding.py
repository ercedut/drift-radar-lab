# Author: Emrullah Erce Dutkan

"""
Embedding drift detector using PCA (multivariate).
"""

from typing import Dict, Any, Optional
import numpy as np
from sklearn.decomposition import PCA


class EmbeddingDriftDetector:
    """
    Feature embedding drift detector using PCA.

    Projects data into a lower-dimensional space using PCA fitted on reference
    data, then measures drift in the embedding space using MMD. This is not
    model embedding (which would use model internals), but a feature space
    embedding for dimensionality reduction.
    """

    def __init__(
        self,
        n_components: int = 10,
        gamma: Optional[float] = None,
        random_state: int = 42,
    ):
        """
        Initialize embedding drift detector.

        Parameters
        ----------
        n_components : int
            Number of principal components to retain.
        gamma : float, optional
            RBF kernel bandwidth for MMD. If None, uses median heuristic.
        random_state : int
            Random seed for PCA and permutation tests.
        """
        self.n_components = n_components
        self.gamma = gamma
        self.random_state = random_state
        self.pca = None
        self.reference_embedded = None
        self.reference = None

    def fit(self, reference: np.ndarray) -> "EmbeddingDriftDetector":
        """
        Fit PCA on reference window.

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
        n_features = reference.shape[1]

        # Adjust n_components if needed
        n_components = min(self.n_components, n_features, len(reference))

        self.pca = PCA(n_components=n_components, random_state=self.random_state)
        self.reference_embedded = self.pca.fit_transform(reference)

        # Compute gamma using median heuristic if not provided
        if self.gamma is None:
            self.gamma = self._compute_median_gamma(self.reference_embedded)

        return self

    def _compute_median_gamma(self, X: np.ndarray) -> float:
        """Compute gamma using median heuristic."""
        if len(X) > 1000:
            rng = np.random.RandomState(self.random_state)
            idx = rng.choice(len(X), size=1000, replace=False)
            X = X[idx]

        dists = self._pairwise_squared_distances(X, X)
        mask = ~np.eye(len(dists), dtype=bool)
        median_dist = np.median(dists[mask])

        if median_dist > 0:
            gamma = 1.0 / (2 * median_dist)
        else:
            gamma = 1.0

        return gamma

    def _pairwise_squared_distances(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Compute pairwise squared Euclidean distances."""
        X_sq = np.sum(X**2, axis=1, keepdims=True)
        Y_sq = np.sum(Y**2, axis=1, keepdims=True)
        XY = X @ Y.T
        dists = X_sq + Y_sq.T - 2 * XY
        dists = np.maximum(dists, 0)
        return dists

    def _rbf_kernel(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Compute RBF kernel matrix."""
        dists = self._pairwise_squared_distances(X, Y)
        return np.exp(-self.gamma * dists)

    def _compute_mmd2(self, X: np.ndarray, Y: np.ndarray) -> float:
        """Compute MMD^2 between X and Y."""
        m, n = len(X), len(Y)

        K_XX = self._rbf_kernel(X, X)
        K_YY = self._rbf_kernel(Y, Y)
        K_XY = self._rbf_kernel(X, Y)

        np.fill_diagonal(K_XX, 0)
        np.fill_diagonal(K_YY, 0)

        term1 = np.sum(K_XX) / (m * (m - 1)) if m > 1 else 0
        term2 = np.sum(K_YY) / (n * (n - 1)) if n > 1 else 0
        term3 = 2 * np.sum(K_XY) / (m * n)

        mmd2 = term1 + term2 - term3

        return mmd2

    def score(self, current: np.ndarray) -> Dict[str, Any]:
        """
        Compute drift score in embedding space.

        Parameters
        ----------
        current : np.ndarray
            Current data of shape (n_samples, n_features).

        Returns
        -------
        result : dict
            Dictionary containing:
            - mmd2: squared MMD in embedding space
            - gamma: bandwidth parameter
            - n_components: number of components used
            - component_shifts: per-component mean shifts
        """
        if self.pca is None:
            raise ValueError("Detector must be fitted before scoring.")

        if current.ndim == 1:
            current = current.reshape(-1, 1)

        if current.shape[1] != self.reference.shape[1]:
            raise ValueError(
                f"Expected {self.reference.shape[1]} features, got {current.shape[1]}"
            )

        # Project to embedding space
        current_embedded = self.pca.transform(current)

        # Compute MMD in embedding space
        mmd2 = self._compute_mmd2(self.reference_embedded, current_embedded)

        # Compute per-component shifts
        ref_mean = np.mean(self.reference_embedded, axis=0)
        curr_mean = np.mean(current_embedded, axis=0)
        component_shifts = np.abs(curr_mean - ref_mean)

        return {
            "mmd2": float(mmd2),
            "gamma": self.gamma,
            "n_components": self.pca.n_components_,
            "component_shifts": component_shifts,
            "explained_variance_ratio": self.pca.explained_variance_ratio_,
        }

    def decide(self, score: Dict[str, Any], threshold: float) -> Dict[str, Any]:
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
