# Author: Emrullah Erce Dutkan

"""
Population Stability Index (PSI) drift detector (univariate, per-feature).
"""

from typing import Dict, Any, Optional
import numpy as np


class PSIDriftDetector:
    """
    Population Stability Index for drift detection on each feature.

    PSI measures the shift in distribution by binning values and comparing
    bin proportions between reference and current data. It is commonly used
    in credit scoring but has known limitations (arbitrary bins, no statistical
    significance).
    """

    def __init__(
        self,
        n_bins: int = 10,
        eps: float = 1e-6,
        threshold: float = 0.1,
        feature_names: Optional[list] = None,
    ):
        """
        Initialize PSI drift detector.

        Parameters
        ----------
        n_bins : int
            Number of bins for discretization.
        eps : float
            Smoothing constant to avoid division by zero and log(0).
        threshold : float
            PSI threshold for detecting drift (common values: 0.1, 0.2).
        feature_names : list, optional
            Names of features for reporting.
        """
        self.n_bins = n_bins
        self.eps = eps
        self.threshold = threshold
        self.feature_names = feature_names
        self.reference = None
        self.bin_edges = None
        self.reference_props = None
        self.n_features = None

    def fit(self, reference: np.ndarray) -> "PSIDriftDetector":
        """
        Fit detector on reference window.

        Computes quantile-based bins on reference data.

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

        if self.feature_names is None:
            self.feature_names = [f"feature_{i}" for i in range(self.n_features)]

        # Compute bin edges using quantiles on reference
        self.bin_edges = []
        self.reference_props = []

        for i in range(self.n_features):
            feature_data = reference[:, i]
            quantiles = np.linspace(0, 100, self.n_bins + 1)
            edges = np.percentile(feature_data, quantiles)

            # Handle duplicate edges (constant feature or insufficient unique values)
            edges = np.unique(edges)
            if len(edges) < 2:
                edges = np.array([-np.inf, np.inf])

            self.bin_edges.append(edges)

            # Compute reference proportions
            counts, _ = np.histogram(feature_data, bins=edges)
            props = (counts + self.eps) / (len(feature_data) + self.eps * len(counts))
            self.reference_props.append(props)

        return self

    def score(self, current: np.ndarray) -> Dict[str, Any]:
        """
        Compute PSI scores for current window.

        Parameters
        ----------
        current : np.ndarray
            Current data of shape (n_samples, n_features).

        Returns
        -------
        result : dict
            Dictionary containing:
            - psi_scores: array of PSI values per feature
            - feature_names: list of feature names
            - max_psi: maximum PSI across features
        """
        if self.reference is None:
            raise ValueError("Detector must be fitted before scoring.")

        if current.ndim == 1:
            current = current.reshape(-1, 1)

        if current.shape[1] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features, got {current.shape[1]}"
            )

        psi_scores = np.zeros(self.n_features)

        for i in range(self.n_features):
            feature_data = current[:, i]
            edges = self.bin_edges[i]

            # Compute current proportions using same bins
            counts, _ = np.histogram(feature_data, bins=edges)
            current_props = (counts + self.eps) / (
                len(feature_data) + self.eps * len(counts)
            )

            ref_props = self.reference_props[i]

            # PSI formula: sum((current - ref) * log(current / ref))
            psi = np.sum((current_props - ref_props) * np.log(current_props / ref_props))
            psi_scores[i] = psi

        return {
            "psi_scores": psi_scores,
            "feature_names": self.feature_names,
            "max_psi": np.max(psi_scores),
        }

    def decide(
        self, score: Dict[str, Any], threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Make drift decision based on PSI threshold.

        Parameters
        ----------
        score : dict
            Output from score method.
        threshold : float, optional
            PSI threshold. If None, uses self.threshold.

        Returns
        -------
        decision : dict
            Dictionary containing:
            - alarm: bool, overall alarm status
            - per_feature_alarm: array of per-feature alarms
            - n_alarms: number of features with alarm
        """
        if threshold is None:
            threshold = self.threshold

        psi_scores = score["psi_scores"]
        per_feature_alarm = psi_scores > threshold
        alarm = np.any(per_feature_alarm)

        return {
            "alarm": bool(alarm),
            "per_feature_alarm": per_feature_alarm,
            "n_alarms": int(np.sum(per_feature_alarm)),
        }
