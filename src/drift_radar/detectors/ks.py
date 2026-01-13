# Author: Emrullah Erce Dutkan

"""
Kolmogorov-Smirnov drift detector (univariate, per-feature).
"""

from typing import Dict, Any, Optional
import numpy as np
from scipy.stats import ks_2samp


class KSDriftDetector:
    """
    Two-sample Kolmogorov-Smirnov test for drift detection on each feature.

    The KS test measures the maximum difference between cumulative distribution
    functions of two samples. It is non-parametric and works for continuous
    distributions.
    """

    def __init__(self, alpha: float = 0.05, feature_names: Optional[list] = None):
        """
        Initialize KS drift detector.

        Parameters
        ----------
        alpha : float
            Significance level for hypothesis testing (before multiple testing correction).
        feature_names : list, optional
            Names of features for reporting.
        """
        self.alpha = alpha
        self.feature_names = feature_names
        self.reference = None
        self.n_features = None

    def fit(self, reference: np.ndarray) -> "KSDriftDetector":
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

        if self.feature_names is None:
            self.feature_names = [f"feature_{i}" for i in range(self.n_features)]

        return self

    def score(self, current: np.ndarray) -> Dict[str, Any]:
        """
        Compute KS statistics and p-values for current window.

        Parameters
        ----------
        current : np.ndarray
            Current data of shape (n_samples, n_features).

        Returns
        -------
        result : dict
            Dictionary containing:
            - statistics: array of KS statistics per feature
            - pvalues: array of p-values per feature
            - feature_names: list of feature names
            - max_statistic: maximum KS statistic across features
            - min_pvalue: minimum p-value across features
        """
        if self.reference is None:
            raise ValueError("Detector must be fitted before scoring.")

        if current.ndim == 1:
            current = current.reshape(-1, 1)

        if current.shape[1] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features, got {current.shape[1]}"
            )

        statistics = np.zeros(self.n_features)
        pvalues = np.zeros(self.n_features)

        for i in range(self.n_features):
            stat, pval = ks_2samp(self.reference[:, i], current[:, i])
            statistics[i] = stat
            pvalues[i] = pval

        return {
            "statistics": statistics,
            "pvalues": pvalues,
            "feature_names": self.feature_names,
            "max_statistic": np.max(statistics),
            "min_pvalue": np.min(pvalues),
        }

    def decide(
        self,
        score: Dict[str, Any],
        threshold: Optional[float] = None,
        adjusted_alpha: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Make drift decision based on p-values.

        Parameters
        ----------
        score : dict
            Output from score method.
        threshold : float, optional
            Not used for KS (uses p-values instead).
        adjusted_alpha : np.ndarray, optional
            Per-feature adjusted alpha levels (after multiple testing correction).
            If None, uses self.alpha for all features.

        Returns
        -------
        decision : dict
            Dictionary containing:
            - alarm: bool, overall alarm status
            - per_feature_alarm: array of per-feature alarms
            - n_alarms: number of features with alarm
        """
        pvalues = score["pvalues"]

        if adjusted_alpha is None:
            adjusted_alpha = np.full(self.n_features, self.alpha)

        per_feature_alarm = pvalues < adjusted_alpha
        alarm = np.any(per_feature_alarm)

        return {
            "alarm": bool(alarm),
            "per_feature_alarm": per_feature_alarm,
            "n_alarms": int(np.sum(per_feature_alarm)),
        }
