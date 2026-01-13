# Author: Emrullah Erce Dutkan

"""
Root-cause analysis for drift alarms.
"""

from typing import Dict, Any, List
import numpy as np


class RootCauseAnalyzer:
    """
    Analyze which features contribute most to detected drift.
    """

    def __init__(self, feature_names: List[str]):
        """
        Initialize root cause analyzer.

        Parameters
        ----------
        feature_names : list
            Names of features.
        """
        self.feature_names = feature_names

    def analyze_univariate(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        statistics: np.ndarray,
        pvalues: np.ndarray,
        per_feature_alarm: np.ndarray,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Analyze root cause for univariate detectors (KS, PSI).

        Parameters
        ----------
        reference : np.ndarray
            Reference window.
        current : np.ndarray
            Current window.
        statistics : np.ndarray
            Per-feature drift statistics.
        pvalues : np.ndarray
            Per-feature p-values (if applicable).
        per_feature_alarm : np.ndarray
            Boolean array of per-feature alarms.
        top_k : int
            Number of top features to report.

        Returns
        -------
        result : dict
            Dictionary containing:
            - top_features: list of (feature_name, statistic, pvalue, alarm, mean_shift, std_shift)
            - n_drifted: number of features with alarm
        """
        n_features = len(statistics)

        # Compute standardized mean shifts
        ref_mean = np.mean(reference, axis=0)
        curr_mean = np.mean(current, axis=0)
        ref_std = np.std(reference, axis=0) + 1e-8
        mean_shifts = (curr_mean - ref_mean) / ref_std

        # Compute standardized std shifts
        ref_std_val = np.std(reference, axis=0)
        curr_std_val = np.std(current, axis=0)
        std_shifts = (curr_std_val - ref_std_val) / (ref_std_val + 1e-8)

        # Sort by statistic magnitude
        sorted_idx = np.argsort(statistics)[::-1]

        top_features = []
        for idx in sorted_idx[:top_k]:
            top_features.append(
                {
                    "feature_name": self.feature_names[idx],
                    "feature_idx": int(idx),
                    "statistic": float(statistics[idx]),
                    "pvalue": float(pvalues[idx]) if pvalues is not None else None,
                    "alarm": bool(per_feature_alarm[idx]),
                    "mean_shift": float(mean_shifts[idx]),
                    "std_shift": float(std_shifts[idx]),
                }
            )

        return {
            "top_features": top_features,
            "n_drifted": int(np.sum(per_feature_alarm)),
        }

    def analyze_multivariate(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Analyze root cause for multivariate drift.

        For multivariate detectors, we compute per-feature statistics to
        provide interpretable root cause, even though the detector operates
        on joint distribution.

        Parameters
        ----------
        reference : np.ndarray
            Reference window.
        current : np.ndarray
            Current window.
        top_k : int
            Number of top features to report.

        Returns
        -------
        result : dict
            Dictionary containing:
            - top_features: list of (feature_name, mean_shift, std_shift)
        """
        # Compute standardized mean shifts
        ref_mean = np.mean(reference, axis=0)
        curr_mean = np.mean(current, axis=0)
        ref_std = np.std(reference, axis=0) + 1e-8
        mean_shifts = np.abs((curr_mean - ref_mean) / ref_std)

        # Sort by mean shift magnitude
        sorted_idx = np.argsort(mean_shifts)[::-1]

        top_features = []
        for idx in sorted_idx[:top_k]:
            top_features.append(
                {
                    "feature_name": self.feature_names[idx],
                    "feature_idx": int(idx),
                    "mean_shift": float(mean_shifts[idx]),
                    "ref_mean": float(ref_mean[idx]),
                    "curr_mean": float(curr_mean[idx]),
                    "ref_std": float(np.std(reference[:, idx])),
                    "curr_std": float(np.std(current[:, idx])),
                }
            )

        return {
            "top_features": top_features,
        }
