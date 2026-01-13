# Author: Emrullah Erce Dutkan

"""
Configuration constants and default parameters.
"""

from typing import Dict, Any

DEFAULT_CONFIG: Dict[str, Any] = {
    "window_size": 256,
    "step_size": 64,
    "baseline_size": 1000,
    "alpha": 0.05,
    "n_calib": 500,
    "mtc": "bonferroni",
    "psi_bins": 10,
    "psi_eps": 1e-6,
    "mmd_gamma": None,  # None means median heuristic
    "mmd_kernel": "rbf",
    "embedding_n_components": 10,
    "random_state": 42,
    "output_dir": "reports",
}

DETECTOR_NAMES = ["ks", "psi", "mmd", "embedding"]

DRIFT_SCENARIOS = ["covariate_shift", "label_shift", "concept_drift"]
