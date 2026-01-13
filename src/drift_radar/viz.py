# Author: Emrullah Erce Dutkan

"""
Visualization utilities for drift detection results.
"""

from typing import List, Dict, Any, Optional
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def plot_drift_scores(
    window_indices: List[int],
    scores: Dict[str, List[float]],
    alarms: Dict[str, List[bool]],
    thresholds: Dict[str, float],
    output_path: str,
    title: str = "Drift Scores Over Time",
) -> None:
    """
    Plot drift scores and alarms over time for multiple methods.

    Parameters
    ----------
    window_indices : list
        Window indices.
    scores : dict
        Dictionary mapping method names to lists of scores.
    alarms : dict
        Dictionary mapping method names to lists of alarm booleans.
    thresholds : dict
        Dictionary mapping method names to threshold values.
    output_path : str
        Path to save plot.
    title : str
        Plot title.
    """
    n_methods = len(scores)
    fig, axes = plt.subplots(n_methods, 1, figsize=(12, 3 * n_methods), sharex=True)

    if n_methods == 1:
        axes = [axes]

    for ax, (method, score_list) in zip(axes, scores.items()):
        ax.plot(window_indices, score_list, label=f"{method} score", linewidth=2)

        # Plot threshold
        if method in thresholds:
            ax.axhline(
                thresholds[method],
                color="red",
                linestyle="--",
                label=f"threshold ({thresholds[method]:.4f})",
            )

        # Mark alarms
        if method in alarms:
            alarm_idx = [window_indices[i] for i, a in enumerate(alarms[method]) if a]
            alarm_scores = [score_list[i] for i, a in enumerate(alarms[method]) if a]
            if alarm_idx:
                ax.scatter(
                    alarm_idx, alarm_scores, color="red", s=100, marker="x", label="alarm", zorder=5
                )

        ax.set_ylabel(f"{method} score")
        ax.legend()
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Window Index")
    axes[0].set_title(title)

    plt.tight_layout()

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()


def plot_top_drift_features(
    top_features: List[Dict[str, Any]],
    output_path: str,
    metric: str = "statistic",
    title: str = "Top Drift Features",
) -> None:
    """
    Plot bar chart of top drifting features.

    Parameters
    ----------
    top_features : list
        List of feature dictionaries from root cause analysis.
    output_path : str
        Path to save plot.
    metric : str
        Metric to plot: 'statistic', 'mean_shift', 'pvalue'.
    title : str
        Plot title.
    """
    feature_names = [f["feature_name"] for f in top_features]
    values = [f[metric] for f in top_features]

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ["red" if f.get("alarm", False) else "steelblue" for f in top_features]

    ax.barh(feature_names, values, color=colors)
    ax.set_xlabel(metric.replace("_", " ").title())
    ax.set_ylabel("Feature")
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()


def plot_feature_distributions(
    reference: np.ndarray,
    current: np.ndarray,
    feature_idx: int,
    feature_name: str,
    output_path: str,
    bins: int = 30,
) -> None:
    """
    Plot overlaid histograms of reference and current distributions for a feature.

    Parameters
    ----------
    reference : np.ndarray
        Reference window.
    current : np.ndarray
        Current window.
    feature_idx : int
        Index of feature to plot.
    feature_name : str
        Name of feature.
    output_path : str
        Path to save plot.
    bins : int
        Number of histogram bins.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ref_data = reference[:, feature_idx]
    curr_data = current[:, feature_idx]

    # Compute common bins
    all_data = np.concatenate([ref_data, curr_data])
    bin_edges = np.histogram_bin_edges(all_data, bins=bins)

    ax.hist(
        ref_data,
        bins=bin_edges,
        alpha=0.5,
        label="reference",
        color="steelblue",
        density=True,
    )
    ax.hist(
        curr_data,
        bins=bin_edges,
        alpha=0.5,
        label="current",
        color="orange",
        density=True,
    )

    ax.set_xlabel("Value")
    ax.set_ylabel("Density")
    ax.set_title(f"Distribution Comparison: {feature_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()


def plot_model_performance(
    window_indices: np.ndarray,
    accuracies: np.ndarray,
    alarms: Optional[Dict[str, List[bool]]] = None,
    alarm_indices: Optional[List[int]] = None,
    output_path: str = "model_performance.png",
) -> None:
    """
    Plot model accuracy over time with drift alarms.

    Parameters
    ----------
    window_indices : np.ndarray
        Window indices.
    accuracies : np.ndarray
        Accuracy per window.
    alarms : dict, optional
        Dictionary mapping method names to alarm lists.
    alarm_indices : list, optional
        Specific window indices where alarms occurred.
    output_path : str
        Path to save plot.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(window_indices, accuracies, label="accuracy", linewidth=2, color="green")

    # Mark alarms if provided
    if alarms is not None and alarm_indices is not None:
        for method, alarm_list in alarms.items():
            method_alarms = [alarm_indices[i] for i, a in enumerate(alarm_list) if a]
            if method_alarms:
                alarm_acc = [
                    accuracies[np.where(window_indices == idx)[0][0]]
                    for idx in method_alarms
                    if idx in window_indices
                ]
                ax.scatter(
                    method_alarms[:len(alarm_acc)],
                    alarm_acc,
                    label=f"{method} alarm",
                    s=100,
                    marker="x",
                    zorder=5,
                )

    ax.set_xlabel("Window Index")
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Performance Over Time")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()
