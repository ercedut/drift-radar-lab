# Author: Emrullah Erce Dutkan

"""
Drift simulation scenarios for validation.
"""

from typing import Tuple, Optional
import numpy as np
from sklearn.linear_model import LogisticRegression


class DriftSimulator:
    """
    Generate controlled drift scenarios for testing drift detection methods.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize drift simulator.

        Parameters
        ----------
        random_state : int
            Random seed for reproducibility.
        """
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)

    def covariate_shift_gradual(
        self,
        n_samples: int = 5000,
        n_features: int = 20,
        drift_features: int = 5,
        drift_start: float = 0.4,
        drift_end: float = 0.8,
        shift_magnitude: float = 2.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate gradual covariate shift.

        A subset of features gradually shifts their mean over time.

        Parameters
        ----------
        n_samples : int
            Total number of samples.
        n_features : int
            Number of features.
        drift_features : int
            Number of features to drift.
        drift_start : float
            Fraction of samples where drift starts.
        drift_end : float
            Fraction of samples where drift completes.
        shift_magnitude : float
            How many standard deviations to shift.

        Returns
        -------
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Labels (for optional model evaluation).
        """
        X = self.rng.randn(n_samples, n_features)

        # Simple linear classification boundary
        y = (X[:, 0] + X[:, 1] > 0).astype(int)

        # Apply gradual shift to selected features
        drift_idx = self.rng.choice(n_features, size=drift_features, replace=False)
        start_idx = int(n_samples * drift_start)
        end_idx = int(n_samples * drift_end)

        for idx in drift_idx:
            for i in range(start_idx, end_idx):
                # Linear interpolation of shift
                progress = (i - start_idx) / (end_idx - start_idx)
                X[i, idx] += progress * shift_magnitude

            # Full shift after drift_end
            X[end_idx:, idx] += shift_magnitude

        return X, y

    def covariate_shift_sudden(
        self,
        n_samples: int = 5000,
        n_features: int = 20,
        drift_features: int = 5,
        drift_point: float = 0.5,
        shift_magnitude: float = 2.0,
        variance_change: float = 1.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate sudden covariate shift.

        A subset of features abruptly changes mean and variance at a point in time.

        Parameters
        ----------
        n_samples : int
            Total number of samples.
        n_features : int
            Number of features.
        drift_features : int
            Number of features to drift.
        drift_point : float
            Fraction of samples where drift occurs.
        shift_magnitude : float
            How many standard deviations to shift mean.
        variance_change : float
            Multiplicative factor for variance change.

        Returns
        -------
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Labels.
        """
        X = self.rng.randn(n_samples, n_features)

        y = (X[:, 0] + X[:, 1] > 0).astype(int)

        drift_idx = self.rng.choice(n_features, size=drift_features, replace=False)
        change_point = int(n_samples * drift_point)

        for idx in drift_idx:
            # Shift mean and scale variance
            X[change_point:, idx] = (
                X[change_point:, idx] * variance_change + shift_magnitude
            )

        return X, y

    def label_shift(
        self,
        n_samples: int = 5000,
        n_features: int = 20,
        drift_point: float = 0.5,
        initial_class_balance: float = 0.5,
        final_class_balance: float = 0.8,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate label shift.

        The class prior p(y) changes over time, but p(x|y) remains similar.

        Parameters
        ----------
        n_samples : int
            Total number of samples.
        n_features : int
            Number of features.
        drift_point : float
            Fraction of samples where shift occurs.
        initial_class_balance : float
            Initial proportion of positive class.
        final_class_balance : float
            Final proportion of positive class.

        Returns
        -------
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Labels.
        """
        change_point = int(n_samples * drift_point)

        # Generate samples with class-conditional distributions
        X = []
        y = []

        # Before drift
        n_before = change_point
        n_pos_before = int(n_before * initial_class_balance)
        n_neg_before = n_before - n_pos_before

        # Positive class: mean shifted in one direction
        X_pos_before = self.rng.randn(n_pos_before, n_features) + 1.0
        y_pos_before = np.ones(n_pos_before, dtype=int)

        # Negative class: mean at origin
        X_neg_before = self.rng.randn(n_neg_before, n_features)
        y_neg_before = np.zeros(n_neg_before, dtype=int)

        X.append(X_pos_before)
        X.append(X_neg_before)
        y.append(y_pos_before)
        y.append(y_neg_before)

        # After drift
        n_after = n_samples - change_point
        n_pos_after = int(n_after * final_class_balance)
        n_neg_after = n_after - n_pos_after

        X_pos_after = self.rng.randn(n_pos_after, n_features) + 1.0
        y_pos_after = np.ones(n_pos_after, dtype=int)

        X_neg_after = self.rng.randn(n_neg_after, n_features)
        y_neg_after = np.zeros(n_neg_after, dtype=int)

        X.append(X_pos_after)
        X.append(X_neg_after)
        y.append(y_pos_after)
        y.append(y_neg_after)

        X = np.vstack(X)
        y = np.concatenate(y)

        # Shuffle to mix classes
        idx = self.rng.permutation(len(X))
        X = X[idx]
        y = y[idx]

        return X, y

    def concept_drift(
        self,
        n_samples: int = 5000,
        n_features: int = 20,
        drift_point: float = 0.5,
        rotation_angle: float = 45.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate concept drift.

        The decision boundary y = f(x) changes over time. We rotate the
        classification boundary in the first two features.

        Parameters
        ----------
        n_samples : int
            Total number of samples.
        n_features : int
            Number of features.
        drift_point : float
            Fraction of samples where drift occurs.
        rotation_angle : float
            Angle in degrees to rotate decision boundary.

        Returns
        -------
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Labels.
        """
        X = self.rng.randn(n_samples, n_features)

        change_point = int(n_samples * drift_point)

        # Before drift: simple boundary
        y = np.zeros(n_samples, dtype=int)
        y[:change_point] = (X[:change_point, 0] + X[:change_point, 1] > 0).astype(int)

        # After drift: rotated boundary
        angle_rad = np.radians(rotation_angle)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)

        # Rotate first two features
        X_rot = X[change_point:, :2].copy()
        X_rot_new = np.zeros_like(X_rot)
        X_rot_new[:, 0] = cos_a * X_rot[:, 0] - sin_a * X_rot[:, 1]
        X_rot_new[:, 1] = sin_a * X_rot[:, 0] + cos_a * X_rot[:, 1]

        y[change_point:] = (X_rot_new[:, 0] + X_rot_new[:, 1] > 0).astype(int)

        return X, y

    def get_scenario(
        self, scenario: str, n_samples: int = 5000, n_features: int = 20
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get a drift scenario by name.

        Parameters
        ----------
        scenario : str
            One of: 'covariate_shift', 'label_shift', 'concept_drift'.
        n_samples : int
            Total number of samples.
        n_features : int
            Number of features.

        Returns
        -------
        X : np.ndarray
            Feature matrix.
        y : np.ndarray
            Labels.
        """
        if scenario == "covariate_shift":
            return self.covariate_shift_gradual(
                n_samples=n_samples, n_features=n_features
            )
        elif scenario == "label_shift":
            return self.label_shift(n_samples=n_samples, n_features=n_features)
        elif scenario == "concept_drift":
            return self.concept_drift(n_samples=n_samples, n_features=n_features)
        else:
            raise ValueError(f"Unknown scenario: {scenario}")


def evaluate_model_performance(
    X: np.ndarray,
    y: np.ndarray,
    window_size: int,
    step_size: int,
    baseline_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Train a simple classifier on baseline and evaluate accuracy over time.

    This demonstrates performance degradation due to drift.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Labels.
    window_size : int
        Size of evaluation windows.
    step_size : int
        Step size for sliding window.
    baseline_size : int
        Number of samples for training.

    Returns
    -------
    window_indices : np.ndarray
        Window indices.
    accuracies : np.ndarray
        Accuracy per window.
    """
    # Train on baseline
    X_train = X[:baseline_size]
    y_train = y[:baseline_size]

    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train, y_train)

    # Evaluate on windows
    idx = baseline_size
    window_indices = []
    accuracies = []

    while idx + window_size <= len(X):
        X_window = X[idx : idx + window_size]
        y_window = y[idx : idx + window_size]

        acc = model.score(X_window, y_window)

        window_indices.append(idx)
        accuracies.append(acc)

        idx += step_size

    return np.array(window_indices), np.array(accuracies)
