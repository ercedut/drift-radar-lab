# Author: Emrullah Erce Dutkan

"""
Preprocessing utilities for drift detection.
"""

from typing import List, Optional, Tuple
import numpy as np
import pandas as pd


def select_numeric_features(df: pd.DataFrame, exclude_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Select all numeric columns from a dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    exclude_cols : list, optional
        Columns to exclude (e.g., time, id).

    Returns
    -------
    df_numeric : pd.DataFrame
        Dataframe with only numeric columns.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if exclude_cols is not None:
        numeric_cols = [col for col in numeric_cols if col not in exclude_cols]

    return df[numeric_cols]


def standardize(X: np.ndarray, mean: Optional[np.ndarray] = None, std: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Standardize features to zero mean and unit variance.

    Parameters
    ----------
    X : np.ndarray
        Input data.
    mean : np.ndarray, optional
        Mean to use. If None, computed from X.
    std : np.ndarray, optional
        Std to use. If None, computed from X.

    Returns
    -------
    X_scaled : np.ndarray
        Standardized data.
    mean : np.ndarray
        Mean used for scaling.
    std : np.ndarray
        Std used for scaling.
    """
    if mean is None:
        mean = np.mean(X, axis=0)
    if std is None:
        std = np.std(X, axis=0)

    std = np.where(std < 1e-8, 1.0, std)  # Avoid division by zero

    X_scaled = (X - mean) / std

    return X_scaled, mean, std


def handle_missing(X: np.ndarray, strategy: str = "mean") -> np.ndarray:
    """
    Handle missing values.

    Parameters
    ----------
    X : np.ndarray
        Input data.
    strategy : str
        Strategy for imputation: 'mean', 'median', 'zero'.

    Returns
    -------
    X_imputed : np.ndarray
        Data with missing values filled.
    """
    X_imputed = X.copy()

    for col in range(X.shape[1]):
        mask = np.isnan(X[:, col])
        if np.any(mask):
            if strategy == "mean":
                fill_value = np.nanmean(X[:, col])
            elif strategy == "median":
                fill_value = np.nanmedian(X[:, col])
            elif strategy == "zero":
                fill_value = 0.0
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            X_imputed[mask, col] = fill_value

    return X_imputed


def get_feature_names(df: pd.DataFrame, feature_cols: Optional[List[str]] = None) -> List[str]:
    """
    Get feature names from dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    feature_cols : list, optional
        Explicit list of feature columns. If None, uses all numeric columns.

    Returns
    -------
    feature_names : list
        List of feature names.
    """
    if feature_cols is not None:
        return feature_cols
    else:
        return df.select_dtypes(include=[np.number]).columns.tolist()
