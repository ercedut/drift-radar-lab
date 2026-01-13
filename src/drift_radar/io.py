# Author: Emrullah Erce Dutkan

"""
Input/output utilities for drift detection results.
"""

from typing import Dict, List, Any
import pandas as pd
import json
from pathlib import Path


def save_alarms(
    alarms: List[Dict[str, Any]],
    output_path: str,
) -> None:
    """
    Save alarm records to CSV.

    Parameters
    ----------
    alarms : list
        List of alarm dictionaries.
    output_path : str
        Path to output CSV file.
    """
    df = pd.DataFrame(alarms)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_file, index=False)


def save_root_cause(
    root_causes: List[Dict[str, Any]],
    output_path: str,
) -> None:
    """
    Save root cause analysis to CSV.

    Parameters
    ----------
    root_causes : list
        List of root cause dictionaries.
    output_path : str
        Path to output CSV file.
    """
    # Flatten nested structure for CSV
    records = []

    for rc in root_causes:
        window_idx = rc["window_idx"]
        method = rc["method"]

        for feature in rc["top_features"]:
            record = {
                "window_idx": window_idx,
                "method": method,
                **feature,
            }
            records.append(record)

    df = pd.DataFrame(records)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_file, index=False)


def save_summary(
    summary: Dict[str, Any],
    output_path: str,
) -> None:
    """
    Save summary statistics to JSON.

    Parameters
    ----------
    summary : dict
        Summary dictionary.
    output_path : str
        Path to output JSON file.
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w") as f:
        json.dump(summary, f, indent=2)


def load_csv_data(
    input_path: str,
    time_col: str = None,
    feature_cols: List[str] = None,
) -> pd.DataFrame:
    """
    Load data from CSV.

    Parameters
    ----------
    input_path : str
        Path to input CSV file.
    time_col : str, optional
        Name of time column (will be excluded from features).
    feature_cols : list, optional
        Explicit list of feature columns. If None, uses all numeric columns.

    Returns
    -------
    df : pd.DataFrame
        Loaded dataframe.
    """
    df = pd.read_csv(input_path)

    # Sort by time if provided
    if time_col is not None and time_col in df.columns:
        df = df.sort_values(time_col).reset_index(drop=True)

    return df
