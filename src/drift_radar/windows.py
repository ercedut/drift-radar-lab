# Author: Emrullah Erce Dutkan

"""
Sliding window iterator for streaming drift detection.
"""

from typing import Tuple, Iterator, Optional
import numpy as np


class SlidingWindow:
    """
    Iterator for sliding windows over streaming data.

    Maintains a reference window and yields current windows with configurable
    step size.
    """

    def __init__(
        self,
        data: np.ndarray,
        baseline_size: int,
        window_size: int,
        step_size: int,
        update_reference: bool = False,
        update_frequency: Optional[int] = None,
    ):
        """
        Initialize sliding window iterator.

        Parameters
        ----------
        data : np.ndarray
            Full dataset of shape (n_samples, n_features).
        baseline_size : int
            Number of samples for the reference window.
        window_size : int
            Size of each sliding window.
        step_size : int
            Number of samples to slide forward at each step.
        update_reference : bool
            Whether to update reference window over time.
        update_frequency : int, optional
            How often to update reference (in number of windows).
        """
        self.data = data
        self.baseline_size = baseline_size
        self.window_size = window_size
        self.step_size = step_size
        self.update_reference = update_reference
        self.update_frequency = update_frequency

        if baseline_size + window_size > len(data):
            raise ValueError(
                f"Not enough data: need at least {baseline_size + window_size} samples, "
                f"got {len(data)}"
            )

        self.reference = data[:baseline_size]
        self.start_idx = baseline_size
        self.window_count = 0

    def __iter__(self) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
        """
        Iterate over windows.

        Yields
        ------
        window_idx : int
            Index of the current window.
        reference : np.ndarray
            Reference window.
        current : np.ndarray
            Current window.
        """
        idx = self.start_idx

        while idx + self.window_size <= len(self.data):
            current = self.data[idx : idx + self.window_size]

            yield self.window_count, self.reference, current

            self.window_count += 1

            # Update reference if configured
            if self.update_reference and self.update_frequency is not None:
                if self.window_count % self.update_frequency == 0:
                    # Use the most recent data as new reference
                    ref_start = max(0, idx + self.window_size - self.baseline_size)
                    self.reference = self.data[ref_start : ref_start + self.baseline_size]

            idx += self.step_size

    def __len__(self) -> int:
        """Return total number of windows."""
        remaining = len(self.data) - self.start_idx
        return max(0, (remaining - self.window_size) // self.step_size + 1)
