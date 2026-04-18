"""
path_recorder.py — Records and smooths the index finger drawing path.

Collects raw (x, y) positions from the index finger tip, applies a
moving-average smoother to reduce jitter, and provides normalization
and grid-mapping utilities for shape analysis.
"""

import numpy as np
from typing import List, Tuple, Optional


# Smoothing window size for the moving average filter
SMOOTHING_WINDOW = 5


class PathRecorder:
    """Records, smooths, and normalizes a hand-drawn path.

    Attributes:
        raw_path: List of raw (x, y) pixel coordinates.
        smoothed_path: List of smoothed (x, y) pixel coordinates.
    """

    def __init__(self):
        """Initialize an empty path recorder."""
        self.raw_path: List[Tuple[int, int]] = []
        self.smoothed_path: List[Tuple[float, float]] = []

    def add_point(self, x: int, y: int) -> None:
        """Add a new raw point to the path and update the smoothed path.

        The smoothed path is recomputed incrementally each time a new
        point is added, using a moving average of the most recent
        SMOOTHING_WINDOW points.

        Args:
            x: X pixel coordinate of the index finger tip.
            y: Y pixel coordinate of the index finger tip.
        """
        self.raw_path.append((x, y))
        self._update_smoothed()

    def _update_smoothed(self) -> None:
        """Apply a moving average smoother to the entire raw path.

        Uses a window of SMOOTHING_WINDOW points. For the first few
        points (less than window size), averages all available points.
        The smoothed path has the same length as the raw path.
        """
        if len(self.raw_path) == 0:
            self.smoothed_path = []
            return

        raw = np.array(self.raw_path, dtype=np.float64)
        n = len(raw)
        smoothed = np.zeros_like(raw)

        for i in range(n):
            start = max(0, i - SMOOTHING_WINDOW // 2)
            end = min(n, i + SMOOTHING_WINDOW // 2 + 1)
            smoothed[i] = np.mean(raw[start:end], axis=0)

        self.smoothed_path = [(float(p[0]), float(p[1])) for p in smoothed]

    def get_point_count(self) -> int:
        """Return the number of recorded points.

        Returns:
            Integer count of raw path points.
        """
        return len(self.raw_path)

    def normalize_path(self) -> List[Tuple[float, float]]:
        """Normalize the smoothed path to a [0, 1] unit square.

        The path is translated so that its bounding box starts at (0, 0)
        and scaled so the larger dimension maps to [0, 1]. The smaller
        dimension is centered within [0, 1]. Aspect ratio is preserved.

        Returns:
            List of (x, y) tuples with coordinates in [0, 1].
            Returns an empty list if the path has fewer than 2 points.
        """
        if len(self.smoothed_path) < 2:
            return []

        pts = np.array(self.smoothed_path, dtype=np.float64)

        min_x, min_y = pts.min(axis=0)
        max_x, max_y = pts.max(axis=0)

        width = max_x - min_x
        height = max_y - min_y

        # Avoid division by zero
        if width < 1e-6 and height < 1e-6:
            return [(0.5, 0.5)] * len(self.smoothed_path)

        scale = max(width, height)
        if scale < 1e-6:
            scale = 1.0

        # Center the smaller dimension
        offset_x = (scale - width) / 2.0
        offset_y = (scale - height) / 2.0

        normalized = []
        for x, y in self.smoothed_path:
            nx = (x - min_x + offset_x) / scale
            ny = (y - min_y + offset_y) / scale
            # Clamp to [0, 1]
            nx = max(0.0, min(1.0, nx))
            ny = max(0.0, min(1.0, ny))
            normalized.append((nx, ny))

        return normalized

    def map_to_grid(
        self, grid_width: int = 64, grid_height: int = 32
    ) -> List[Tuple[int, int]]:
        """Map the normalized path to integer grid coordinates.

        Args:
            grid_width: Width of the target grid (default 64).
            grid_height: Height of the target grid (default 32).

        Returns:
            List of (col, row) integer tuples within [0, grid_width-1]
            and [0, grid_height-1]. Returns empty list if path is too short.
        """
        normalized = self.normalize_path()
        if not normalized:
            return []

        grid_points = []
        for nx, ny in normalized:
            col = int(nx * (grid_width - 1))
            row = int(ny * (grid_height - 1))
            col = max(0, min(grid_width - 1, col))
            row = max(0, min(grid_height - 1, row))
            grid_points.append((col, row))

        return grid_points

    def get_raw_path(self) -> List[Tuple[int, int]]:
        """Return a copy of the raw path.

        Returns:
            List of (x, y) pixel coordinate tuples.
        """
        return list(self.raw_path)

    def get_smoothed_path(self) -> List[Tuple[float, float]]:
        """Return a copy of the smoothed path.

        Returns:
            List of (x, y) smoothed coordinate tuples.
        """
        return list(self.smoothed_path)

    def reset(self) -> None:
        """Clear all recorded path data."""
        self.raw_path = []
        self.smoothed_path = []
