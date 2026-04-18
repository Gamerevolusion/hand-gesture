"""
shape_recognizer.py — Shape detection algorithms for hand-drawn paths.

Analyzes a smoothed, normalized list of (x, y) points and classifies
the drawn shape into one of: Circle, Heart, Triangle, Rectangle, Square,
Star, Zigzag, Checkmark, Infinity, Spiral, or Unknown.

All detection thresholds are defined as constants at the top of this file
for easy tuning.
"""

import numpy as np
import cv2
from typing import List, Tuple, Dict, Any, Optional


# =============================================================================
# TUNABLE THRESHOLD CONSTANTS
# =============================================================================

# --- Circle ---
# Max distance (as fraction of path length) between start and end for closure
CIRCLE_CLOSURE_THRESHOLD = 0.15
# Aspect ratio range for bounding box (width/height)
CIRCLE_ASPECT_RATIO_MIN = 0.7
CIRCLE_ASPECT_RATIO_MAX = 1.3
# Max allowed std/mean of radial distances from centroid
CIRCLE_RADIAL_STD_RATIO = 0.20

# --- Heart ---
HEART_CLOSURE_THRESHOLD = 0.18
HEART_MIN_HUMPS = 2
HEART_HUMP_SEARCH_TOP_FRACTION = 0.5  # search for humps in top half

# --- Triangle ---
TRIANGLE_VERTICES = 3
TRIANGLE_EPSILON_FACTOR = 0.04  # factor for approxPolyDP epsilon

# --- Rectangle / Square ---
RECT_VERTICES = 4
RECT_EPSILON_FACTOR = 0.04
RECT_ANGLE_TOLERANCE = 20  # degrees deviation from 90°
SQUARE_ASPECT_RATIO_MIN = 0.85
SQUARE_ASPECT_RATIO_MAX = 1.15

# --- Star ---
STAR_MIN_OUTER_POINTS = 4
STAR_MAX_OUTER_POINTS = 6
STAR_RADIAL_ALTERNATION_MIN = 0.3  # min ratio between inner and outer radii

# --- Zigzag ---
ZIGZAG_MIN_DIRECTION_FLIPS = 4

# --- Checkmark ---
CHECKMARK_MIN_SEGMENTS = 2
CHECKMARK_ANGLE_TOLERANCE = 45  # degrees

# --- Infinity ---
INFINITY_MIN_CROSSINGS = 2

# --- Spiral ---
SPIRAL_MONOTONIC_FRACTION = 0.75  # fraction of segments that must be monotonic

# --- General ---
MIN_PATH_POINTS = 10  # minimum points needed for any shape analysis


def recognize_shape(
    normalized_path: List[Tuple[float, float]],
) -> Dict[str, Any]:
    """Run all shape checks in priority order and return the best match.

    Priority order: Heart, Circle, Triangle, Rectangle/Square, Star,
    Zigzag, Checkmark, Infinity, Spiral, Unknown.

    Heart is checked before Circle because a heart is also roughly closed
    and somewhat circular. Triangle before Rectangle because 3 vertices
    is a subset check of 4.

    Args:
        normalized_path: List of (x, y) tuples normalized to [0, 1].

    Returns:
        Dictionary with keys:
            "shape": str — name of the recognized shape
            "confidence": float — confidence score [0, 1]
            "simplified_path": list — simplified vertex positions
    """
    if len(normalized_path) < MIN_PATH_POINTS:
        return {
            "shape": "UNKNOWN",
            "confidence": 0.0,
            "simplified_path": normalized_path,
        }

    pts = np.array(normalized_path, dtype=np.float64)

    # Compute common properties
    centroid = pts.mean(axis=0)
    distances_from_centroid = np.sqrt(
        np.sum((pts - centroid) ** 2, axis=1)
    )
    path_length = _total_path_length(pts)
    start_end_dist = np.sqrt(np.sum((pts[0] - pts[-1]) ** 2))
    is_closed = start_end_dist < CIRCLE_CLOSURE_THRESHOLD * path_length if path_length > 0 else False

    bbox = _bounding_box(pts)
    bbox_width = bbox[2] - bbox[0]
    bbox_height = bbox[3] - bbox[1]
    aspect_ratio = bbox_width / bbox_height if bbox_height > 1e-6 else 1.0

    # Simplified path using Ramer-Douglas-Peucker via OpenCV
    simplified = _simplify_path(pts)

    # Collect all results and return the best
    results = []

    # 1. Heart (before circle — both are closed)
    conf = _check_heart(pts, centroid, is_closed, start_end_dist, path_length)
    if conf > 0:
        results.append(("HEART", conf, simplified))

    # 2. Circle
    conf = _check_circle(
        pts, centroid, distances_from_centroid, is_closed,
        aspect_ratio, start_end_dist, path_length,
    )
    if conf > 0:
        results.append(("CIRCLE", conf, simplified))

    # 3. Triangle
    conf = _check_triangle(pts, simplified)
    if conf > 0:
        results.append(("TRIANGLE", conf, simplified))

    # 4. Rectangle / Square
    shape_name, conf = _check_rectangle(pts, simplified, aspect_ratio)
    if conf > 0:
        results.append((shape_name, conf, simplified))

    # 5. Star
    conf = _check_star(pts, centroid, distances_from_centroid)
    if conf > 0:
        results.append(("STAR", conf, simplified))

    # 6. Zigzag
    conf = _check_zigzag(pts)
    if conf > 0:
        results.append(("ZIGZAG", conf, simplified))

    # 7. Checkmark
    conf = _check_checkmark(pts)
    if conf > 0:
        results.append(("CHECKMARK", conf, simplified))

    # 8. Infinity
    conf = _check_infinity(pts, centroid)
    if conf > 0:
        results.append(("INFINITY", conf, simplified))

    # 9. Spiral
    conf = _check_spiral(pts, centroid, distances_from_centroid, is_closed)
    if conf > 0:
        results.append(("SPIRAL", conf, simplified))

    if not results:
        return {
            "shape": "UNKNOWN",
            "confidence": 0.0,
            "simplified_path": normalized_path,
        }

    # Pick the highest-confidence result
    results.sort(key=lambda r: r[1], reverse=True)
    best = results[0]

    return {
        "shape": best[0],
        "confidence": round(best[1], 2),
        "simplified_path": best[2].tolist() if isinstance(best[2], np.ndarray) else best[2],
    }


def get_all_confidences(
    normalized_path: List[Tuple[float, float]],
) -> Dict[str, float]:
    """Compute confidence scores for ALL shapes (useful for --debug mode).

    Args:
        normalized_path: List of (x, y) tuples normalized to [0, 1].

    Returns:
        Dictionary mapping shape name → confidence score.
    """
    if len(normalized_path) < MIN_PATH_POINTS:
        return {s: 0.0 for s in [
            "CIRCLE", "HEART", "TRIANGLE", "RECTANGLE", "SQUARE",
            "STAR", "ZIGZAG", "CHECKMARK", "INFINITY", "SPIRAL",
        ]}

    pts = np.array(normalized_path, dtype=np.float64)
    centroid = pts.mean(axis=0)
    distances_from_centroid = np.sqrt(np.sum((pts - centroid) ** 2, axis=1))
    path_length = _total_path_length(pts)
    start_end_dist = np.sqrt(np.sum((pts[0] - pts[-1]) ** 2))
    is_closed = start_end_dist < CIRCLE_CLOSURE_THRESHOLD * path_length if path_length > 0 else False
    bbox = _bounding_box(pts)
    bbox_width = bbox[2] - bbox[0]
    bbox_height = bbox[3] - bbox[1]
    aspect_ratio = bbox_width / bbox_height if bbox_height > 1e-6 else 1.0
    simplified = _simplify_path(pts)

    confs = {}
    confs["HEART"] = _check_heart(pts, centroid, is_closed, start_end_dist, path_length)
    confs["CIRCLE"] = _check_circle(
        pts, centroid, distances_from_centroid, is_closed,
        aspect_ratio, start_end_dist, path_length,
    )
    confs["TRIANGLE"] = _check_triangle(pts, simplified)
    shape_name, rect_conf = _check_rectangle(pts, simplified, aspect_ratio)
    confs["RECTANGLE"] = rect_conf if shape_name == "RECTANGLE" else 0.0
    confs["SQUARE"] = rect_conf if shape_name == "SQUARE" else 0.0
    confs["STAR"] = _check_star(pts, centroid, distances_from_centroid)
    confs["ZIGZAG"] = _check_zigzag(pts)
    confs["CHECKMARK"] = _check_checkmark(pts)
    confs["INFINITY"] = _check_infinity(pts, centroid)
    confs["SPIRAL"] = _check_spiral(pts, centroid, distances_from_centroid, is_closed)

    return {k: round(v, 2) for k, v in confs.items()}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def _total_path_length(pts: np.ndarray) -> float:
    """Compute the total arc length of the path.

    Args:
        pts: Nx2 array of path points.

    Returns:
        Total Euclidean distance along the path.
    """
    if len(pts) < 2:
        return 0.0
    diffs = np.diff(pts, axis=0)
    segment_lengths = np.sqrt(np.sum(diffs ** 2, axis=1))
    return float(np.sum(segment_lengths))


def _bounding_box(pts: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute the axis-aligned bounding box of the path.

    Args:
        pts: Nx2 array of path points.

    Returns:
        (min_x, min_y, max_x, max_y).
    """
    return (
        float(pts[:, 0].min()),
        float(pts[:, 1].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].max()),
    )


def _simplify_path(pts: np.ndarray, epsilon_factor: float = 0.03) -> np.ndarray:
    """Simplify the path using the Ramer-Douglas-Peucker algorithm via OpenCV.

    Args:
        pts: Nx2 array of path points (float64).
        epsilon_factor: Fraction of the arc length used as epsilon.

    Returns:
        Mx2 array of simplified vertices.
    """
    arc_len = cv2.arcLength(
        pts.reshape(-1, 1, 2).astype(np.float32), closed=False
    )
    epsilon = epsilon_factor * arc_len
    approx = cv2.approxPolyDP(
        pts.reshape(-1, 1, 2).astype(np.float32), epsilon, closed=False
    )
    return approx.reshape(-1, 2)


def _angle_at_vertex(
    p1: np.ndarray, vertex: np.ndarray, p2: np.ndarray
) -> float:
    """Compute the interior angle (in degrees) at a vertex.

    Args:
        p1: Point before the vertex.
        vertex: The vertex point.
        p2: Point after the vertex.

    Returns:
        Angle in degrees [0, 180].
    """
    v1 = p1 - vertex
    v2 = p2 - vertex
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def _count_direction_flips(pts: np.ndarray) -> int:
    """Count horizontal direction reversals in the path.

    A flip occurs when the horizontal movement direction changes from
    left-to-right to right-to-left or vice versa.

    Args:
        pts: Nx2 array of path points.

    Returns:
        Number of horizontal direction changes.
    """
    if len(pts) < 3:
        return 0

    dx = np.diff(pts[:, 0])
    # Remove near-zero movements
    significant = dx[np.abs(dx) > 1e-4]
    if len(significant) < 2:
        return 0

    signs = np.sign(significant)
    flips = np.sum(np.abs(np.diff(signs)) > 0)
    return int(flips)


def _find_crossings(pts: np.ndarray, x_line: float) -> int:
    """Count how many times the path crosses a vertical line at x=x_line.

    Args:
        pts: Nx2 array of path points.
        x_line: The x-coordinate of the vertical line to check.

    Returns:
        Number of crossings.
    """
    crossings = 0
    for i in range(len(pts) - 1):
        x1, x2 = pts[i, 0], pts[i + 1, 0]
        if (x1 < x_line and x2 >= x_line) or (x1 >= x_line and x2 < x_line):
            crossings += 1
    return crossings


def _find_self_intersections(pts: np.ndarray) -> int:
    """Count approximate self-intersections in the path.

    Uses a simplified check: divides path into segments and checks
    for crossings between non-adjacent segments.

    Args:
        pts: Nx2 array of path points.

    Returns:
        Number of self-intersection points detected.
    """
    n = len(pts)
    if n < 4:
        return 0

    # Sample segments to avoid O(n^2) on long paths
    step = max(1, n // 100)
    segments = []
    for i in range(0, n - 1, step):
        segments.append((pts[i], pts[min(i + step, n - 1)]))

    intersections = 0
    for i in range(len(segments)):
        for j in range(i + 2, len(segments)):
            if _segments_intersect(
                segments[i][0], segments[i][1],
                segments[j][0], segments[j][1],
            ):
                intersections += 1

    return intersections


def _segments_intersect(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> bool:
    """Check if line segment p1-p2 intersects with p3-p4.

    Uses the cross-product orientation test.

    Args:
        p1, p2: Endpoints of the first segment.
        p3, p4: Endpoints of the second segment.

    Returns:
        True if segments intersect, False otherwise.
    """
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1 = cross(p3, p4, p1)
    d2 = cross(p3, p4, p2)
    d3 = cross(p1, p2, p3)
    d4 = cross(p1, p2, p4)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
       ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True

    return False


# =============================================================================
# SHAPE DETECTION FUNCTIONS
# =============================================================================


def _check_circle(
    pts: np.ndarray,
    centroid: np.ndarray,
    distances: np.ndarray,
    is_closed: bool,
    aspect_ratio: float,
    start_end_dist: float,
    path_length: float,
) -> float:
    """Detect a circle in the drawn path.

    Algorithm:
    1. Check that the path is closed (start ≈ end).
    2. Check bounding box aspect ratio is roughly square.
    3. Check radial distance variance from centroid is low
       (std < 20% of mean radius).

    Args:
        pts: Nx2 array of normalized path points.
        centroid: (x, y) centroid of the path.
        distances: Array of distances from each point to centroid.
        is_closed: Whether start and end are close together.
        aspect_ratio: Width/height of bounding box.
        start_end_dist: Distance between start and end points.
        path_length: Total arc length of the path.

    Returns:
        Confidence score [0, 1]. Returns 0 if not a circle.
    """
    if not is_closed:
        return 0.0

    if not (CIRCLE_ASPECT_RATIO_MIN <= aspect_ratio <= CIRCLE_ASPECT_RATIO_MAX):
        return 0.0

    mean_radius = np.mean(distances)
    if mean_radius < 1e-6:
        return 0.0

    std_radius = np.std(distances)
    radial_ratio = std_radius / mean_radius

    if radial_ratio > CIRCLE_RADIAL_STD_RATIO:
        return 0.0

    # Confidence: lower radial variance → higher confidence
    # Perfect circle = 0 variance → confidence = 1.0
    confidence = max(0.0, 1.0 - (radial_ratio / CIRCLE_RADIAL_STD_RATIO))

    # Boost for good aspect ratio (closer to 1.0)
    aspect_score = 1.0 - abs(aspect_ratio - 1.0) / 0.3
    confidence *= max(0.3, aspect_score)

    # Boost for good closure
    closure_score = 1.0 - (start_end_dist / (CIRCLE_CLOSURE_THRESHOLD * path_length + 1e-9))
    confidence *= max(0.3, closure_score)

    return min(1.0, confidence)


def _check_heart(
    pts: np.ndarray,
    centroid: np.ndarray,
    is_closed: bool,
    start_end_dist: float,
    path_length: float,
) -> float:
    """Detect a heart shape in the drawn path.

    Algorithm:
    1. Check the path is closed (≈ start meets end).
    2. Look for two distinct humps (local maxima of -Y, i.e. topmost
       points) in the top half of the bounding box.
    3. Check for a single sharp vertex (minimum Y = bottom point)
       forming a V-shape at the bottom.

    The Y axis is inverted (top of screen = smaller Y), so "top humps"
    are local minima in Y, and the "bottom point" is maximal Y.

    Args:
        pts: Nx2 array of normalized path points.
        centroid: (x, y) centroid.
        is_closed: Whether path is closed.
        start_end_dist: Distance between start and end.
        path_length: Total arc length.

    Returns:
        Confidence score [0, 1]. Returns 0 if not a heart.
    """
    # Heart closure can be slightly looser
    heart_closed = start_end_dist < HEART_CLOSURE_THRESHOLD * path_length if path_length > 0 else False
    if not heart_closed:
        return 0.0

    min_y = pts[:, 1].min()
    max_y = pts[:, 1].max()
    y_range = max_y - min_y
    if y_range < 1e-6:
        return 0.0

    # Top half: points where y < centroid_y (remember: smaller y = higher on screen)
    mid_y = (min_y + max_y) / 2.0
    top_mask = pts[:, 1] < mid_y

    if np.sum(top_mask) < 5:
        return 0.0

    # Look for two humps in the top half
    # Resample the top-half points by angle from centroid
    top_pts = pts[top_mask]

    # Sort top points by x coordinate
    sorted_indices = np.argsort(top_pts[:, 0])
    sorted_top = top_pts[sorted_indices]

    # Find local minima in Y among top points (humps = points going UP = low Y)
    # Smooth with a window to avoid noise
    y_vals = sorted_top[:, 1]
    window = max(3, len(y_vals) // 10)

    # Simple peak detection: look for local minima in y (topmost points)
    humps = []
    for i in range(window, len(y_vals) - window):
        left_mean = np.mean(y_vals[max(0, i - window):i])
        right_mean = np.mean(y_vals[i + 1:i + window + 1])
        if y_vals[i] < left_mean and y_vals[i] < right_mean:
            humps.append(i)

    # Merge nearby humps
    merged_humps = _merge_nearby_indices(humps, min_gap=len(y_vals) // 5)

    if len(merged_humps) < HEART_MIN_HUMPS:
        return 0.0

    # Check for bottom vertex (max Y = bottom of heart, should be sharp)
    bottom_idx = np.argmax(pts[:, 1])
    bottom_pt = pts[bottom_idx]

    # Check sharpness: points near the bottom should converge to a point
    bottom_region = pts[np.abs(pts[:, 1] - max_y) < 0.15 * y_range]
    if len(bottom_region) < 2:
        return 0.0

    bottom_x_spread = bottom_region[:, 0].max() - bottom_region[:, 0].min()
    sharpness = 1.0 - (bottom_x_spread / (pts[:, 0].max() - pts[:, 0].min() + 1e-9))

    confidence = 0.5
    # Bonus for exactly 2 humps
    if len(merged_humps) == 2:
        confidence += 0.25
    elif len(merged_humps) >= 2:
        confidence += 0.1

    # Bonus for sharp bottom
    confidence += 0.25 * max(0.0, sharpness)

    return min(1.0, confidence)


def _merge_nearby_indices(indices: List[int], min_gap: int) -> List[int]:
    """Merge indices that are within min_gap of each other.

    Args:
        indices: Sorted list of integer indices.
        min_gap: Minimum gap required between merged groups.

    Returns:
        List of representative indices (one per merged group).
    """
    if not indices:
        return []

    merged = [indices[0]]
    for idx in indices[1:]:
        if idx - merged[-1] >= max(1, min_gap):
            merged.append(idx)

    return merged


def _check_triangle(pts: np.ndarray, simplified: np.ndarray) -> float:
    """Detect a triangle.

    Algorithm:
    Use Ramer-Douglas-Peucker (via OpenCV) to simplify the path. If the
    simplified path has exactly 3 dominant corners (vertices), classify
    as triangle.

    Args:
        pts: Nx2 array of normalized path points.
        simplified: Pre-simplified path vertices.

    Returns:
        Confidence score [0, 1]. Returns 0 if not a triangle.
    """
    # Try multiple epsilon values to find 3 vertices
    for eps_factor in [0.03, 0.04, 0.05, 0.06, 0.08]:
        simp = _simplify_path(pts, eps_factor)
        n_vertices = len(simp)
        if n_vertices == TRIANGLE_VERTICES or n_vertices == TRIANGLE_VERTICES + 1:
            # Check that the path is reasonably closed for a triangle
            start_end = np.sqrt(np.sum((pts[0] - pts[-1]) ** 2))
            path_len = _total_path_length(pts)
            if path_len > 0 and start_end < 0.25 * path_len:
                # Compute interior angles
                verts = simp[:TRIANGLE_VERTICES]
                angles = []
                for i in range(len(verts)):
                    p1 = verts[(i - 1) % len(verts)]
                    v = verts[i]
                    p2 = verts[(i + 1) % len(verts)]
                    angles.append(_angle_at_vertex(p1, v, p2))

                angle_sum = sum(angles)
                # Triangle angles should sum to ~180°
                angle_deviation = abs(angle_sum - 180.0)
                if angle_deviation < 40:
                    confidence = max(0.4, 1.0 - angle_deviation / 40.0)
                    return min(1.0, confidence)

    return 0.0


def _check_rectangle(
    pts: np.ndarray, simplified: np.ndarray, aspect_ratio: float
) -> Tuple[str, float]:
    """Detect a rectangle or square.

    Algorithm:
    Simplify path, check for 4 vertices, verify all angles are ~90°.
    If aspect ratio is near 1:1, label as Square; otherwise Rectangle.

    Args:
        pts: Nx2 array of normalized path points.
        simplified: Pre-simplified path vertices.
        aspect_ratio: Bounding box width / height.

    Returns:
        Tuple of (shape_name, confidence). shape_name is "SQUARE" or
        "RECTANGLE". Returns ("RECTANGLE", 0.0) if not detected.
    """
    for eps_factor in [0.03, 0.04, 0.05, 0.06, 0.08]:
        simp = _simplify_path(pts, eps_factor)
        n_vertices = len(simp)
        if n_vertices == RECT_VERTICES or n_vertices == RECT_VERTICES + 1:
            verts = simp[:RECT_VERTICES]

            # Check closure
            start_end = np.sqrt(np.sum((pts[0] - pts[-1]) ** 2))
            path_len = _total_path_length(pts)
            if path_len > 0 and start_end > 0.25 * path_len:
                continue

            # Check all angles are ~90°
            angles = []
            for i in range(len(verts)):
                p1 = verts[(i - 1) % len(verts)]
                v = verts[i]
                p2 = verts[(i + 1) % len(verts)]
                angles.append(_angle_at_vertex(p1, v, p2))

            angle_deviations = [abs(a - 90.0) for a in angles]
            max_deviation = max(angle_deviations)

            if max_deviation <= RECT_ANGLE_TOLERANCE:
                avg_deviation = np.mean(angle_deviations)
                confidence = max(0.5, 1.0 - avg_deviation / RECT_ANGLE_TOLERANCE)

                if SQUARE_ASPECT_RATIO_MIN <= aspect_ratio <= SQUARE_ASPECT_RATIO_MAX:
                    return ("SQUARE", min(1.0, confidence))
                else:
                    return ("RECTANGLE", min(1.0, confidence))

    return ("RECTANGLE", 0.0)


def _check_star(
    pts: np.ndarray,
    centroid: np.ndarray,
    distances: np.ndarray,
) -> float:
    """Detect a 5-pointed star.

    Algorithm:
    Check for alternating local maxima and minima in the distance from
    the centroid. A 5-pointed star has 5 outer peaks (far from center)
    alternating with 5 inner valleys (close to center).

    Args:
        pts: Nx2 array of normalized path points.
        centroid: (x, y) centroid of the path.
        distances: Distance of each point from centroid.

    Returns:
        Confidence score [0, 1]. Returns 0 if not a star.
    """
    if len(distances) < 20:
        return 0.0

    # Smooth the distances
    window = max(3, len(distances) // 20)
    smoothed_d = np.convolve(distances, np.ones(window) / window, mode="same")

    # Find local maxima and minima
    local_max = []
    local_min = []

    for i in range(1, len(smoothed_d) - 1):
        if smoothed_d[i] > smoothed_d[i - 1] and smoothed_d[i] > smoothed_d[i + 1]:
            local_max.append((i, smoothed_d[i]))
        if smoothed_d[i] < smoothed_d[i - 1] and smoothed_d[i] < smoothed_d[i + 1]:
            local_min.append((i, smoothed_d[i]))

    # Merge nearby peaks
    merged_max = _merge_peaks(local_max, min_gap=len(smoothed_d) // 12)
    merged_min = _merge_peaks(local_min, min_gap=len(smoothed_d) // 12)

    n_max = len(merged_max)
    n_min = len(merged_min)

    if not (STAR_MIN_OUTER_POINTS <= n_max <= STAR_MAX_OUTER_POINTS):
        return 0.0

    if n_min < STAR_MIN_OUTER_POINTS - 1:
        return 0.0

    # Check alternation ratio (inner radius should be significantly less than outer)
    if merged_max and merged_min:
        avg_max_dist = np.mean([m[1] for m in merged_max])
        avg_min_dist = np.mean([m[1] for m in merged_min])

        if avg_max_dist < 1e-6:
            return 0.0

        ratio = avg_min_dist / avg_max_dist
        if ratio > (1.0 - STAR_RADIAL_ALTERNATION_MIN):
            return 0.0

        # Confidence based on how close to 5 peaks and good alternation
        peak_score = 1.0 - abs(n_max - 5) / 3.0
        alt_score = 1.0 - ratio
        confidence = 0.5 * peak_score + 0.5 * alt_score

        return max(0.0, min(1.0, confidence))

    return 0.0


def _merge_peaks(
    peaks: List[Tuple[int, float]], min_gap: int
) -> List[Tuple[int, float]]:
    """Merge nearby peaks, keeping the one with the largest value.

    Args:
        peaks: List of (index, value) tuples.
        min_gap: Minimum index gap between distinct peaks.

    Returns:
        List of merged (index, value) tuples.
    """
    if not peaks:
        return []

    merged = [peaks[0]]
    for idx, val in peaks[1:]:
        if idx - merged[-1][0] < max(1, min_gap):
            # Keep the peak with the larger value
            if val > merged[-1][1]:
                merged[-1] = (idx, val)
        else:
            merged.append((idx, val))

    return merged


def _check_zigzag(pts: np.ndarray) -> float:
    """Detect a zigzag / lightning bolt pattern.

    Algorithm:
    Count the number of horizontal direction flips. If the path
    reverses horizontal direction more than ZIGZAG_MIN_DIRECTION_FLIPS
    times, it's a zigzag.

    Args:
        pts: Nx2 array of normalized path points.

    Returns:
        Confidence score [0, 1]. Returns 0 if not a zigzag.
    """
    flips = _count_direction_flips(pts)

    if flips < ZIGZAG_MIN_DIRECTION_FLIPS:
        return 0.0

    # More flips → higher confidence, capped at 1.0
    confidence = min(1.0, 0.5 + (flips - ZIGZAG_MIN_DIRECTION_FLIPS) * 0.1)
    return confidence


def _check_checkmark(pts: np.ndarray) -> float:
    """Detect a checkmark / tick mark.

    Algorithm:
    The path should have two dominant segments:
    1. First segment goes downward-right (decreasing X + increasing Y,
       or just going down).
    2. Second segment goes upward-right (increasing X + decreasing Y).
    3. There is a single low vertex (minimum Y) near the transition.

    The checkmark has a single sharp bottom vertex where the two
    segments meet.

    Args:
        pts: Nx2 array of normalized path points.

    Returns:
        Confidence score [0, 1]. Returns 0 if not a checkmark.
    """
    if len(pts) < 10:
        return 0.0

    # Find the lowest point (max Y in screen coords)
    bottom_idx = np.argmax(pts[:, 1])

    # Must not be at the very start or end
    if bottom_idx < len(pts) * 0.15 or bottom_idx > len(pts) * 0.85:
        return 0.0

    # Split into two segments
    seg1 = pts[:bottom_idx + 1]
    seg2 = pts[bottom_idx:]

    if len(seg1) < 3 or len(seg2) < 3:
        return 0.0

    # Segment 1: should generally go downward (increasing Y)
    seg1_dy = seg1[-1, 1] - seg1[0, 1]  # Should be positive (going down)

    # Segment 2: should generally go upward (decreasing Y) and rightward
    seg2_dy = seg2[-1, 1] - seg2[0, 1]  # Should be negative (going up)
    seg2_dx = seg2[-1, 0] - seg2[0, 0]  # Should be positive (going right)

    if seg1_dy <= 0 or seg2_dy >= 0:
        return 0.0

    # Check that segment 2 goes rightward
    if seg2_dx <= 0:
        return 0.0

    # Confidence based on angle sharpness at the bottom
    y_range = pts[:, 1].max() - pts[:, 1].min()
    if y_range < 1e-6:
        return 0.0

    # How much does each segment travel vertically relative to total height
    seg1_coverage = abs(seg1_dy) / y_range
    seg2_coverage = abs(seg2_dy) / y_range

    confidence = 0.4
    confidence += 0.3 * min(1.0, seg1_coverage)
    confidence += 0.3 * min(1.0, seg2_coverage)

    return min(1.0, confidence)


def _check_infinity(pts: np.ndarray, centroid: np.ndarray) -> float:
    """Detect an infinity symbol (∞).

    Algorithm:
    1. The path crosses itself once in the middle.
    2. Two lobes: one left of centroid, one right.
    3. Path crosses over the centroid X line at least twice.

    Args:
        pts: Nx2 array of normalized path points.
        centroid: (x, y) centroid of the path.

    Returns:
        Confidence score [0, 1]. Returns 0 if not infinity.
    """
    # Check crossings over centroid X line
    crossings = _find_crossings(pts, centroid[0])

    if crossings < INFINITY_MIN_CROSSINGS:
        return 0.0

    # Check for left and right lobes
    left_pts = pts[pts[:, 0] < centroid[0]]
    right_pts = pts[pts[:, 0] >= centroid[0]]

    if len(left_pts) < 5 or len(right_pts) < 5:
        return 0.0

    # Both lobes should have reasonable Y spread
    left_y_spread = left_pts[:, 1].max() - left_pts[:, 1].min()
    right_y_spread = right_pts[:, 1].max() - right_pts[:, 1].min()

    y_range = pts[:, 1].max() - pts[:, 1].min()
    if y_range < 1e-6:
        return 0.0

    left_ratio = left_y_spread / y_range
    right_ratio = right_y_spread / y_range

    if left_ratio < 0.3 or right_ratio < 0.3:
        return 0.0

    # Check for self-intersection
    self_intersections = _find_self_intersections(pts)

    confidence = 0.3
    # More crossings of center = better
    confidence += min(0.3, crossings * 0.1)
    # Self-intersections confirm infinity
    if self_intersections > 0:
        confidence += 0.2
    # Balanced lobes
    lobe_balance = 1.0 - abs(left_ratio - right_ratio)
    confidence += 0.2 * lobe_balance

    return min(1.0, confidence)


def _check_spiral(
    pts: np.ndarray,
    centroid: np.ndarray,
    distances: np.ndarray,
    is_closed: bool,
) -> float:
    """Detect a spiral.

    Algorithm:
    1. Path is NOT closed (start and end are far apart).
    2. Distance from centroid continuously increases (or decreases)
       as the path progresses.
    3. Check monotonicity of radial distances.

    Args:
        pts: Nx2 array of normalized path points.
        centroid: (x, y) centroid.
        distances: Array of distances from centroid.
        is_closed: Whether path start ≈ end.

    Returns:
        Confidence score [0, 1]. Returns 0 if not a spiral.
    """
    # Spiral should NOT be closed
    if is_closed:
        return 0.0

    if len(distances) < 20:
        return 0.0

    # Smooth distances to reduce noise
    window = max(3, len(distances) // 15)
    smoothed = np.convolve(distances, np.ones(window) / window, mode="valid")

    if len(smoothed) < 5:
        return 0.0

    # Check monotonicity: count how many successive differences are positive
    diffs = np.diff(smoothed)
    n_increasing = np.sum(diffs > 0)
    n_decreasing = np.sum(diffs < 0)
    n_total = len(diffs)

    if n_total == 0:
        return 0.0

    # Either mostly increasing or mostly decreasing
    mono_fraction = max(n_increasing, n_decreasing) / n_total

    if mono_fraction < SPIRAL_MONOTONIC_FRACTION:
        return 0.0

    # The path should wind around: check angular coverage
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
    angle_diffs = np.diff(np.unwrap(angles))
    total_rotation = abs(np.sum(angle_diffs))

    # Spiral should have at least ~1.5 full rotations
    if total_rotation < 3 * np.pi:
        return 0.0

    # Confidence from monotonicity and rotation
    mono_score = (mono_fraction - SPIRAL_MONOTONIC_FRACTION) / (1.0 - SPIRAL_MONOTONIC_FRACTION)
    rotation_score = min(1.0, total_rotation / (4 * np.pi))

    confidence = 0.4 * mono_score + 0.6 * rotation_score
    return min(1.0, max(0.0, confidence))
