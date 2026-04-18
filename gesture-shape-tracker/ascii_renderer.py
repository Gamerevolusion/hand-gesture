"""
ascii_renderer.py — ASCII art generation for recognized shapes.

Accepts a shape name and the user's recorded path, then generates
a grid of ASCII characters representing the recognized shape or the
raw drawn path for unknown shapes.

Grid size: 64 wide × 32 tall.
"""

import math
import numpy as np
from typing import List, Tuple, Optional


# Grid dimensions
GRID_WIDTH = 64
GRID_HEIGHT = 32

# ASCII characters for each shape
SHAPE_CHARS = {
    "CIRCLE": "O",
    "HEART": "*",
    "TRIANGLE": "*",
    "RECTANGLE_CORNER": "#",
    "RECTANGLE_HORIZ": "-",
    "RECTANGLE_VERT": "|",
    "SQUARE_CORNER": "#",
    "SQUARE_HORIZ": "-",
    "SQUARE_VERT": "|",
    "STAR": "*",
    "ZIGZAG_FWD": "/",
    "ZIGZAG_BWD": "\\",
    "CHECKMARK_FWD": "/",
    "CHECKMARK_BWD": "\\",
    "INFINITY": "~",
    "SPIRAL": "@",
    "UNKNOWN": ".",
}


def render_shape(
    shape_name: str,
    grid_path: List[Tuple[int, int]],
    width: int = GRID_WIDTH,
    height: int = GRID_HEIGHT,
) -> List[str]:
    """Render a recognized shape as ASCII art on a character grid.

    For recognized shapes, draws a mathematically perfect representation.
    For unknown shapes, plots the user's actual drawn path as dots.

    Args:
        shape_name: Name of the recognized shape (e.g. "CIRCLE", "HEART").
        grid_path: List of (col, row) integer tuples mapped to the grid.
        width: Width of the ASCII grid (default 64).
        height: Height of the ASCII grid (default 32).

    Returns:
        List of strings, one per row, representing the ASCII art.
    """
    grid = [[" " for _ in range(width)] for _ in range(height)]

    renderer_map = {
        "CIRCLE": _render_circle,
        "HEART": _render_heart,
        "TRIANGLE": _render_triangle,
        "RECTANGLE": _render_rectangle,
        "SQUARE": _render_square,
        "STAR": _render_star,
        "ZIGZAG": _render_zigzag,
        "CHECKMARK": _render_checkmark,
        "INFINITY": _render_infinity,
        "SPIRAL": _render_spiral,
    }

    renderer = renderer_map.get(shape_name.upper())

    if renderer:
        renderer(grid, width, height)
    else:
        _render_unknown(grid, grid_path, width, height)

    return ["".join(row) for row in grid]


def _set_pixel(
    grid: List[List[str]], col: int, row: int, char: str,
    width: int = GRID_WIDTH, height: int = GRID_HEIGHT,
) -> None:
    """Safely set a character at a grid position.

    Args:
        grid: The 2D character grid.
        col: Column index (x).
        row: Row index (y).
        char: The character to place.
        width: Grid width.
        height: Grid height.
    """
    if 0 <= row < height and 0 <= col < width:
        grid[row][col] = char


def _render_circle(
    grid: List[List[str]], width: int, height: int
) -> None:
    """Draw a mathematically perfect circle using 'O' characters.

    Uses the parametric circle equation to place characters along
    the circumference, centered in the grid.

    Args:
        grid: The 2D character grid to draw on.
        width: Grid width.
        height: Grid height.
    """
    cx = width // 2
    cy = height // 2
    # Use slightly smaller radius to fit in grid with padding
    rx = width // 2 - 4  # horizontal radius
    ry = height // 2 - 3  # vertical radius (account for char aspect ratio)

    char = SHAPE_CHARS["CIRCLE"]
    steps = 200

    for i in range(steps):
        angle = 2 * math.pi * i / steps
        col = int(cx + rx * math.cos(angle))
        row = int(cy + ry * math.sin(angle))
        _set_pixel(grid, col, row, char, width, height)


def _render_heart(
    grid: List[List[str]], width: int, height: int
) -> None:
    """Draw a mathematically perfect heart using '♥' characters.

    Uses the parametric heart curve equation:
        x = 16 sin³(t)
        y = 13 cos(t) - 5 cos(2t) - 2 cos(3t) - cos(4t)

    Args:
        grid: The 2D character grid to draw on.
        width: Grid width.
        height: Grid height.
    """
    char = SHAPE_CHARS["HEART"]
    steps = 300

    # Generate heart curve points
    points = []
    for i in range(steps):
        t = 2 * math.pi * i / steps
        x = 16 * (math.sin(t) ** 3)
        y = -(13 * math.cos(t) - 5 * math.cos(2 * t) -
              2 * math.cos(3 * t) - math.cos(4 * t))
        points.append((x, y))

    # Normalize to grid
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    pad = 3
    for x, y in points:
        col = int((x - min_x) / (max_x - min_x + 1e-9) * (width - 2 * pad) + pad)
        row = int((y - min_y) / (max_y - min_y + 1e-9) * (height - 2 * pad) + pad)
        _set_pixel(grid, col, row, char, width, height)


def _render_triangle(
    grid: List[List[str]], width: int, height: int
) -> None:
    """Draw an equilateral triangle using '*' characters.

    Draws three edges connecting the three vertices of an equilateral
    triangle centered in the grid.

    Args:
        grid: The 2D character grid to draw on.
        width: Grid width.
        height: Grid height.
    """
    char = SHAPE_CHARS["TRIANGLE"]
    pad = 3

    # Equilateral triangle vertices
    top = (width // 2, pad)
    bottom_left = (pad, height - pad - 1)
    bottom_right = (width - pad - 1, height - pad - 1)

    _draw_line(grid, top[0], top[1], bottom_left[0], bottom_left[1], char, width, height)
    _draw_line(grid, bottom_left[0], bottom_left[1], bottom_right[0], bottom_right[1], char, width, height)
    _draw_line(grid, bottom_right[0], bottom_right[1], top[0], top[1], char, width, height)


def _render_rectangle(
    grid: List[List[str]], width: int, height: int
) -> None:
    """Draw a rectangle using '#', '-', and '|' characters.

    '#' for corners, '-' for horizontal edges, '|' for vertical.

    Args:
        grid: The 2D character grid to draw on.
        width: Grid width.
        height: Grid height.
    """
    pad_x = 6
    pad_y = 4

    left = pad_x
    right = width - pad_x - 1
    top = pad_y
    bottom = height - pad_y - 1

    # Corners
    _set_pixel(grid, left, top, "#", width, height)
    _set_pixel(grid, right, top, "#", width, height)
    _set_pixel(grid, left, bottom, "#", width, height)
    _set_pixel(grid, right, bottom, "#", width, height)

    # Top and bottom edges
    for col in range(left + 1, right):
        _set_pixel(grid, col, top, "-", width, height)
        _set_pixel(grid, col, bottom, "-", width, height)

    # Left and right edges
    for row in range(top + 1, bottom):
        _set_pixel(grid, left, row, "|", width, height)
        _set_pixel(grid, right, row, "|", width, height)


def _render_square(
    grid: List[List[str]], width: int, height: int
) -> None:
    """Draw a square using '#', '-', and '|' characters.

    The square is centered and uses the smaller dimension to ensure
    equal side lengths in character space.

    Args:
        grid: The 2D character grid to draw on.
        width: Grid width.
        height: Grid height.
    """
    # Make it square-ish, accounting for character aspect ratio (~2:1)
    side = min(width - 10, (height - 6) * 2)
    pad_x = (width - side) // 2
    pad_y = (height - side // 2) // 2

    left = pad_x
    right = pad_x + side
    top = pad_y
    bottom = pad_y + side // 2

    right = min(right, width - 1)
    bottom = min(bottom, height - 1)

    # Corners
    _set_pixel(grid, left, top, "#", width, height)
    _set_pixel(grid, right, top, "#", width, height)
    _set_pixel(grid, left, bottom, "#", width, height)
    _set_pixel(grid, right, bottom, "#", width, height)

    # Top and bottom edges
    for col in range(left + 1, right):
        _set_pixel(grid, col, top, "-", width, height)
        _set_pixel(grid, col, bottom, "-", width, height)

    # Left and right edges
    for row in range(top + 1, bottom):
        _set_pixel(grid, left, row, "|", width, height)
        _set_pixel(grid, right, row, "|", width, height)


def _render_star(
    grid: List[List[str]], width: int, height: int
) -> None:
    """Draw a 5-pointed star using '★' characters.

    Generates alternating outer and inner vertices and connects them
    sequentially.

    Args:
        grid: The 2D character grid to draw on.
        width: Grid width.
        height: Grid height.
    """
    char = SHAPE_CHARS["STAR"]
    cx = width // 2
    cy = height // 2
    outer_rx = width // 2 - 4
    outer_ry = height // 2 - 3
    inner_rx = outer_rx * 0.38
    inner_ry = outer_ry * 0.38

    # Generate star vertices (outer and inner alternating)
    vertices = []
    for i in range(5):
        # Outer vertex
        angle_out = -math.pi / 2 + 2 * math.pi * i / 5
        ox = int(cx + outer_rx * math.cos(angle_out))
        oy = int(cy + outer_ry * math.sin(angle_out))
        vertices.append((ox, oy))

        # Inner vertex
        angle_in = angle_out + math.pi / 5
        ix = int(cx + inner_rx * math.cos(angle_in))
        iy = int(cy + inner_ry * math.sin(angle_in))
        vertices.append((ix, iy))

    # Connect vertices sequentially
    for i in range(len(vertices)):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % len(vertices)]
        _draw_line(grid, x1, y1, x2, y2, char, width, height)


def _render_zigzag(
    grid: List[List[str]], width: int, height: int
) -> None:
    """Draw a zigzag pattern using '/' and '\\' characters.

    Creates a series of alternating diagonal segments.

    Args:
        grid: The 2D character grid to draw on.
        width: Grid width.
        height: Grid height.
    """
    pad = 4
    n_zigs = 5
    zig_width = (width - 2 * pad) / n_zigs

    top_y = pad
    bottom_y = height - pad - 1

    for i in range(n_zigs):
        x_start = int(pad + i * zig_width)
        x_mid = int(pad + (i + 0.5) * zig_width)
        x_end = int(pad + (i + 1) * zig_width)

        if i % 2 == 0:
            # Going down: use '\'
            _draw_line(grid, x_start, top_y, x_mid, bottom_y, "\\", width, height)
            _draw_line(grid, x_mid, bottom_y, x_end, top_y, "/", width, height)
        # The pairs handle both legs


def _render_checkmark(
    grid: List[List[str]], width: int, height: int
) -> None:
    """Draw a checkmark using '\\' and '/' characters.

    First segment goes down-right (\\), second goes up-right (/).

    Args:
        grid: The 2D character grid to draw on.
        width: Grid width.
        height: Grid height.
    """
    pad = 3

    # Start point (top-left area)
    start = (pad + 5, height // 2 - 2)
    # Bottom vertex (lower-center)
    bottom = (width // 3, height - pad - 1)
    # End point (top-right)
    end = (width - pad - 3, pad + 2)

    _draw_line(grid, start[0], start[1], bottom[0], bottom[1], "\\", width, height)
    _draw_line(grid, bottom[0], bottom[1], end[0], end[1], "/", width, height)


def _render_infinity(
    grid: List[List[str]], width: int, height: int
) -> None:
    """Draw an infinity symbol using '∞' or '*' characters.

    Uses the lemniscate of Bernoulli parametric equation.

    Args:
        grid: The 2D character grid to draw on.
        width: Grid width.
        height: Grid height.
    """
    char = SHAPE_CHARS["INFINITY"]
    cx = width // 2
    cy = height // 2
    a = width // 2 - 6  # half-width of the figure

    steps = 300
    for i in range(steps):
        t = 2 * math.pi * i / steps
        denom = 1 + math.sin(t) ** 2
        x = a * math.cos(t) / denom
        y = a * math.sin(t) * math.cos(t) / denom

        # Scale y for character aspect ratio
        col = int(cx + x)
        row = int(cy + y * (height - 8) / (width - 12 + 1e-9))
        _set_pixel(grid, col, row, char, width, height)


def _render_spiral(
    grid: List[List[str]], width: int, height: int
) -> None:
    """Draw a spiral using '@' characters.

    Uses an Archimedean spiral: r = a + b*θ.

    Args:
        grid: The 2D character grid to draw on.
        width: Grid width.
        height: Grid height.
    """
    char = SHAPE_CHARS["SPIRAL"]
    cx = width // 2
    cy = height // 2

    max_rx = width // 2 - 5
    max_ry = height // 2 - 3
    max_turns = 3
    steps = 400

    for i in range(steps):
        t = max_turns * 2 * math.pi * i / steps
        r_frac = i / steps  # 0 to 1
        rx = max_rx * r_frac
        ry = max_ry * r_frac

        col = int(cx + rx * math.cos(t))
        row = int(cy + ry * math.sin(t))
        _set_pixel(grid, col, row, char, width, height)


def _render_unknown(
    grid: List[List[str]],
    grid_path: List[Tuple[int, int]],
    width: int,
    height: int,
) -> None:
    """Plot the user's raw drawn path as dots on the grid.

    Used when no known shape is recognized.

    Args:
        grid: The 2D character grid to draw on.
        grid_path: List of (col, row) grid coordinates from the path.
        width: Grid width.
        height: Grid height.
    """
    char = SHAPE_CHARS["UNKNOWN"]
    for col, row in grid_path:
        _set_pixel(grid, col, row, char, width, height)

    # Also draw a large "?" in the center
    q_mark = [
        "  ???  ",
        " ?   ? ",
        "     ? ",
        "    ?  ",
        "   ?   ",
        "   ?   ",
        "       ",
        "   ?   ",
    ]

    start_row = height // 2 - len(q_mark) // 2
    start_col = width // 2 - len(q_mark[0]) // 2

    for r, line in enumerate(q_mark):
        for c, ch in enumerate(line):
            if ch == "?":
                _set_pixel(grid, start_col + c, start_row + r, "?", width, height)


def _draw_line(
    grid: List[List[str]],
    x1: int, y1: int,
    x2: int, y2: int,
    char: str,
    width: int, height: int,
) -> None:
    """Draw a line between two points using Bresenham's algorithm.

    Args:
        grid: The 2D character grid.
        x1, y1: Start point (col, row).
        x2, y2: End point (col, row).
        char: Character to draw the line with.
        width: Grid width.
        height: Grid height.
    """
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1
    err = dx - dy

    x, y = x1, y1
    while True:
        _set_pixel(grid, x, y, char, width, height)
        if x == x2 and y == y2:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
