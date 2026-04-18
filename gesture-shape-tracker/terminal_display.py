"""
terminal_display.py — Rich-based terminal UI for shape display.

Uses Rich's Live display, Panels, and styled text to show ASCII art
of recognized shapes with colored output, confidence bars, and a
rolling history of the last 3 detected shapes.
"""

import time
import threading
from typing import List, Optional, Dict, Any

from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.layout import Layout
from rich.table import Table
from rich.progress_bar import ProgressBar
from rich.live import Live
from rich.align import Align
from rich.columns import Columns
from rich import box


# Color mapping for each shape type
SHAPE_COLORS = {
    "CIRCLE": "cyan",
    "HEART": "red",
    "TRIANGLE": "green",
    "RECTANGLE": "blue",
    "SQUARE": "bright_blue",
    "STAR": "yellow",
    "ZIGZAG": "bright_magenta",
    "CHECKMARK": "bright_green",
    "INFINITY": "bright_cyan",
    "SPIRAL": "magenta",
    "UNKNOWN": "white",
}

# Emoji / symbol for each shape
SHAPE_ICONS = {
    "CIRCLE": "(O)",
    "HEART": "<3",
    "TRIANGLE": "^",
    "RECTANGLE": "[-]",
    "SQUARE": "[#]",
    "STAR": "*",
    "ZIGZAG": "Z",
    "CHECKMARK": "V",
    "INFINITY": "8",
    "SPIRAL": "@",
    "UNKNOWN": "?",
}


class TerminalDisplay:
    """Rich-based terminal display for shape recognition output.

    Shows ASCII art in a styled panel with shape name, confidence bar,
    and a scrollable history of the last 3 detected shapes.

    Attributes:
        console: Rich Console instance.
        history: List of recent detection results (max 3).
        current_shape: Currently displayed shape data.
        flash_active: Whether the panel border is flashing.
        status_text: Current system status text.
    """

    def __init__(self):
        """Initialize the terminal display with Rich console."""
        self.console = Console()
        self.history: List[Dict[str, Any]] = []
        self.current_shape: Optional[Dict[str, Any]] = None
        self.flash_active = False
        self._flash_color = "white"
        self.status_text = "Waiting for hand..."
        self._debug_mode = False
        self._debug_scores: Dict[str, float] = {}

    def set_debug_mode(self, enabled: bool) -> None:
        """Enable or disable debug output.

        Args:
            enabled: If True, shows extra debug info including all
                     shape confidence scores.
        """
        self._debug_mode = enabled

    def update_status(self, status: str) -> None:
        """Update the status text shown in the display.

        Args:
            status: New status string (e.g. "DRAWING", "IDLE").
        """
        self.status_text = status

    def display_shape(
        self,
        shape_name: str,
        confidence: float,
        ascii_art: List[str],
        debug_scores: Optional[Dict[str, float]] = None,
    ) -> None:
        """Display a newly recognized shape with ASCII art.

        Triggers a flash effect on the panel border, updates the
        current display, and adds the result to history.

        Args:
            shape_name: Name of the recognized shape.
            confidence: Confidence score [0, 1].
            ascii_art: List of strings representing the ASCII art grid.
            debug_scores: Optional dict of all shape confidence scores
                         for debug display.
        """
        self.current_shape = {
            "name": shape_name,
            "confidence": confidence,
            "ascii_art": ascii_art,
            "timestamp": time.time(),
        }

        # Add to history (keep last 3)
        self.history.append(self.current_shape.copy())
        if len(self.history) > 3:
            self.history = self.history[-3:]

        if debug_scores:
            self._debug_scores = debug_scores

        # Trigger flash effect
        self._trigger_flash(shape_name)

        # Render immediately
        self._render()

    def _trigger_flash(self, shape_name: str) -> None:
        """Start a brief border flash effect for new shape detection.

        Changes the panel border color to bright white for 0.5 seconds,
        then reverts to the shape's color.

        Args:
            shape_name: Shape name to determine the final color.
        """
        self.flash_active = True
        self._flash_color = "bright_white"

        def _end_flash():
            time.sleep(0.5)
            self.flash_active = False
            self._flash_color = SHAPE_COLORS.get(shape_name, "white")

        flash_thread = threading.Thread(target=_end_flash, daemon=True)
        flash_thread.start()

    def _render(self) -> None:
        """Render the full terminal display.

        Layout:
        - Top: ASCII art panel with shape name title
        - Middle: Shape label + confidence bar
        - Bottom: History of last 3 shapes
        - (Debug): All shape confidence scores
        """
        self.console.clear()

        if self.current_shape is None:
            self._render_idle()
            return

        shape = self.current_shape
        color = SHAPE_COLORS.get(shape["name"], "white")
        icon = SHAPE_ICONS.get(shape["name"], "")
        border_color = self._flash_color if self.flash_active else color

        # === ASCII Art Panel ===
        art_text = Text()
        for line in shape["ascii_art"]:
            art_text.append(line + "\n", style=color)

        panel_title = f"{icon} {shape['name']} DETECTED {icon}"
        art_panel = Panel(
            Align.center(art_text),
            title=f"[bold {border_color}]{panel_title}[/]",
            border_style=border_color,
            box=box.DOUBLE,
            padding=(1, 2),
        )
        self.console.print(art_panel)

        # === Shape Label (large bold) ===
        label = Text()
        label.append(f"\n  {icon} ", style="bold")
        label.append(shape["name"], style=f"bold {color} underline")
        label.append(f" {icon}\n", style="bold")
        self.console.print(Align.center(label))

        # === Confidence Bar ===
        conf_pct = int(shape["confidence"] * 100)
        conf_text = Text()
        conf_text.append("  Confidence: ", style="bold white")
        conf_text.append(f"{conf_pct}%", style=f"bold {color}")

        self.console.print(Align.center(conf_text))

        # Draw a text-based progress bar
        bar_width = 40
        filled = int(bar_width * shape["confidence"])
        bar = f"  [{'█' * filled}{'░' * (bar_width - filled)}]"
        bar_text = Text(bar, style=color)
        self.console.print(Align.center(bar_text))

        # === Debug: All Scores ===
        if self._debug_mode and self._debug_scores:
            self.console.print()
            debug_table = Table(
                title="[bold yellow]Debug: All Shape Scores[/]",
                border_style="yellow",
                box=box.SIMPLE,
            )
            debug_table.add_column("Shape", style="bold", width=15)
            debug_table.add_column("Confidence", width=12)
            debug_table.add_column("Bar", width=30)

            for sname, score in sorted(
                self._debug_scores.items(), key=lambda x: -x[1]
            ):
                s_color = SHAPE_COLORS.get(sname, "white")
                s_icon = SHAPE_ICONS.get(sname, "")
                pct = int(score * 100)
                bar_filled = int(20 * score)
                bar_str = "█" * bar_filled + "░" * (20 - bar_filled)
                debug_table.add_row(
                    f"{s_icon} {sname}",
                    f"[{s_color}]{pct}%[/]",
                    f"[{s_color}]{bar_str}[/]",
                )

            self.console.print(debug_table)

        # === History ===
        if self.history:
            self.console.print()
            history_text = Text("  Recent Shapes: ", style="bold dim")

            for i, h in enumerate(reversed(self.history)):
                h_color = SHAPE_COLORS.get(h["name"], "white")
                h_icon = SHAPE_ICONS.get(h["name"], "")
                h_conf = int(h["confidence"] * 100)
                history_text.append(
                    f"{h_icon} {h['name']}({h_conf}%) ",
                    style=f"{h_color}",
                )
                if i < len(self.history) - 1:
                    history_text.append("│ ", style="dim")

            self.console.print(Align.center(history_text))

        self.console.print()

    def _render_idle(self) -> None:
        """Render the idle state when no shape has been detected yet."""
        idle_panel = Panel(
            Align.center(
                Text(
                    "Hold up your index finger to draw!\n"
                    "Curl your fist to submit the shape.\n\n"
                    f"Status: {self.status_text}",
                    style="bold bright_white",
                )
            ),
            title="[bold cyan]Gesture Shape Tracker[/]",
            border_style="cyan",
            box=box.DOUBLE,
            padding=(2, 4),
        )
        self.console.print(idle_panel)

    def show_calibration_countdown(self, seconds: int = 3) -> None:
        """Show a calibration countdown in the terminal.

        Asks the user to hold their hand open flat for the specified
        number of seconds to establish baseline tracking.

        Args:
            seconds: Number of seconds for the countdown (default 3).
        """
        for remaining in range(seconds, 0, -1):
            self.console.clear()
            countdown_panel = Panel(
                Align.center(
                    Text(
                        f"CALIBRATION\n\n"
                        f"Hold your hand open and flat in front of the camera.\n\n"
                        f"Starting in {remaining}...\n\n"
                        f"{'#' * remaining}{'-' * (seconds - remaining)}",
                        style="bold bright_yellow",
                        justify="center",
                    )
                ),
                title="[bold yellow]Calibration[/]",
                border_style="yellow",
                box=box.DOUBLE,
                padding=(2, 4),
            )
            self.console.print(countdown_panel)
            time.sleep(1)

        self.console.clear()
        ready_panel = Panel(
            Align.center(
                Text(
                    "Calibration complete!\n\n"
                    "Start drawing by raising only your index finger.\n"
                    "Close your fist to submit the shape.\n"
                    "Press Q in the camera window to quit.",
                    style="bold bright_green",
                    justify="center",
                )
            ),
            title="[bold green]Ready[/]",
            border_style="green",
            box=box.DOUBLE,
            padding=(2, 4),
        )
        self.console.print(ready_panel)
        time.sleep(1.5)

    def show_no_hand(self) -> None:
        """Display a 'no hand detected' message in the terminal."""
        self.status_text = "No hand detected"

    def show_drawing_mode(self, point_count: int) -> None:
        """Update status to show drawing mode with point count.

        Args:
            point_count: Number of points recorded so far.
        """
        self.status_text = f"DRAWING - {point_count} points"

    def show_idle_mode(self) -> None:
        """Update status to show idle mode."""
        self.status_text = "IDLE - Raise index finger to draw"

    def clear(self) -> None:
        """Clear the console."""
        self.console.clear()
