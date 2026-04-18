"""
main.py — Entry point for the Gesture Shape Tracker application.

Initializes the webcam, MediaPipe hand tracker, path recorder,
shape recognizer, ASCII renderer, and Rich terminal display.
Runs the main loop that reads frames, detects gestures, records
the drawing path, recognizes shapes, and renders them.

Usage:
    python main.py             # Normal mode
    python main.py --debug     # Debug mode (shows raw path + all scores)
"""

import argparse
import sys
import time

import cv2
import numpy as np

from hand_tracker import HandTracker
from path_recorder import PathRecorder
from shape_recognizer import recognize_shape, get_all_confidences
from ascii_renderer import render_shape, GRID_WIDTH, GRID_HEIGHT
from terminal_display import TerminalDisplay
from download_model import download_if_missing


# =============================================================================
# CONSTANTS
# =============================================================================

# Minimum number of path points required before triggering shape recognition
MIN_PATH_POINTS = 30

# OpenCV window name
WINDOW_NAME = "Gesture Shape Tracker"

# Path drawing color (BGR) — bright yellow
PATH_COLOR = (0, 255, 255)

# Path line thickness
PATH_THICKNESS = 3

# Status text position on frame
STATUS_POS = (20, 40)
STATUS_FONT = cv2.FONT_HERSHEY_SIMPLEX
STATUS_FONT_SCALE = 1.0
STATUS_THICKNESS = 2

# Colors for status text (BGR)
DRAWING_COLOR = (0, 255, 0)   # Green
IDLE_COLOR = (255, 255, 255)  # White
NO_HAND_COLOR = (0, 0, 255)   # Red

# Frame resize width for performance
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Debounce: minimum time (seconds) between shape recognitions
RECOGNITION_COOLDOWN = 1.5


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace with 'debug' flag.
    """
    parser = argparse.ArgumentParser(
        description="Gesture Shape Tracker — Draw shapes in the air!",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode: shows raw path overlay and all shape scores.",
    )
    return parser.parse_args()


def draw_path_on_frame(
    frame: np.ndarray,
    path: list,
    color: tuple = PATH_COLOR,
    thickness: int = PATH_THICKNESS,
) -> None:
    """Draw the recorded path on the OpenCV frame.

    Draws connected line segments between consecutive path points.

    Args:
        frame: BGR image to draw on (modified in place).
        path: List of (x, y) pixel coordinate tuples.
        color: BGR color tuple for the path.
        thickness: Line thickness in pixels.
    """
    if len(path) < 2:
        return

    for i in range(1, len(path)):
        pt1 = (int(path[i - 1][0]), int(path[i - 1][1]))
        pt2 = (int(path[i][0]), int(path[i][1]))
        cv2.line(frame, pt1, pt2, color, thickness)


def draw_status_text(
    frame: np.ndarray,
    text: str,
    color: tuple,
) -> None:
    """Draw status text on the frame.

    Adds a semi-transparent background behind the text for readability.

    Args:
        frame: BGR image to draw on (modified in place).
        text: Status text string.
        color: BGR color tuple for the text.
    """
    # Draw background rectangle for text
    text_size = cv2.getTextSize(
        text, STATUS_FONT, STATUS_FONT_SCALE, STATUS_THICKNESS
    )[0]
    x, y = STATUS_POS
    cv2.rectangle(
        frame,
        (x - 5, y - text_size[1] - 10),
        (x + text_size[0] + 10, y + 10),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        frame, text, STATUS_POS,
        STATUS_FONT, STATUS_FONT_SCALE, color, STATUS_THICKNESS,
    )


def draw_debug_points(
    frame: np.ndarray,
    path: list,
) -> None:
    """Draw individual path points as circles in debug mode.

    Args:
        frame: BGR image to draw on (modified in place).
        path: List of (x, y) pixel coordinate tuples.
    """
    for pt in path:
        cv2.circle(frame, (int(pt[0]), int(pt[1])), 3, (0, 128, 255), -1)


def draw_point_count(
    frame: np.ndarray,
    count: int,
    frame_height: int,
) -> None:
    """Draw the current point count on the frame.

    Args:
        frame: BGR image to draw on (modified in place).
        count: Number of path points.
        frame_height: Height of the frame for positioning.
    """
    text = f"Points: {count}"
    pos = (20, frame_height - 20)
    cv2.putText(
        frame, text, pos,
        STATUS_FONT, 0.7, (255, 255, 0), 2,
    )


def main() -> None:
    """Main application loop.

    Initializes all components, runs the webcam capture loop,
    processes hand gestures, records paths, recognizes shapes,
    and displays results in both the OpenCV window and the terminal.
    """
    args = parse_args()

    # --- Ensure model is downloaded ---
    if not download_if_missing():
        sys.exit(1)

    # --- Initialize components ---
    hand_tracker = HandTracker()
    path_recorder = PathRecorder()
    display = TerminalDisplay()
    display.set_debug_mode(args.debug)

    # --- Open webcam ---
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        display.console.print(
            "[bold red]ERROR: Could not open webcam.[/]\n"
            "Make sure a camera is connected and no other app is using it.",
        )
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    # --- Calibration countdown ---
    display.show_calibration_countdown(seconds=3)

    # --- State variables ---
    is_drawing = False
    last_recognition_time = 0.0
    frame_count = 0

    display.console.print(
        "[bold green]Gesture Shape Tracker is running![/]\n"
        "[dim]Press Q in the camera window to quit.[/]\n"
    )

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                display.console.print("[bold red]Failed to capture frame.[/]")
                break

            # Mirror the frame for natural interaction
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # --- Process hand detection ---
            hand_tracker.process_frame(frame)

            # Draw hand landmarks on frame
            hand_tracker.draw_landmarks(frame)

            # --- Classify gesture once per frame ---
            # _get_current_gesture handles the stability filter internally
            gesture = hand_tracker._get_current_gesture(w, h)

            if gesture == "NONE":
                # No hand detected at all
                draw_status_text(frame, "NO HAND", NO_HAND_COLOR)
                display.show_no_hand()

                # If we were drawing, treat loss of hand as pen-up
                if is_drawing and path_recorder.get_point_count() > MIN_PATH_POINTS:
                    _process_shape(path_recorder, display, args.debug)
                    last_recognition_time = time.time()
                is_drawing = False

            elif gesture == "DRAWING":
                # --- PEN DOWN: Drawing mode ---
                is_drawing = True
                index_tip = hand_tracker.get_index_finger_tip(w, h)

                if index_tip is not None:
                    path_recorder.add_point(index_tip[0], index_tip[1])
                    # Draw bright fingertip indicator
                    cv2.circle(frame, index_tip, 10, (0, 255, 0), -1, cv2.LINE_AA)
                    cv2.circle(frame, index_tip, 12, (255, 255, 255), 2, cv2.LINE_AA)

                draw_status_text(frame, "DRAWING", DRAWING_COLOR)
                display.show_drawing_mode(path_recorder.get_point_count())
                draw_point_count(frame, path_recorder.get_point_count(), h)

            elif gesture == "PEN_UP":
                # --- PEN UP: Recognize shape ---
                current_time = time.time()
                if (
                    is_drawing
                    and path_recorder.get_point_count() > MIN_PATH_POINTS
                    and (current_time - last_recognition_time) > RECOGNITION_COOLDOWN
                ):
                    _process_shape(path_recorder, display, args.debug)
                    last_recognition_time = current_time

                is_drawing = False
                draw_status_text(frame, "IDLE", IDLE_COLOR)
                display.show_idle_mode()

            else:
                # Hand detected but in a transitional/other gesture
                draw_status_text(frame, "IDLE", IDLE_COLOR)
                display.show_idle_mode()

                # If we were drawing, trigger recognition
                if is_drawing and path_recorder.get_point_count() > MIN_PATH_POINTS:
                    current_time = time.time()
                    if (current_time - last_recognition_time) > RECOGNITION_COOLDOWN:
                        _process_shape(path_recorder, display, args.debug)
                        last_recognition_time = current_time
                is_drawing = False

            # --- Draw current path on frame ---
            smoothed = path_recorder.get_smoothed_path()
            draw_path_on_frame(frame, smoothed)

            # Debug: draw raw points and finger state info
            if args.debug:
                hand_tracker.draw_debug_info(frame)
                if smoothed:
                    draw_debug_points(frame, path_recorder.get_raw_path())

            # Show gesture label on the bottom-left
            gesture_label = f"Gesture: {gesture}"
            cv2.putText(frame, gesture_label, (20, h - 50),
                        STATUS_FONT, 0.6, (200, 200, 0), 1, cv2.LINE_AA)

            # --- Display frame ---
            cv2.imshow(WINDOW_NAME, frame)

            # --- Check for quit ---
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == ord("Q"):
                break

            frame_count += 1



    except KeyboardInterrupt:
        pass
    finally:
        # --- Cleanup ---
        cap.release()
        cv2.destroyAllWindows()
        hand_tracker.release()
        display.console.print("\n[bold cyan]Goodbye![/]")


def _process_shape(
    path_recorder: PathRecorder,
    display: TerminalDisplay,
    debug: bool,
) -> None:
    """Process the recorded path: recognize shape, render ASCII, display.

    This function is called when the user finishes drawing (pen up).
    It normalizes the path, runs shape recognition, generates ASCII art,
    and displays the result in the terminal.

    Args:
        path_recorder: The PathRecorder with the drawn path.
        display: The TerminalDisplay for output.
        debug: Whether to show debug scores.
    """
    # Normalize the path to [0, 1]
    normalized = path_recorder.normalize_path()

    if not normalized:
        path_recorder.reset()
        return

    # Recognize the shape
    result = recognize_shape(normalized)
    shape_name = result["shape"]
    confidence = result["confidence"]

    # Get grid-mapped points for rendering
    grid_path = path_recorder.map_to_grid(GRID_WIDTH, GRID_HEIGHT)

    # Generate ASCII art
    ascii_art = render_shape(shape_name, grid_path, GRID_WIDTH, GRID_HEIGHT)

    # Get debug scores if needed
    debug_scores = None
    if debug:
        debug_scores = get_all_confidences(normalized)

    # Display in terminal
    display.display_shape(shape_name, confidence, ascii_art, debug_scores)

    # Reset path for next drawing
    path_recorder.reset()


if __name__ == "__main__":
    main()
