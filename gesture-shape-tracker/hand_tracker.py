"""
hand_tracker.py — MediaPipe Tasks hand detection and finger state analysis.

Detects hand landmarks in video frames using the modern MediaPipe Tasks API
(VIDEO running mode for temporal tracking) and determines finger extension
states for gesture recognition.

Includes image preprocessing (CLAHE contrast enhancement) to improve
detection reliability under varying lighting conditions.
"""

import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import numpy as np
from typing import Optional, Tuple, List, Dict


# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

# Connections for drawing (index1, index2)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # Index
    (5, 9), (9, 10), (10, 11), (11, 12),      # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),    # Ring
    (0, 17), (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky + palm
]

# Number of consecutive frames a gesture must hold before being accepted.
GESTURE_STABILITY_FRAMES = 2

# Number of frames to keep using the last known result when detection drops.
GRACE_PERIOD_FRAMES = 8


class HandTracker:
    """Wraps MediaPipe Tasks HandLandmarker for real-time hand landmark
    detection and finger-state classification.

    Uses VIDEO running mode so MediaPipe can leverage temporal information
    across frames for much more stable and reliable tracking compared to
    per-frame IMAGE mode.

    Includes image preprocessing via CLAHE to normalise contrast, which
    significantly helps hand detection in dim or uneven lighting.

    Attributes:
        detector: The MediaPipe HandLandmarker instance.
        _last_result: The most recent successful detection result.
        _frame_ts: Monotonically increasing real timestamp for VIDEO mode.
        _no_hand_count: Frames since last successful detection.
        _gesture_history: Recent gesture labels for stability filtering.
        _clahe: OpenCV CLAHE instance for contrast enhancement.
        _start_time: Reference time for timestamp calculation.
        detection_score: Last detection confidence score (for debug overlay).
    """

    def __init__(
        self,
        model_path: str = "hand_landmarker.task",
        num_hands: int = 1,
        min_detection_confidence: float = 0.3,
        min_tracking_confidence: float = 0.3,
    ):
        """Initialize the hand landmarker with MediaPipe Tasks VIDEO mode.

        Uses very low thresholds (0.3) to aggressively detect hands.
        False positives are filtered out by the gesture stability system
        rather than at the model level.

        Args:
            model_path: Path to the .task model file.
            num_hands: Maximum number of hands to detect.
            min_detection_confidence: Minimum detection confidence threshold.
            min_tracking_confidence: Minimum hand-presence confidence.
        """
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            running_mode=vision.RunningMode.VIDEO,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self._last_result = None
        self._start_time = time.monotonic()  # Real time reference
        self._no_hand_count = 0
        self._gesture_history: List[str] = []
        self.detection_score: float = 0.0  # Exposed for debug overlay

        # CLAHE for adaptive contrast enhancement
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Apply contrast enhancement to improve hand detection.

        Converts to LAB colour space, applies CLAHE to the luminance
        channel, then converts back to BGR. This normalises brightness
        and boosts contrast, helping the model see the hand clearly
        even in dim or backlit conditions.

        Args:
            frame: BGR image from the webcam.

        Returns:
            Preprocessed BGR image with enhanced contrast.
        """
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_enhanced = self._clahe.apply(l_channel)
        lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
        return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    def process_frame(self, frame: np.ndarray) -> Optional[object]:
        """Process a BGR video frame and return detected hand landmarks.

        Pipeline:
        1. Preprocess frame with CLAHE contrast enhancement.
        2. Convert to RGB and wrap as MediaPipe Image.
        3. Run detect_for_video() with a real monotonic timestamp.
        4. Cache successful results; apply grace period on miss.

        Args:
            frame: A BGR image (numpy array) from OpenCV.

        Returns:
            The HandLandmarkerResult object, or None if detection fails.
        """
        # 1. Preprocess for better detection
        enhanced = self._preprocess_frame(frame)

        # 2. Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # 3. Use real monotonic timestamp (milliseconds) for VIDEO mode.
        #    This gives the temporal tracker accurate timing info for
        #    velocity estimation and motion prediction.
        timestamp_ms = int((time.monotonic() - self._start_time) * 1000)

        # 4. Run detection
        try:
            result = self.detector.detect_for_video(mp_image, timestamp_ms)
        except Exception:
            # Fallback: if timestamp is rejected (e.g. not monotonic due
            # to thread scheduling), just skip this frame
            return None

        if result and result.hand_landmarks:
            self._last_result = result
            self._no_hand_count = 0
            # Store the confidence score for debug overlay
            if result.hand_world_landmarks:
                self.detection_score = 1.0  # World landmarks present = good
            else:
                self.detection_score = 0.5
        else:
            self._no_hand_count += 1
            if self._no_hand_count > GRACE_PERIOD_FRAMES:
                self._last_result = None
                self.detection_score = 0.0

        return result

    def get_landmark_positions(
        self, frame_width: int, frame_height: int
    ) -> Optional[Dict[int, Tuple[int, int]]]:
        """Return pixel positions for all 21 hand landmarks.

        Args:
            frame_width: Width of the video frame in pixels.
            frame_height: Height of the video frame in pixels.

        Returns:
            A dictionary mapping landmark index -> (x_pixel, y_pixel),
            or None if no hand is currently detected.
        """
        if self._last_result is None or not self._last_result.hand_landmarks:
            return None

        landmarks = self._last_result.hand_landmarks[0]

        positions = {}
        for idx, landmark in enumerate(landmarks):
            px = int(landmark.x * frame_width)
            py = int(landmark.y * frame_height)
            positions[idx] = (px, py)

        return positions

    def get_index_finger_tip(
        self, frame_width: int, frame_height: int
    ) -> Optional[Tuple[int, int]]:
        """Return the pixel position of the index finger tip (landmark #8).

        Returns:
            (x, y) pixel coordinate, or None if no hand detected.
        """
        positions = self.get_landmark_positions(frame_width, frame_height)
        if positions is None:
            return None
        return positions.get(INDEX_TIP)

    def get_finger_states(
        self, frame_width: int, frame_height: int
    ) -> Optional[Dict[str, bool]]:
        """Determine which fingers are extended (up) or curled (down).

        For each finger (except thumb), a finger is considered extended if
        its TIP landmark is above (lower Y value) its PIP joint landmark.
        For thumb, we compare tip X vs IP X accounting for hand orientation.
        """
        positions = self.get_landmark_positions(frame_width, frame_height)
        if positions is None:
            return None

        states = {}

        # Thumb: compare tip X to IP joint X
        # Determine handedness by checking wrist vs middle MCP
        wrist_x = positions[WRIST][0]
        middle_mcp_x = positions[MIDDLE_MCP][0]
        is_right_hand = wrist_x < middle_mcp_x

        if is_right_hand:
            states["thumb"] = positions[THUMB_TIP][0] > positions[THUMB_IP][0]
        else:
            states["thumb"] = positions[THUMB_TIP][0] < positions[THUMB_IP][0]

        # Fingers: tip Y < PIP Y means extended (Y increases downward)
        states["index"] = positions[INDEX_TIP][1] < positions[INDEX_PIP][1]
        states["middle"] = positions[MIDDLE_TIP][1] < positions[MIDDLE_PIP][1]
        states["ring"] = positions[RING_TIP][1] < positions[RING_PIP][1]
        states["pinky"] = positions[PINKY_TIP][1] < positions[PINKY_PIP][1]

        return states

    def _get_current_gesture(self, frame_width: int, frame_height: int) -> str:
        """Classify the current frame's gesture with stability filtering.

        Appends the raw per-frame gesture to a history buffer and returns
        a stabilized result. A gesture transition is only accepted after
        GESTURE_STABILITY_FRAMES consecutive identical classifications.

        Args:
            frame_width: Frame width in pixels.
            frame_height: Frame height in pixels.

        Returns:
            One of "DRAWING", "PEN_UP", "NONE", or "OTHER".
        """
        states = self.get_finger_states(frame_width, frame_height)

        if states is None:
            raw_gesture = "NONE"
        else:
            index_up = states["index"]
            others_down = (not states["middle"] and not states["ring"]
                           and not states["pinky"])

            if index_up and others_down:
                raw_gesture = "DRAWING"
            elif not index_up and others_down:
                raw_gesture = "PEN_UP"
            else:
                raw_gesture = "OTHER"

        # Append to history and keep bounded
        self._gesture_history.append(raw_gesture)
        if len(self._gesture_history) > GESTURE_STABILITY_FRAMES * 4:
            self._gesture_history = self._gesture_history[-GESTURE_STABILITY_FRAMES * 4:]

        # Check if recent frames are all the same gesture
        recent = self._gesture_history[-GESTURE_STABILITY_FRAMES:]
        if len(recent) >= GESTURE_STABILITY_FRAMES and all(g == raw_gesture for g in recent):
            return raw_gesture

        # Not stable yet — hold the previous stable state
        if len(self._gesture_history) >= GESTURE_STABILITY_FRAMES + 1:
            return self._gesture_history[-(GESTURE_STABILITY_FRAMES + 1)]

        return "OTHER"

    def draw_landmarks(self, frame: np.ndarray) -> np.ndarray:
        """Draw hand landmarks and connections on the frame using OpenCV.

        Draws coloured connections between joints and highlights fingertip
        landmarks with a distinct colour for easy visual feedback.

        Args:
            frame: BGR image to draw on (modified in-place).

        Returns:
            The frame with landmarks drawn on it.
        """
        if self._last_result is None or not self._last_result.hand_landmarks:
            return frame

        h, w = frame.shape[:2]
        landmarks = self._last_result.hand_landmarks[0]

        # Draw connections as coloured lines
        for start_idx, end_idx in HAND_CONNECTIONS:
            x1 = int(landmarks[start_idx].x * w)
            y1 = int(landmarks[start_idx].y * h)
            x2 = int(landmarks[end_idx].x * w)
            y2 = int(landmarks[end_idx].y * h)
            cv2.line(frame, (x1, y1), (x2, y2), (0, 220, 0), 2, cv2.LINE_AA)

        # Draw landmark points
        for i, landmark in enumerate(landmarks):
            px, py = int(landmark.x * w), int(landmark.y * h)
            if i in [4, 8, 12, 16, 20]:
                # Fingertips: large bright yellow circles
                cv2.circle(frame, (px, py), 7, (0, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), 8, (255, 255, 255), 1, cv2.LINE_AA)
            elif i in [0, 5, 9, 13, 17]:
                # Key joints: medium red circles
                cv2.circle(frame, (px, py), 5, (0, 0, 255), -1, cv2.LINE_AA)
            else:
                # Other joints: small blue circles
                cv2.circle(frame, (px, py), 3, (255, 100, 50), -1, cv2.LINE_AA)

        return frame

    def draw_debug_info(self, frame: np.ndarray) -> np.ndarray:
        """Draw diagnostic info on the frame for debugging.

        Shows finger states and gesture classification directly on the
        camera feed so the user can see what the system is detecting.

        Args:
            frame: BGR image to draw on (modified in-place).

        Returns:
            The frame with debug info overlaid.
        """
        h, w = frame.shape[:2]
        states = self.get_finger_states(w, h)

        if states is None:
            cv2.putText(frame, "NO HAND DETECTED", (w // 2 - 120, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return frame

        # Draw finger states in the top-right corner
        y_offset = 25
        finger_names = ["thumb", "index", "middle", "ring", "pinky"]
        for name in finger_names:
            is_up = states[name]
            color = (0, 255, 0) if is_up else (0, 0, 255)
            label = f"{name.upper()}: {'UP' if is_up else 'DOWN'}"
            cv2.putText(frame, label, (w - 180, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            y_offset += 22

        return frame

    def release(self):
        """Release detector resources."""
        self.detector.close()
