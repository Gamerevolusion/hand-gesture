# 🎨 Gesture Shape Tracker

Draw shapes in the air using hand gestures — recognized and rendered as ASCII art in your terminal!

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-WebCam-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands-orange)

## Overview

**Gesture Shape Tracker** uses your webcam and hand tracking to let you "draw" shapes in the air with your index finger. The application recognizes 10 different shapes and renders them as styled ASCII art in the terminal.

## Features

- 🖐 **Real-time hand tracking** via MediaPipe Hands
- ✏️ **Gesture-based drawing** — extend only your index finger to draw
- ✊ **Pen-up detection** — close your fist to submit the shape
- 🔍 **10 Shape recognizers**: Circle, Heart, Triangle, Rectangle, Square, Star, Zigzag, Checkmark, Infinity, Spiral
- 🎨 **Colored ASCII art** output in the terminal using Rich
- 📊 **Confidence scoring** for each recognized shape
- 📜 **Shape history** — last 3 detected shapes visible
- 🐛 **Debug mode** — see all confidence scores and raw path points

## Recognized Shapes

| Shape | Symbol | Detection Method |
|-------|--------|-----------------|
| Circle | ⭕ | Closed path, square bbox, low radial variance |
| Heart | ❤ | Two top humps, sharp bottom vertex |
| Triangle | 🔺 | 3 vertices via Ramer-Douglas-Peucker |
| Rectangle | ▬ | 4 vertices with ~90° angles |
| Square | ⬛ | Rectangle with aspect ratio ≈ 1:1 |
| Star | ⭐ | 5 alternating radial maxima/minima |
| Zigzag | ⚡ | >4 horizontal direction reversals |
| Checkmark | ✅ | Down-right then up-right segments |
| Infinity | ♾ | Path crosses centroid X-line 2+ times |
| Spiral | 🌀 | Monotonic radial distance, >1.5 rotations |

## Installation

```bash
# Clone or navigate to the project
cd gesture-shape-tracker

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Normal Mode
```bash
python main.py
```

### Debug Mode
Shows raw path points on the camera feed and all shape confidence scores in the terminal.
```bash
python main.py --debug
```

## How to Draw

1. **Start**: Hold your hand open in front of the camera during the 3-second calibration
2. **Draw**: Extend **only your index finger** (curl all others) and trace a shape in the air
3. **Submit**: Close your fist (curl all fingers) to stop drawing and trigger recognition
4. **Repeat**: The path resets automatically — draw another shape!
5. **Quit**: Press `Q` in the camera window to exit

## Gesture Reference

| Gesture | Action |
|---------|--------|
| ☝️ Index finger only up | **Drawing mode** — path is recorded |
| ✊ Fist (all fingers curled) | **Pen up** — stops recording, triggers recognition |
| 🖐 Open hand / other | **Idle** — no recording |

## File Structure

```
gesture-shape-tracker/
├── main.py                  # Entry point, webcam loop
├── hand_tracker.py          # MediaPipe hand detection, finger state
├── path_recorder.py         # Records index finger path, smoothing
├── shape_recognizer.py      # All shape detection algorithms
├── ascii_renderer.py        # ASCII art generation for each shape
├── terminal_display.py      # Rich-based terminal UI
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## Requirements

- Python 3.10+
- Webcam
- Terminal with Unicode support (for emoji/symbols)

## Tips for Better Recognition

- Draw shapes **slowly and deliberately**
- Make shapes **large** — use the full camera view
- Keep your hand **steady** — avoid shaking
- For closed shapes (circle, heart, triangle, rectangle), make sure to **close the loop** (end near where you started)
- Ensure good **lighting** for reliable hand detection

## Tuning

All shape detection thresholds are defined as constants at the top of `shape_recognizer.py`. Adjust these values to fine-tune detection sensitivity for your drawing style.

## License

MIT
