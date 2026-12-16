# HandFollower (`pointer.py`)

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.1.0-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-1.3.0-0097A7)
![Platform](https://img.shields.io/badge/Linux-Wayland%20%7C%20X11-informational?logo=linux&logoColor=white)

A webcam-based hand-tracking mouse controller built with OpenCV and MediaPipe Hand Landmarker. Control your cursor and trigger left/right mouse buttons using single-hand pinch gestures, with automatic backend selection for Wayland (`evdev`/`uinput`) and X11 (`pyautogui`).

## Features

- **Single-hand gesture control** powered by MediaPipe `HandLandmarker` (`running_mode=VIDEO`).
- **Smoothed cursor tracking** with configurable frame margins so you can reach screen edges comfortably.
- **Left & right button press/hold** (supports both clicking and dragging) via thumb-to-index and thumb-to-middle pinches.
- **Automatic display-server backend**:
  - **Wayland** (`XDG_SESSION_TYPE=wayland`): creates a virtual `uinput` mouse device (`hand-mouse`) via `evdev`.
  - **X11 / other**: uses `pyautogui` (and automatically resolves `XAUTHORITY` if unset).
- **Live preview window** (`Hand Tracking`) displaying mirrored webcam video with overlaid hand landmarks.

## Gesture Controls

All pointer actions require the **activation posture** (`fist_closed`): curl your **ring** and **pinky** fingers toward your palm.

| Action | Gesture | Threshold / Landmark |
| --- | --- | --- |
| **Move cursor** | Ring & pinky curled + thumb near index or middle finger | Normalized distance `< 0.40`; tracks thumb tip (`lm[4]`) |
| **Left mouse down / up** | Ring & pinky curled + pinch thumb (`lm[4]`) and index (`lm[8]`) | Normalized distance `< 0.15` |
| **Right mouse down / up** | Ring & pinky curled + pinch thumb (`lm[4]`) and middle (`lm[12]`) | Normalized distance `< 0.18` |
| **Quit** | Press `q` with the `Hand Tracking` window focused | — |

> [!NOTE]
> Pinch distances are normalized by the distance between the wrist (`lm[0]`) and thumb tip (`lm[4]`) so detection scales with hand distance from the camera.

## Requirements

- Python 3.x
- A webcam accessible via `cv2.VideoCapture(0)`
- A valid MediaPipe `hand_landmarker.task` model file in the repository root
- Dependencies listed in [`requirements.txt`](requirements.txt):
  - `opencv-python==5.1.0.95`
  - `mediapipe==1.3.0`
  - `PyAutoGUI==0.9.54`
  - `evdev==2.0.0` (Linux only)

## Installation & Setup

1. **Clone the repository:**

   ```bash
   git clone https://github.com/geoblr008/HandFollower.git
   cd HandFollower
   ```

2. **Create and activate a virtual environment:**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Provide the MediaPipe model file:**

   > [!IMPORTANT]
   > `pointer.py` loads `hand_landmarker.task` from the current working directory. Ensure a valid MediaPipe `hand_landmarker.task` model binary is saved in the repository root before running.

5. **Wayland permissions (Linux `uinput` only):**

   When `XDG_SESSION_TYPE=wayland`, `pointer.py` creates a virtual `UInput` device and requires write access to `/dev/uinput` (for example, via the `input` group and a udev rule granting access to `/dev/uinput`).

## Usage

Run `pointer.py` from the repository root:

```bash
python pointer.py
```

On startup, the script prints the selected backend (`Backend: uinput (Wayland)` or `Backend: pyautogui (X11)`) and opens the `Hand Tracking` window. Press `q` to close the window and exit cleanly.

## Configuration

Tune the constants at the top of [`pointer.py`](pointer.py):

| Constant | Default | Description |
| --- | --- | --- |
| `MARGIN` | `0.20` | Outer camera-frame margin excluded from cursor mapping (`0.20` maps the inner 60% of the frame to 0–100% of the screen). |
| `SMOOTH` | `0.3` | Exponential smoothing factor (`0`–`1`); lower values are smoother, higher values respond faster. |
| `TOLERANCE` | `1.05` | Curl-detection multiplier for `fist_closed`; raise (e.g., `1.15`) if ring/pinky curl detection is too strict. |
