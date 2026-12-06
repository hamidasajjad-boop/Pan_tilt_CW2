# PDE4446 — Sensing and Control

## Project Overview

This project develops a Python-based computer vision system for detecting and tracking objects with a camera mounted on an Arduino-controlled pan–tilt rig. OpenCV processes camera frames to estimate an object's position relative to the image centre. The automatic tracker uses this position error to calculate pan and tilt commands, which are transmitted to the Arduino over a serial connection.

The project is under active development. Camera-only detection and calibration can be tested without the physical rig.

## Target Objects

- **Object A — Tennis ball:** HSV-based colour detection; the ball has blurred text/markings.
- **Object B — Mini football:** Small black-and-white football/stress ball; an edge/circle-based detector has been implemented.
- **Object C — Square:** Plain, non-spherical object with the same HSV colour range as Object A. Shape classification and integration are planned.

## Implemented Features

- Live webcam/USB-camera capture with OpenCV.
- HSV colour segmentation and contour-based ball localisation.
- Interactive HSV calibration with saved JSON profiles.
- Image-processing controls for improving detection under varying lighting.
- Separate circular-object detection using edges and Hough circles.
- Serial communication with an Arduino pan–tilt rig.
- Manual pan–tilt controls for rig checks.
- Automatic proportional tracking with smoothing, dead zone, and command limits.
- On-screen visual feedback for detection and tracking.

**Status:** Automatic HSV-based tracking has moved the physical rig successfully in preliminary tests. Tracking the actual tennis ball, integrating all three object types, and formal performance measurements still require validation.

## Software Requirements

- Windows 10 or Windows 11
- Python 3.11 or later (the project was developed with Python 3.15; compatibility on other versions should be tested)
- Visual Studio Code with the Python extension (recommended)
- Git (recommended for version control)
- Built-in webcam or external USB camera
- Arduino and pan–tilt rig for physical tracking only

Python packages in `requirements.txt`:

```text
opencv-python
numpy
pyserial
matplotlib
```

## Installation — New Laptop

Open a terminal in the **`PDE4446_Sensing_Control` project folder** (the folder containing `main.py` and `requirements.txt`).

1. Create a virtual environment:

   ```powershell
   python -m venv .venv
   ```

2. Activate it in PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If activation is blocked by PowerShell's execution policy, use the following for the current terminal session:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Verify imports:

   ```powershell
   python -c "import cv2, numpy, serial, matplotlib; print('Dependencies installed successfully')"
   ```

5. In VS Code, select the Python interpreter at `.venv\Scripts\python.exe` using **Python: Select Interpreter**.

If your virtual environment is stored in a parent folder instead, select that environment and activate it from its actual location. Do not copy a virtual environment between laptops; recreate it.

## Project Structure

```text
PDE4446_Sensing_Control/
├── camera/
│   └── webcam.py
├── control/
│   └── auto_tracker.py
├── detection/
│   ├── orange_ball.py
│   └── tennis_ball.py
├── hardware/
├── testing/
│   ├── calibrate_hsv.py
│   └── rig_preview.py
├── recordings/
├── results/
│   └── calibration/
│       └── lab_orange.json
├── main.py
├── requirements.txt
└── .gitignore
```

## Running the Project

Run commands from the project root folder.

### Camera and detection preview

```powershell
python main.py
```

This currently launches the camera application from `camera/webcam.py`, not the full automatic tracker.

### HSV calibration

```powershell
python -m testing.calibrate_hsv
```

Use the on-screen controls to adjust HSV thresholds and other detection settings. Calibration profiles are saved in `results/calibration/`.

### Camera-only rig preview / manual controls

```powershell
python -m testing.rig_preview
```

This can be launched without specifying a serial port. To use physical rig controls, configure the appropriate serial connection.

### Automatic pan–tilt tracking

```powershell
python -m control.auto_tracker --port COM5 --profile lab
```

Replace `COM5` with the Arduino's actual COM port. The current tracker defaults to 115200 baud and loads the named HSV calibration profile. It requires the compatible Arduino firmware and physical rig for motor movement.

To choose a different camera index, append `--camera 0` or `--camera 1` as appropriate.

**Important:** Do not run multiple camera applications simultaneously if they need the same webcam. Close Arduino Serial Monitor before running Python serial communication.

## Detection and Control Approach

1. Capture a frame from the camera.
2. Process the frame to locate the selected object.
3. Estimate the detected object's centre coordinates.
4. Calculate horizontal and vertical error relative to the frame centre.
5. Apply proportional control, smoothing, dead-zone handling, and movement limits.
6. Send bounded pan and tilt commands over serial to the Arduino.
7. Repeat while displaying live feedback.

The current HSV automatic tracker is primarily configured for the coloured ball. The separate mini-football detector and planned square classifier are not yet combined into a fully unified three-object tracker.

## Testing and Evaluation Plan

Camera-only testing can be performed before access to the physical rig:

- Check detection on Objects A, B, and C separately.
- Check that Objects A and C can be distinguished by shape despite matching colours.
- Test different backgrounds, lighting conditions, distances, and movement speeds.
- Observe detection failures, false positives, and frame rate.
- Save example recordings and results.

When the rig is available, evaluate centring error, movement smoothness, response to fast motion, recovery after temporary occlusion, and serial communication reliability.

## Planned Improvements

- Test and calibrate detection for the actual tennis ball.
- Implement square detection using contour geometry and shape classification.
- Integrate the mini-football detector with automatic tracking.
- Add object selection within a unified application.
- Add Kalman-filter-based position prediction.
- Log tracking errors, FPS, detections, and pan–tilt commands.
- Produce quantitative results, plots, and recorded demonstrations.
- Complete the final documentation and narrated demonstration video.

## Git and GitHub

To check whether this folder is a Git repository and whether a GitHub remote is configured:

```powershell
git status
git remote -v
```

To upload an updated README in an existing repository:

```powershell
git add README.md
git commit -m "Add project README"
git push
```

These commands assume the repository is already configured and you have permission to push. Do not commit `.venv/`, `__pycache__/`, or other generated environment files.

## Coursework Deliverables

The intended final submission includes a Git repository with source code and a README describing the approach, setup, and measured performance, together with a short narrated demonstration of the working system.
