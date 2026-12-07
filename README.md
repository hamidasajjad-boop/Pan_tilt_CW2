# PDE4446 – Sensing and Control
## Multi-Object Detection and Pan-Tilt Tracking System

**MSc Robotics | Middlesex University Dubai**

### 1. Project Overview

This project develops a real-time computer vision system capable of detecting and tracking multiple objects using a webcam and a two-axis pan-tilt mechanism.

The system integrates computer vision, object detection, state estimation, and feedback control to maintain a selected target near the centre of the camera frame.

Three objects are supported:

1. Black-and-white mini football
2. Orange ball
3. Orange square (7 cm × 7 cm)

The application combines traditional image processing with deep learning and Kalman filtering to improve object tracking and reduce the effects of noisy measurements and temporary detection losses.

The system supports both software simulation and Arduino-based pan-tilt control.

### 2. Project Objectives

- Detect and track three different objects in real time.
- Implement YOLO11-based football detection using a custom-trained model.
- Apply HSV colour segmentation for orange-object detection.
- Differentiate orange objects using contour geometry.
- Calculate object centroids from bounding boxes or image moments.
- Apply Kalman filtering for smoother position estimation.
- Estimate target positions during short detection interruptions.
- Implement proportional feedback control for pan-tilt movement.
- Support simulation and physical hardware operation.
- Evaluate tracking performance under different lighting conditions.

### 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing, webcam capture and Kalman filtering |
| Ultralytics YOLO11 | Custom football object detection |
| NumPy | Numerical operations and matrix calculations |
| HSV Colour Segmentation | Orange ball and square detection |
| Contour Analysis | Shape recognition and centroid calculation |
| Kalman Filter | Position estimation and tracking |
| Arduino | Pan-tilt servo control |
| PySerial | Serial communication |
| VS Code | Development environment |
| Git and GitHub | Version control |

### 4. Object Detection Methods

#### 4.1 Black-and-White Mini Football

The mini football is detected using a custom-trained YOLO11 model.

The training dataset contains images of the football captured under different lighting conditions and orientations.

The model produces a bounding box and confidence score for each detected object.

The centre of the selected bounding box is calculated as:

\[
c_x = \frac{x_1+x_2}{2}
\]

\[
c_y = \frac{y_1+y_2}{2}
\]

The resulting centroid is passed to the Kalman tracker.

**Model location:**

`PDE4446_Sensing_Control/models/football_training/improved_model/weights/best.pt`

#### 4.2 Orange Ball

The orange ball is detected using HSV colour segmentation.

The process includes:

1. Convert the camera frame from BGR to HSV.
2. Apply an orange-colour threshold.
3. Perform morphological opening and closing.
4. Extract contours.
5. Filter contours using area and circularity.
6. Calculate the centroid using image moments.

Circularity is calculated using:

\[
C=\frac{4\pi A}{P^2}
\]

Where:

- \(A\) is the contour area.
- \(P\) is the contour perimeter.

A circularity value close to 1 indicates a circular shape.

**Detector:** `detection/orange_ball.py`

#### 4.3 Orange Square

The orange square measures **7 cm × 7 cm**.

Detection is performed using HSV colour segmentation and geometric contour analysis.

The detector examines:

- Contour area
- Rotated bounding rectangle
- Width-to-height aspect ratio
- Contour solidity
- Rectangle extent
- Circularity

The square is recognised using its orange colour and approximately square geometry.

Its physical dimensions are known, but the current detector uses pixel-based geometry rather than direct centimetre measurements.

**Detector:** `detection/orange_square.py`

### 5. Kalman Filter Tracking

A Kalman filter estimates the target's position and velocity.

The state vector is:

\[
x=
\begin{bmatrix}
p_x\\
p_y\\
v_x\\
v_y
\end{bmatrix}
\]

Where:

- \(p_x\) is the horizontal position.
- \(p_y\) is the vertical position.
- \(v_x\) is the horizontal velocity.
- \(v_y\) is the vertical velocity.

The state transition model is:

\[
F=
\begin{bmatrix}
1&0&\Delta t&0\\
0&1&0&\Delta t\\
0&0&1&0\\
0&0&0&1
\end{bmatrix}
\]

The filter performs two main operations:

**Prediction:** Estimate the next position using the previous state and elapsed time.

**Correction:** Update the estimate using the latest detected centroid.

During brief detection interruptions, the filter can continue estimating the target position.

The tracking display distinguishes:

- **Green:** Actual object detection and raw centroid.
- **Blue:** Kalman-filtered centroid.
- **Yellow:** Estimated target position during temporary detection loss.

Estimated-only positions are displayed for visual continuity but are not used to generate new pan-tilt movement commands.

### 6. Pan-Tilt Feedback Control

The pan-tilt mechanism is intended to maintain the selected object near the centre of the camera frame.

The image-centre error is calculated as:

\[
e_x=\frac{c_x-W/2}{W/2}
\]

\[
e_y=\frac{c_y-H/2}{H/2}
\]

Where:

- \(c_x,c_y\) are the filtered target coordinates.
- \(W,H\) are the frame width and height.

A proportional controller calculates movement commands:

\[
u_{pan}=K_p e_x
\]

\[
u_{tilt}=K_p e_y
\]

The implementation includes:

- Proportional gain
- Dead zone
- Maximum movement step
- Pan and tilt limits
- Command-rate limiting
- Adjustable movement directions

Pan and tilt commands are only generated when tracking is enabled and the selected object is detected.

### 7. Simulation and Hardware Modes

#### Simulation Mode

Simulation mode is enabled by default.

It calculates pan and tilt commands without sending them to the Arduino.

This allows the control logic to be tested before connecting the physical rig.

#### Hardware Mode

Hardware mode is intended to communicate with the Arduino through a serial connection.

The current Python controller uses a serial protocol that sends pan and tilt values and expects an acknowledgement.

Physical hardware testing, servo direction calibration, and verification of the Arduino communication protocol are required before using this mode.

### 8. Project Structure

```text
Pan_tilt_CW2/
│
├── README.md
│
└── PDE4446_Sensing_Control/
    ├── main.py
    ├── requirements.txt
    │
    ├── camera/
    │   └── webcam.py
    │
    ├── control/
    │   └── auto_tracker.py
    │
    ├── detection/
    │   ├── orange_ball.py
    │   ├── orange_square.py
    │   ├── tennis_ball.py
    │   └── yolo_detector.py
    │
    ├── models/
    │   └── football_training/
    │       ├── first_model/
    │       └── improved_model/
    │
    ├── datasets/
    ├── results/
    └── testing/
```

Additional dataset, calibration, and testing files are maintained within the project directory.

### 9. Installation

#### Step 1: Clone the Repository

```bash
git clone https://github.com/hamidasajjad-boop/Pan_tilt_CW2.git
```

#### Step 2: Open the Project Folder

```bash
cd Pan_tilt_CW2/PDE4446_Sensing_Control
```

#### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

#### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The application requires OpenCV, NumPy, Ultralytics, PySerial, and their dependencies.

The trained YOLO weights must also be present at the expected model path.

### 10. Running the Application

Run all commands from inside `PDE4446_Sensing_Control`.

#### Start the Main Application

```bash
python main.py
```

This launches football tracking in simulation mode.

#### Start with Orange Ball Detection

```bash
python main.py --target 2
```

#### Start with Orange Square Detection

```bash
python main.py --target 3
```

#### Run Individual Detection Tests

Football:

```bash
python -m testing.test_custom_football
```

Orange square:

```bash
python -m testing.test_orange_square
```

The application uses camera index `1` by default.

An alternative camera can be selected using:

```bash
python main.py --camera 0
```

### 11. Keyboard Controls

| Key | Function |
|---|---|
| 1 | Select mini football |
| 2 | Select orange ball |
| 3 | Select orange square |
| A | Start or pause pan-tilt tracking |
| X | Stop tracking |
| F | Reverse pan direction |
| V | Reverse tilt direction |
| R | Reset simulation position |
| Q | Quit application |

Switching between targets automatically pauses pan-tilt tracking.

### 12. Testing and Evaluation

The system is being evaluated through individual object detection tests and integrated tracking experiments.

Testing focuses on:

- Detection stability
- Centroid accuracy
- Tracking smoothness
- Temporary occlusion handling
- False detections
- Lighting sensitivity
- Target switching
- Simulated pan-tilt response
- Physical servo response

Initial testing identified sensitivity to lighting and background conditions, particularly when the orange square was held directly by hand.

Skin-coloured regions can overlap with the orange HSV threshold and merge with the target contour.

Further testing and calibration are planned under university laboratory lighting.

### 13. Current Development Status

| Component | Status |
|---|---|
| Webcam acquisition | Implemented |
| Custom YOLO11 football detection | Implemented |
| HSV orange-ball detection | Implemented |
| HSV orange-square detection | Implemented |
| Kalman position estimation | Implemented |
| Multi-object mode selection | Implemented |
| Pan-tilt simulation | Implemented; testing in progress |
| Arduino communication | Implemented in Python; hardware verification pending |
| Physical pan-tilt calibration | Pending |
| Final evaluation and demonstration | Pending |

### 14. Limitations and Future Improvements

Current limitations include:

- Sensitivity to lighting changes.
- Similarity between orange object colours and skin tones.
- Temporary detection interruptions.
- Potential false positives from visually similar objects.
- CPU inference limitations for YOLO.
- Physical pan-tilt response not yet fully calibrated.

Planned improvements include:

- HSV calibration under controlled lighting.
- Improved target association and contour filtering.
- Pan-tilt servo direction and limit calibration.
- Evaluation of tracking accuracy and response time.
- Testing under target motion and brief occlusion.
- Final integrated system demonstration.

### 15. Conclusion

This project demonstrates the integration of traditional computer vision, deep-learning object detection, Kalman filtering, and feedback control within a multi-object tracking system.

The implementation provides a foundation for testing target detection, position estimation, and pan-tilt movement in both simulated and physical environments.

Final hardware calibration and experimental evaluation will establish the overall tracking performance and reliability.

---

**Project:** PDE4446 – Sensing and Control Coursework 2  
**Programme:** MSc Robotics  
**Institution:** Middlesex University Dubai  
**Repository:** https://github.com/hamidasajjad-boop/Pan_tilt_CW2
