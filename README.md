
# PDE4446 – Sensing and Control Coursework

## Real-Time Multi-Object Detection and Pan-Tilt Tracking Using Computer Vision and Kalman Filtering

**Programme:** MSc Robotics  
**Institution:** Middlesex University Dubai  
**Module:** PDE4446 – Sensing and Control  
**Academic Year:** 2026–2027  
**Student:** Hamida Sajjad  

**GitHub Repository:** https://github.com/hamidasajjad-boop/Pan_tilt_CW2

---

## Abstract

This project investigates the design and implementation of a real-time vision-based object tracking system using a USB camera mounted on an Arduino-controlled pan-tilt mechanism.

The system integrates computer vision, object detection, state estimation and feedback control to maintain a selected target near the centre of the camera frame.

The coursework specifies a tennis ball (Object A), a small football-pattern stress ball (Object B), and an optional non-spherical object (Object C). A 7 cm × 7 cm orange square has been selected as Object C.

The implemented detection approaches include HSV colour segmentation, contour analysis and a custom-trained YOLO11 model. A Kalman filter estimates target position and velocity, while a proportional controller converts image-centre errors into bounded pan-tilt commands.

The software supports webcam-based testing, target selection and simulated pan-tilt operation. Physical hardware validation and quantitative performance evaluation are required to establish final tracking accuracy and responsiveness.

**Final experimental findings:** [INSERT SUMMARY AFTER TESTING]

## Index Terms

Computer Vision, Object Detection, YOLO11, HSV Segmentation, Kalman Filtering, Pan-Tilt Tracking, Proportional Control, Arduino, Real-Time Robotics.

---

# I. Introduction

## A. Project Background

Vision-based object tracking is an important application of sensing and control in robotics. It combines image acquisition, object localisation, position estimation and actuator control within a feedback loop.

The objective of this coursework is to develop a Python-based vision system that detects a target and controls a camera mounted on a two-axis pan-tilt mechanism.

The camera observes the target, the software calculates its position relative to the frame centre, and the controller generates commands to reposition the camera.

## B. Project Objectives

The objectives are to:

1. Acquire real-time video from a USB camera.
2. Detect and localise the specified target objects.
3. Extract object-centre coordinates.
4. Estimate target motion using Kalman filtering.
5. Calculate image-centre tracking error.
6. Generate bounded pan and tilt commands.
7. Communicate with the Arduino using the supplied serial protocol.
8. Provide target selection and tracking controls.
9. Evaluate centring accuracy, responsiveness, smoothness and frame rate.
10. Document the complete system architecture and experimental findings.

## C. Target Objects

| Object | Description | Detection approach |
|---|---|---|
| A | Tennis ball | HSV-based detection; validation against the required object pending |
| B | Small black-and-white football | Custom-trained YOLO11 |
| C | Orange square, 7 cm × 7 cm | HSV segmentation and geometric contour filtering |

Object C was selected because its non-spherical geometry allows the investigation of orientation-dependent contour changes.

Unlike a ball, the square may exhibit changes in apparent aspect ratio, contour shape and projected area as it rotates.

**Figure 1.** Target objects used in the coursework.

![Figure 1 - Three target objects](PDE4446_Sensing_Control/results/report/fig01_objects.jpg)

## D. Scope of the Work

The project focuses on the computer-side implementation of the sensing and control pipeline.

The Arduino runs the supplied PanTiltSerial firmware, which must remain unchanged.

The system is developed and tested using webcam input and simulated control commands before physical integration with the laboratory pan-tilt rig.

---

# II. Materials and Methods

## A. Development Tools and Hardware

The project uses the following hardware and software components.

| Component | Description |
|---|---|
| Operating system | Windows 11 |
| Programming language | Python |
| Development environment | Visual Studio Code |
| Camera | USB webcam |
| Image processing | OpenCV |
| Numerical processing | NumPy |
| Deep learning | Ultralytics YOLO11 |
| State estimation | Kalman filter |
| Communication | PySerial |
| Controller | Arduino with PanTiltSerial firmware |
| Actuators | Two servo motors |
| Version control | Git and GitHub |

The development system uses a webcam configuration of 640 × 480 pixels.

The custom YOLO model is executed using CPU inference.

## B. Methodology and Research Approach

An incremental development methodology was adopted.

The system was divided into individual modules for camera acquisition, detection, tracking, control and serial communication.

Individual detection algorithms were tested before integration into the complete tracking application.

The development sequence was:

1. Establish webcam acquisition.
2. Develop object-specific detection methods.
3. Verify centroid extraction.
4. Implement Kalman filtering.
5. Integrate pan-tilt control logic.
6. Test simulated commands.
7. Integrate serial communication.
8. Validate the complete system using the physical rig.
9. Collect and evaluate performance measurements.

This modular approach allows individual components to be tested and debugged independently.

## C. System Design and Architecture

The system consists of six main processing stages:

**1. Image Acquisition**

The USB camera captures a video frame.

**2. Object Detection**

The selected detector identifies the target using YOLO11 or HSV-based image processing.

**3. Position Extraction**

The detected bounding box or contour is converted into an object-centre coordinate.

**4. State Estimation**

A Kalman filter estimates target position and velocity and reduces the effect of noisy measurements.

**5. Feedback Control**

The filtered position is compared with the image centre to calculate horizontal and vertical tracking errors.

**6. Serial Communication and Actuation**

The controller converts the errors into bounded pan and tilt commands, which are transmitted to the Arduino.

The servos move the camera, and the next captured frame provides feedback to the system.

### Information Flow

```text
USB Camera
    |
    v
Frame Acquisition
    |
    v
Target Selection
    |
    +---- Object A: HSV Detection
    |
    +---- Object B: YOLO11 Detection
    |
    +---- Object C: HSV + Shape Detection
    |
    v
Centroid Extraction
    |
    v
Kalman Filter
    |
    v
Tracking Error Calculation
    |
    v
Proportional Controller
    |
    v
Command Limits and Safety Checks
    |
    v
Serial Communication (115200 baud)
    |
    v
Arduino / PanTiltSerial
    |
    v
Pan and Tilt Servos
    |
    v
Camera Reorientation
    |
    +------ Feedback to Camera Acquisition
```

**Figure 2.** Complete system architecture and information flow.

![Figure 2 - System architecture](PDE4446_Sensing_Control/results/report/fig02_architecture.png)

## D. Software Architecture

The application is organised into independent Python modules.

The main entry point launches the tracking application, while the detection and control modules provide specialised functionality.

### Project Structure

```text
Pan_tilt_CW2/
|
|-- README.md
|
`-- PDE4446_Sensing_Control/
    |
    |-- main.py
    |-- requirements.txt
    |
    |-- camera/
    |-- control/
    |-- detection/
    |-- models/
    |-- testing/
    |-- datasets/
    `-- results/
```

The primary application logic is located in:

`control/auto_tracker.py`

The object-specific detection modules include:

`detection/orange_ball.py`

`detection/orange_square.py`

The trained football model is stored at:

`models/football_training/improved_model/weights/best.pt`

**Figure 3.** Python project structure in Visual Studio Code.

![Figure 3 - Project structure](PDE4446_Sensing_Control/results/report/fig03_project_structure.png)

## E. Reproducibility and Testing Strategy

The project uses Git for version control and a Python virtual environment for dependency management.

Individual detector tests allow the computer vision pipeline to be evaluated without the pan-tilt rig.

Simulation mode allows the software to calculate pan-tilt commands without physically moving the camera.

Recorded-video replay and command-log analysis should also be used to provide repeatable testing evidence.

[INSERT DETAILS OF IMPLEMENTED VIDEO REPLAY AND COMMAND LOGGING TOOLS]

---

# III. Models and Algorithms

## A. Camera Acquisition and Image Processing

Video frames are acquired using OpenCV.

The camera is configured to capture images at 640 × 480 pixels.

Each frame is processed by the selected object detector.

The image centre is defined as:

\[
c_x = \frac{W}{2}
\]

\[
c_y = \frac{H}{2}
\]

where \(W\) and \(H\) represent the image width and height.

For a 640 × 480 image, the centre is located at (320, 240).

## B. Object Detection

### 1. Object A – Tennis Ball

HSV colour segmentation is used for the orange-ball detection pipeline.

The BGR image is converted into HSV colour space, and a threshold is applied to isolate pixels within the selected colour range.

Morphological operations reduce noise and remove small isolated regions.

Contour analysis is then used to identify approximately circular regions.

The detector must be validated against the actual tennis ball specified in the coursework.

**Figure 4.** HSV tennis-ball detection, showing the original frame, segmentation mask and detected centroid.

![Figure 4 - Tennis ball detection](PDE4446_Sensing_Control/results/report/fig04_tennis_detection.png)

### 2. Object B – Mini Football

The football detector uses a custom-trained YOLO11 model.

The model was trained using images of the football captured under different conditions.

During inference, the model predicts a bounding box and confidence score.

The centroid is calculated from the bounding-box coordinates:

\[
p_x = \frac{x_1+x_2}{2}
\]

\[
p_y = \frac{y_1+y_2}{2}
\]

The detected position is subsequently passed to the tracking algorithm.

YOLO was selected because the football contains distinctive visual patterns that are less suitable for simple colour-based segmentation.

The use of a lightweight YOLO11 model supports CPU-based inference, although processing latency must be evaluated experimentally.

**Figure 5.** Football detection using the custom YOLO11 model.

![Figure 5 - YOLO football detection](PDE4446_Sensing_Control/results/report/fig05_football_detection.png)

**Figure 6.** YOLO training and validation performance.

![Figure 6 - YOLO training results](PDE4446_Sensing_Control/results/report/fig06_yolo_training.png)

### 3. Object C – Orange Square

The orange square is detected using HSV colour segmentation and geometric contour analysis.

After colour thresholding, candidate contours are evaluated using:

- Contour area
- Aspect ratio
- Solidity
- Rectangular extent
- Circularity

Circularity is calculated as:

\[
C = \frac{4\pi A}{P^2}
\]

where \(A\) represents contour area and \(P\) represents contour perimeter.

A circular object has a circularity value approaching 1, while a square has a theoretical circularity of approximately 0.785.

The geometric properties help distinguish the square from circular objects and other orange regions.

A limitation is that objects with similar HSV values, including skin-coloured regions, can merge with the target contour.

**Figure 7.** Orange-square detection with contour and centroid overlay.

![Figure 7 - Orange square detection](PDE4446_Sensing_Control/results/report/fig07_square_detection.png)

**Figure 8.** Comparison of square detection under different orientations and background conditions.

![Figure 8 - Square rotation experiment](PDE4446_Sensing_Control/results/report/fig08_square_rotation.png)

## C. Kalman Filter for Position Estimation

A Kalman filter is used to estimate the object's position and velocity.

The state vector is:

\[
\mathbf{x}_k =
\begin{bmatrix}
p_x & p_y & v_x & v_y
\end{bmatrix}^{T}
\]

The state transition matrix is:

\[
F =
\begin{bmatrix}
1 & 0 & \Delta t & 0 \\
0 & 1 & 0 & \Delta t \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1
\end{bmatrix}
\]

The prediction step is:

\[
\hat{x}_{k|k-1} = F\hat{x}_{k-1|k-1}
\]

The correction step incorporates the detected object position.

The filter is intended to reduce measurement noise and estimate the object's location during short detection interruptions.

The display distinguishes between the detected centroid, filtered estimate and predicted position.

**Figure 9.** Raw detection and Kalman-filtered position shown on the same video frame.

![Figure 9 - Kalman tracking overlay](PDE4446_Sensing_Control/results/report/fig09_kalman_overlay.png)

## D. Pan-Tilt Feedback Control

The tracking error is calculated by comparing the estimated object position with the image centre.

The normalised horizontal error is:

\[
e_x = \frac{p_x-W/2}{W/2}
\]

The normalised vertical error is:

\[
e_y = \frac{p_y-H/2}{H/2}
\]

A proportional controller generates movement corrections:

\[
u_{pan} = K_p e_x
\]

\[
u_{tilt} = K_p e_y
\]

The commands are adjusted according to the required servo direction and constrained to safe operating limits.

The controller includes a dead zone to reduce unnecessary movement when the object is already close to the centre.

A maximum movement step and command interval are used to prevent excessively rapid updates.

**Figure 10.** Tracking interface showing the image centre, detected object, tracking error and pan-tilt commands.

![Figure 10 - Control overlay](PDE4446_Sensing_Control/results/report/fig10_control_overlay.png)

## E. Serial Communication and Safety

The Arduino uses the supplied PanTiltSerial firmware.

Communication takes place at 115200 baud.

The firmware accepts two normalised values, representing pan and tilt, within the range -1.0 to +1.0.

A valid command is acknowledged with `OK`.

The Python implementation must:

1. Restrict commands to the supported range.
2. Avoid flooding the Arduino with commands.
3. Handle serial connection errors.
4. Process acknowledgements.
5. Avoid unstable movement when the object is not detected.
6. Allow the user to stop tracking.

The supplied Arduino firmware is not modified.

**Figure 11.** Serial communication output showing pan-tilt commands and Arduino acknowledgements.

![Figure 11 - Serial communication](PDE4446_Sensing_Control/results/report/fig11_serial_output.png)

---

# IV. The Experiments

## A. Experimental Setup

Experiments are designed to evaluate detection reliability, tracking accuracy, smoothness, responsiveness and computational performance.

### Experimental Conditions

| Parameter | Value |
|---|---|
| Camera resolution | 640 × 480 |
| Camera | USB webcam |
| Processing device | CPU |
| Lighting | [RECORD CONDITIONS] |
| Camera-to-object distance | [MEASURE] |
| Test duration | [RECORD] |
| Number of trials | [RECORD] |
| Pan-tilt hardware | [RECORD HARDWARE CONFIGURATION] |

The experiments should include stationary targets, slow movement, normal hand-speed movement, partial occlusion and changes in target position.

**Figure 12.** Experimental setup showing the webcam, Arduino, pan-tilt rig and target.

![Figure 12 - Experimental setup](PDE4446_Sensing_Control/results/report/fig12_experimental_setup.jpg)

## B. Object Detection Experiments

Each object is tested under comparable conditions.

The detection success rate is calculated as:

\[
Detection\ Rate = \frac{N_{detected}}{N_{total}} \times 100
\]

where \(N_{detected}\) is the number of frames containing a valid target detection and \(N_{total}\) is the total number of evaluated frames.

### Detection Results

| Object | Frames evaluated | Valid detections | Detection rate |
|---|---:|---:|---:|
| A – Tennis ball | TBD | TBD | TBD |
| B – Football | TBD | TBD | TBD |
| C – Orange square | TBD | TBD | TBD |

The results will be used to compare the reliability of colour-based detection, learned detection and geometric filtering.

## C. Kalman Filter Evaluation

The Kalman filter is evaluated by comparing raw detected positions against filtered estimates.

The evaluation should include:

- Stationary target position variation
- Moving target trajectories
- Short detection interruptions
- Filter recovery after occlusion

A time-series plot should show the measured and filtered coordinates.

**Figure 13.** Raw versus Kalman-filtered target position over time.

![Figure 13 - Kalman comparison](PDE4446_Sensing_Control/results/report/fig13_kalman_comparison.png)

### Filtering Results

| Measurement | Raw detection | Kalman-filtered |
|---|---:|---:|
| Position variation | TBD | TBD |
| Tracking jitter | TBD | TBD |
| Recovery after occlusion | TBD | TBD |

The results should be interpreted to determine whether filtering improves tracking smoothness without introducing excessive lag.

## D. Pan-Tilt Tracking and Centring Accuracy

The principal performance objective is to maintain the object near the centre of the camera frame.

The pixel-based centring error is:

\[
E_k = \sqrt{(p_x-W/2)^2+(p_y-H/2)^2}
\]

Mean centring error is calculated as:

\[
MAE_c = \frac{1}{N}\sum_{k=1}^{N}E_k
\]

where \(N\) is the number of valid evaluation frames.

For comparison across resolutions, the error can also be normalised by the image half-diagonal.

### Tracking Results

| Object | Mean error (px) | Maximum error (px) | Recovery time (s) |
|---|---:|---:|---:|
| A – Tennis ball | TBD | TBD | TBD |
| B – Football | TBD | TBD | TBD |
| C – Orange square | TBD | TBD | TBD |

**Figure 14.** Centring error against time during pan-tilt tracking.

![Figure 14 - Centring error](PDE4446_Sensing_Control/results/report/fig14_centring_error.png)

The results should be interpreted in relation to object speed, controller responsiveness and camera movement.

## E. Frame Rate and Latency

Frame rate is calculated as:

\[
FPS = \frac{N}{T}
\]

where \(N\) is the number of processed frames and \(T\) is the elapsed processing time in seconds.

The evaluation should distinguish camera capture rate from actual end-to-end processing throughput.

### Processing Performance

| Object | Mean FPS | Mean processing time (ms) | Maximum processing time (ms) |
|---|---:|---:|---:|
| A – Tennis ball | TBD | TBD | TBD |
| B – Football | TBD | TBD | TBD |
| C – Orange square | TBD | TBD | TBD |

**Figure 15.** Processing FPS or latency comparison across the three object detectors.

![Figure 15 - FPS comparison](PDE4446_Sensing_Control/results/report/fig15_fps_comparison.png)

## F. Tracking Smoothness and Response

Tracking smoothness is evaluated using observed camera oscillation, position fluctuations and overshoot.

Response tests should move each object between predefined positions in the camera field of view.

Measurements should include:

- Settling time
- Overshoot
- Command variation
- Tracking interruptions
- Recovery after target loss

The evaluation should compare slow and normal-speed object movements.

**Figure 16.** Pan and tilt commands plotted against time.

![Figure 16 - Pan tilt response](PDE4446_Sensing_Control/results/report/fig16_pan_tilt_response.png)

## G. System Verification and Overall Evaluation

The complete system is evaluated by integrating detection, Kalman filtering, feedback control and Arduino communication.

The final hardware demonstration should verify that:

1. The target is detected correctly.
2. The camera responds to target movement.
3. Pan and tilt commands remain within valid limits.
4. The camera remains reasonably steady when the target is lost.
5. The user can switch between objects.
6. The system tracks Objects A and B at normal hand speed.
7. Object C remains detectable during representative movements.

### Overall Performance Summary

| Criterion | Result | Evidence |
|---|---|---|
| Object A detection | TBD | Figure 4 |
| Object B detection | TBD | Figure 5 |
| Object C detection | TBD | Figures 7–8 |
| Kalman filtering | TBD | Figures 9 and 13 |
| Physical pan-tilt tracking | TBD | Figures 12 and 14 |
| FPS and latency | TBD | Figure 15 |
| Control smoothness | TBD | Figure 16 |
| Serial communication | TBD | Figure 11 |

### Critical Evaluation

[DISCUSS THE EXPERIMENTAL RESULTS HERE.]

The evaluation should address:

- Which detection method was most reliable and why.
- Whether Kalman filtering improved smoothness.
- Whether the control system produced overshoot or oscillation.
- How lighting affected detection.
- Whether CPU inference limited tracking speed.
- How the system behaved during target loss.
- Whether performance differed between spherical and non-spherical objects.

Only conclusions supported by measured results should be reported.

---

# V. Conclusion and Future Work

This coursework presents a modular computer vision and feedback-control system for multi-object tracking using a pan-tilt camera.

The implementation integrates object detection, centroid extraction, Kalman filtering and proportional control within a Python application.

The project also supports simulated operation, allowing software components to be tested independently of the physical rig.

[INSERT FINAL RESULTS AND CONFIRMED HARDWARE PERFORMANCE.]

Future improvements may include:

- Improved robustness to lighting variation.
- More reliable discrimination between similarly coloured objects.
- Reduced inference latency.
- Improved tracking under rapid target movement.
- Further controller tuning to reduce overshoot.
- More extensive recorded-video and hardware-based evaluation.

The final conclusions should be supported by the measured centring accuracy, tracking smoothness, detection reliability and processing frame rate.

---

# Project Installation and Execution

## 1. Clone the Repository

```bash
git clone https://github.com/hamidasajjad-boop/Pan_tilt_CW2.git
```

## 2. Open the Project Directory

```bash
cd Pan_tilt_CW2/PDE4446_Sensing_Control
```

## 3. Create a Virtual Environment

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

## 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## 5. Run the Application

```bash
python main.py
```

Start with orange-ball detection:

```bash
python main.py --target 2
```

Start with orange-square detection:

```bash
python main.py --target 3
```

The default operating mode is simulation.

## Keyboard Controls

| Key | Function |
|---|---|
| 1 | Select football |
| 2 | Select orange ball |
| 3 | Select orange square |
| A | Enable or pause tracking |
| X | Stop tracking |
| F | Reverse pan direction |
| V | Reverse tilt direction |
| R | Reset simulated position |
| Q | Quit |

---

# Appendices

## Appendix A – Software Module Documentation

Document the purpose of each major Python file and its important functions.

For each function, describe:

- Purpose
- Input parameters
- Return values
- Error handling
- Role within the tracking pipeline

## Appendix B – Experimental Logs

Include raw measurements used to calculate:

- Detection success rates
- Centring errors
- Frame rates
- Processing latency
- Kalman filter comparisons
- Pan and tilt command histories

## Appendix C – Calibration and Testing

Include relevant HSV calibration settings, control parameters, screenshots and testing observations.

## Appendix D – Git Development History

Provide evidence of incremental commits and the use of branches for independent development tasks.

---

# References

Use Harvard author–date citations throughout the technical sections.

The following are relevant starting references; verify publication details and access dates before final submission.

Kalman, R.E. (1960) 'A New Approach to Linear Filtering and Prediction Problems', *Journal of Basic Engineering*, 82(1), pp. 35–45. https://doi.org/10.1115/1.3662552

Bradski, G. (2000) 'The OpenCV Library', *Dr. Dobb's Journal of Software Tools*.

Ultralytics (n.d.) *Ultralytics YOLO Documentation*. Available at: https://docs.ultralytics.com/ (Accessed: [DATE]).

OpenCV (n.d.) *OpenCV Documentation*. Available at: https://docs.opencv.org/ (Accessed: [DATE]).

Arduino (n.d.) *Arduino Documentation*. Available at: https://docs.arduino.cc/ (Accessed: [DATE]).

MrRox1337 (n.d.) *PanTiltSerial*. GitHub repository. Available at: https://github.com/MrRox1337/PanTiltSerial (Accessed: [DATE]).

---

# Demonstration Video

**Five-minute video demonstration:** [ADD VIDEO LINK]

The demonstration will show the physical pan-tilt rig, object detection, target switching, tracking performance and an explanation of the implemented algorithms.

---

**PDE4446 – Sensing and Control | MSc Robotics | Middlesex University Dubai**
