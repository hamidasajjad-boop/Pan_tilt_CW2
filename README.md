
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

This project presents the development and evaluation of a real-time, vision-based multi-object detection and pan-tilt tracking system.

The system integrates computer vision, object detection, Kalman filtering, proportional feedback control and Arduino serial communication.

Three objects are investigated:

- Object A: University-provided orange JOEREX tennis ball.
- Object B: Small black-and-white football.
- Object C: Orange square measuring approximately 7 cm × 7 cm.

HSV colour segmentation and contour analysis are used for Objects A and C, while a custom-trained YOLO11 model is used for Object B.

A Kalman filter estimates target position and velocity. A proportional controller generates bounded pan and tilt commands based on the target's displacement from the camera-frame centre.

The application supports real-time target selection, simulated pan-tilt tracking, Arduino hardware communication and CSV-based performance logging.

Software experiments demonstrate successful object localisation, Kalman-based tracking and control-command generation.

Recorded performance data show average processing rates of 19.14 FPS for the football, 23.49 FPS for the orange tennis ball and 19.08 FPS for the orange square.

The physical Arduino-controlled pan-tilt rig has also been operated successfully with all three target objects. These observations demonstrate initial hardware functionality, although quantitative physical tracking accuracy, settling time and overshoot have not yet been established.

## Index Terms

Computer Vision, Object Detection, YOLO11, HSV Segmentation, Kalman Filtering, Pan-Tilt Tracking, Proportional Control, Arduino, Real-Time Robotics.

---

# I. Introduction

## A. Project Background

Vision-based object tracking combines sensing, state estimation and feedback control to enable a robotic system to respond to moving targets.

A camera captures images of the environment, an object detector identifies the selected target, and a tracking algorithm estimates its position.

The estimated position is compared with the image centre to determine the required corrective movement.

In a pan-tilt system, these corrections are translated into commands for two rotational axes.

This coursework investigates the implementation of such a system using Python, OpenCV, a custom-trained YOLO11 model, Kalman filtering and an Arduino-compatible pan-tilt controller.

## B. Project Objectives

The objectives are to:

1. Acquire real-time images using a USB webcam.
2. Detect and localise three different target objects.
3. Compare colour-based and deep-learning-based detection methods.
4. Extract target-centre coordinates.
5. Estimate target position and velocity using Kalman filtering.
6. Calculate horizontal and vertical tracking errors.
7. Generate bounded pan and tilt commands.
8. Implement serial communication with the Arduino.
9. Evaluate detection reliability, processing speed and control behaviour.
10. Document the complete system and experimental findings.

## C. Target Objects

| Object | Description | Detection Method |
|---|---|---|
| A | Orange JOEREX tennis ball supplied by the university | HSV segmentation and circular contour analysis |
| B | Small black-and-white football | Custom-trained YOLO11 |
| C | Orange square, approximately 7 cm × 7 cm | HSV segmentation and geometric contour filtering |

Object C was selected to investigate the detection and tracking of a non-spherical object.

Unlike a ball, the square can exhibit changes in apparent aspect ratio, contour shape and projected area when rotated.

**Figure 1.** Three objects selected for the coursework.

![Figure 1 - Target objects](PDE4446_Sensing_Control/results/report/fig01_objects.png)

## D. Scope of the Work

The project focuses on the Python-based implementation of object detection, tracking, state estimation and feedback control.

The system supports simulation mode, where pan and tilt commands are calculated without moving physical servos.

The same application supports hardware mode through Arduino communication using the supplied PanTiltSerial firmware.

The firmware is not modified.

Initial physical tracking has been successfully tested with the connected pan-tilt rig. Further quantitative hardware measurements would be required to establish actual settling time, overshoot and closed-loop tracking accuracy.

---

# II. Materials and Methods

## A. Development Tools and Hardware

| Component | Description |
|---|---|
| Operating system | Windows 11 |
| Programming language | Python |
| Development environment | Visual Studio Code |
| Camera | USB webcam |
| Camera resolution | 640 × 480 pixels |
| Image processing | OpenCV |
| Numerical processing | NumPy |
| Object detection | HSV segmentation and YOLO11 |
| State estimation | OpenCV Kalman filter |
| Control | Proportional feedback controller |
| Serial communication | PySerial |
| Microcontroller | Arduino |
| Actuation | Two-axis servo-driven pan-tilt rig |
| Data analysis | CSV, Matplotlib |
| Version control | Git and GitHub |

The football detection model runs using CPU inference.

## B. Development Methodology

An incremental development methodology was adopted.

The implementation was divided into independent stages:

1. Establish webcam acquisition.
2. Implement object-specific detection.
3. Verify target-centre extraction.
4. Integrate Kalman filtering.
5. Implement proportional pan-tilt control.
6. Test simulated commands.
7. Implement CSV-based performance logging.
8. Integrate Arduino serial communication.
9. Test physical pan-tilt tracking.

This modular approach enables individual algorithms to be tested independently before full system integration.

## C. System Architecture

The system consists of six processing stages.

### 1. Image Acquisition

The USB camera captures video frames at a configured resolution of 640 × 480 pixels.

### 2. Object Detection

The selected detection algorithm identifies the target.

HSV segmentation is used for the orange tennis ball and orange square.

YOLO11 is used for the football.

### 3. Position Extraction

The target centre is calculated from the detected contour or bounding box.

### 4. State Estimation

A Kalman filter estimates the target's position and velocity.

### 5. Feedback Control

The estimated target position is compared with the centre of the image.

A proportional controller calculates bounded pan and tilt corrections.

### 6. Communication and Actuation

In simulation mode, commands update software pan and tilt values.

In hardware mode, commands are transmitted to the Arduino, which controls the pan-tilt servos.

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
    +---- Simulation Mode
    |         |
    |         v
    |    Software Pan/Tilt Values
    |
    +---- Hardware Mode
              |
              v
          Serial Communication
              |
              v
          Arduino / Servos
              |
              v
          Camera Reorientation
              |
              v
          Next Camera Frame
```

**Figure 2.** System architecture and processing pipeline.

![Figure 2 - System architecture](PDE4446_Sensing_Control/results/report/fig02_architecture.png)

## D. Software Architecture

The application is organised into separate modules for detection, tracking, control and testing.

### Project Structure

```text
PDE446CW2/
|
|-- README.md
|-- .venv/
|
|-- PDE4446_Sensing_Control/
    |
    |-- main.py
    |-- requirements.txt
    |
    |-- camera/
    |
    |-- control/
    |   |-- auto_tracker.py
    |
    |-- detection/
    |   |-- orange_ball.py
    |   |-- orange_square.py
    |   |-- tennis_ball.py
    |   |-- yolo_detector.py
    |
    |-- models/
    |   |-- football_training/
    |       |-- improved_model/
    |           |-- weights/
    |               |-- best.pt
    |
    |-- testing/
    |   |-- plot_performance.py
    |
    |-- datasets/
    |
    |-- results/
        |-- report/
            |-- fig01_objects.png
            |-- fig02_architecture.png
            |-- fig03_project_structure.png
            |-- fig04_tennis_detection.png
            |-- fig05_football_detection.png
            |-- fig06_yolo_training.png
            |-- fig07_square_detection.png
            |-- fig08_square_rotation.png
            |-- fig09_control_overlay.png
            |-- fig12_kalman_comparison.png
            |-- fig13_centring_error.png
            |-- fig14_fps_comparison.png
            |-- fig15_pan_tilt_response.png
```

The primary application is launched through:

`PDE4446_Sensing_Control/main.py`

The main tracking implementation is contained in:

`PDE4446_Sensing_Control/control/auto_tracker.py`

The trained football model is stored at:

`PDE4446_Sensing_Control/models/football_training/improved_model/weights/best.pt`

**Figure 3.** Project structure in Visual Studio Code.

![Figure 3 - Project structure](PDE4446_Sensing_Control/results/report/fig03_project_structure.png)

## E. Reproducibility and Data Logging

The system supports repeated experiments using recorded CSV measurements.

The tracking application records:

- Raw detected object coordinates.
- Kalman-filtered coordinates.
- Processing frame rate.
- Selected target number.
- Pan and tilt command values.
- Tracking activation state.

Two principal datasets are produced:

`kalman_data.csv`

`performance_data.csv`

The updated application creates timestamped datasets for subsequent experiments, preserving previous measurements.

These datasets support quantitative analysis and graph generation without requiring modifications to the object-detection algorithms.

The camera-tracking application and plotting application are maintained separately.

---

# III. Models and Algorithms

## A. Camera Acquisition

Frames are captured using OpenCV.

The configured image resolution is:

640 × 480 pixels.

The image centre is calculated as:

\[
c_x = \frac{W}{2}
\]

\[
c_y = \frac{H}{2}
\]

where W and H represent the image width and height.

For the configured resolution:

\[
(c_x,c_y)=(320,240)
\]

This reference position is used to calculate tracking errors.

## B. Object Detection

### 1. Object A – Orange Tennis Ball

The university-provided JOEREX tennis ball is orange.

The detector uses HSV colour segmentation to identify the ball.

The image is converted from BGR to HSV colour space.

Colour thresholding isolates orange regions.

Morphological operations reduce small regions of noise.

Contour analysis is used to identify the approximately circular target.

The detected centroid is passed to the Kalman filter.

This method is computationally efficient but sensitive to lighting conditions and similarly coloured background objects.

**Figure 4.** Orange tennis-ball detection using HSV segmentation.

![Figure 4 - Tennis ball detection](PDE4446_Sensing_Control/results/report/fig04_tennis_detection.png)

### 2. Object B – Football Detection Using YOLO11

The football detector uses a custom-trained YOLO11 model.

The model was trained using football images captured under different lighting and background conditions.

During inference, YOLO predicts bounding boxes and confidence scores.

The centre of each bounding box is calculated as:

\[
p_x=\frac{x_1+x_2}{2}
\]

\[
p_y=\frac{y_1+y_2}{2}
\]

The resulting coordinates are passed to the tracking algorithm.

YOLO was selected because the football contains distinctive visual patterns that are less suitable for simple HSV segmentation.

The lightweight YOLO11 architecture supports CPU-based inference.

**Figure 5.** Football detection using the custom YOLO11 model.

![Figure 5 - Football detection](PDE4446_Sensing_Control/results/report/fig05_football_detection.png)

**Figure 6.** YOLO11 training and validation results.

![Figure 6 - YOLO training](PDE4446_Sensing_Control/results/report/fig06_yolo_training.png)

### 3. Object C – Orange Square

The orange square is detected using HSV segmentation and geometric contour filtering.

After colour thresholding, candidate contours are evaluated using geometric properties such as:

- Contour area.
- Aspect ratio.
- Solidity.
- Rectangular extent.
- Circularity.

Circularity is calculated as:

\[
C=\frac{4\pi A}{P^2}
\]

where A represents contour area and P represents contour perimeter.

A circular object has a circularity approaching 1.

A square has a theoretical circularity of approximately 0.785.

Geometric analysis helps distinguish the square from circular objects.

However, similarly coloured regions and background reflections may introduce false detections.

**Figure 7.** Orange-square detection with bounding-box and centroid overlay.

![Figure 7 - Square detection](PDE4446_Sensing_Control/results/report/fig07_square_detection.png)

**Figure 8.** Orange-square detection under different orientations.

![Figure 8 - Square rotation](PDE4446_Sensing_Control/results/report/fig08_square_rotation.png)

## C. Kalman Filter

A Kalman filter estimates target position and velocity.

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
\hat{x}_{k|k-1}=F\hat{x}_{k-1|k-1}
\]

The correction step incorporates the detected object position.

The filter provides an estimated position between detections and helps reduce the influence of measurement noise.

The implementation distinguishes three tracking states:

**DETECTED:** A valid measurement is available.

**ESTIMATED:** The filter predicts the target position during a short detection interruption.

**SEARCHING:** The target is no longer reliably available.

The filter is reset when the target has been lost beyond the configured interval.

## D. Pan-Tilt Feedback Control

The controller calculates the horizontal and vertical displacement of the target from the image centre.

The normalised errors are:

\[
e_x=\frac{p_x-W/2}{W/2}
\]

\[
e_y=\frac{p_y-H/2}{H/2}
\]

The proportional control corrections are:

\[
u_{pan}=K_p e_x
\]

\[
u_{tilt}=K_p e_y
\]

The controller uses a proportional gain of 0.16 for both axes.

A dead zone of 0.06 prevents unnecessary commands when the target is near the image centre.

The maximum correction per update is limited to 0.025.

The software pan and tilt values are restricted to:

\[
-0.40 \leq pan \leq 0.40
\]

\[
-0.40 \leq tilt \leq 0.40
\]

The minimum command interval is 0.12 seconds.

These restrictions are intended to reduce excessive command changes and maintain controlled operation.

### Figure 9 – Real-Time Tracking and Control Overlay

The tracking interface was tested using the orange square in simulation mode.

The screenshot demonstrates:

- Successful orange-square detection.
- Green contour and bounding-box overlay.
- Blue Kalman-filtered position indicator.
- Active tracking status.
- Simulated pan and tilt commands.
- HSV segmentation mask.

The recorded screenshot displays:

**Tracking status:** ON

**Pan command:** -0.204

**Tilt command:** +0.400

The tilt command reaches the configured software limit.

These values represent simulated control commands rather than measured physical servo positions.

The HSV mask demonstrates that the orange square is successfully isolated from most of the background.

Minor segmentation noise remains visible in isolated image regions.

The detection and Kalman labels overlap slightly, representing a display-formatting limitation rather than a failure of the detection algorithm.

**Figure 9.** Real-time orange-square detection and Kalman-based pan-tilt tracking in simulation mode. The green contour represents the detected object, the blue overlay represents the Kalman-filtered estimate, and the interface displays active tracking and simulated pan-tilt commands. The adjacent HSV mask shows colour-based segmentation.

![Figure 9 - Tracking and control overlay](PDE4446_Sensing_Control/results/report/fig09_control_overlay.png)

## E. Serial Communication and Safety

The application supports communication with the supplied Arduino PanTiltSerial firmware.

The configured communication parameters used for the working physical setup are:

| Parameter | Value |
|---|---|
| Serial port | COM3 |
| Baud rate | 115200 |
| Command format | Two normalised pan/tilt values |
| Acknowledgement | OK |
| Acknowledgement timeout | 0.30 seconds |

The implementation includes:

1. Command limits.
2. Controlled command intervals.
3. Serial error handling.
4. Arduino acknowledgement checking.
5. Tracking pause and stop controls.
6. Automatic tracking interruption when communication fails.

The Arduino firmware is not modified.

Initial physical operation has been verified through successful movement of the connected pan-tilt rig.

**Figure 10.** Serial communication showing transmitted pan-tilt commands and Arduino acknowledgements.

![Figure 10 - Arduino serial communication](PDE4446_Sensing_Control/results/report/fig10_serial_communication.png)

---

# IV. The Experiments

## A. Experimental Setup

Software experiments were conducted using a webcam connected to a Windows computer.

The application was executed in simulation mode without requiring physical servo movement.

The experimental setup included:

- USB camera.
- Python tracking application.
- HSV and YOLO detection algorithms.
- Kalman position estimation.
- Simulated pan-tilt controller.
- CSV-based measurement logging.

The application was subsequently tested using the connected Arduino pan-tilt rig.

### Experimental Configuration

| Parameter | Value |
|---|---|
| Camera resolution | 640 × 480 |
| Processing | CPU |
| Football model | Custom YOLO11 |
| Orange tennis-ball detector | HSV |
| Orange-square detector | HSV + contour filtering |
| Pan/tilt proportional gain | 0.16 |
| Dead zone | 0.06 |
| Maximum control step | 0.025 |
| Command interval | 0.12 seconds |
| Software pan/tilt limits | ±0.40 |
| Hardware serial port | COM3 |
| Serial baud rate | 115200 |

The tests included different target positions, movements and orientations.

The physical rig was operated successfully with the football, orange tennis ball and orange square.

**Figure 11.** Physical experimental setup showing the webcam, Arduino, pan-tilt rig and target objects.

![Figure 11 - Physical experimental setup](PDE4446_Sensing_Control/results/report/fig11_COMPLETE_PHYSICAL_RIG.jpeg)

## B. Object Detection Experiments

All three detection pipelines were integrated into the application.

The user can select a target using the keyboard:

- 1: Football.
- 2: Orange tennis ball.
- 3: Orange square.

The HSV detectors provide contour-based object localisation.

The YOLO detector provides learned bounding-box predictions.

The square detector was tested under changes in orientation.

The tennis-ball and football detectors were also evaluated using the live camera.

### Detection Reliability

Detection success rate can be calculated as:

\[
Detection\ Rate =
\frac{N_{detected}}{N_{total}}\times100
\]

where:

- N_detected is the number of frames containing valid detections.
- N_total is the number of evaluated frames.

A complete quantitative detection-rate comparison requires frame-level detection counts from comparable trials.

The existing performance CSV primarily records frame rate, selected target and control values; it does not independently establish detection accuracy.

## C. Kalman Filter Evaluation

The Kalman filter was evaluated using logged raw and filtered target positions.

The application records:

- Raw X coordinate.
- Raw Y coordinate.
- Kalman X coordinate.
- Kalman Y coordinate.
- Measurement timestamp.

The initial Kalman dataset contained approximately 4,510 recorded rows.

The measurements were used to produce Figure 12.

### Figure 12 – Raw Versus Kalman-Filtered Position

Figure 12 compares the raw detected target position with the Kalman-filtered estimate over time.

The purpose is to examine differences between direct detector measurements and the estimated target trajectory.

The filtered estimate generally follows the detected target position while reducing some short-term fluctuations.

However, the degree of improvement depends on the movement pattern, measurement noise and filter configuration.

The plot provides evidence of the estimation pipeline, but quantitative jitter reduction should be calculated separately before claiming a specific improvement.

**Figure 12.** Comparison of raw object-detection coordinates and Kalman-filtered position estimates during webcam-based tracking.

![Figure 12 - Kalman comparison](PDE4446_Sensing_Control/results/report/fig12_kalman_comparison.png)

## D. Pan-Tilt Tracking and Centring Accuracy

The controller aims to reduce the displacement between the estimated target position and the camera-frame centre.

The pixel-based centring error is:

\[
E_k =
\sqrt{
(p_x-W/2)^2+
(p_y-H/2)^2
}
\]

Mean centring error is:

\[
MAE_c =
\frac{1}{N}
\sum_{k=1}^{N}E_k
\]

where N is the number of evaluated frames.

### Figure 13 – Camera-Frame Centring Error

Figure 13 presents the target's distance from the image centre over time.

This provides a measure of target displacement within the camera frame during the recorded software experiment.

The graph is useful for analysing target movement and the controller's input error.

However, because the plotted experiment was conducted in simulation mode, the camera did not physically reorient in response to the commands.

Consequently, Figure 13 does not establish the final physical tracking accuracy or settling performance of the pan-tilt rig.

Additional hardware measurements would be required to quantify the improvement in centring error through actual camera movement.

**Figure 13.** Camera-frame centring error calculated from recorded target coordinates during software-based tracking.

![Figure 13 - Centring error](PDE4446_Sensing_Control/results/report/fig13_centring_error.png)

## E. Frame Rate and Processing Performance

Processing performance was evaluated using frame-rate measurements recorded during the detection and tracking experiments.

The performance dataset contained 7,372 records across the three target modes.

The measured average frame rates were:

| Target | Recorded Frames | Mean FPS |
|---|---:|---:|
| Football – YOLO11 | 2,978 | 19.14 |
| Orange tennis ball – HSV | 3,437 | 23.49 |
| Orange square – HSV | 957 | 19.08 |
| **Total** | **7,372** | |

### Figure 14 – FPS Comparison

Figure 14 compares the average processing speed of the three detection pipelines.

The orange tennis-ball detector achieved the highest average frame rate at approximately 23.49 FPS.

The football detector achieved approximately 19.14 FPS.

The orange-square detector achieved approximately 19.08 FPS.

The results indicate that the tennis-ball HSV pipeline was the fastest in these recorded trials.

Although HSV detection is generally computationally less demanding than deep-learning inference, the measured performance also depends on camera acquisition, contour processing, target conditions and other runtime factors.

The football and orange-square pipelines produced similar average frame rates in this dataset.

The results should not be interpreted as an isolated benchmark of the detection algorithms because the trials were not necessarily conducted under identical processing conditions.

**Figure 14.** Average recorded frame rate for football detection using YOLO11 and orange tennis-ball and square detection using HSV-based processing.

![Figure 14 - FPS comparison](PDE4446_Sensing_Control/results/report/fig14_fps_comparison.png)

## F. Pan-Tilt Control Response

The performance logger records the commanded pan and tilt values together with the selected target and tracking state.

These measurements support analysis of the controller's software response to changing target positions.

The recorded orange-square experiment contained 957 performance records, including 924 records with tracking activated.

The observed simulated command ranges were approximately:

| Parameter | Recorded Range |
|---|---|
| Pan command | -0.400 to +0.400 |
| Tilt command | -0.343 to +0.400 |
| Software command limits | ±0.400 |

### Figure 15 – Simulated Pan-Tilt Response

Figure 15 illustrates how the pan and tilt command values change during orange-square tracking.

The plotted commands demonstrate that the proportional controller responds to target-position error.

The values remain within the configured software limits.

Periods where the commands reach their limits indicate command saturation.

This behaviour is consistent with the controller's bounded-command implementation.

Because the data were collected in simulation mode, the graph represents requested software positions rather than measured servo angles.

Therefore, it cannot independently establish physical tracking smoothness, motor response time or mechanical overshoot.

These properties would require separate measurements using the connected pan-tilt rig.

**Figure 15.** Simulated pan and tilt command values recorded during orange-square tracking, showing controller response and software command saturation.

![Figure 15 - Pan tilt response](PDE4446_Sensing_Control/results/report/fig15_pan_tilt_response.png)

## G. Overall System Evaluation

The software experiments demonstrate successful integration of the major components of the vision-based tracking system.

### Completed Software and Hardware Evidence

| Criterion | Result | Evidence |
|---|---|---|
| Orange tennis-ball detection | Implemented and tested | Figure 4 |
| Football YOLO detection | Implemented and tested | Figures 5–6 |
| Orange-square detection | Implemented and tested | Figures 7–8 |
| Kalman state estimation | Implemented | Figures 9 and 12 |
| Active software tracking | Demonstrated | Figure 9 |
| Camera-frame centring error | Analysed | Figure 13 |
| Processing frame rate | Measured | Figure 14 |
| Simulated pan-tilt commands | Recorded | Figure 15 |
| Arduino hardware operation | Successfully tested | Physical rig operation |
| Physical tracking of three targets | Successfully tested | Physical rig operation |
| Arduino communication screenshot | Not yet included | Figure 10 |
| Complete physical setup photograph | Not yet included | Figure 11 |

### Critical Evaluation

The experiments show that the implemented system can detect and track three visually different objects.

HSV segmentation provides an efficient method for detecting the orange tennis ball and square.

The custom YOLO11 model provides an alternative approach for detecting the patterned football.

The Kalman filter integrates target measurements into a continuous state-estimation process.

The proportional controller converts position errors into bounded pan and tilt commands.

The software includes tracking activation, target switching, direction reversal and simulation reset controls.

The performance experiments demonstrate that the system can process the selected targets at approximately 19–23 FPS under the recorded conditions.

The physical tests additionally demonstrate that the Arduino-controlled pan-tilt rig can respond to the selected objects.

### Limitations

The main limitations are:

1. HSV detection can be affected by lighting variation and similarly coloured objects.
2. YOLO detection may fluctuate with target appearance and confidence.
3. The Kalman filter may introduce estimation lag during rapid motion.
4. The proportional controller can reach its software command limits.
5. Simulation results do not establish physical servo performance.
6. Physical settling time, tracking accuracy and overshoot have not been quantitatively measured.
7. Recorded frame-rate differences may reflect variations in experimental conditions.

These limitations should be considered when interpreting the results.

## H. Physical Hardware Validation

The physical rig has been operated using the three target modes.

The following hardware functions were tested:

1. Arduino connection through COM3.
2. Physical servo movement.
3. Football tracking using YOLO11.
4. Orange tennis-ball tracking using HSV.
5. Orange-square tracking using HSV.
6. Tracking activation through the application.

The completed tests establish physical operation of the integrated system
across all three target modes.

Quantitative image-centre tracking error was evaluated using recorded
Kalman-filtered coordinates and controller performance logs. The results
are presented in the following subsection.

The following measurements have not been separately quantified:

- Ground-truth physical positioning accuracy.
- Settling time.
- Mechanical overshoot.
- Actual servo angles.
- Quantitative detection success rate under matched hardware conditions.

### Quantitative Physical Tracking Accuracy

Physical tracking performance was evaluated using timestamped Kalman-filtered object coordinates and controller performance logs collected during Arduino hardware operation. The recorded target identifiers were used to separate the football (YOLO11), tennis ball (HSV), and orange square (HSV), even when targets were switched during a recording.

The centring error was calculated as the Euclidean distance between the Kalman-filtered target position and the image centre (320, 240) pixels, using a 640 × 480 camera frame.

| Tracked Object | Active Samples | Mean Centring Error (px) | Maximum Error (px) | Samples Within 50 px |
|---|---:|---:|---:|---:|
| Football (YOLO11) | 1,268 | 87.0 | 324.3 | 30.4% |
| Tennis Ball (HSV) | 2,079 | 80.3 | 259.7 | 25.8% |
| Orange Square (HSV) | 995 | 84.8 | 308.4 | 28.4% |

The tennis ball achieved the lowest mean centring error (80.3 pixels), followed by the orange square (84.8 pixels) and football (87.0 pixels). These results demonstrate that the physical system was able to track all three target categories, although the recorded positions were not consistently close to the image centre.

The measurements represent observed image-centre error during active tracking, rather than independently validated ground-truth accuracy. Variations may be influenced by object movement, detection fluctuations, mechanical response and controller behaviour.

---

# V. Conclusion and Future Work

This coursework developed a modular, real-time computer vision and pan-tilt tracking application.

The system integrates three object-detection pipelines, Kalman state estimation, proportional feedback control and Arduino serial communication.

The orange tennis ball and square are detected using HSV-based image processing, while the football is detected using a custom-trained YOLO11 model.

The software experiments demonstrate successful object localisation, target selection, Kalman tracking and simulated pan-tilt command generation.

Quantitative performance analysis was performed using 7,372 recorded performance samples.

The orange tennis-ball pipeline achieved an average frame rate of 23.49 FPS, compared with 19.14 FPS for the football and 19.08 FPS for the orange square.

The Kalman and centring-error plots provide evidence of the state-estimation and tracking-analysis pipelines.

The simulated pan-tilt response demonstrates that the controller generates bounded commands and respects the configured software limits.

The connected Arduino pan-tilt rig has also been tested successfully with all three objects.

Together, these results demonstrate functional integration of sensing, state estimation, feedback control and physical actuation.

However, final quantitative conclusions regarding physical tracking accuracy, servo responsiveness, oscillation and settling time require additional measurements.

Future improvements may include:

- Improved robustness to changing lighting conditions.
- Better rejection of similarly coloured background objects.
- Additional YOLO training data.
- Reduced inference latency.
- Further Kalman-filter tuning.
- Controller gain optimisation.
- Hardware-based settling-time and overshoot measurements.
- More extensive testing under rapid movement and partial occlusion.

---

# VI. Installation and Execution

## A. Requirements

The application requires Python and the packages listed in `requirements.txt`.

Core dependencies include:

- opencv-python
- numpy
- ultralytics
- pyserial
- matplotlib

Open a terminal and navigate to the project directory:

```powershell
cd "C:\Users\C2-Digital\Desktop\MSC Robotics\Sensing and Control\PDE446CW2\PDE4446_Sensing_Control"
```

Install dependencies using:

```powershell
python -m pip install -r requirements.txt
```

## B. Running the Tracking Application

Run football tracking:

```powershell
python main.py --target 1
```

Run orange tennis-ball tracking:

```powershell
python main.py --target 2
```

Run orange-square tracking:

```powershell
python main.py --target 3
```

The application runs in simulation mode by default.

To enable Arduino hardware tracking, use the connected COM3 port.

### Football hardware tracking

```powershell
python main.py --target 1 --hardware --port COM3
```

### Orange tennis-ball hardware tracking

```powershell
python main.py --target 2 --hardware --port COM3
```

### Orange-square hardware tracking

```powershell
python main.py --target 3 --hardware --port COM3
```

Hardware mode should only be used when the Arduino and pan-tilt rig are correctly connected and safe to operate.

## C. Keyboard Controls

| Key | Function |
|---|---|
| 1 | Select football |
| 2 | Select orange tennis ball |
| 3 | Select orange square |
| A | Start or pause tracking |
| X | Stop tracking |
| F | Reverse pan direction |
| V | Reverse tilt direction |
| R | Reset simulated pan-tilt position |
| Q | Quit application |

## D. Data Collection

The tracking application automatically records experimental data.

Kalman measurements include raw and filtered target coordinates.

Performance measurements include:

- Timestamp.
- Target mode.
- Frame rate.
- Pan command.
- Tilt command.
- Tracking state.

The data are saved inside:

`results/report/`

The updated application uses timestamped filenames for new experiments.

For example:

`kalman_data_YYYYMMDD_HHMMSS_microseconds.csv`

`performance_data_YYYYMMDD_HHMMSS_microseconds.csv`

This prevents previous experimental datasets from being overwritten.

The existing simulation CSV datasets are preserved.

## E. Generating Performance Graphs

The plotting application is separate from the camera-tracking application.

To regenerate the original performance graphs from the recorded dataset:

```powershell
python testing/plot_performance.py
```

The plotting script reads:

`results/report/performance_data.csv`

For a newly recorded experiment, the plotting script must be directed to the corresponding timestamped performance CSV.

The resulting graphs are saved in:

`results/report/`

The plotting application should not replace `control/auto_tracker.py`.

---

# VII. Experimental Evidence and Figures

| Figure | Description | Evidence Status |
|---|---|---|
| 1 | Three target objects | Existing |
| 2 | System architecture | Existing |
| 3 | Project structure | Existing |
| 4 | Orange tennis-ball HSV detection | Existing |
| 5 | Football YOLO detection | Existing |
| 6 | YOLO training and validation | Existing |
| 7 | Orange-square detection | Existing |
| 8 | Square rotation experiment | Existing |
| 9 | Real-time tracking and control overlay | Captured in simulation |
| 10 | Arduino serial commands and acknowledgements | Screenshot to be added |
| 11 | Complete physical pan-tilt setup | Photograph to be added |
| 12 | Raw versus Kalman-filtered positions | Generated |
| 13 | Camera-frame centring error | Generated |
| 14 | FPS comparison | Generated |
| 15 | Simulated pan-tilt command response | Generated |

The figure numbering is consecutive. The previous unused Figure 9 has been eliminated by renumbering the later figures.

All available figure hyperlinks use paths relative to the `README.md` located in the parent `PDE446CW2` folder.

---

# VIII. References

1. OpenCV Documentation. https://docs.opencv.org/
2. Ultralytics YOLO Documentation. https://docs.ultralytics.com/
3. NumPy Documentation. https://numpy.org/doc/
4. PySerial Documentation. https://pyserial.readthedocs.io/
5. Kalman, R. E. (1960). A New Approach to Linear Filtering and Prediction Problems. Journal of Basic Engineering.
6. Matplotlib Documentation. https://matplotlib.org/stable/
7. Middlesex University. PDE4446 Sensing and Control coursework specification and supplied laboratory materials.

---

# IX. Demonstration

**Demonstration video:** 

The demonstration should show:

1. Football detection using YOLO11.
2. Orange tennis-ball detection using HSV.
3. Orange-square detection and rotation.
4. Kalman tracking overlay.
5. Tracking activation and target switching.
6. Simulated pan-tilt command generation.
7. Arduino serial communication.
8. Physical camera movement using the pan-tilt rig.
9. Final system behaviour during target movement and loss.

The recorded demonstration should distinguish simulation from physical hardware operation.

---

# X. Final Submission Checklist

- [x] Multi-object detection implemented.
- [x] Football YOLO11 model trained.
- [x] Orange tennis-ball HSV detection implemented.
- [x] Orange-square HSV detection implemented.
- [x] Kalman filter integrated.
- [x] Proportional controller integrated.
- [x] Simulated pan-tilt commands tested.
- [x] Tracking interface demonstrated.
- [x] Kalman position data recorded.
- [x] Frame-rate data recorded.
- [x] Pan-tilt command data recorded.
- [x] Original performance graphs generated.
- [x] Simulation tracking screenshot captured.
- [x] Arduino hardware connection and servo movement tested.
- [x] Physical tracking tested with all three target objects.
- [x] Verified Arduino communication screenshot added.
- [x] Complete physical rig photograph added.
- [x] Quantitative physical tracking accuracy measured, if required.
- [ ] Final demonstration video recorded.
