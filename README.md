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

-