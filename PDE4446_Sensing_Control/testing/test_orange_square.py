
"""
PDE4446 - Orange Square Kalman Tracking

GREEN = Actual detected square
BLUE = Kalman filtered centroid
YELLOW = Estimated position during detection loss

Press Q to quit.
"""

import time

import cv2
import numpy as np

from detection.orange_square import (
    detect_orange_square
)

CAMERA_INDEX = 1
MAX_LOST_SECONDS = 1.0


def create_kalman():

    kalman = cv2.KalmanFilter(4, 2)

    kalman.measurementMatrix = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ],
        dtype=np.float32
    )

    kalman.processNoiseCov = (
        np.eye(4, dtype=np.float32) * 0.03
    )

    kalman.measurementNoiseCov = (
        np.eye(2, dtype=np.float32) * 10
    )

    kalman.errorCovPost = (
        np.eye(4, dtype=np.float32) * 100
    )

    return kalman


def main():

    cap = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    cap.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        640
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        480
    )

    if not cap.isOpened():
        raise RuntimeError("Camera not found")

    kalman = create_kalman()

    initialized = False

    last_detection_time = 0.0
    last_box_size = (50, 50)

    previous_time = time.monotonic()

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            now = time.monotonic()

            dt = max(
                0.001,
                min(now - previous_time, 0.2)
            )

            previous_time = now

            kalman.transitionMatrix = np.array(
                [
                    [1, 0, dt, 0],
                    [0, 1, 0, dt],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1]
                ],
                dtype=np.float32
            )

            predicted = None

            if initialized:
                prediction = kalman.predict()

                predicted = (
                    float(prediction[0, 0]),
                    float(prediction[1, 0])
                )

            detection, mask = (
                detect_orange_square(frame)
            )

            status = "SEARCHING"
            position = None

            if detection is not None:

                centroid, contour = detection

                cx, cy = centroid

                x, y, w, h = cv2.boundingRect(
                    contour
                )

                last_box_size = (w, h)

                if not initialized:

                    kalman.statePost = np.array(
                        [
                            [float(cx)],
                            [float(cy)],
                            [0],
                            [0]
                        ],
                        dtype=np.float32
                    )

                    initialized = True

                    position = (
                        float(cx),
                        float(cy)
                    )

                else:

                    measurement = np.array(
                        [
                            [float(cx)],
                            [float(cy)]
                        ],
                        dtype=np.float32
                    )

                    corrected = kalman.correct(
                        measurement
                    )

                    position = (
                        float(corrected[0, 0]),
                        float(corrected[1, 0])
                    )

                last_detection_time = now

                cv2.drawContours(
                    frame,
                    [contour],
                    -1,
                    (0, 255, 0),
                    2
                )

                cv2.circle(
                    frame,
                    (cx, cy),
                    5,
                    (0, 255, 0),
                    -1
                )

                status = "DETECTED"

            elif (
                initialized
                and predicted is not None
                and now - last_detection_time
                <= MAX_LOST_SECONDS
            ):

                position = predicted
                status = "ESTIMATED"

            else:

                initialized = False
                kalman = create_kalman()

            if position is not None:

                px = round(position[0])
                py = round(position[1])

                color = (
                    (255, 0, 0)
                    if status == "DETECTED"
                    else (0, 255, 255)
                )

                cv2.circle(
                    frame,
                    (px, py),
                    7,
                    color,
                    -1
                )

                box_w, box_h = last_box_size

                x1 = px - box_w // 2
                y1 = py - box_h // 2

                x2 = px + box_w // 2
                y2 = py + box_h // 2

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

            cv2.putText(
                frame,
                status,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "Orange Square Tracking",
                frame
            )

            cv2.imshow(
                "Orange Square HSV Mask",
                mask
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

    finally:

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
