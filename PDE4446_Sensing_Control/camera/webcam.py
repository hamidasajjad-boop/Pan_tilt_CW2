"""Run one Logitech preview with two selectable ball detectors."""

from time import perf_counter

import cv2
import numpy as np

from detection.orange_ball import (
    LOWER_ORANGE,
    UPPER_ORANGE,
    detect_orange_ball,
)


CAMERA_INDEX = 1
PREVIEW_WINDOW = "PDE4446 - Ball Detection"
DETECTION_WINDOW = "Detection View"
SLIDER_WINDOW = "Orange HSV Sliders"

ORANGE_MODE = "Orange ball"
TENNIS_MODE = "Mini football"

BLUE = (255, 100, 0)
GREEN = (0, 255, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

SLIDERS = (
    ("H min", 179),
    ("S min", 255),
    ("V min", 255),
    ("H max", 179),
    ("S max", 255),
    ("V max", 255),
)


def create_sliders():
    """Create the orange HSV controls with the current-room preset."""
    cv2.namedWindow(SLIDER_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(SLIDER_WINDOW, 480, 350)
    cv2.imshow(SLIDER_WINDOW, np.zeros((36, 480), dtype=np.uint8))

    for (name, maximum), value in zip(SLIDERS, LOWER_ORANGE + UPPER_ORANGE):
        cv2.createTrackbar(name, SLIDER_WINDOW, value, maximum, lambda _: None)


def read_sliders():
    """Read the lower and upper HSV bounds."""
    values = tuple(
        cv2.getTrackbarPos(name, SLIDER_WINDOW) for name, _ in SLIDERS
    )
    return values[:3], values[3:]


def blur_ball(frame, contour):
    """Blur the orange ball inside its detected contour."""
    x, y, width, height = cv2.boundingRect(contour)
    region = frame[y:y + height, x:x + width]

    sigma = max(3.0, min(width, height) * 0.10)
    blurred = cv2.GaussianBlur(region, (0, 0), sigmaX=sigma)

    region_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(
        region_mask, [contour], -1, 255, cv2.FILLED, offset=(-x, -y)
    )

    inside_ball = region_mask != 0
    region[inside_ball] = blurred[inside_ball]


def start_camera():
    """Open the camera once and switch detectors with keys 1 and 2."""
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_MSMF)

    try:
        if not camera.isOpened():
            print(f"Could not open camera index {CAMERA_INDEX}.")
            return

        create_sliders()
        ball_mode = ORANGE_MODE
        previous_time = perf_counter()

        print(f"Camera {CAMERA_INDEX} connected.")
        print("1 = Orange HSV | 2 = Mini football shape | P = Print HSV | Q = Quit")

        while True:
            success, frame = camera.read()
            if not success:
                print("Could not read a camera frame.")
                break

            height, width = frame.shape[:2]
            frame_centre = (width // 2, height // 2)
            lower_hsv, upper_hsv = read_sliders()

            status = f"{ball_mode}: searching"

            if ball_mode == ORANGE_MODE:
                detection, detection_view = detect_orange_ball(
                    frame, lower_hsv, upper_hsv
                )
                view_label = "Filled HSV mask"

                if detection is not None:
                    ball_centre, contour = detection
                    blur_ball(frame, contour)

                    dx = ball_centre[0] - frame_centre[0]
                    dy = ball_centre[1] - frame_centre[1]

                    (x, y), radius = cv2.minEnclosingCircle(contour)
                    cv2.circle(frame, (round(x), round(y)), round(radius), BLUE, 2)
                    cv2.circle(frame, ball_centre, 5, BLUE, cv2.FILLED)
                    status = f"Orange ball | dx: {dx:+d} px  dy: {dy:+d} px"

            else:
                detection, detection_view = detect_tennis_ball(frame)
                view_label = "Cleaned Canny edges"

                if detection is not None:
                    ball_centre, radius = detection
                    dx = ball_centre[0] - frame_centre[0]
                    dy = ball_centre[1] - frame_centre[1]

                    cv2.circle(frame, ball_centre, radius, BLUE, 2)
                    cv2.circle(frame, ball_centre, 5, BLUE, cv2.FILLED)
                    status = (
                        f"Mini football | dx: {dx:+d} px  dy: {dy:+d} px"
                        f"  r: {radius} px"
                    )

            cv2.drawMarker(
                frame, frame_centre, GREEN, cv2.MARKER_CROSS, 30, 2
            )

            now = perf_counter()
            elapsed = now - previous_time
            fps = 1 / elapsed if elapsed > 0 else 0.0
            previous_time = now

            labels = (
                status,
                f"{view_label} | {width}x{height} | FPS: {fps:.1f}",
                "1 Orange HSV   2 Mini football   P Print HSV   Q Quit",
            )

            cv2.rectangle(frame, (0, 0), (width - 1, 70), BLACK, cv2.FILLED)
            for index, label in enumerate(labels):
                cv2.putText(
                    frame, label, (10, 20 + 21 * index),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, WHITE, 1, cv2.LINE_AA,
                )

            cv2.imshow(PREVIEW_WINDOW, frame)
            cv2.imshow(DETECTION_WINDOW, detection_view)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break
            if key == ord("1"):
                ball_mode = ORANGE_MODE
            if key == ord("2") and ball_mode == ORANGE_MODE:
                try:
                    from detection.tennis_ball import detect_tennis_ball
                except (ImportError, SyntaxError) as error:
                    print(f"Could not load the tennis-ball detector: {error}")
                else:
                    ball_mode = TENNIS_MODE
            if key in (ord("p"), ord("P")):
                print(f"Orange ball: LOWER = {lower_hsv}, UPPER = {upper_hsv}")

    finally:
        camera.release()
        cv2.destroyAllWindows()