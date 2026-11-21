"""Detect the black-and-white practice ball by its circular outline."""

import cv2
import numpy as np


BLUR_SIZE = (5, 5)
CANNY_HIGH = 100
HOUGH_THRESHOLD = 25
MIN_RADIUS = 14
MAX_RADIUS = 100
MIN_RIM_SUPPORT = 0.25

EDGE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

ANGLES = np.linspace(0, 2 * np.pi, 48, endpoint=False)
RIM_X = np.cos(ANGLES)
RIM_Y = np.sin(ANGLES)


def detect_tennis_ball(frame):
    """Return ((centre, radius), cleaned_edges), or (None, cleaned_edges)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, BLUR_SIZE, 0)

    edges = cv2.Canny(blurred, CANNY_HIGH // 2, CANNY_HIGH)
    cleaned_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, EDGE_KERNEL)

    # Widen the edges slightly for the rim check.
    edge_band = cv2.dilate(cleaned_edges, EDGE_KERNEL, iterations=1)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=35,
        param1=CANNY_HIGH,
        param2=HOUGH_THRESHOLD,
        minRadius=MIN_RADIUS,
        maxRadius=MAX_RADIUS,
    )

    if circles is None:
        return None, cleaned_edges

    height, width = gray.shape
    best_detection = None
    best_support = 0.0

    for circle in circles[0]:
        x, y, radius = (round(float(value)) for value in circle)

        # Keep candidates whose full rim is inside the image.
        if (
            x - radius < 0 or x + radius >= width
            or y - radius < 0 or y + radius >= height
        ):
            continue

        rim_x = np.rint(x + radius * RIM_X).astype(np.intp)
        rim_y = np.rint(y + radius * RIM_Y).astype(np.intp)
        support = np.mean(edge_band[rim_y, rim_x] != 0)

        if support >= MIN_RIM_SUPPORT and support > best_support:
            best_detection = ((x, y), radius)
            best_support = support

    return best_detection, cleaned_edges