
"""Detect the small black-and-white football-patterned stress ball."""

import cv2
import numpy as np

MIN_RADIUS = 12
MAX_RADIUS = 110
MIN_WHITE_RATIO = 0.22
MIN_DARK_RATIO = 0.06
MIN_RIM_SUPPORT = 0.28

ANGLES = np.linspace(0, 2 * np.pi, 64, endpoint=False)
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def detect_tennis_ball(frame):
    """
    Return ((centre, radius), edge_image), or (None, edge_image).

    The existing webcam.py expects exactly this return format.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 45, 110)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, KERNEL)
    edge_band = cv2.dilate(edges, KERNEL, iterations=1)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=40,
        param1=110,
        param2=23,
        minRadius=MIN_RADIUS,
        maxRadius=MAX_RADIUS,
    )

    if circles is None:
        return None, edges

    height, width = gray.shape
    best_detection = None
    best_score = -1.0

    for circle in circles[0]:
        x, y, radius = map(lambda v: int(round(v)), circle)

        if (
            x - radius < 0
            or x + radius >= width
            or y - radius < 0
            or y + radius >= height
        ):
            continue

        # Inspect the interior of each candidate circle.
        yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
        interior = xx * xx + yy * yy <= (radius * 0.85) ** 2

        roi = gray[
            y - radius:y + radius + 1,
            x - radius:x + radius + 1
        ]

        pixels = roi[interior]

        white_ratio = np.mean(pixels >= 165)
        dark_ratio = np.mean(pixels <= 95)

        if white_ratio < MIN_WHITE_RATIO:
            continue

        if dark_ratio < MIN_DARK_RATIO:
            continue

        # Check whether the candidate has a visible circular rim.
        rim_x = np.rint(
            x + radius * np.cos(ANGLES)
        ).astype(int)

        rim_y = np.rint(
            y + radius * np.sin(ANGLES)
        ).astype(int)

        rim_support = np.mean(edge_band[rim_y, rim_x] > 0)

        if rim_support < MIN_RIM_SUPPORT:
            continue

        # Prefer candidates with good circular edges and both colours.
        score = (
            0.55 * rim_support
            + 0.25 * min(white_ratio, 0.60)
            + 0.20 * min(dark_ratio, 0.40)
        )

        if score > best_score:
            best_score = score
            best_detection = ((x, y), radius)

    return best_detection, edges
