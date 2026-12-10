
"""Detect an orange tennis ball using HSV and robust contour filtering.

Returns:
    ((centre_x, centre_y), contour), mask
    or
    None, mask

Compatible with the existing PDE4446 auto_tracker.py.
"""

from math import pi

import cv2
import numpy as np


# HSV range for the orange tennis ball
LOWER_ORANGE = (0, 75, 110)
UPPER_ORANGE = (25, 255, 255)

# Detection parameters
MIN_AREA = 180
MIN_CIRCULARITY = 0.42
MIN_FILL_RATIO = 0.48
MIN_RADIUS = 10
MAX_RADIUS = 220

# Morphological kernels
SMALL_KERNEL = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (3, 3)
)

LARGE_KERNEL = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (9, 9)
)


def detect_orange_ball(
    frame,
    lower_hsv=LOWER_ORANGE,
    upper_hsv=UPPER_ORANGE,
):
    """Detect the best orange ball candidate in a camera frame."""

    # 1. Smooth small colour variations.
    blurred = cv2.GaussianBlur(frame, (5, 5), 0)

    # 2. Convert to HSV.
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # 3. Segment orange regions.
    mask = cv2.inRange(
        hsv,
        np.array(lower_hsv, dtype=np.uint8),
        np.array(upper_hsv, dtype=np.uint8),
    )

    # 4. Remove small noise.
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        SMALL_KERNEL,
    )

    # 5. Close small holes caused by the logo or shadows.
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        LARGE_KERNEL,
    )

    # 6. Find external contours.
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    best_contour = None
    best_score = -1.0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_AREA:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter <= 0:
            continue

        # Circularity: 1.0 is a perfect circle.
        circularity = (
            4.0 * pi * area / (perimeter * perimeter)
        )

        # Minimum enclosing circle.
        (circle_x, circle_y), radius = (
            cv2.minEnclosingCircle(contour)
        )

        if radius < MIN_RADIUS or radius > MAX_RADIUS:
            continue

        # Fraction of enclosing-circle area occupied.
        circle_area = pi * radius * radius

        if circle_area <= 0:
            continue

        fill_ratio = area / circle_area

        # Reject very irregular objects.
        if circularity < MIN_CIRCULARITY:
            continue

        if fill_ratio < MIN_FILL_RATIO:
            continue

        # Prefer large, reasonably circular candidates.
        score = area * (
            0.5 * circularity + 0.5 * fill_ratio
        )

        if score > best_score:
            best_score = score
            best_contour = contour

    # Return the mask even when detection fails.
    if best_contour is None:
        return None, mask

    # 7. Calculate contour centroid.
    moments = cv2.moments(best_contour)

    if moments["m00"] <= 0:
        return None, mask

    centre_x = round(
        moments["m10"] / moments["m00"]
    )

    centre_y = round(
        moments["m01"] / moments["m00"]
    )

    centre = (centre_x, centre_y)

    # 8. Fill the selected contour for the mask display.
    filled_mask = mask.copy()

    cv2.drawContours(
        filled_mask,
        [best_contour],
        -1,
        255,
        cv2.FILLED,
    )

    return (centre, best_contour), filled_mask
