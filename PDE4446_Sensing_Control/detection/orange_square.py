
"""
PDE4446 - Improved Orange Square Detection

Object: 7 cm x 7 cm orange square

Uses:
- HSV colour segmentation
- Rotated rectangle geometry
- Shape filtering
- Contour centroid

Returns:
    ((centroid, contour), mask)
    or
    (None, mask)
"""

import cv2
import numpy as np

LOWER_ORANGE = (0, 65, 75)
UPPER_ORANGE = (25, 255, 255)

MIN_AREA = 100
MIN_ASPECT_RATIO = 0.65
MIN_EXTENT = 0.58
MIN_SOLIDITY = 0.80

KERNEL = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (5, 5)
)


def detect_orange_square(
    frame,
    lower_hsv=LOWER_ORANGE,
    upper_hsv=UPPER_ORANGE
):

    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    mask = cv2.inRange(
        hsv,
        np.array(lower_hsv, dtype=np.uint8),
        np.array(upper_hsv, dtype=np.uint8)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        KERNEL,
        iterations=2
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        KERNEL
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best_contour = None
    best_area = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < MIN_AREA:
            continue

        rectangle = cv2.minAreaRect(contour)

        width, height = rectangle[1]

        if width <= 0 or height <= 0:
            continue

        aspect_ratio = (
            min(width, height)
            / max(width, height)
        )

        if aspect_ratio < MIN_ASPECT_RATIO:
            continue

        rectangle_area = width * height

        extent = area / rectangle_area

        if extent < MIN_EXTENT:
            continue

        hull = cv2.convexHull(contour)

        hull_area = cv2.contourArea(hull)

        if hull_area <= 0:
            continue

        solidity = area / hull_area

        if solidity < MIN_SOLIDITY:
            continue

        # Reject strongly circular objects.
        perimeter = cv2.arcLength(
            contour,
            True
        )

        if perimeter <= 0:
            continue

        circularity = (
            4 * np.pi * area / (perimeter ** 2)
        )

        # A clean square is about 0.785.
        # This is a tolerant upper limit.
        if circularity > 0.89:
            continue

        if area > best_area:
            best_area = area
            best_contour = contour

    if best_contour is None:
        return None, mask

    moments = cv2.moments(best_contour)

    if moments["m00"] == 0:
        return None, mask

    cx = round(
        moments["m10"] / moments["m00"]
    )

    cy = round(
        moments["m01"] / moments["m00"]
    )

    centroid = (cx, cy)

    filled_mask = mask.copy()

    cv2.drawContours(
        filled_mask,
        [best_contour],
        -1,
        255,
        cv2.FILLED
    )

    return (
        centroid,
        best_contour
    ), filled_mask
