"""Detect the orange ball using HSV and calculate its contour centroid."""

from math import pi

import cv2


LOWER_ORANGE = (0, 90, 135)
UPPER_ORANGE = (23, 255, 255)

MIN_AREA = 150
MIN_CIRCULARITY = 0.60
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def detect_orange_ball(frame, lower_hsv=LOWER_ORANGE, upper_hsv=UPPER_ORANGE):
    """Return ((centroid, contour), filled_mask), or (None, mask)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)

    # Opening removes small specks. Closing bridges small gaps.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    best_contour = None
    best_area = 0.0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_AREA or area <= best_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue

        circularity = 4 * pi * area / perimeter**2
        if circularity >= MIN_CIRCULARITY:
            best_contour = contour
            best_area = area

    if best_contour is None:
        return None, mask

    moments = cv2.moments(best_contour)
    if moments["m00"] == 0:
        return None, mask

    centre = (
        round(moments["m10"] / moments["m00"]),
        round(moments["m01"] / moments["m00"]),
    )

    # Fill the logo hole inside the selected outer contour.
    filled_mask = mask.copy()
    cv2.drawContours(filled_mask, [best_contour], -1, 255, cv2.FILLED)
    return (centre, best_contour), filled_mask