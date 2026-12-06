
"""
PDE4446 - Home and Lab Camera Calibration

Orange-ball HSV calibration with:
- CLAHE illumination correction
- Gaussian blur for detection
- Visible blur inside the detected ball
- Morphological opening and closing
- Filled HSV mask and centroid
- Separate saved home/lab profiles
- Optional Logitech exposure control

Controls:
C = Toggle CLAHE
B = Toggle detection blur
D = Toggle visible ball blur
H = Load home calibration
L = Load lab calibration
S = Save calibration
P = Print calibration
E = Try manual camera exposure
[ = Decrease exposure
] = Increase exposure
A = Restore automatic exposure
Q = Quit
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAVE_DIR = PROJECT_ROOT / "results" / "calibration"

PREVIEW_WINDOW = "Live Camera - Calibration"
MASK_WINDOW = "HSV Mask"
CONTROL_WINDOW = "HSV Calibration Controls"

DEFAULT_SETTINGS = {
    "hsv": [12, 90, 135, 23, 255, 255],
    "kernel": 5,
    "iterations": 1,
    "blur": True,
    "clahe": True,
    "display_blur": True,
}

SLIDERS = [
    ("H min", 179),
    ("S min", 255),
    ("V min", 255),
    ("H max", 179),
    ("S max", 255),
    ("V max", 255),
    ("Kernel", 21),
    ("Iterations", 5),
]

GREEN = (0, 255, 0)
BLUE = (255, 100, 0)
WHITE = (255, 255, 255)

CLAHE_FILTER = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)


def preset_path(profile):
    return SAVE_DIR / f"{profile}_orange.json"


def load_preset(profile):
    settings = DEFAULT_SETTINGS.copy()
    settings["hsv"] = DEFAULT_SETTINGS["hsv"].copy()

    path = preset_path(profile)

    if path.exists():
        with open(path, "r", encoding="utf-8") as file:
            settings.update(json.load(file))

    return settings


def save_preset(profile, settings):
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    with open(preset_path(profile), "w", encoding="utf-8") as file:
        json.dump(settings, file, indent=4)

    print(f"Saved {profile} calibration: {preset_path(profile)}")


def create_sliders(settings):
    cv2.namedWindow(CONTROL_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CONTROL_WINDOW, 480, 430)

    values = settings["hsv"] + [
        settings["kernel"],
        settings["iterations"]
    ]

    for (name, maximum), value in zip(SLIDERS, values):
        cv2.createTrackbar(
            name,
            CONTROL_WINDOW,
            value,
            maximum,
            lambda _: None
        )


def set_sliders(settings):
    values = settings["hsv"] + [
        settings["kernel"],
        settings["iterations"]
    ]

    for (name, _), value in zip(SLIDERS, values):
        cv2.setTrackbarPos(name, CONTROL_WINDOW, value)


def read_sliders(settings):
    values = [
        cv2.getTrackbarPos(name, CONTROL_WINDOW)
        for name, _ in SLIDERS
    ]

    kernel = max(1, values[6])

    if kernel % 2 == 0:
        kernel += 1

    settings["hsv"] = values[:6]
    settings["kernel"] = kernel
    settings["iterations"] = values[7]

    return settings


def process_frame(frame, settings):
    """Return detected ball and filled HSV mask."""

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Improve local contrast on the Value channel.
    if settings["clahe"]:
        h, s, v = cv2.split(hsv)
        v = CLAHE_FILTER.apply(v)
        hsv = cv2.merge((h, s, v))

    # Smooth the image before HSV segmentation.
    if settings["blur"]:
        hsv = cv2.GaussianBlur(
            hsv, (7, 7), 0
        )

    values = settings["hsv"]

    lower = np.array(values[:3], dtype=np.uint8)
    upper = np.array(values[3:], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower, upper)

    # Morphological filtering.
    size = settings["kernel"]

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (size, size)
    )

    iterations = settings["iterations"]

    if iterations > 0:
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel,
            iterations=iterations
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=iterations
        )

    # Find contours in the binary mask.
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best_contour = None
    best_area = 150

    for contour in contours:
        area = cv2.contourArea(contour)

        if area <= best_area:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        circularity = (
            4 * math.pi * area / (perimeter ** 2)
        )

        if circularity >= 0.60:
            best_contour = contour
            best_area = area

    if best_contour is None:
        return None, mask

    moments = cv2.moments(best_contour)

    if moments["m00"] == 0:
        return None, mask

    centre = (
        round(moments["m10"] / moments["m00"]),
        round(moments["m01"] / moments["m00"])
    )

    # Preserve the filled-mask return.
    filled_mask = mask.copy()

    cv2.drawContours(
        filled_mask,
        [best_contour],
        -1,
        255,
        cv2.FILLED
    )

    return (centre, best_contour), filled_mask


def blur_detected_ball(frame, contour):
    """
    Visibly blur only the detected ball in the preview.
    The detection circle and centroid are drawn afterwards.
    """

    x, y, width, height = cv2.boundingRect(contour)

    if width < 3 or height < 3:
        return

    region = frame[y:y + height, x:x + width]

    # Stronger blur proportional to apparent ball size.
    sigma = max(5.0, min(width, height) * 0.16)

    blurred_region = cv2.GaussianBlur(
        region,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma
    )

    # Include the full outer contour, including the text region.
    region_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    cv2.drawContours(
        region_mask,
        [contour],
        -1,
        255,
        cv2.FILLED,
        offset=(-x, -y)
    )

    inside_ball = region_mask != 0

    region[inside_ball] = blurred_region[inside_ball]


def try_manual_exposure(camera):
    """
    Request manual exposure.
    Support and value ranges depend on the camera driver.
    """

    supported = camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)

    current = camera.get(cv2.CAP_PROP_EXPOSURE)

    print("Manual exposure request:", supported)
    print("Current exposure reading:", current)

    if not supported:
        print("Manual exposure may not be supported by this backend.")

    return current


def change_exposure(camera, current, step):
    """Attempt to adjust manual exposure by one driver unit."""

    if not math.isfinite(current):
        print("Exposure reading unavailable.")
        return current

    requested = current + step
    success = camera.set(cv2.CAP_PROP_EXPOSURE, requested)
    actual = camera.get(cv2.CAP_PROP_EXPOSURE)

    print(
        f"Exposure request={requested}, "
        f"accepted={success}, reported={actual}"
    )

    if not success:
        return current

    return actual


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--camera",
        type=int,
        default=1
    )

    parser.add_argument(
        "--profile",
        choices=["home", "lab"],
        default="lab"
    )

    args = parser.parse_args()

    profile = args.profile
    settings = load_preset(profile)

    camera = cv2.VideoCapture(
        args.camera,
        cv2.CAP_MSMF
    )

    if not camera.isOpened():
        print("ERROR: Cannot open camera.")
        camera.release()
        return

    create_sliders(settings)

    print("Camera connected.")
    print("C CLAHE | B Detection blur | D Display blur")
    print("H Home | L Lab | S Save | P Print")
    print("E Manual exposure | [ Decrease | ] Increase | A Auto")
    print("Q Quit")

    exposure_value = None
    manual_exposure = False

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("ERROR: Cannot read camera frame.")
                break

            settings = read_sliders(settings)

            detection, mask = process_frame(
                frame,
                settings
            )

            height, width = frame.shape[:2]
            frame_centre = (
                width // 2,
                height // 2
            )

            # Apply visible blur before drawing markers.
            if (
                detection is not None
                and settings["display_blur"]
            ):
                _, contour = detection
                blur_detected_ball(frame, contour)

            cv2.drawMarker(
                frame,
                frame_centre,
                GREEN,
                cv2.MARKER_CROSS,
                30,
                2
            )

            status = "Ball not detected"

            if detection is not None:
                ball_centre, contour = detection

                (x, y), radius = cv2.minEnclosingCircle(
                    contour
                )

                cv2.circle(
                    frame,
                    (round(x), round(y)),
                    round(radius),
                    BLUE,
                    2
                )

                cv2.circle(
                    frame,
                    ball_centre,
                    5,
                    BLUE,
                    cv2.FILLED
                )

                dx = ball_centre[0] - frame_centre[0]
                dy = ball_centre[1] - frame_centre[1]

                status = f"dx: {dx:+d}  dy: {dy:+d}"

            # Display status.
            cv2.rectangle(
                frame,
                (0, 0),
                (width - 1, 112),
                (0, 0, 0),
                cv2.FILLED
            )

            lines = [
                f"Profile: {profile.upper()} | {status}",
                f"CLAHE: {settings['clahe']} | "
                f"Detection blur: {settings['blur']}",
                f"Visible blur: {settings['display_blur']}",
                "C CLAHE | B Detect blur | D Visible blur",
                "S Save | P Print | E Exposure | Q Quit"
            ]

            for index, line in enumerate(lines):
                cv2.putText(
                    frame,
                    line,
                    (10, 18 + index * 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    WHITE,
                    1,
                    cv2.LINE_AA
                )

            cv2.imshow(PREVIEW_WINDOW, frame)
            cv2.imshow(MASK_WINDOW, mask)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

            elif key in (ord("c"), ord("C")):
                settings["clahe"] = not settings["clahe"]
                print("CLAHE:", settings["clahe"])

            elif key in (ord("b"), ord("B")):
                settings["blur"] = not settings["blur"]
                print("Detection blur:", settings["blur"])

            elif key in (ord("d"), ord("D")):
                settings["display_blur"] = not settings["display_blur"]
                print("Visible blur:", settings["display_blur"])

            elif key in (ord("s"), ord("S")):
                save_preset(profile, settings)

            elif key in (ord("p"), ord("P")):
                print(json.dumps(settings, indent=4))

            elif key in (ord("h"), ord("H")):
                profile = "home"
                settings = load_preset(profile)
                set_sliders(settings)

            elif key in (ord("l"), ord("L")):
                profile = "lab"
                settings = load_preset(profile)
                set_sliders(settings)

            elif key in (ord("e"), ord("E")):
                exposure_value = try_manual_exposure(camera)
                manual_exposure = True

            elif key == ord("[") and manual_exposure:
                exposure_value = change_exposure(
                    camera, exposure_value, -1
                )

            elif key == ord("]") and manual_exposure:
                exposure_value = change_exposure(
                    camera, exposure_value, 1
                )

            elif key in (ord("a"), ord("A")):
                success = camera.set(
                    cv2.CAP_PROP_AUTO_EXPOSURE,
                    0.75
                )
                manual_exposure = False
                print("Automatic exposure request:", success)

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
