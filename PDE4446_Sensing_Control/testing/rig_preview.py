
"""
PDE4446 - Background Blur and Manual Rig Test

Uses the existing laboratory HSV calibration.
Does not change the original detector or webcam files.

Commands:
B = Toggle background blur
J / L = Pan left / right
I / K = Tilt up / down (initial assumed directions)
C = Centre rig
X = Disable further rig commands
Q = Quit

Movement is manual only until axis directions are verified.
"""

import argparse
import time

import cv2
import numpy as np

from testing.calibrate_hsv import load_preset, process_frame


PREVIEW = "PDE4446 - Rig Test"
MASK_VIEW = "Detection Mask"

BLUE = (255, 100, 0)
GREEN = (0, 255, 0)
WHITE = (255, 255, 255)

STEP = 0.05
COMMAND_DELAY = 0.15


def clamp(value):
    return max(-1.0, min(1.0, value))


def make_background_blur(frame, contour):
    """
    Blur the background while preserving the detected ball.

    The detector operates on the original frame.
    This function changes only the displayed image.
    """
    blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=18)

    mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    # Fill only the selected ball contour.
    cv2.drawContours(
        mask,
        [contour],
        -1,
        255,
        cv2.FILLED
    )

    # Smooth the transition at the object's edge.
    mask = cv2.GaussianBlur(mask, (9, 9), 0)

    alpha = mask.astype(np.float32)[:, :, None] / 255.0

    result = (
        frame.astype(np.float32) * alpha
        + blurred.astype(np.float32) * (1.0 - alpha)
    )

    return np.clip(result, 0, 255).astype(np.uint8)


class RigController:
    def __init__(self, port):
        import serial

        self.serial = serial.Serial(
            port=port,
            baudrate=115200,
            timeout=0.15,
            write_timeout=0.5,
        )

        # Many Arduino boards reset when serial opens.
        time.sleep(2)
        self.serial.reset_input_buffer()

        self.pan = 0.0
        self.tilt = 0.0
        self.enabled = True

        print("Rig serial connection opened:", port)

    def send(self, pan, tilt):
        if not self.enabled:
            return False

        pan = clamp(pan)
        tilt = clamp(tilt)

        command = f"{pan:.3f} {tilt:.3f}\n"

        try:
            self.serial.write(command.encode("ascii"))
            self.serial.flush()

            # Look for the firmware's expected acknowledgement.
            deadline = time.monotonic() + 0.8

            while time.monotonic() < deadline:
                response = self.serial.readline().decode(
                    "utf-8", errors="replace"
                ).strip()

                if response:
                    print("Arduino:", response)

                if response == "OK":
                    self.pan = pan
                    self.tilt = tilt
                    return True

            print("No OK acknowledgement. Movement disabled.")
            self.enabled = False
            return False

        except Exception as error:
            print("Serial error:", error)
            self.enabled = False
            return False

    def close(self):
        self.serial.close()


def start():
    parser = argparse.ArgumentParser()

    parser.add_argument("--camera", type=int, default=1)
    parser.add_argument("--port", default=None)
    parser.add_argument(
        "--profile", choices=["home", "lab"], default="lab"
    )

    args = parser.parse_args()

    settings = load_preset(args.profile)

    camera = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)

    if not camera.isOpened():
        print("Cannot open camera.")
        camera.release()
        return

    rig = None

    try:
        if args.port:
            rig = RigController(args.port)

        blur_enabled = True

        print("B Background blur | Q Quit")
        print("J/L Pan | I/K Tilt | C Centre | X Disable")
        print("Rig only moves when a movement key is pressed.")

        last_command = 0.0

        while True:
            success, frame = camera.read()

            if not success:
                print("Camera frame unavailable.")
                break

            detection, mask = process_frame(frame, settings)

            height, width = frame.shape[:2]
            frame_centre = (width // 2, height // 2)

            display = frame.copy()
            status = "Ball not detected"

            if detection is not None:
                ball_centre, contour = detection

                if blur_enabled:
                    display = make_background_blur(frame, contour)

                (x, y), radius = cv2.minEnclosingCircle(contour)

                cv2.circle(
                    display, (round(x), round(y)),
                    round(radius), BLUE, 2
                )

                cv2.circle(
                    display, ball_centre,
                    5, BLUE, cv2.FILLED
                )

                dx = ball_centre[0] - frame_centre[0]
                dy = ball_centre[1] - frame_centre[1]

                status = f"Ball detected | dx: {dx:+d} dy: {dy:+d}"

            cv2.drawMarker(
                display, frame_centre, GREEN,
                cv2.MARKER_CROSS, 30, 2
            )

            if rig is None:
                rig_status = "Preview only - no rig port"
            else:
                rig_status = (
                    f"Pan {rig.pan:+.2f} Tilt {rig.tilt:+.2f}"
                    f" | Enabled: {rig.enabled}"
                )

            cv2.rectangle(
                display, (0, 0), (width - 1, 85),
                (0, 0, 0), cv2.FILLED
            )

            for index, line in enumerate((
                status,
                rig_status,
                "B Blur | J/L Pan | I/K Tilt | C Centre | X Stop | Q Quit"
            )):
                cv2.putText(
                    display, line,
                    (10, 20 + index * 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, WHITE, 1, cv2.LINE_AA
                )

            cv2.imshow(PREVIEW, display)
            cv2.imshow(MASK_VIEW, mask)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

            if key in (ord("b"), ord("B")):
                blur_enabled = not blur_enabled

            if key in (ord("x"), ord("X")) and rig:
                rig.enabled = False
                print("Further rig commands disabled.")

            # Manual commands only.
            if rig and rig.enabled:
                now = time.monotonic()

                if now - last_command >= COMMAND_DELAY:
                    pan = rig.pan
                    tilt = rig.tilt
                    move = True

                    if key == ord("j"):
                        pan -= STEP
                    elif key == ord("l"):
                        pan += STEP
                    elif key == ord("i"):
                        tilt += STEP
                    elif key == ord("k"):
                        tilt -= STEP
                    elif key == ord("c"):
                        pan, tilt = 0.0, 0.0
                    else:
                        move = False

                    if move:
                        last_command = now
                        rig.send(pan, tilt)

    finally:
        camera.release()
        cv2.destroyAllWindows()

        if rig:
            rig.close()

        print("Camera and serial connections closed.")


if __name__ == "__main__":
    start()
