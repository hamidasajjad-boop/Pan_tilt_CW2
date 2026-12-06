
"""
PDE4446 - Automatic Pan-Tilt Ball Tracking

Uses the LAB orange-ball calibration from:
testing/calibrate_hsv.py

Camera: Logitech, index 1
Arduino: COM5
Baud: 115200 (coursework specification)

Controls:
A = Enable / pause automatic tracking
X = Stop sending commands
F = Reverse pan direction
V = Reverse tilt direction
B = Toggle background blur
Q = Quit

Start with the ball visible and the rig clear of obstructions.
"""

import argparse
import time

import cv2
import numpy as np
import serial

from testing.calibrate_hsv import load_preset, process_frame


CAMERA_INDEX = 1
SERIAL_PORT = "COM5"
BAUD_RATE = 115200

# Initial conservative settings.
KP_PAN = 0.16
KP_TILT = 0.16
DEAD_ZONE = 0.06
SMOOTHING = 0.35

# Maximum change in normalized servo position per command.
MAX_STEP = 0.025

# Initial working region; expand only after testing.
PAN_LIMIT = 0.40
TILT_LIMIT = 0.40

COMMAND_INTERVAL = 0.12
ACK_TIMEOUT = 0.30

# Signs require verification on the physical rig.
PAN_SIGN = 1
TILT_SIGN = 1

WINDOW = "PDE4446 - Automatic Tracking"
MASK_WINDOW = "Tracking Mask"


def clamp(value, low, high):
    return max(low, min(high, value))


def blur_background(frame, contour):
    """Blur only the displayed background."""
    background = cv2.GaussianBlur(
        frame, (0, 0), sigmaX=16
    )

    mask = np.zeros(frame.shape[:2], dtype=np.uint8)

    cv2.drawContours(
        mask, [contour], -1, 255, cv2.FILLED
    )

    mask = cv2.GaussianBlur(mask, (9, 9), 0)
    alpha = mask.astype(np.float32)[:, :, None] / 255.0

    result = (
        frame.astype(np.float32) * alpha
        + background.astype(np.float32) * (1.0 - alpha)
    )

    return np.clip(result, 0, 255).astype(np.uint8)


class PanTiltRig:
    def __init__(self, port, baud):
        self.connection = serial.Serial(
            port=port,
            baudrate=baud,
            timeout=0.08,
            write_timeout=0.3,
        )

        # Allow Arduino to restart when USB serial connects.
        time.sleep(2)
        self.connection.reset_input_buffer()

        self.pan = 0.0
        self.tilt = 0.0
        self.ready = True

        print(f"Serial connected: {port} at {baud} baud")
        print("Position reference starts at 0.0, 0.0.")

    def send(self, pan, tilt):
        if not self.ready:
            return False

        pan = clamp(pan, -PAN_LIMIT, PAN_LIMIT)
        tilt = clamp(tilt, -TILT_LIMIT, TILT_LIMIT)

        command = f"{pan:.4f} {tilt:.4f}\n"

        try:
            self.connection.write(command.encode("ascii"))
            self.connection.flush()

            deadline = time.monotonic() + ACK_TIMEOUT

            while time.monotonic() < deadline:
                response = self.connection.readline().decode(
                    "ascii", errors="replace"
                ).strip()

                if response == "OK":
                    self.pan = pan
                    self.tilt = tilt
                    return True

                if response:
                    print("Arduino response:", response)

            print("No OK acknowledgement. Tracking disabled.")
            self.ready = False
            return False

        except (serial.SerialException, OSError) as error:
            print("Serial communication error:", error)
            self.ready = False
            return False

    def close(self):
        if self.connection.is_open:
            self.connection.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    parser.add_argument("--port", default=SERIAL_PORT)
    parser.add_argument("--baud", type=int, default=BAUD_RATE)
    parser.add_argument("--profile", default="lab")
    args = parser.parse_args()

    settings = load_preset(args.profile)

    camera = cv2.VideoCapture(args.camera, cv2.CAP_MSMF)
    if not camera.isOpened():
        print("ERROR: Could not open camera.")
        camera.release()
        return

    rig = None
    tracking_enabled = False
    blur_enabled = True

    pan_sign = PAN_SIGN
    tilt_sign = TILT_SIGN

    filtered_x = None
    filtered_y = None
    last_command_time = 0.0
    missed_frames = 0

    try:
        rig = PanTiltRig(args.port, args.baud)

        print("Automatic tracking starts PAUSED.")
        print("A = Toggle tracking")
        print("X = Stop tracking")
        print("F = Reverse pan direction")
        print("V = Reverse tilt direction")
        print("B = Background blur")
        print("Q = Quit")

        while True:
            success, frame = camera.read()

            if not success:
                print("Camera frame unavailable. Stopping.")
                tracking_enabled = False
                break

            height, width = frame.shape[:2]
            centre_x = width // 2
            centre_y = height // 2

            # Detect on the original unmodified frame.
            detection, mask = process_frame(frame, settings)

            display = frame.copy()
            status = "TARGET LOST"
            raw_dx = 0
            raw_dy = 0

            if detection is not None:
                ball_centre, contour = detection
                ball_x, ball_y = ball_centre

                missed_frames = 0

                # Smooth the measured ball coordinates.
                if filtered_x is None:
                    filtered_x = float(ball_x)
                    filtered_y = float(ball_y)
                else:
                    filtered_x = (
                        SMOOTHING * ball_x
                        + (1.0 - SMOOTHING) * filtered_x
                    )
                    filtered_y = (
                        SMOOTHING * ball_y
                        + (1.0 - SMOOTHING) * filtered_y
                    )

                raw_dx = ball_x - centre_x
                raw_dy = ball_y - centre_y

                # Normalize error to roughly -1..1.
                error_x = (filtered_x - centre_x) / (width / 2)
                error_y = (filtered_y - centre_y) / (height / 2)

                if blur_enabled:
                    display = blur_background(frame, contour)

                (circle_x, circle_y), radius = (
                    cv2.minEnclosingCircle(contour)
                )

                cv2.circle(
                    display,
                    (round(circle_x), round(circle_y)),
                    round(radius),
                    (255, 100, 0),
                    2,
                )

                cv2.circle(
                    display,
                    (ball_x, ball_y),
                    5,
                    (255, 100, 0),
                    -1,
                )

                cv2.circle(
                    display,
                    (round(filtered_x), round(filtered_y)),
                    4,
                    (0, 255, 255),
                    -1,
                )

                status = "BALL DETECTED"

                # Proportional closed-loop control.
                if tracking_enabled and rig.ready:
                    now = time.monotonic()

                    if now - last_command_time >= COMMAND_INTERVAL:
                        if abs(error_x) > DEAD_ZONE:
                            delta_pan = clamp(
                                KP_PAN * error_x * pan_sign,
                                -MAX_STEP,
                                MAX_STEP,
                            )
                        else:
                            delta_pan = 0.0

                        if abs(error_y) > DEAD_ZONE:
                            delta_tilt = clamp(
                                KP_TILT * error_y * tilt_sign,
                                -MAX_STEP,
                                MAX_STEP,
                            )
                        else:
                            delta_tilt = 0.0

                        if delta_pan != 0 or delta_tilt != 0:
                            next_pan = rig.pan + delta_pan
                            next_tilt = rig.tilt + delta_tilt

                            if not rig.send(next_pan, next_tilt):
                                tracking_enabled = False

                            last_command_time = now

            else:
                missed_frames += 1

                # Don't use stale target coordinates.
                if missed_frames >= 2:
                    filtered_x = None
                    filtered_y = None

                # No commands when detection is lost.

            cv2.drawMarker(
                display,
                (centre_x, centre_y),
                (0, 255, 0),
                cv2.MARKER_CROSS,
                30,
                2,
            )

            cv2.rectangle(
                display,
                (0, 0),
                (width - 1, 105),
                (0, 0, 0),
                cv2.FILLED,
            )

            mode = (
                "AUTO" if tracking_enabled and rig.ready
                else "PAUSED"
            )

            text_lines = [
                f"{mode} | {status}",
                f"dx: {raw_dx:+d} px | dy: {raw_dy:+d} px",
                f"Pan: {rig.pan:+.3f} | Tilt: {rig.tilt:+.3f}",
                f"Pan sign: {pan_sign:+d} | Tilt sign: {tilt_sign:+d}",
                "A Auto | X Stop | F/V Reverse | B Blur | Q Quit",
            ]

            for index, line in enumerate(text_lines):
                cv2.putText(
                    display,
                    line,
                    (10, 18 + 20 * index),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            cv2.imshow(WINDOW, display)
            cv2.imshow(MASK_WINDOW, mask)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

            elif key in (ord("a"), ord("A")):
                if rig.ready:
                    tracking_enabled = not tracking_enabled
                    print("Automatic tracking:", tracking_enabled)

            elif key in (ord("x"), ord("X")):
                tracking_enabled = False
                print("Tracking paused.")

            elif key in (ord("f"), ord("F")):
                tracking_enabled = False
                pan_sign *= -1
                print("Pan sign reversed:", pan_sign)

            elif key in (ord("v"), ord("V")):
                tracking_enabled = False
                tilt_sign *= -1
                print("Tilt sign reversed:", tilt_sign)

            elif key in (ord("b"), ord("B")):
                blur_enabled = False

    finally:
        camera.release()
        cv2.destroyAllWindows()

        if rig is not None:
            rig.close()

        print("Tracking program closed.")


if __name__ == "__main__":
    main()
