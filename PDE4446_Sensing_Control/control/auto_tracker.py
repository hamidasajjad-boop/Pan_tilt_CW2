
"""
PDE4446 - Sensing and Control
Multi-object detection and pan-tilt tracking

1 = Football (YOLO)
2 = Orange ball (HSV)
3 = Orange square (HSV)

A = Start/pause tracking
X = Stop tracking
F = Reverse pan
V = Reverse tilt
R = Reset simulation
Q = Quit

Simulation mode is enabled by default.
Use --hardware to connect to Arduino.

Data collected:
- Kalman raw/filtered positions (Figure 13)
- FPS for each target (Figure 15)
- Pan/tilt commands (Figure 16)

Every run creates new CSV files to preserve previous data.
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from detection.orange_ball import detect_orange_ball
from detection.orange_square import detect_orange_square


# ============================================================
# PROJECT SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT
    / "models"
    / "football_training"
    / "improved_model"
    / "weights"
    / "best.pt"
)

REPORT_DIR = ROOT / "results" / "report"

CAMERA_INDEX = 1
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

SERIAL_PORT = "COM5"
BAUD_RATE = 115200

YOLO_CONFIDENCE = 0.25
YOLO_IMAGE_SIZE = 416

MAX_LOST_SECONDS = 0.35
MAX_ASSOCIATION_DISTANCE = 130
MAX_FILTER_ERROR = 50

KP_PAN = 0.16
KP_TILT = 0.16

DEAD_ZONE = 0.06
MAX_STEP = 0.025

PAN_LIMIT = 0.40
TILT_LIMIT = 0.40

COMMAND_INTERVAL = 0.12
ACK_TIMEOUT = 0.30

TARGET_NAMES = {
    1: "FOOTBALL",
    2: "ORANGE BALL",
    3: "ORANGE SQUARE",
}


def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


# ============================================================
# PAN-TILT RIG
# ============================================================

class PanTiltRig:

    def __init__(
        self,
        simulation=True,
        port=SERIAL_PORT,
        baud=BAUD_RATE
    ):
        self.simulation = simulation
        self.serial = None

        self.pan = 0.0
        self.tilt = 0.0
        self.ready = True

        if not simulation:
            import serial

            self.serial = serial.Serial(
                port,
                baud,
                timeout=0.05
            )

            time.sleep(2.0)
            self.serial.reset_input_buffer()

            print(f"Arduino connected: {port}")

        else:
            print("SIMULATION MODE - Arduino disabled")

    def send(self, pan, tilt):

        pan = clamp(pan, -PAN_LIMIT, PAN_LIMIT)
        tilt = clamp(tilt, -TILT_LIMIT, TILT_LIMIT)

        if self.simulation:
            self.pan = pan
            self.tilt = tilt

            print(
                f"[SIM] Pan={pan:.3f} "
                f"Tilt={tilt:.3f}"
            )

            return True

        if self.serial is None:
            return False

        try:
            command = f"{pan:.3f} {tilt:.3f}\n"

            self.serial.write(command.encode("ascii"))

            deadline = time.monotonic() + ACK_TIMEOUT

            while time.monotonic() < deadline:

                response = (
                    self.serial.readline()
                    .decode("ascii", errors="ignore")
                    .strip()
                )

                if response == "OK":
                    self.pan = pan
                    self.tilt = tilt
                    self.ready = True
                    return True

            self.ready = False
            print("Arduino ACK timeout")
            return False

        except Exception as error:
            self.ready = False
            print(f"Arduino communication error: {error}")
            return False

    def close(self):
        if self.serial is not None:
            self.serial.close()


# ============================================================
# KALMAN FILTER
# ============================================================

def create_kalman():

    kalman = cv2.KalmanFilter(4, 2)

    kalman.transitionMatrix = np.eye(
        4, dtype=np.float32
    )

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


class TargetTracker:

    def __init__(self):
        self.reset()

    def reset(self):
        self.kalman = create_kalman()
        self.initialized = False
        self.last_seen = 0.0
        self.last_size = (40, 40)

    def update(self, candidates, now, dt):

        self.kalman.transitionMatrix = np.array(
            [
                [1, 0, dt, 0],
                [0, 1, 0, dt],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ],
            dtype=np.float32
        )

        prediction = None

        if self.initialized:
            predicted_state = self.kalman.predict()

            prediction = (
                float(predicted_state[0, 0]),
                float(predicted_state[1, 0])
            )

        selected = None

        if candidates:

            if not self.initialized:
                selected = max(
                    candidates,
                    key=lambda item: item[0]
                )

            else:
                nearby = [
                    candidate
                    for candidate in candidates
                    if (
                        (candidate[1] - prediction[0]) ** 2
                        + (candidate[2] - prediction[1]) ** 2
                    ) ** 0.5 <= MAX_ASSOCIATION_DISTANCE
                ]

                if nearby:
                    selected = max(
                        nearby,
                        key=lambda item: item[0]
                    )

        if selected is not None:

            _, cx, cy, w, h = selected

            raw_position = (cx, cy)

            self.last_size = (w, h)
            self.last_seen = now

            if not self.initialized:

                self.kalman.statePost = np.array(
                    [
                        [float(cx)],
                        [float(cy)],
                        [0],
                        [0]
                    ],
                    dtype=np.float32
                )

                self.initialized = True
                filtered_position = (float(cx), float(cy))

            else:

                measurement = np.array(
                    [
                        [float(cx)],
                        [float(cy)]
                    ],
                    dtype=np.float32
                )

                corrected = self.kalman.correct(measurement)

                filtered_position = (
                    float(corrected[0, 0]),
                    float(corrected[1, 0])
                )

                error = (
                    (filtered_position[0] - cx) ** 2
                    + (filtered_position[1] - cy) ** 2
                ) ** 0.5

                if error > MAX_FILTER_ERROR:

                    self.kalman = create_kalman()

                    self.kalman.statePost = np.array(
                        [
                            [float(cx)],
                            [float(cy)],
                            [0],
                            [0]
                        ],
                        dtype=np.float32
                    )

                    filtered_position = (float(cx), float(cy))

            return (
                "DETECTED",
                raw_position,
                filtered_position,
                self.last_size
            )

        if (
            self.initialized
            and prediction is not None
            and now - self.last_seen <= MAX_LOST_SECONDS
        ):
            return (
                "ESTIMATED",
                None,
                prediction,
                self.last_size
            )

        self.reset()

        return (
            "SEARCHING",
            None,
            None,
            self.last_size
        )


# ============================================================
# HSV DETECTION
# ============================================================

def detect_hsv_target(frame, detector):

    detection, mask = detector(frame)

    if detection is None:
        return [], None, mask

    centroid, contour = detection
    cx, cy = centroid

    x, y, w, h = cv2.boundingRect(contour)

    candidates = [
        (
            1.0,
            float(cx),
            float(cy),
            float(w),
            float(h)
        )
    ]

    return candidates, contour, mask


# ============================================================
# YOLO FOOTBALL DETECTION
# ============================================================

def detect_football(frame, model):

    results = model.predict(
        source=frame,
        conf=YOLO_CONFIDENCE,
        imgsz=YOLO_IMAGE_SIZE,
        verbose=False
    )

    candidates = []

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            confidence = float(box.conf[0])

            x1, y1, x2, y2 = (
                box.xyxy[0].cpu().numpy()
            )

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            w = x2 - x1
            h = y2 - y1

            candidates.append(
                (confidence, cx, cy, w, h)
            )

    return candidates


# ============================================================
# DRAW DETECTION BOX
# ============================================================

def draw_target_box(frame, position, size, color, label):

    cx, cy = position
    w, h = size

    x1 = round(cx - w / 2)
    y1 = round(cy - h / 2)

    x2 = round(cx + w / 2)
    y2 = round(cy + h / 2)

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )


# ============================================================
# CAMERA INTERFACE
# ============================================================

def draw_interface(
    frame,
    target_mode,
    status,
    tracking_enabled,
    rig,
    pan_sign,
    tilt_sign
):

    height, width = frame.shape[:2]

    center = (width // 2, height // 2)

    cv2.drawMarker(
        frame,
        center,
        (255, 255, 255),
        cv2.MARKER_CROSS,
        20,
        2
    )

    cv2.putText(
        frame,
        f"TARGET: {TARGET_NAMES[target_mode]}",
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"STATUS: {status}",
        (15, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    tracking_text = (
        "TRACKING: ON"
        if tracking_enabled
        else "TRACKING: PAUSED"
    )

    cv2.putText(
        frame,
        tracking_text,
        (15, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0) if tracking_enabled else (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Pan: {rig.pan:.3f}  Tilt: {rig.tilt:.3f}",
        (15, height - 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Pan sign: {pan_sign:+d}  Tilt sign: {tilt_sign:+d}",
        (15, height - 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        "1 Football  2 Ball  3 Square",
        (15, height - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1
    )


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--hardware",
        action="store_true",
        help="Enable Arduino hardware"
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=CAMERA_INDEX
    )

    parser.add_argument(
        "--port",
        default=SERIAL_PORT
    )

    parser.add_argument(
        "--baud",
        type=int,
        default=BAUD_RATE
    )

    parser.add_argument(
        "--target",
        type=int,
        choices=[1, 2, 3],
        default=1
    )

    args = parser.parse_args()

    model = None

    if args.target == 1:

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Football model not found: {MODEL_PATH}"
            )

        from ultralytics import YOLO
        model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(
        args.camera,
        cv2.CAP_DSHOW
    )

    cap.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError("Camera could not be opened")

    try:
        rig = PanTiltRig(
            simulation=not args.hardware,
            port=args.port,
            baud=args.baud
        )

    except Exception:
        cap.release()
        raise

    tracker = TargetTracker()

    # ========================================================
    # DATA LOGGING - PRESERVE PREVIOUS EXPERIMENTS
    # ========================================================

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Each run gets a unique filename.
    # Existing performance_data.csv and kalman_data.csv
    # will NOT be overwritten.

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    kalman_path = (
        REPORT_DIR / f"kalman_data_{run_id}.csv"
    )

    performance_path = (
        REPORT_DIR / f"performance_data_{run_id}.csv"
    )

    kalman_file = open(
        kalman_path,
        "x",
        newline="",
        encoding="utf-8"
    )

    performance_file = open(
        performance_path,
        "x",
        newline="",
        encoding="utf-8"
    )

    kalman_writer = csv.writer(kalman_file)

    kalman_writer.writerow(
        [
            "time",
            "raw_x",
            "raw_y",
            "kalman_x",
            "kalman_y"
        ]
    )

    performance_writer = csv.writer(performance_file)

    performance_writer.writerow(
        [
            "time",
            "target",
            "fps",
            "pan",
            "tilt",
            "tracking"
        ]
    )

    start_time = time.monotonic()

    print(f"Kalman logging enabled: {kalman_path}")
    print(f"Performance logging enabled: {performance_path}")

    # ========================================================
    # TRACKING SETTINGS
    # ========================================================

    target_mode = args.target
    tracking_enabled = False

    pan_sign = 1
    tilt_sign = 1

    last_command_time = 0.0
    previous_time = time.monotonic()

    try:

        while True:

            frame_start = time.monotonic()

            success, frame = cap.read()

            if not success:
                print("Camera frame unavailable")
                break

            now = time.monotonic()

            dt = clamp(
                now - previous_time,
                0.001,
                0.2
            )

            previous_time = now

            contour = None
            mask = None

            # ================================================
            # OBJECT DETECTION
            # ================================================

            if target_mode == 1:

                if model is None:

                    if not MODEL_PATH.exists():
                        print("Football model missing")
                        break

                    from ultralytics import YOLO
                    model = YOLO(str(MODEL_PATH))

                candidates = detect_football(frame, model)

            elif target_mode == 2:

                candidates, contour, mask = detect_hsv_target(
                    frame,
                    detect_orange_ball
                )

            else:

                candidates, contour, mask = detect_hsv_target(
                    frame,
                    detect_orange_square
                )

            # ================================================
            # KALMAN FILTER
            # ================================================

            (
                status,
                raw_position,
                filtered_position,
                box_size
            ) = tracker.update(
                candidates,
                now,
                dt
            )

            # ================================================
            # FIGURE 13 - KALMAN DATA
            # ================================================

            if (
                raw_position is not None
                and filtered_position is not None
            ):

                kalman_writer.writerow(
                    [
                        round(now - start_time, 3),
                        raw_position[0],
                        raw_position[1],
                        filtered_position[0],
                        filtered_position[1]
                    ]
                )

            # ================================================
            # RAW DETECTION - GREEN
            # ================================================

            if raw_position is not None:

                if contour is not None:

                    cv2.drawContours(
                        frame,
                        [contour],
                        -1,
                        (0, 255, 0),
                        2
                    )

                draw_target_box(
                    frame,
                    raw_position,
                    box_size,
                    (0, 255, 0),
                    "DETECTION"
                )

                cv2.circle(
                    frame,
                    (
                        round(raw_position[0]),
                        round(raw_position[1])
                    ),
                    5,
                    (0, 255, 0),
                    -1
                )

            # ================================================
            # KALMAN FILTER - BLUE / ESTIMATE - YELLOW
            # ================================================

            if filtered_position is not None:

                if status == "DETECTED":
                    color = (255, 0, 0)
                    label = "KALMAN"
                else:
                    color = (0, 255, 255)
                    label = "ESTIMATED"

                draw_target_box(
                    frame,
                    filtered_position,
                    box_size,
                    color,
                    label
                )

                cv2.circle(
                    frame,
                    (
                        round(filtered_position[0]),
                        round(filtered_position[1])
                    ),
                    6,
                    color,
                    -1
                )

            # ================================================
            # PAN-TILT CONTROLLER
            # ================================================

            if (
                tracking_enabled
                and status == "DETECTED"
                and filtered_position is not None
                and rig.ready
            ):

                if now - last_command_time >= COMMAND_INTERVAL:

                    height, width = frame.shape[:2]

                    center_x = width / 2
                    center_y = height / 2

                    error_x = (
                        filtered_position[0] - center_x
                    ) / center_x

                    error_y = (
                        filtered_position[1] - center_y
                    ) / center_y

                    if abs(error_x) < DEAD_ZONE:
                        error_x = 0.0

                    if abs(error_y) < DEAD_ZONE:
                        error_y = 0.0

                    pan_step = clamp(
                        KP_PAN * error_x,
                        -MAX_STEP,
                        MAX_STEP
                    )

                    tilt_step = clamp(
                        KP_TILT * error_y,
                        -MAX_STEP,
                        MAX_STEP
                    )

                    new_pan = rig.pan + pan_sign * pan_step
                    new_tilt = rig.tilt + tilt_sign * tilt_step

                    if pan_step != 0.0 or tilt_step != 0.0:

                        command_success = rig.send(
                            new_pan,
                            new_tilt
                        )

                        if not command_success:
                            tracking_enabled = False

                    last_command_time = now

            # ================================================
            # DRAW CAMERA INTERFACE
            # ================================================

            draw_interface(
                frame,
                target_mode,
                status,
                tracking_enabled,
                rig,
                pan_sign,
                tilt_sign
            )

            # ================================================
            # FIGURES 15 AND 16 - PERFORMANCE DATA
            # ================================================

            frame_duration = time.monotonic() - frame_start

            frame_fps = 1.0 / max(frame_duration, 0.001)

            performance_writer.writerow(
                [
                    round(now - start_time, 3),
                    target_mode,
                    round(frame_fps, 2),
                    round(rig.pan, 4),
                    round(rig.tilt, 4),
                    int(tracking_enabled)
                ]
            )

            # ================================================
            # DISPLAY CAMERA
            # ================================================

            cv2.imshow(
                "PDE4446 Multi-Object Tracking",
                frame
            )

            if mask is not None:

                cv2.imshow(
                    "HSV Mask",
                    mask
                )

            else:

                try:
                    cv2.destroyWindow("HSV Mask")
                except cv2.error:
                    pass

            # ================================================
            # KEYBOARD CONTROLS
            # ================================================

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key in (ord("1"), ord("2"), ord("3")):

                new_mode = int(chr(key))

                if new_mode != target_mode:

                    target_mode = new_mode
                    tracker.reset()
                    tracking_enabled = False

                    print(
                        f"Target changed to "
                        f"{TARGET_NAMES[target_mode]}"
                    )

            elif key == ord("a"):

                if rig.ready:

                    tracking_enabled = not tracking_enabled

                    print(
                        "Tracking ON"
                        if tracking_enabled
                        else "Tracking PAUSED"
                    )

            elif key == ord("x"):

                tracking_enabled = False
                print("Tracking STOPPED")

            elif key == ord("f"):

                pan_sign *= -1
                tracking_enabled = False
                print("Pan direction reversed")

            elif key == ord("v"):

                tilt_sign *= -1
                tracking_enabled = False
                print("Tilt direction reversed")

            elif key == ord("r"):

                tracking_enabled = False

                if rig.simulation:

                    rig.pan = 0.0
                    rig.tilt = 0.0

                    print("Simulation position reset")

                else:

                    print(
                        "Hardware reset disabled for safety"
                    )

    finally:

        kalman_file.close()
        performance_file.close()

        cap.release()
        cv2.destroyAllWindows()
        rig.close()

        print()
        print("EXPERIMENT COMPLETED")
        print(f"Kalman data saved: {kalman_path}")
        print(f"Performance data saved: {performance_path}")
        print("Previous CSV data preserved.")


if __name__ == "__main__":
    main()
