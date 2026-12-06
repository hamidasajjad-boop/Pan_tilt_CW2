
"""
PDE4446 - Automatic Football Pan-Tilt Tracking

Custom YOLO11 + Kalman Filter + Arduino

Modes:
    Simulation (default): no Arduino required
    Hardware: Arduino pan-tilt control

Arduino protocol:
    pan tilt\\n
    Values: -1.0 to +1.0
    Baud: 115200
    Expected response: OK

Controls:
    A = Enable / pause tracking
    X = Stop tracking
    F = Reverse pan direction (pauses tracking)
    V = Reverse tilt direction (pauses tracking)
    R = Reset simulated positions (simulation only)
    Q = Quit

Start:
    python main.py

Hardware:
    python main.py --hardware --port COM5
"""

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT
    / "models"
    / "football_training"
    / "improved_model"
    / "weights"
    / "best.pt"
)

CAMERA_INDEX = 1
SERIAL_PORT = "COM5"
BAUD_RATE = 115200

# Working camera settings
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Working YOLO settings
CONFIDENCE = 0.25
IMAGE_SIZE = 416

# Working Kalman settings
MAX_LOST_SECONDS = 0.25
MAX_ASSOCIATION_DISTANCE = 130
MAX_FILTER_ERROR = 50

# Original conservative pan-tilt settings
KP_PAN = 0.16
KP_TILT = 0.16

DEAD_ZONE = 0.06

MAX_STEP = 0.025

PAN_LIMIT = 0.40
TILT_LIMIT = 0.40

COMMAND_INTERVAL = 0.12
ACK_TIMEOUT = 0.30

PAN_SIGN = 1
TILT_SIGN = 1

WINDOW = "PDE4446 - Football Auto Tracking"


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def clamp(value, low, high):
    return max(low, min(high, value))


def draw_box(frame, cx, cy, w, h, color, label):
    height, width = frame.shape[:2]

    x1 = max(0, int(cx - w / 2))
    y1 = max(0, int(cy - h / 2))

    x2 = min(width - 1, int(cx + w / 2))
    y2 = min(height - 1, int(cy + h / 2))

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
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2
    )


# ==========================================
# 3. PAN-TILT RIG
# ==========================================

class PanTiltRig:

    def __init__(self, simulation=True,
                 port=SERIAL_PORT,
                 baud=BAUD_RATE):

        self.simulation = simulation
        self.connection = None

        # Assumes physical rig starts at 0,0.
        # Verify this before enabling hardware.
        self.pan = 0.0
        self.tilt = 0.0

        self.ready = True

        if simulation:
            print("SIMULATION MODE")
            print("No Arduino connection required.")
            return

        import serial

        self.connection = serial.Serial(
            port=port,
            baudrate=baud,
            timeout=0.08,
            write_timeout=0.3
        )

        time.sleep(2)

        self.connection.reset_input_buffer()

        print(f"Arduino connected: {port}")
        print(f"Baud rate: {baud}")
        print("Tracking starts PAUSED.")

    def send(self, pan, tilt):

        if not self.ready:
            return False

        pan = clamp(
            pan, -PAN_LIMIT, PAN_LIMIT
        )

        tilt = clamp(
            tilt, -TILT_LIMIT, TILT_LIMIT
        )

        command = f"{pan:.4f} {tilt:.4f}\n"

        if self.simulation:

            self.pan = pan
            self.tilt = tilt

            print(
                f"SIM -> Pan: {pan:+.3f} "
                f"Tilt: {tilt:+.3f}"
            )

            return True

        try:

            self.connection.write(
                command.encode("ascii")
            )

            self.connection.flush()

            deadline = (
                time.monotonic()
                + ACK_TIMEOUT
            )

            while time.monotonic() < deadline:

                response = (
                    self.connection.readline()
                    .decode(
                        "ascii",
                        errors="replace"
                    )
                    .strip()
                )

                if response == "OK":

                    self.pan = pan
                    self.tilt = tilt

                    return True

                if response:
                    print(
                        "Arduino response:",
                        response
                    )

            print(
                "No Arduino OK acknowledgement. "
                "Tracking disabled."
            )

            self.ready = False
            return False

        except Exception as error:

            print(
                "Arduino communication error:",
                error
            )

            self.ready = False
            return False

    def close(self):

        if self.connection is not None:

            if self.connection.is_open:
                self.connection.close()


# ==========================================
# 4. KALMAN FILTER
# ==========================================

def create_kalman():

    kalman = cv2.KalmanFilter(4, 2)

    kalman.measurementMatrix = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ],
        dtype=np.float32
    )

    kalman.processNoiseCov = (
        np.eye(4, dtype=np.float32)
        * 0.03
    )

    kalman.measurementNoiseCov = (
        np.eye(2, dtype=np.float32)
        * 10
    )

    kalman.errorCovPost = (
        np.eye(4, dtype=np.float32)
        * 100
    )

    return kalman


# ==========================================
# 5. MAIN TRACKING PROGRAM
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--hardware",
        action="store_true",
        help="Enable real Arduino control"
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

    args = parser.parse_args()

    simulation = not args.hardware

    # --------------------------------------
    # LOAD FOOTBALL MODEL
    # --------------------------------------

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    print("Loading custom football model...")

    model = YOLO(str(MODEL_PATH))

    print("Football model loaded.")

    # --------------------------------------
    # CAMERA SETUP
    # --------------------------------------

    camera = cv2.VideoCapture(
        args.camera,
        cv2.CAP_DSHOW
    )

    camera.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG")
    )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    camera.set(
        cv2.CAP_PROP_BUFFERSIZE,
        1
    )

    if not camera.isOpened():

        camera.release()

        raise RuntimeError(
            "Camera could not be opened."
        )

    time.sleep(1)

    rig = None

    try:

        rig = PanTiltRig(
            simulation=simulation,
            port=args.port,
            baud=args.baud
        )

        # ----------------------------------
        # TRACKING STATE
        # ----------------------------------

        kalman = create_kalman()

        initialized = False

        last_detection_time = 0.0

        box_size = None

        tracking_enabled = False

        pan_sign = PAN_SIGN
        tilt_sign = TILT_SIGN

        previous_time = time.perf_counter()
        last_command_time = time.monotonic()

        fps = 0.0

        print()
        print("Football auto tracking ready.")
        print("GREEN = YOLO")
        print("BLUE = Kalman")
        print("YELLOW = Prediction")
        print()
        print("A = Enable / pause tracking")
        print("X = Stop tracking")
        print("F = Reverse pan direction")
        print("V = Reverse tilt direction")
        print("R = Reset simulation")
        print("Q = Quit")
        print()

        # ==================================
        # MAIN LOOP
        # ==================================

        while True:

            success, frame = camera.read()

            if not success:
                print(
                    "Camera frame unavailable."
                )
                break

            height, width = frame.shape[:2]

            center_x = width / 2
            center_y = height / 2

            now = time.perf_counter()

            dt = max(
                0.001,
                min(
                    now - previous_time,
                    0.2
                )
            )

            previous_time = now

            fps = (
                0.85 * fps
                + 0.15 * (1.0 / dt)
            )

            # ------------------------------
            # KALMAN PREDICTION
            # ------------------------------

            kalman.transitionMatrix = np.array(
                [
                    [1, 0, dt, 0],
                    [0, 1, 0, dt],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1]
                ],
                dtype=np.float32
            )

            predicted_x = None
            predicted_y = None

            if initialized:

                prediction = kalman.predict()

                predicted_x = float(
                    prediction[0, 0]
                )

                predicted_y = float(
                    prediction[1, 0]
                )

            # ------------------------------
            # YOLO DETECTION
            # ------------------------------

            results = model.predict(
                source=frame,
                conf=CONFIDENCE,
                imgsz=IMAGE_SIZE,
                verbose=False
            )

            candidates = []

            for detection in results[0].boxes:

                x1, y1, x2, y2 = map(
                    float,
                    detection.xyxy[0].tolist()
                )

                confidence = float(
                    detection.conf[0]
                )

                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                w = x2 - x1
                h = y2 - y1

                candidates.append(
                    (confidence, cx, cy, w, h)
                )

            # ------------------------------
            # SELECT FOOTBALL
            # ------------------------------

            selected = None

            if candidates:

                if not initialized:

                    selected = max(
                        candidates,
                        key=lambda c: c[0]
                    )

                else:

                    nearby = [
                        candidate
                        for candidate in candidates
                        if math.hypot(
                            candidate[1] - predicted_x,
                            candidate[2] - predicted_y
                        ) <= MAX_ASSOCIATION_DISTANCE
                    ]

                    if nearby:

                        selected = max(
                            nearby,
                            key=lambda c: c[0]
                        )

            status = "SEARCHING"
            raw_box = None

            # ------------------------------
            # KALMAN CORRECTION
            # ------------------------------

            if selected is not None:

                confidence, cx, cy, w, h = selected

                raw_box = (
                    cx, cy, w, h
                )

                if not initialized:

                    kalman.statePost = np.array(
                        [
                            [cx],
                            [cy],
                            [0],
                            [0]
                        ],
                        dtype=np.float32
                    )

                    kalman.errorCovPost = (
                        np.eye(
                            4,
                            dtype=np.float32
                        ) * 100
                    )

                    initialized = True

                else:

                    measurement = np.array(
                        [
                            [cx],
                            [cy]
                        ],
                        dtype=np.float32
                    )

                    kalman.correct(measurement)

                    estimated_x = float(
                        kalman.statePost[0, 0]
                    )

                    estimated_y = float(
                        kalman.statePost[1, 0]
                    )

                    distance = math.hypot(
                        cx - estimated_x,
                        cy - estimated_y
                    )

                    if distance > MAX_FILTER_ERROR:

                        kalman.statePost[0, 0] = cx
                        kalman.statePost[1, 0] = cy

                        kalman.statePost[2, 0] = 0
                        kalman.statePost[3, 0] = 0

                        kalman.errorCovPost = (
                            np.eye(
                                4,
                                dtype=np.float32
                            ) * 100
                        )

                last_detection_time = (
                    time.perf_counter()
                )

                if box_size is None:

                    box_size = [w, h]

                else:

                    box_size[0] = (
                        0.6 * box_size[0]
                        + 0.4 * w
                    )

                    box_size[1] = (
                        0.6 * box_size[1]
                        + 0.4 * h
                    )

                status = "DETECTED"

            elif initialized:

                elapsed = (
                    time.perf_counter()
                    - last_detection_time
                )

                if elapsed <= MAX_LOST_SECONDS:

                    status = "PREDICTED"

                else:

                    initialized = False
                    box_size = None

            # ------------------------------
            # DRAW YOLO BOX
            # ------------------------------

            if raw_box is not None:

                cx, cy, w, h = raw_box

                draw_box(
                    frame,
                    cx, cy, w, h,
                    (0, 255, 0),
                    f"YOLO {confidence:.2f}"
                )

            # ------------------------------
            # DRAW KALMAN BOX
            # ------------------------------

            target_x = None
            target_y = None

            if initialized and box_size is not None:

                state = kalman.statePost

                target_x = float(
                    state[0, 0]
                )

                target_y = float(
                    state[1, 0]
                )

                w, h = box_size

                color = (
                    (255, 0, 0)
                    if status == "DETECTED"
                    else (0, 255, 255)
                )

                draw_box(
                    frame,
                    target_x,
                    target_y,
                    w,
                    h,
                    color,
                    "KALMAN"
                    if status == "DETECTED"
                    else "PREDICTED"
                )

                cv2.circle(
                    frame,
                    (
                        int(target_x),
                        int(target_y)
                    ),
                    5,
                    color,
                    -1
                )

            # ------------------------------
            # IMAGE CENTRE
            # ------------------------------

            cv2.drawMarker(
                frame,
                (
                    int(center_x),
                    int(center_y)
                ),
                (255, 255, 255),
                cv2.MARKER_CROSS,
                25,
                2
            )

            # ------------------------------
            # PAN-TILT CONTROL
            # ------------------------------

            # Only confirmed YOLO detections
            # can generate servo commands.
            #
            # Predicted-only coordinates
            # never move the motors.

            if (
                tracking_enabled
                and rig.ready
                and status == "DETECTED"
                and target_x is not None
                and target_y is not None
            ):

                error_x = (
                    target_x - center_x
                ) / center_x

                error_y = (
                    target_y - center_y
                ) / center_y

                command_now = time.monotonic()

                if (
                    command_now - last_command_time
                    >= COMMAND_INTERVAL
                ):

                    delta_pan = 0.0
                    delta_tilt = 0.0

                    if abs(error_x) > DEAD_ZONE:

                        delta_pan = clamp(
                            KP_PAN
                            * error_x
                            * pan_sign,
                            -MAX_STEP,
                            MAX_STEP
                        )

                    if abs(error_y) > DEAD_ZONE:

                        delta_tilt = clamp(
                            KP_TILT
                            * error_y
                            * tilt_sign,
                            -MAX_STEP,
                            MAX_STEP
                        )

                    if (
                        delta_pan != 0.0
                        or delta_tilt != 0.0
                    ):

                        next_pan = (
                            rig.pan + delta_pan
                        )

                        next_tilt = (
                            rig.tilt + delta_tilt
                        )

                        if not rig.send(
                            next_pan,
                            next_tilt
                        ):

                            tracking_enabled = False

                    last_command_time = command_now

            # ------------------------------
            # DISPLAY INFORMATION
            # ------------------------------

            mode = (
                "AUTO"
                if tracking_enabled and rig.ready
                else "PAUSED"
            )

            hardware_mode = (
                "SIMULATION"
                if simulation
                else "ARDUINO"
            )

            lines = [
                f"{mode} | {status} | {hardware_mode}",
                f"FPS: {fps:.1f}",
                (
                    f"Pan: {rig.pan:+.3f} "
                    f"Tilt: {rig.tilt:+.3f}"
                ),
                (
                    f"Pan sign: {pan_sign:+d} "
                    f"Tilt sign: {tilt_sign:+d}"
                ),
                "A Auto | X Stop | F/V Reverse | Q Quit"
            ]

            cv2.rectangle(
                frame,
                (0, 0),
                (width - 1, 110),
                (0, 0, 0),
                cv2.FILLED
            )

            for index, line in enumerate(lines):

                cv2.putText(
                    frame,
                    line,
                    (
                        10,
                        18 + 21 * index
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

            cv2.imshow(
                WINDOW,
                frame
            )

            # ------------------------------
            # KEYBOARD CONTROLS
            # ------------------------------

            key = cv2.waitKey(1) & 0xFF

            if key in (
                ord("q"),
                ord("Q")
            ):
                break

            elif key in (
                ord("a"),
                ord("A")
            ):

                if rig.ready:

                    tracking_enabled = (
                        not tracking_enabled
                    )

                    last_command_time = (
                        time.monotonic()
                    )

                    print(
                        "Automatic tracking:",
                        tracking_enabled
                    )

            elif key in (
                ord("x"),
                ord("X")
            ):

                tracking_enabled = False

                print("Tracking paused.")

            elif key in (
                ord("f"),
                ord("F")
            ):

                tracking_enabled = False

                pan_sign *= -1

                print(
                    "Pan direction reversed:",
                    pan_sign
                )

            elif key in (
                ord("v"),
                ord("V")
            ):

                tracking_enabled = False

                tilt_sign *= -1

                print(
                    "Tilt direction reversed:",
                    tilt_sign
                )

            elif key in (
                ord("r"),
                ord("R")
            ):

                if simulation:

                    tracking_enabled = False

                    rig.pan = 0.0
                    rig.tilt = 0.0

                    print(
                        "Simulation positions reset."
                    )

    finally:

        camera.release()

        cv2.destroyAllWindows()

        if rig is not None:
            rig.close()

        print("Tracking program closed.")


if __name__ == "__main__":
    main()
