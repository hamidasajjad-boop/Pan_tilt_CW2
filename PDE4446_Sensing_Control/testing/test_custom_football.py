
import cv2
import numpy as np
import time
import math
from pathlib import Path
from ultralytics import YOLO

# ==========================================
# 1. LOAD CUSTOM FOOTBALL MODEL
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

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

# ==========================================
# 2. CAMERA SETUP
# ==========================================

cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("Camera not found")

time.sleep(1)

# ==========================================
# 3. SETTINGS
# ==========================================

CONFIDENCE = 0.25
IMAGE_SIZE = 416

MAX_LOST_SECONDS = 0.25
MAX_ASSOCIATION_DISTANCE = 130
MAX_FILTER_ERROR = 50

# ==========================================
# 4. KALMAN FILTER
# ==========================================

# State:
# x, y, velocity_x, velocity_y

kalman = cv2.KalmanFilter(4, 2)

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

initialized = False
last_detection_time = 0.0
box_size = None

previous_time = time.perf_counter()
fps = 0.0

print("Football tracking started")
print("GREEN = YOLO detection")
print("BLUE = Kalman filtered position")
print("YELLOW = Short-term prediction")
print("Press Q to quit")

# ==========================================
# 5. MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame unavailable")
        break

    frame_height, frame_width = frame.shape[:2]

    now = time.perf_counter()

    dt = max(
        0.001,
        min(now - previous_time, 0.2)
    )

    previous_time = now

    fps = (
        0.85 * fps
        + 0.15 * (1.0 / dt)
    )

    # --------------------------------------
    # UPDATE KALMAN TRANSITION MATRIX
    # --------------------------------------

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

        predicted_x = float(prediction[0, 0])
        predicted_y = float(prediction[1, 0])

    # --------------------------------------
    # YOLO DETECTION
    # --------------------------------------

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

    # --------------------------------------
    # CHOOSE THE FOOTBALL DETECTION
    # --------------------------------------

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

    # --------------------------------------
    # CORRECT KALMAN USING YOLO
    # --------------------------------------

    if selected is not None:

        confidence, cx, cy, w, h = selected

        raw_box = (cx, cy, w, h)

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
                np.eye(4, dtype=np.float32) * 100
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

            # --------------------------------
            # RESET FILTER IF IT DRIFTS
            # --------------------------------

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
                    np.eye(4, dtype=np.float32) * 100
                )

        last_detection_time = time.perf_counter()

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

    # --------------------------------------
    # HANDLE MISSING DETECTIONS
    # --------------------------------------

    elif initialized:

        if (
            time.perf_counter() - last_detection_time
            <= MAX_LOST_SECONDS
        ):

            status = "PREDICTED"

        else:

            initialized = False
            box_size = None

    # ======================================
    # 6. DRAW RAW YOLO BOX - GREEN
    # ======================================

    if raw_box is not None:

        cx, cy, w, h = raw_box

        x1 = max(0, int(cx - w / 2))
        y1 = max(0, int(cy - h / 2))

        x2 = min(
            frame_width - 1,
            int(cx + w / 2)
        )

        y2 = min(
            frame_height - 1,
            int(cy + h / 2)
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"YOLO {confidence:.2f}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    # ======================================
    # 7. DRAW KALMAN BOX
    # ======================================

    if initialized and box_size is not None:

        # statePost contains the corrected state
        # after YOLO, or the predicted state
        # when YOLO is missing.

        state = kalman.statePost

        filtered_x = float(state[0, 0])
        filtered_y = float(state[1, 0])

        w, h = box_size

        x1 = max(
            0,
            int(filtered_x - w / 2)
        )

        y1 = max(
            0,
            int(filtered_y - h / 2)
        )

        x2 = min(
            frame_width - 1,
            int(filtered_x + w / 2)
        )

        y2 = min(
            frame_height - 1,
            int(filtered_y + h / 2)
        )

        if status == "DETECTED":

            color = (255, 0, 0)

        else:

            color = (0, 255, 255)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.circle(
            frame,
            (
                int(filtered_x),
                int(filtered_y)
            ),
            5,
            color,
            -1
        )

    # ======================================
    # 8. DISPLAY STATUS AND FPS
    # ======================================

    cv2.putText(
        frame,
        f"{status} | FPS: {fps:.1f}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "YOLO + Kalman Football Tracking",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==========================================
# 9. CLEANUP
# ==========================================

cap.release()
cv2.destroyAllWindows()
