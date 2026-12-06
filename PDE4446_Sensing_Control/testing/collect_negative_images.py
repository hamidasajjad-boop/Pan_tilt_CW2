
import cv2
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAVE_DIR = ROOT / "datasets" / "mini_football" / "negative_images"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

CAMERA_INDEX = 1
TARGET = 40
INTERVAL = 1.0

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

count = len(list(SAVE_DIR.glob("negative_*.jpg")))
last_save = 0
recording = False

print("IMPORTANT: Remove the black-and-white football.")
print("Show the orange ball, charger, hands and backgrounds.")
print("Press S to start/pause recording.")
print("Press Q to quit.")

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    now = time.time()

    if recording and count < TARGET and now - last_save >= INTERVAL:
        filename = SAVE_DIR / f"negative_{time.time_ns()}.jpg"

        if cv2.imwrite(str(filename), frame):
            count += 1
            last_save = now
            print(f"Saved {count}/{TARGET}")

    display = frame.copy()

    cv2.putText(
        display,
        f"Negative images: {count}/{TARGET}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display,
        f"Recording: {recording} | S=Start/Pause | Q=Quit",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("Collect Negative Images", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        recording = not recording

    elif key == ord("q"):
        break

    if count >= TARGET:
        print("Collected 40 negative images!")
        break

cap.release()
cv2.destroyAllWindows()

