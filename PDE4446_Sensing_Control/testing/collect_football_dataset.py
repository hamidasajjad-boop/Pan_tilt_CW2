
"""
PDE4446 - Mini Football Dataset Collector

Collect images of the black-and-white football
for custom YOLO training.

Controls:
SPACE = Start/Pause automatic collection
S     = Save one image manually
Q     = Quit

Images are saved in:
datasets/mini_football/raw/
"""

import cv2
import time
import argparse
from pathlib import Path


# Find project root automatically
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset output folder
SAVE_FOLDER = PROJECT_ROOT / "datasets" / "mini_football" / "raw"

# Create folder if it does not exist
SAVE_FOLDER.mkdir(parents=True, exist_ok=True)

# Collection settings
TARGET_IMAGES = 300
SAVE_INTERVAL = 0.5


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--camera",
        type=int,
        default=1
    )

    args = parser.parse_args()

    # Open webcam
    camera = cv2.VideoCapture(
        args.camera,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():
        print("ERROR: Camera could not be opened.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    existing = sorted(SAVE_FOLDER.glob("football_*.jpg"))

    count = len(existing)

    # Use unique filenames so previous images are not overwritten
    next_id = int(time.time() * 1000)

    collecting = False
    last_save_time = 0.0

    print("Mini Football Dataset Collector")
    print("SPACE = Start/Pause")
    print("S = Save image")
    print("Q = Quit")

    def save_image(frame):
        nonlocal count, next_id

        next_id += 1

        filename = SAVE_FOLDER / f"football_{next_id}.jpg"

        success = cv2.imwrite(str(filename), frame)

        if success:
            count += 1
            print(f"Saved {count}: {filename.name}")

    try:
        while True:

            success, frame = camera.read()

            if not success:
                print("Camera frame unavailable.")
                break

            # Save original frame without overlays
            clean_frame = frame.copy()

            current_time = time.monotonic()

            # Automatic image collection
            if collecting and count < TARGET_IMAGES:

                if current_time - last_save_time >= SAVE_INTERVAL:

                    save_image(clean_frame)
                    last_save_time = current_time

            if count >= TARGET_IMAGES:
                collecting = False

            # Display information
            display = frame.copy()

            status = "RECORDING" if collecting else "PAUSED"

            cv2.rectangle(
                display,
                (0, 0),
                (640, 100),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                display,
                f"Status: {status}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if collecting else (0, 255, 255),
                2
            )

            cv2.putText(
                display,
                f"Images: {count}/{TARGET_IMAGES}",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                display,
                "SPACE Start/Pause | S Save | Q Quit",
                (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                "PDE4446 - Football Dataset Collector",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord(" "):
                collecting = not collecting
                last_save_time = 0.0

            elif key == ord("s"):
                save_image(clean_frame)

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Collection complete. Total images: {count}")
    print(f"Saved in: {SAVE_FOLDER}")


if __name__ == "__main__":
    main()
