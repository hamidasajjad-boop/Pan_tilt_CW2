
"""
PDE4446 - Automatic Football Dataset Labelling

Uses pretrained YOLO to propose bounding boxes for
your black-and-white mini football.

Original images are NOT modified.

Run:
    python -m testing.auto_label_football
"""

from pathlib import Path
import csv

import cv2
from ultralytics import YOLO


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "datasets" / "mini_football"

RAW = DATASET / "raw"
LABELS = DATASET / "annotations"
PREVIEWS = DATASET / "annotation_previews"

REPORT = DATASET / "annotation_report.csv"

LABELS.mkdir(parents=True, exist_ok=True)
PREVIEWS.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

MODEL_NAME = "yolo11n.pt"

# Pretrained YOLO may identify your football as
# either "sports ball" or "remote".
ACCEPTED_CLASSES = {"sports ball", "remote"}

CONFIDENCE_THRESHOLD = 0.25
REVIEW_THRESHOLD = 0.55


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("Loading YOLO model...")

model = YOLO(MODEL_NAME)


# --------------------------------------------------
# FIND IMAGES
# --------------------------------------------------

extensions = {".jpg", ".jpeg", ".png"}

images = sorted(
    p for p in RAW.iterdir()
    if p.suffix.lower() in extensions
)

if not images:
    raise RuntimeError(
        f"No images found in {RAW}"
    )

print(f"Found {len(images)} images")


# --------------------------------------------------
# PROCESS IMAGES
# --------------------------------------------------

report_rows = []

automatic_labels = 0
needs_review = 0

for index, image_path in enumerate(images, start=1):

    frame = cv2.imread(str(image_path))

    if frame is None:
        print(f"Cannot read: {image_path.name}")
        continue

    height, width = frame.shape[:2]

    results = model.predict(
        source=frame,
        conf=CONFIDENCE_THRESHOLD,
        imgsz=640,
        verbose=False
    )[0]

    candidates = []

    for box in results.boxes:

        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])

        if class_name not in ACCEPTED_CLASSES:
            continue

        x1, y1, x2, y2 = map(
            float,
            box.xyxy[0].tolist()
        )

        box_width = x2 - x1
        box_height = y2 - y1

        # Reject invalid boxes
        if box_width <= 0 or box_height <= 0:
            continue

        candidates.append({
            "confidence": confidence,
            "class_name": class_name,
            "box": (x1, y1, x2, y2)
        })

    # Select highest-confidence candidate
    candidates.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )

    label_path = LABELS / (
        image_path.stem + ".txt"
    )

    preview = frame.copy()

    if candidates:

        selected = candidates[0]

        x1, y1, x2, y2 = selected["box"]

        confidence = selected["confidence"]

        # Convert bounding box to YOLO format
        center_x = ((x1 + x2) / 2) / width
        center_y = ((y1 + y2) / 2) / height

        normalized_width = (x2 - x1) / width
        normalized_height = (y2 - y1) / height

        # Our custom class is always 0
        annotation = (
            f"0 {center_x:.6f} {center_y:.6f} "
            f"{normalized_width:.6f} "
            f"{normalized_height:.6f}\n"
        )

        label_path.write_text(
            annotation,
            encoding="utf-8"
        )

        x1, y1, x2, y2 = map(
            int,
            (x1, y1, x2, y2)
        )

        # Mark uncertain detections in orange
        if confidence < REVIEW_THRESHOLD:
            status = "REVIEW"
            color = (0, 165, 255)
            needs_review += 1
        else:
            status = "PROPOSED"
            color = (0, 255, 0)
            automatic_labels += 1

        cv2.rectangle(
            preview,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            preview,
            f"{status} {confidence:.2f}",
            (max(0, x1), max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )

        report_rows.append([
            image_path.name,
            status,
            round(confidence, 3),
            selected["class_name"],
            len(candidates)
        ])

    else:

        # No detection: do NOT create an empty label.
        # Every image is expected to contain the ball.
        if label_path.exists():
            label_path.unlink()

        needs_review += 1

        cv2.putText(
            preview,
            "NO DETECTION - REVIEW",
            (15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        report_rows.append([
            image_path.name,
            "NO DETECTION",
            0,
            "",
            0
        ])

    cv2.imwrite(
        str(PREVIEWS / image_path.name),
        preview
    )

    print(
        f"[{index}/{len(images)}] "
        f"{image_path.name}: "
        f"{report_rows[-1][1]}"
    )


# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

with REPORT.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "image",
        "status",
        "confidence",
        "detected_class",
        "candidate_count"
    ])

    writer.writerows(report_rows)


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n" + "=" * 45)
print("AUTOMATIC ANNOTATION FINISHED")
print("=" * 45)

print(f"Total images: {len(images)}")
print(f"Higher-confidence proposals: {automatic_labels}")
print(f"Need review / missing: {needs_review}")

print(f"\nLabels saved to: {LABELS}")
print(f"Preview images saved to: {PREVIEWS}")
print(f"Report saved to: {REPORT}")

print("\nIMPORTANT:")
print("All labels are proposals, not verified ground truth.")
print("Check previews before training.")
