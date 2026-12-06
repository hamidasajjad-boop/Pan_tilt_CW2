
"""
PDE4446 - Train Custom Mini Football YOLO

Uses ONLY verified football annotations.
Does not change original images or labels.

Run:
    python -m testing.train_football
"""

from pathlib import Path
import random
import shutil

import cv2
from ultralytics import YOLO


# ---------------------------------------
# PATHS
# ---------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "datasets" / "mini_football"

RAW = DATASET / "raw"
VERIFIED = DATASET / "verified_labels"

TRAINING = DATASET / "verified_training"

MODEL_OUTPUT = ROOT / "models" / "football_training"

# ---------------------------------------
# SETTINGS
# ---------------------------------------

SEED = 42
EPOCHS = 30
IMAGE_SIZE = 640
BATCH_SIZE = 8

random.seed(SEED)


# ---------------------------------------
# FIND VERIFIED IMAGES
# ---------------------------------------

pairs = []

for label_path in sorted(VERIFIED.glob("*.txt")):

    image_path = RAW / (label_path.stem + ".jpg")

    if not image_path.exists():
        print(f"Missing image: {image_path.name}")
        continue

    frame = cv2.imread(str(image_path))

    if frame is None:
        print(f"Unreadable image: {image_path.name}")
        continue

    lines = label_path.read_text(
        encoding="utf-8"
    ).strip().splitlines()

    if len(lines) != 1:
        print(f"Invalid label: {label_path.name}")
        continue

    try:
        values = lines[0].split()

        class_id = int(values[0])
        cx, cy, w, h = map(float, values[1:])

        valid = (
            len(values) == 5
            and class_id == 0
            and 0 <= cx <= 1
            and 0 <= cy <= 1
            and 0 < w <= 1
            and 0 < h <= 1
            and cx - w / 2 >= 0
            and cy - h / 2 >= 0
            and cx + w / 2 <= 1
            and cy + h / 2 <= 1
        )

        if not valid:
            print(f"Invalid coordinates: {label_path.name}")
            continue

    except (ValueError, IndexError):
        print(f"Invalid label: {label_path.name}")
        continue

    pairs.append((image_path, label_path))


print(f"Valid verified images: {len(pairs)}")

if len(pairs) < 20:
    raise RuntimeError(
        "Need at least 20 verified images before training."
    )


# ---------------------------------------
# SPLIT TRAINING AND VALIDATION
# ---------------------------------------

# Keep nearby filenames together in small groups
# to reduce leakage from consecutive camera frames.

pairs.sort(key=lambda pair: pair[0].name)

groups = [
    pairs[i:i + 5]
    for i in range(0, len(pairs), 5)
]

random.shuffle(groups)

val_group_count = max(
    1,
    round(len(groups) * 0.2)
)

val_pairs = [
    pair
    for group in groups[:val_group_count]
    for pair in group
]

train_pairs = [
    pair
    for group in groups[val_group_count:]
    for pair in group
]

print(f"Training images: {len(train_pairs)}")
print(f"Validation images: {len(val_pairs)}")


# ---------------------------------------
# CREATE TRAINING FOLDERS
# ---------------------------------------

# Rebuild only this generated training folder.
# Raw and verified labels remain untouched.

if TRAINING.exists():
    shutil.rmtree(TRAINING)

for split in ("train", "val"):

    (TRAINING / "images" / split).mkdir(
        parents=True,
        exist_ok=True
    )

    (TRAINING / "labels" / split).mkdir(
        parents=True,
        exist_ok=True
    )


def copy_pairs(items, split):

    for image_path, label_path in items:

        shutil.copy2(
            image_path,
            TRAINING / "images" / split / image_path.name
        )

        shutil.copy2(
            label_path,
            TRAINING / "labels" / split / label_path.name
        )


copy_pairs(train_pairs, "train")
copy_pairs(val_pairs, "val")


# ---------------------------------------
# CREATE YOLO CONFIGURATION
# ---------------------------------------

yaml_path = TRAINING / "data.yaml"

yaml_content = (
    f"path: '{TRAINING.as_posix()}'\n"
    "train: images/train\n"
    "val: images/val\n"
    "nc: 1\n"
    "names:\n"
    "  0: mini_football\n"
)

yaml_path.write_text(
    yaml_content,
    encoding="utf-8"
)


# ---------------------------------------
# TRAIN MODEL
# ---------------------------------------

print("\nLoading pretrained YOLO11n...")

model = YOLO("yolo11n.pt")

print("\nStarting custom football training...")

model.train(
    data=str(yaml_path),
    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,
    device="cpu",
    workers=0,
    project=str(MODEL_OUTPUT),
    name="first_model",
    exist_ok=True,
    patience=10,
    seed=SEED,
    plots=True
)


# ---------------------------------------
# FINAL MODEL LOCATION
# ---------------------------------------

best_model = (
    MODEL_OUTPUT
    / "first_model"
    / "weights"
    / "best.pt"
)

print("\nTraining finished!")

if best_model.exists():
    print(f"Your trained model: {best_model}")
else:
    print("Could not find best.pt. Check training output.")
