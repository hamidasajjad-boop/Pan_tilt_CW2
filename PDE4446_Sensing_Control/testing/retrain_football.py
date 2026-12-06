
from pathlib import Path
import random
import shutil
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "mini_football"

RAW = DATASET / "raw"
VERIFIED = DATASET / "verified_labels"
NEGATIVE = DATASET / "negative_images"

OUTPUT = DATASET / "improved_training"
MODELS = ROOT / "models" / "football_training"

random.seed(42)

positive = []

for label in sorted(VERIFIED.glob("*.txt")):
    image = RAW / f"{label.stem}.jpg"

    if image.exists():
        positive.append((image, label))

negative = [
    (image, None)
    for image in sorted(NEGATIVE.glob("*.jpg"))
]

if len(positive) < 20:
    raise RuntimeError("Not enough verified football images")

if len(negative) < 20:
    raise RuntimeError("Collect at least 20 negative images first")

print(f"Positive images: {len(positive)}")
print(f"Negative images: {len(negative)}")

# Group nearby positive images to reduce overlap
# between training and validation.
positive_groups = [
    positive[i:i + 5]
    for i in range(0, len(positive), 5)
]

random.shuffle(positive_groups)
random.shuffle(negative)

val_group_count = max(1, round(len(positive_groups) * 0.2))
val_negative_count = max(1, round(len(negative) * 0.2))

val = [
    item
    for group in positive_groups[:val_group_count]
    for item in group
] + negative[:val_negative_count]

train = [
    item
    for group in positive_groups[val_group_count:]
    for item in group
] + negative[val_negative_count:]

# Rebuild generated training folder only.
# Original images and verified labels are preserved.
if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

for split in ("train", "val"):
    (OUTPUT / "images" / split).mkdir(parents=True)
    (OUTPUT / "labels" / split).mkdir(parents=True)


def prepare(items, split):
    for image, label in items:
        shutil.copy2(
            image,
            OUTPUT / "images" / split / image.name
        )

        destination = (
            OUTPUT / "labels" / split / f"{image.stem}.txt"
        )

        if label is None:
            # No football present = empty annotation
            destination.write_text("", encoding="utf-8")
        else:
            shutil.copy2(label, destination)


prepare(train, "train")
prepare(val, "val")

yaml_path = OUTPUT / "data.yaml"

yaml_path.write_text(
    f"path: '{OUTPUT.as_posix()}'\n"
    "train: images/train\n"
    "val: images/val\n"
    "nc: 1\n"
    "names:\n"
    "  0: mini_football\n",
    encoding="utf-8"
)

print(f"Training images: {len(train)}")
print(f"Validation images: {len(val)}")

# Fine-tune the first custom model
previous_model = (
    MODELS / "first_model" / "weights" / "best.pt"
)

if not previous_model.exists():
    raise FileNotFoundError(previous_model)

model = YOLO(str(previous_model))

model.train(
    data=str(yaml_path),
    epochs=50,
    imgsz=640,
    batch=8,
    device="cpu",
    workers=0,
    patience=15,
    seed=42,
    project=str(MODELS),
    name="improved_model",
    exist_ok=True,
    plots=True
)

print("\nImproved model saved at:")
print(
    MODELS / "improved_model" / "weights" / "best.pt"
)
