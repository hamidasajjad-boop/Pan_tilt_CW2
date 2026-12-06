
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "mini_football"

RAW = DATASET / "raw"
ANNOTATIONS = DATASET / "annotations"
VERIFIED = DATASET / "verified_labels"

VERIFIED.mkdir(parents=True, exist_ok=True)

images = sorted(RAW.glob("*.jpg"))

current_box = None
drawing = False
start_point = None


def mouse_callback(event, x, y, flags, param):
    global current_box, drawing, start_point

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_point = (x, y)

    elif event == cv2.EVENT_LBUTTONUP and drawing:
        drawing = False

        x1 = min(start_point[0], x)
        y1 = min(start_point[1], y)
        x2 = max(start_point[0], x)
        y2 = max(start_point[1], y)

        if x2 > x1 and y2 > y1:
            current_box = (x1, y1, x2, y2)


def load_box(image_path, width, height):
    label_path = ANNOTATIONS / (image_path.stem + ".txt")

    if not label_path.exists():
        return None

    lines = label_path.read_text().strip().splitlines()

    if not lines:
        return None

    parts = lines[0].split()

    if len(parts) != 5:
        return None

    _, cx, cy, w, h = map(float, parts)

    x1 = int((cx - w / 2) * width)
    y1 = int((cy - h / 2) * height)
    x2 = int((cx + w / 2) * width)
    y2 = int((cy + h / 2) * height)

    return (x1, y1, x2, y2)


def save_box(image_path, box, width, height):
    x1, y1, x2, y2 = box

    cx = ((x1 + x2) / 2) / width
    cy = ((y1 + y2) / 2) / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height

    label_path = VERIFIED / (image_path.stem + ".txt")

    label_path.write_text(
        f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"
    )


window_name = "Football Label Verification"

cv2.namedWindow(window_name)
cv2.setMouseCallback(window_name, mouse_callback)

verified_count = len(list(VERIFIED.glob("*.txt")))

for index, image_path in enumerate(images):

    if (VERIFIED / (image_path.stem + ".txt")).exists():
        continue

    frame = cv2.imread(str(image_path))

    if frame is None:
        continue

    height, width = frame.shape[:2]

    current_box = load_box(image_path, width, height)

    while True:
        display = frame.copy()

        if current_box is not None:
            x1, y1, x2, y2 = current_box

            cv2.rectangle(
                display,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        cv2.putText(
            display,
            f"Image {index + 1}/{len(images)} | Verified {verified_count}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            "ENTER=Accept | Mouse=Draw | C=Clear | N=Skip | Q=Quit",
            (10, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

        cv2.imshow(window_name, display)

        key = cv2.waitKey(20) & 0xFF

        if key == 13:
            if current_box is not None:
                save_box(image_path, current_box, width, height)
                verified_count += 1
                print(f"Verified: {image_path.name}")
                break

        elif key == ord("c"):
            current_box = None

        elif key == ord("n"):
            break

        elif key == ord("q"):
            cv2.destroyAllWindows()
            print(f"Total verified: {verified_count}")
            raise SystemExit

    if verified_count >= 70:
        print("Reached 70 verified images.")
        break

cv2.destroyAllWindows()

print(f"Total verified: {verified_count}")
print(f"Saved in: {VERIFIED}")
