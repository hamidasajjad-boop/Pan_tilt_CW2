"""Reviewable YOLO bounding-box annotation tool for PDE4446 mini football.

Run from project root:
    python -m testing.annotate_football --camera-model yolo11n.pt

Controls:
    Drag left mouse button to draw box; A = YOLO suggestion; C = clear;
    S or Enter = save and next; E = mark empty and next;
    B = previous; N = skip; Q = quit.

All originals remain in datasets/mini_football/raw. Reviewed labels are stored
in datasets/mini_football/annotations and can later be split into YOLO format.
"""

import argparse
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW = ROOT / 'datasets' / 'mini_football' / 'raw'
DEFAULT_ANN = ROOT / 'datasets' / 'mini_football' / 'annotations'
WINDOW = 'PDE4446 - Annotate Mini Football'
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


class Annotator:
    def __init__(self, image_dir, label_dir, model_name=None):
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.label_dir.mkdir(parents=True, exist_ok=True)
        self.images = sorted(p for p in self.image_dir.iterdir() if p.suffix.lower() in EXTENSIONS)
        if not self.images:
            raise RuntimeError(f'No images found in {self.image_dir}')
        self.index = 0
        self.image = None
        self.box = None
        self.drag_start = None
        self.drag_end = None
        self.model_name = model_name
        self.model = None
        self.message = ''
        self.load_image()

    def label_path(self):
        return self.label_dir / (self.images[self.index].stem + '.txt')

    def load_image(self):
        path = self.images[self.index]
        self.image = cv2.imread(str(path))
        if self.image is None:
            raise RuntimeError(f'Could not open {path}')
        self.box = None
        self.drag_start = None
        self.drag_end = None
        label_path = self.label_path()
        if label_path.exists():
            lines = [line.strip() for line in label_path.read_text(encoding='utf-8').splitlines() if line.strip()]
            if lines:
                try:
                    _, cx, cy, w, h = lines[0].split()[:5]
                    ih, iw = self.image.shape[:2]
                    cx, cy, w, h = map(float, (cx, cy, w, h))
                    self.box = (int((cx - w/2)*iw), int((cy - h/2)*ih),
                                int((cx + w/2)*iw), int((cy + h/2)*ih))
                except (ValueError, IndexError):
                    self.message = 'Existing label invalid; redraw it.'
        self.message = f'Image {self.index+1}/{len(self.images)}: {path.name}'

    def on_mouse(self, event, x, y, flags, userdata):
        h, w = self.image.shape[:2]
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x, y)
            self.drag_end = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            x0, y0 = self.drag_start
            x1, y1 = x, y
            self.drag_start = None
            self.drag_end = None
            left, right = sorted((x0, x1))
            top, bottom = sorted((y0, y1))
            if right - left >= 5 and bottom - top >= 5:
                self.box = (left, top, right, bottom)
                self.message = 'Box set. Press S to save, or redraw.'
            else:
                self.message = 'Box too small. Drag again.'

    def suggest(self):
        if self.model_name is None:
            self.message = 'No YOLO model supplied. Draw box manually.'
            return
        if self.model is None:
            try:
                from ultralytics import YOLO
                self.model = YOLO(self.model_name)
            except Exception as exc:
                self.message = f'Could not load YOLO: {exc}'
                return
        try:
            result = self.model.predict(self.image, conf=0.12, imgsz=640, verbose=False)[0]
            candidates = []
            for obj in result.boxes:
                cls = int(obj.cls[0])
                name = str(self.model.names[cls]).lower()
                if name not in {'sports ball', 'remote'}:
                    continue
                confidence = float(obj.conf[0])
                x1, y1, x2, y2 = map(int, obj.xyxy[0].tolist())
                candidates.append((confidence, (x1, y1, x2, y2), name))
            if not candidates:
                self.message = 'No YOLO candidate. Draw manually.'
                return
            confidence, box, name = max(candidates, key=lambda item: item[0])
            self.box = box
            self.message = f'Suggestion: {name} {confidence:.2f}. VERIFY before saving.'
        except Exception as exc:
            self.message = f'YOLO suggestion failed: {exc}'

    def save(self, empty=False):
        path = self.label_path()
        if empty:
            path.write_text('', encoding='utf-8')
        elif self.box is not None:
            x1, y1, x2, y2 = self.box
            ih, iw = self.image.shape[:2]
            x1, x2 = sorted((max(0, min(iw, x1)), max(0, min(iw, x2))))
            y1, y2 = sorted((max(0, min(ih, y1)), max(0, min(ih, y2))))
            if x2 <= x1 or y2 <= y1:
                self.message = 'Invalid box. Redraw.'
                return False
            cx = (x1 + x2) / (2 * iw)
            cy = (y1 + y2) / (2 * ih)
            bw = (x2 - x1) / iw
            bh = (y2 - y1) / ih
            path.write_text(f'0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n', encoding='utf-8')
        else:
            self.message = 'Draw a box or press E for empty image.'
            return False
        return True

    def move(self, step):
        new_index = self.index + step
        if 0 <= new_index < len(self.images):
            self.index = new_index
            self.load_image()
        else:
            self.message = 'Reached beginning/end of dataset.'

    def render(self):
        display = self.image.copy()
        if self.box is not None:
            x1, y1, x2, y2 = self.box
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if self.drag_start is not None and self.drag_end is not None:
            cv2.rectangle(display, self.drag_start, self.drag_end, (0, 255, 255), 2)
        h, w = display.shape[:2]
        cv2.rectangle(display, (0, 0), (w, 83), (0, 0, 0), -1)
        cv2.putText(display, f'{self.index+1}/{len(self.images)} {self.images[self.index].name}',
                    (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(display, 'DRAG box | A suggest | S save | E empty | B back | N skip | Q quit',
                    (8, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)
        cv2.putText(display, self.message[:95], (8, 65), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 255, 255), 1)
        return display

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        while True:
            cv2.imshow(WINDOW, self.render())
            key = cv2.waitKey(30) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('a'):
                self.suggest()
            elif key == ord('c'):
                self.box = None
                self.message = 'Cleared box.'
            elif key in (ord('s'), 13):
                if self.save():
                    self.move(1)
            elif key == ord('e'):
                if self.save(empty=True):
                    self.move(1)
            elif key == ord('b'):
                self.move(-1)
            elif key == ord('n'):
                self.move(1)
        cv2.destroyAllWindows()
        print(f'Annotations saved in: {self.label_dir}')


def main():
    parser = argparse.ArgumentParser(description='Reviewable mini-football YOLO annotator')
    parser.add_argument('--images', type=Path, default=DEFAULT_RAW)
    parser.add_argument('--labels', type=Path, default=DEFAULT_ANN)
    parser.add_argument('--camera-model', default='yolo11n.pt',
                        help='YOLO model for optional suggestions (use none to disable)')
    args = parser.parse_args()
    model = None if args.camera_model.lower() == 'none' else args.camera_model
    Annotator(args.images, args.labels, model).run()


if __name__ == '__main__':
    main()
