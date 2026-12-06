
"""
PDE4446 - YOLO Ball Detector

Detects the black-and-white mini football using YOLO.

Temporary detection classes:
- sports ball
- remote

The pretrained YOLO model sometimes identifies our
mini football as a remote control.

This is a temporary workaround until we train a
custom YOLO model for our actual objects.
"""

import cv2
from ultralytics import YOLO


class YOLOBallDetector:

    def __init__(
        self,
        model_path="yolo11n.pt",
        confidence=0.20
    ):
        # Load pretrained YOLO model
        self.model = YOLO(model_path)

        # Minimum detection confidence
        self.confidence = confidence

        # Classes temporarily accepted as the ball
        self.allowed_classes = ["sports ball", "remote"]

    def detect(self, frame):

        # Run YOLO object detection
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            imgsz=640,
            verbose=False
        )[0]

        best_detection = None
        best_confidence = 0.0

        # Check every detected object
        for box in results.boxes:

            class_id = int(box.cls[0])
            class_name = self.model.names[class_id]
            score = float(box.conf[0])

            # Ignore unwanted classes
            if class_name not in self.allowed_classes:
                continue

            # Select highest-confidence candidate
            if score > best_confidence:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                # Calculate centre
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # Estimate ball radius
                radius = max(
                    x2 - x1,
                    y2 - y1
                ) // 2

                best_detection = (
                    (cx, cy),
                    radius
                )

                best_confidence = score

        # YOLO's annotated frame
        display = results.plot()

        # Draw selected tracking position
        if best_detection is not None:

            (cx, cy), radius = best_detection

            cv2.circle(
                display,
                (cx, cy),
                radius,
                (0, 255, 0),
                2
            )

            cv2.circle(
                display,
                (cx, cy),
                5,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                display,
                f"BALL TRACKED: {best_confidence:.2f}",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        return best_detection, display
