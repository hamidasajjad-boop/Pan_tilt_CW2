
import cv2
from detection.yolo_detector import YOLOBallDetector

detector = YOLOBallDetector()

camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not camera.isOpened():
    raise RuntimeError("Camera could not be opened")

while True:
    success, frame = camera.read()

    if not success:
        break

    detection, display = detector.detect(frame)

    if detection is not None:
        (cx, cy), radius = detection

        cv2.circle(display, (cx, cy), radius, (0, 255, 0), 2)
        cv2.circle(display, (cx, cy), 5, (0, 0, 255), -1)

        cv2.putText(
            display,
            "YOLO BALL DETECTED",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )
    else:
        cv2.putText(
            display,
            "NO BALL DETECTED",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    cv2.imshow("YOLO Ball Detection Test", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
