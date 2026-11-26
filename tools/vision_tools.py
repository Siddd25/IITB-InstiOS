

import cv2
from ultralytics import YOLO

from langchain_core.tools import tool

@tool
def check_crowd():
    """Returns number of people observed in a cafe"""
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture("gulmohar.mp4")

    unique_ids = set()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # persist=True keeps track IDs consistent across frames
        results = model.track(frame, classes=[0], conf=0.4, persist=True, verbose=False)

        if results[0].boxes.id is not None:
            track_ids = results[0].boxes.id.int().tolist()
            unique_ids.update(track_ids)

        annotated_frame = results[0].plot()
        cv2.putText(
            annotated_frame,
            f"Total Unique People: {len(unique_ids)}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )

        cv2.imshow("People Counter", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Total unique people:", len(unique_ids))
    return len(unique_ids)