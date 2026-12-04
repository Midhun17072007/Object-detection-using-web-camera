# YOLOv8 Object Detection Using Laptop Camera

## Aim

To access the **laptop camera**, capture an image, and detect objects using **YOLOv8**.

## Requirements

* Anaconda
* Jupyter Notebook
* Laptop Camera

## Steps

1. Open **Jupyter Notebook** using Anaconda.
2. Access your **laptop camera** using OpenCV.
3. Wait for **5 seconds** and capture an image.
4. Display the captured image.
5. Apply **YOLOv8 object detection**.
6. Display the detected image with **bounding boxes and labels**.

## Algorithm

```text
Laptop Camera
      ↓
Capture Image
      ↓
Display Image
      ↓
YOLOv8 Detection
      ↓
Display Detected Objects
```

## PROGRAM
```py
import cv2
from ultralytics import YOLO
from IPython.display import display, Image
import time

# Load YOLO model
model = YOLO("yolov8m.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")

else:
    print("YOLO Detection Started!")

    # Display first frame inside Jupyter
    ret, frame = cap.read()

    if ret:
        results = model(frame, conf=0.60, verbose=False)
        annotated = results[0].plot()

        _, buffer = cv2.imencode(".jpg", annotated)

        display_handle = display(
            Image(data=buffer.tobytes()),
            display_id=True
        )

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                # Object detection
                results = model(frame, conf=0.60, verbose=False)

                # Draw bounding boxes
                annotated = results[0].plot()

                # Convert frame to JPEG
                success, buffer = cv2.imencode(
                    ".jpg", annotated
                )

                if success:
                    display_handle.update(
                        Image(data=buffer.tobytes())
                    )

                time.sleep(0.01)

        except KeyboardInterrupt:
            print("Detection stopped.")

    cap.release()
    print("Webcam released.")
```


## OUTPUT

<img width="661" height="540" alt="Screenshot 2026-12-04 140232" src="https://github.com/user-attachments/assets/89ab8c80-6979-4562-975e-726823efef6e" />


## RESULT
The laptop camera was successfully accessed using OpenCV. The captured video frames were processed using the YOLOv8 object detection model, and the detected objects were displayed with their corresponding bounding boxes, class labels, and confidence scores. Thus, the implementation of YOLOv8 object detection using the laptop camera was successfully completed.

