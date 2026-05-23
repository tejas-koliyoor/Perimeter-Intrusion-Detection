import cv2

import torch

original_load = torch.load
torch.load = lambda *args, **kwargs: original_load(
    *args, **{**kwargs, 'weights_only': False}
)

from ultralytics import YOLO

# Load a pretrained YOLOv8 model
model = YOLO('yolov8s.pt')  # Adjust the model path or name as needed

# Initialize video capture from webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame horizontally (mirror effect)
    frame = cv2.flip(frame, 1)

    # Define the perimeter as 10% of the left side of the frame
    height, width, _ = frame.shape
    perimeter = (0, 0, int(width * 0.1), height)
    cv2.rectangle(frame, (perimeter[0], perimeter[1]), (perimeter[2], perimeter[3]), (255, 0, 0), 2)

    # Run YOLOv8 model for object detection on the frame
    results = model(frame)

    # Check if results is a list
    if isinstance(results, list):
        for result in results:
            if result.boxes and hasattr(result.boxes, 'xyxy'):
                # Process each box
                for i, box in enumerate(result.boxes.xyxy):
                    x1, y1, x2, y2 = map(int, box[:4])
                    conf = result.boxes.conf[i]
                    cls_id = int(result.boxes.cls[i].item())  # Convert tensor to integer

                    # Display the classification of each item
                    label = f"{result.names[cls_id]} {conf:.2f}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    # Check if any part of the object is inside the perimeter and log it
                    if x1 < perimeter[2] and y1 < perimeter[3]:
                        print(f"Perimeter Breach Detected: Class - {result.names[cls_id]}, Confidence - {conf:.2f}, Coordinates - ({x1}, {y1}, {x2}, {y2})")

    # Display the frame
    cv2.imshow('YOLOv8 Object Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()