from ultralytics import YOLO

model = YOLO("crime_yolov8m_latest.pt")

# Print summary info
model.info()

# Print class names
print(model.names)