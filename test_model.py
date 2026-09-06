from ultralytics import YOLO
import os
import cv2

model = YOLO("best.pt")


results = model.predict(
    source="wildfire-2.jpg", conf=0.2, save=True, project=os.getcwd(), name="exp"
)

# results_video = model.predict(
#     source="wildfire_video.mp4", conf=0.2, save=True, project=os.getcwd(), name="exp"
# )

