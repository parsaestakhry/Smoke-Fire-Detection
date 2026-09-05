from ultralytics import YOLO
import os

model = YOLO("best.pt")


results = model.predict(
    source="fire_video.mp4", conf=0.2, save=True, project=os.getcwd()
)
