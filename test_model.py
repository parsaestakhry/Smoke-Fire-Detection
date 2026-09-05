from ultralytics import YOLO
import os 
model = YOLO("best.pt")


results = model("fire_test.jpg")

results = model.predict(source="fire_test.jpg", conf=0.2, save=True, project=os.getcwd())
