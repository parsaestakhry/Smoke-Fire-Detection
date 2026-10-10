from ultralytics import YOLO

m = YOLO("best.pt")
print(m.names)  # confirm the classes are what you expect

r = m.predict(
    "test.mp4",
    imgsz=640,
    conf=0.05,
    quantize=32,
    device=0,
    max_det=50,
    stream=False,
    verbose=True,
)
print(sum(len(x.boxes) for x in r), "total detections")  # type: ignore
    