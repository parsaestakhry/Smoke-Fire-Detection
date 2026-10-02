import json, os, subprocess, uuid
import cv2
import imageio_ffmpeg
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from ultralytics import YOLO

app = FastAPI()
model = YOLO("best.pt")
model.to("cuda")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()  # bundled binary, no system install needed
os.makedirs("tmp", exist_ok=True)


@app.post("/predict")
def predict(file: UploadFile = File(...)):  # sync def: heavy work runs in a threadpool
    job = uuid.uuid4().hex
    src = f"tmp/{job}_src.mp4"
    raw = f"tmp/{job}_raw.mp4"
    final = f"tmp/{job}_final.mp4"

    with open(src, "wb") as f:
        f.write(file.file.read())

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise HTTPException(400, "Could not read video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )
    writer = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))  # type: ignore

    results_json = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model(frame, verbose=False)[0]  # type: ignore
        writer.write(r.plot())  # type: ignore
        results_json.append(
            {
                "frame": i,
                "detections": [
                    {
                        "class": model.names[int(b.cls)],
                        "conf": float(b.conf),
                        "box": b.xyxy[0].tolist(),
                    }
                    for b in r.boxes  # type: ignore
                ],
            }
        )
        i += 1
    cap.release()
    writer.release()

    # re-encode to H.264 so browsers/Postman can play it
    subprocess.run(
        [FFMPEG, "-y", "-i", raw, "-vcodec", "libx264", "-pix_fmt", "yuv420p", final],
        check=True,
        capture_output=True,
    )

    with open(f"tmp/{job}_results.json", "w") as f:
        json.dump({"job_id": job, "frames": i, "results": results_json}, f)

    os.remove(src)
    os.remove(raw)

    return FileResponse(
        final,
        media_type="video/mp4",
        filename="detected.mp4",
        headers={"X-Job-Id": job, "X-Results-Url": f"/results/{job}"},
    )


@app.get("/results/{job}")
def results(job: str):
    path = f"tmp/{job}_results.json"
    if not os.path.exists(path):
        raise HTTPException(404, "job not found")
    return FileResponse(path, media_type="application/json")


@app.get("/video/{job}")
def video(job: str):
    path = f"tmp/{job}_final.mp4"
    if not os.path.exists(path):
        raise HTTPException(404, "job not found")
    return FileResponse(path, media_type="video/mp4")


@app.get("/summary/{job}")
def summary(job: str):
    path = f"tmp/{job}_summary.json"
    if not os.path.exists(path):
        raise HTTPException(404, "job not found")
    return FileResponse(path, media_type="application/json")
