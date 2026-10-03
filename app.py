import json, os, subprocess, uuid
from collections import defaultdict
import cv2
import imageio_ffmpeg
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from ultralytics import YOLO

app = FastAPI()
model = YOLO("best.pt")
model.to("cuda")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
os.makedirs("tmp", exist_ok=True)


def aggregate(results_json, total_frames):
    stats = defaultdict(
        lambda: {"frames": 0, "detections": 0, "conf_sum": 0.0, "max_conf": 0.0}
    )
    for fr in results_json:
        seen = set()
        for d in fr["detections"]:
            s = stats[d["class"]]
            s["detections"] += 1
            s["conf_sum"] += d["conf"]
            s["max_conf"] = max(s["max_conf"], d["conf"])
            seen.add(d["class"])
        for c in seen:
            stats[c]["frames"] += 1

    summary = {
        c: {
            "frames_present": s["frames"],
            "presence_ratio": (
                round(s["frames"] / total_frames, 3) if total_frames else 0
            ),
            "total_detections": s["detections"],
            "avg_conf": round(s["conf_sum"] / s["detections"], 3),
            "max_conf": round(s["max_conf"], 3),
        }
        for c, s in stats.items()
    }
    top_class = max(summary, key=lambda c: summary[c]["frames_present"], default=None)
    return {"total_frames": total_frames, "top_class": top_class, "classes": summary}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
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
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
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

    subprocess.run(
        [FFMPEG, "-y", "-i", raw, "-vcodec", "libx264", "-pix_fmt", "yuv420p", final],
        check=True,
        capture_output=True,
    )

    summary = aggregate(results_json, i)

    with open(f"tmp/{job}_results.json", "w") as f:
        json.dump({"job_id": job, "frames": i, "results": results_json}, f)
    with open(f"tmp/{job}_summary.json", "w") as f:
        json.dump({"job_id": job, **summary}, f)

    os.remove(src)
    os.remove(raw)

    return FileResponse(
        final,
        media_type="video/mp4",
        filename="detected.mp4",
        headers={
            "X-Job-Id": job,
            "X-Top-Class": str(summary["top_class"]),
            "X-Results-Url": f"/results/{job}",
            "X-Summary-Url": f"/summary/{job}",
        },
    )


@app.get("/summary/{job}")
def summary(job: str):
    path = f"tmp/{job}_summary.json"
    if not os.path.exists(path):
        raise HTTPException(404, "job not found")
    return FileResponse(path, media_type="application/json")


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
