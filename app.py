import json, os, subprocess, uuid
from collections import defaultdict
import cv2
import imageio_ffmpeg
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from ultralytics import YOLO

# ---- tuning knobs ----
BATCH = 16
STRIDE = 1
IMGSZ = 640
MAX_WIDTH = 1280

app = FastAPI()
model = YOLO("best.pt")
model.to("cuda")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
os.makedirs("tmp", exist_ok=True)


def build_summary(stats, total_frames):
    classes = {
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
    top_class = max(classes, key=lambda c: classes[c]["frames_present"], default=None)
    n = sum(s["detections"] for s in stats.values())
    total = sum(s["conf_sum"] for s in stats.values())
    return {
        "total_frames": total_frames,
        "top_class": top_class,
        "overall_confidence": round(total / n, 3) if n else 0.0,
        "classes": classes,
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    job = uuid.uuid4().hex
    src = f"tmp/{job}_src.mp4"
    raw = f"tmp/{job}_raw.mp4"

    with open(src, "wb") as f:
        f.write(file.file.read())

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise HTTPException(400, "Could not read video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    scale = min(1.0, MAX_WIDTH / w) if w else 1.0
    out_w, out_h = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    writer = cv2.VideoWriter(
        raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h)  # type: ignore
    )

    stats = defaultdict(
        lambda: {"frames": 0, "detections": 0, "conf_sum": 0.0, "max_conf": 0.0}
    )
    frame_count = 0
    pending = []
    last = {"plot": None, "dets": []}  # dets: list of (class, conf)

    def flush():
        nonlocal frame_count
        to_infer = [f for f, run in pending if run]
        preds = iter(
            model(to_infer, imgsz=IMGSZ, quantize=16, device=0, verbose=False)
            if to_infer
            else []
        )
        for frame, run in pending:
            if run:
                r = next(preds)
                last["plot"] = r.plot()  # type: ignore
                last["dets"] = [
                    (model.names[int(b.cls)], float(b.conf)) for b in r.boxes  # type: ignore
                ]
            writer.write(last["plot"] if last["plot"] is not None else frame)

            seen = set()
            for cls, conf in last["dets"]:
                s = stats[cls]
                s["detections"] += 1
                s["conf_sum"] += conf
                s["max_conf"] = max(s["max_conf"], conf)
                seen.add(cls)
            for cls in seen:
                stats[cls]["frames"] += 1
            frame_count += 1
        pending.clear()

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if scale < 1.0:
            frame = cv2.resize(frame, (out_w, out_h))
        pending.append((frame, idx % STRIDE == 0))
        idx += 1
        if len(pending) == BATCH:
            flush()
    if pending:
        flush()

    cap.release()
    writer.release()

    final = f"tmp/{job}_final.mp4"
    subprocess.run(
        [
            FFMPEG,
            "-y",
            "-i",
            raw,
            "-vcodec",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            final,
        ],
        check=True,
        capture_output=True,
    )
    os.remove(raw)

    summary = build_summary(stats, frame_count)

    with open(f"tmp/{job}_summary.json", "w") as f:
        json.dump({"job_id": job, **summary}, f)

    os.remove(src)

    return JSONResponse(
        {
            "job_id": job,
            "frames": frame_count,
            "top_class": summary["top_class"],
            "overall_accuracy": summary["overall_confidence"],
            "summary_url": f"/summary/{job}",
            "video_url": f"/video/{job}",
        },
        headers={
            "X-Job-Id": job,
            "X-Top-Class": str(summary["top_class"]),
            "X-Summary-Url": f"/summary/{job}",
            "X-Video-Url": f"/video/{job}",
        },
    )


@app.get("/summary/{job}")
def summary(job: str):
    path = f"tmp/{job}_summary.json"
    if not os.path.exists(path):
        raise HTTPException(404, "job not found")
    return FileResponse(path, media_type="application/json")


@app.get("/video/{job}")
def video(job: str):
    raw = f"tmp/{job}_raw.mp4"
    final = f"tmp/{job}_final.mp4"
    if not os.path.exists(final):
        if not os.path.exists(raw):
            raise HTTPException(404, "job not found")
        subprocess.run(
            [
                FFMPEG,
                "-y",
                "-i",
                raw,
                "-vcodec",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                final,
            ],
            check=True,
            capture_output=True,
        )
        os.remove(raw)
    return FileResponse(final, media_type="video/mp4", filename=f"{job}_annotated.mp4")


_metrics = None


@app.get("/metrics")
def metrics():
    global _metrics
    if _metrics is None:
        m = YOLO("best.pt").val(data="data.yaml", device=0, verbose=False)
        _metrics = {
            "precision": round(float(m.box.mp), 3),
            "recall": round(float(m.box.mr), 3),
            "mAP50": round(float(m.box.map50), 3),
            "mAP50_95": round(float(m.box.map), 3),
        }
    return _metrics
