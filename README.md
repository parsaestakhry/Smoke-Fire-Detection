<div align="center">

# 🔥 Smoke & Fire Detection

**A fine-tuned YOLO26n model, served through a FastAPI video-inference API, that finds smoke and fire in video and returns an annotated clip plus a per-class summary.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics YOLO](https://img.shields.io/badge/YOLO26n-Ultralytics-111F68)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)

Part of **Ember (Fire Watch)** · [Backend API](https://github.com/parsaestakhry/fire-watch-api-v2) · [Web client](https://github.com/parsaestakhry/fire-watch-client)

</div>

---

## Overview

This repository is the AI service behind **Ember**, a full-stack platform where users upload videos and get smoke and fire detections back. It contains:

- **`best.pt`**: a **YOLO26n (nano)** detector fine-tuned on a smoke and fire dataset, with two classes: `smoke` and `fire`. It was trained for 50 epochs at 640 px.
- **`app.py`**: a **FastAPI** service that runs the model over a whole video, draws the detections, re-encodes the result for the browser and writes a JSON summary.

The nano model was chosen on purpose: it is small enough to run on **low-power hardware**, and it reaches **94% detection accuracy**.

## Features

- 🎞️ **Whole-video inference**: frames are read with OpenCV and sent to the GPU in **batches of 16**.
- ⚡ **Fast and light**: half-precision inference, optional frame striding and automatic downscaling of wide videos to 1280 px.
- 🖼️ **Annotated output**: bounding boxes and labels are drawn on every frame, then re-encoded to **H.264** with FFmpeg so the result plays in any browser.
- 📊 **Per-class summary**: for each class, the frames it appears in, presence ratio, number of detections, and average and maximum confidence, plus the most frequent class.
- 📈 **Metrics endpoint**: precision, recall, mAP@50 and mAP@50-95 from the validation set.

## API

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/predict` | Upload a video (`multipart/form-data`, field `file`). Returns the job ID, frame count, top class, overall confidence and URLs for the summary and video. |
| `GET` | `/summary/{job_id}` | JSON summary with per-class statistics. |
| `GET` | `/video/{job_id}` | The annotated MP4. |
| `GET` | `/metrics` | Validation metrics (precision, recall, mAP@50, mAP@50-95). |

The job ID and result URLs are also sent as response headers (`X-Job-Id`, `X-Top-Class`, `X-Summary-Url`, `X-Video-Url`), so the backend can pick them up without parsing the body.

<details>
<summary>Example response from <code>/predict</code></summary>

```json
{
  "job_id": "3f9c1e...",
  "frames": 742,
  "top_class": "fire",
  "overall_accuracy": 0.87,
  "summary_url": "/summary/3f9c1e...",
  "video_url": "/video/3f9c1e..."
}
```

</details>

## Getting started

Requirements: Python 3.10+, an NVIDIA GPU with CUDA (the service calls `model.to("cuda")`).

```bash
git clone https://github.com/parsaestakhry/Smoke-Fire-Detection.git
cd Smoke-Fire-Detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 9000
```

Then send a video:

```bash
curl -F "file=@test.mp4" http://localhost:9000/predict
```

Port 9000 matches the `PYTHON_API_URL` the [Ember backend](https://github.com/parsaestakhry/fire-watch-api-v2) expects.

### Tuning

These constants are at the top of `app.py`:

| Constant | Default | Effect |
| --- | --- | --- |
| `BATCH` | `16` | Frames per GPU batch |
| `STRIDE` | `1` | Run the model on every n-th frame and reuse the last result in between |
| `IMGSZ` | `640` | Inference resolution |
| `MAX_WIDTH` | `1280` | Wider videos are downscaled to this width |

## Project structure

```
Smoke-Fire-Detection/
├── app.py            # FastAPI video-inference service
├── best.pt           # Fine-tuned YOLO26n weights (classes: smoke, fire)
├── test.py           # Quick video sanity check
├── test_model.py     # Single-image prediction test
└── requirements.txt
```

## Training

| | |
| --- | --- |
| Base model | `yolo26n.pt` (Ultralytics) |
| Classes | `smoke`, `fire` |
| Epochs | 50 |
| Image size | 640 |
| Batch size | 16 |
| Environment | Google Colab GPU |

## Author

**Parsa Estakhri**: M.Sc. Embedded Systems Engineering, University of Freiburg
[GitHub](https://github.com/parsaestakhry) · [LinkedIn](https://www.linkedin.com/in/parsa-estakhri)
