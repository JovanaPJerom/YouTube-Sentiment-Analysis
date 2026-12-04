"""FastAPI backend for YouTube comment sentiment analysis.

Loads the fine-tuned DistilBERT model from ./model and exposes:
  GET  /health   - status of the API, model and YouTube key
  POST /predict  - sentiment for a single piece of text
  POST /analyze  - fetch comments for a YouTube video and classify them
"""
import os
import re
from contextlib import asynccontextmanager
from typing import List, Literal

import emoji
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "").strip()
MODEL_DIR = os.getenv("MODEL_DIR", os.path.join(BASE_DIR, "model"))
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if o.strip()
]

COMMENTS_URL = "https://www.googleapis.com/youtube/v3/commentThreads"

classifier = None
model_error = None


# ---------------------------------------------------------------- model ----
def load_model():
    """Load the fine-tuned model once at startup. Never crashes the server."""
    global classifier, model_error
    if not os.path.isfile(os.path.join(MODEL_DIR, "config.json")):
        model_error = (
            f"Model not found in '{MODEL_DIR}'. Unzip your fine-tuned model "
            "files into backend/model/ and restart the server."
        )
        return
    try:
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        classifier = pipeline("text-classification", model=MODEL_DIR, device=device)
        model_error = None
        print(f"Model loaded from {MODEL_DIR} (device={'cuda' if device == 0 else 'cpu'})")
    except Exception as e:  # noqa: BLE001
        classifier = None
        model_error = f"Failed to load model: {e}"
        print(model_error)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield


app = FastAPI(title="YouTube Comment Sentiment API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------- helpers ----
def clean_text(t: str) -> str:
    """Same cleaning used during training in the Colab notebook."""
    t = str(t)
    t = re.sub(r"https?://\S+|www\.\S+", "http", t)
    t = re.sub(r"@\w+", "@user", t)
    t = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", "", t)
    t = emoji.demojize(t, delimiters=(" ", " ")).replace("_", " ")
    return re.sub(r"\s+", " ", t).strip()


def get_video_id(url_or_id: str):
    s = url_or_id.strip()
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})", s)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    return None


def require_model():
    if classifier is None:
        raise HTTPException(status_code=503, detail=model_error or "Model not loaded.")


def classify(texts: List[str]):
    cleaned = [clean_text(t) or "." for t in texts]
    outputs = classifier(cleaned, batch_size=32, truncation=True, max_length=128)
    return [(o["label"].lower(), float(o["score"])) for o in outputs]


def fetch_comments(video_id: str, max_comments: int, order: str):
    rows, token = [], None
    while len(rows) < max_comments:
        params = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": min(100, max_comments - len(rows)),
            "textFormat": "plainText",
            "order": order,
            "key": YOUTUBE_API_KEY,
        }
        if token:
            params["pageToken"] = token

        try:
            resp = requests.get(COMMENTS_URL, params=params, timeout=20)
        except requests.RequestException as e:
            raise HTTPException(502, f"Could not reach the YouTube API: {e}")

        if resp.status_code != 200:
            try:
                err = resp.json()["error"]
                reason = err["errors"][0]["reason"]
                message = err.get("message", "")
            except Exception:  # noqa: BLE001
                reason, message = "unknown", resp.text[:200]
            if reason == "commentsDisabled":
                raise HTTPException(400, "Comments are disabled for this video.")
            if reason in ("videoNotFound", "notFound"):
                raise HTTPException(404, "Video not found. Check the URL.")
            if reason in ("quotaExceeded", "rateLimitExceeded"):
                raise HTTPException(429, "YouTube API quota exceeded. Try again tomorrow.")
            if reason in ("keyInvalid", "forbidden", "accessNotConfigured"):
                raise HTTPException(
                    502,
                    "YouTube API rejected the key. Check YOUTUBE_API_KEY and that "
                    "YouTube Data API v3 is enabled.",
                )
            raise HTTPException(502, f"YouTube API error ({reason}): {message}")

        data = resp.json()
        for item in data.get("items", []):
            s = item["snippet"]["topLevelComment"]["snippet"]
            rows.append({"text": s["textDisplay"], "like_count": s.get("likeCount", 0)})
        token = data.get("nextPageToken")
        if not token:
            break
    return rows[:max_comments]


# -------------------------------------------------------------- schemas ----
class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


class AnalyzeRequest(BaseModel):
    url: str = Field(..., min_length=5)
    max_comments: int = Field(200, ge=10, le=1000)
    order: Literal["relevance", "time"] = "relevance"


# ------------------------------------------------------------ endpoints ----
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": classifier is not None,
        "model_error": model_error,
        "youtube_key_configured": bool(YOUTUBE_API_KEY),
    }


@app.post("/predict")
def predict(req: PredictRequest):
    require_model()
    label, score = classify([req.text])[0]
    return {"label": label, "score": round(score, 4)}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    require_model()
    if not YOUTUBE_API_KEY:
        raise HTTPException(500, "YOUTUBE_API_KEY is not set. Add it to backend/.env.")

    video_id = get_video_id(req.url)
    if not video_id:
        raise HTTPException(400, "Could not find a video ID in that URL.")

    rows = fetch_comments(video_id, req.max_comments, req.order)
    if not rows:
        raise HTTPException(404, "No comments found for this video.")

    preds = classify([r["text"] for r in rows])
    comments = [
        {
            "text": r["text"],
            "label": label,
            "score": round(score, 4),
            "like_count": r["like_count"],
        }
        for r, (label, score) in zip(rows, preds)
    ]

    total = len(comments)
    counts = {"positive": 0, "neutral": 0, "negative": 0}
    for c in comments:
        counts[c["label"]] = counts.get(c["label"], 0) + 1
    percentages = {k: round(100 * v / total, 1) for k, v in counts.items()}

    def top(label):
        subset = [c for c in comments if c["label"] == label]
        return sorted(subset, key=lambda c: c["score"], reverse=True)[:5]

    return {
        "video_id": video_id,
        "total": total,
        "counts": counts,
        "percentages": percentages,
        "net_sentiment": round(percentages.get("positive", 0) - percentages.get("negative", 0), 1),
        "top_positive": top("positive"),
        "top_negative": top("negative"),
        "comments": comments,
    }
