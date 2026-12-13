import gc
import re
import tempfile
import threading
import time

from pathlib import Path
from urllib.parse import urlparse, parse_qs

import mlx.core as mx
from mlx_audio.stt import load
import yt_dlp

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl


app = FastAPI(title="YouTube Transcript API")

MODEL_ID = "distil-whisper/distil-large-v3"
IDLE_TIMEOUT = 600  # 10 minutes
CHECK_INTERVAL = 30

model = None
last_used = 0.0
model_lock = threading.Lock()


class TranscriptRequest(BaseModel):
    url: HttpUrl


def extract_video_id(url: str):
    parsed = urlparse(str(url))
    host = parsed.hostname or ""

    if host not in {
        "youtube.com", "www.youtube.com",
        "m.youtube.com", "youtu.be"
    }:
        return None

    if host == "youtu.be":
        return parsed.path.strip("/")

    if parsed.path == "/watch":
        return parse_qs(parsed.query).get("v", [None])[0]

    match = re.match(r"^/(shorts|embed)/([^/?]+)", parsed.path)
    return match.group(2) if match else None


def get_model():
    global model, last_used

    if model is None:
        print(f"Loading transcription model: {MODEL_ID}")
        model = load(MODEL_ID)
        print("Model loaded successfully.")

    last_used = time.monotonic()
    return model


def unload_idle_model():
    global model

    while True:
        time.sleep(CHECK_INTERVAL)

        with model_lock:
            if model is None:
                continue

            idle_time = time.monotonic() - last_used

            if idle_time >= IDLE_TIMEOUT:
                print("Unloading idle transcription model...")

                model = None
                gc.collect()

                clear_cache = getattr(mx, "clear_cache", None)
                if callable(clear_cache):
                    clear_cache()

                print("Model unloaded.")


@app.on_event("startup")
def start_idle_monitor():
    thread = threading.Thread(
        target=unload_idle_model,
        daemon=True
    )
    thread.start()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "transcription": "mlx-whisper-apple-gpu",
        "model": MODEL_ID,
        "device": str(mx.default_device()),
        "model_loaded": model is not None,
    }


@app.post("/transcript")
def get_transcript(request: TranscriptRequest):
    global last_used

    url = str(request.url)
    video_id = extract_video_id(url)

    if not video_id:
        raise HTTPException(400, "Invalid YouTube URL")

    try:
        with tempfile.TemporaryDirectory() as temp:
            output = str(Path(temp) / "audio.%(ext)s")

            options = {
                "format": "bestaudio/best",
                "outtmpl": output,
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
            }

            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(url, download=True)
                audio_file = ydl.prepare_filename(info)

            if not Path(audio_file).exists():
                raise RuntimeError("Downloaded audio file not found")

            # Serialize inference to protect GPU memory.
            with model_lock:
                transcription_model = get_model()
                result = transcription_model.generate(audio_file)
                last_used = time.monotonic()

            segments = [
                {
                    "start": round(float(segment["start"]), 2),
                    "end": round(float(segment["end"]), 2),
                    "text": segment["text"].strip(),
                }
                for segment in (result.segments or [])
            ]

            transcript = " ".join(
                segment["text"] for segment in segments
            )

            return {
                "video_id": video_id,
                "title": info.get("title"),
                "language": getattr(result, "language", None),
                "transcript": transcript,
                "segments": segments,
            }

    except HTTPException:
        raise
    except Exception as error:
        print(f"Transcription error: {error}")
        raise HTTPException(500, detail=str(error))
