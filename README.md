# YouTube Transcript Service

A local FastAPI service that downloads audio from YouTube videos and transcribes it on Apple Silicon using MLX (`distil-whisper/distil-large-v3`), wired up as an OpenAPI Tool Server for **Open WebUI**.

## Architecture

```text
User (Browser :3000)
  │
  ▼
Open WebUI (Docker container, port 3000 -> 8080)
  ├── Custom Model ("YouTube Learning Assistant")
  ├── LLM Provider (OpenAI-compatible API or local Ollama on host port 11434)
  └── OpenAPI Tool Server (server:0 -> http://host.docker.internal:8000/openapi.json)
        │
        ▼
YouTube Transcript API (macOS host, uvicorn on 0.0.0.0:8000)
  ├── yt-dlp (downloads best audio to a temporary directory)
  ├── ffmpeg (audio decoding)
  └── mlx-audio / MLX Whisper (distil-whisper/distil-large-v3 on Apple GPU)
```

## Backend Setup

### How the Backend Works (`app.py`)

- **Framework**: FastAPI (`uvicorn app:app --host 0.0.0.0 --port 8000`).
- **URL Validation**: Accepts `youtube.com` (`/watch?v=...`, `/shorts/...`, `/embed/...`), `www.youtube.com`, `m.youtube.com`, and `youtu.be` links.
- **Audio Download**: Uses `yt-dlp` (`bestaudio/best`, `noplaylist: True`) into an ephemeral `tempfile.TemporaryDirectory()` so audio files are cleaned up automatically after each request.
- **Transcription & Memory Management**:
  - Loads `distil-whisper/distil-large-v3` lazily on first request via `mlx_audio.stt.load`.
  - Serializes inference with a `threading.Lock()` to protect unified/GPU memory.
  - Runs a background daemon thread (`CHECK_INTERVAL = 30` seconds) that unloads the model and clears MLX cache after `IDLE_TIMEOUT = 600` seconds (10 minutes) of inactivity.

### Runtime Requirements

The active local macOS setup runs natively on Apple Silicon (not inside Docker) so it can use Apple GPU acceleration via MLX:

- **System dependencies**:
  - `ffmpeg` (e.g., `brew install ffmpeg`) — required for audio decoding
  - Python 3.11+ (local `.venv-mlx` virtual environment)
- **Python packages (native MLX setup)**:
  - `fastapi`
  - `uvicorn`
  - `yt-dlp`
  - `mlx`
  - `mlx-audio`
  - `mlx-whisper`
- **Service management (macOS `launchd`)**:
  - Configured as a user LaunchAgent (`RunAtLoad` + `KeepAlive`) running the virtual environment's `uvicorn` on `0.0.0.0:8000` with `PATH` including Homebrew (`/opt/homebrew/bin`) so `ffmpeg` is available to the background service, and stdout/stderr directed to `logs/`.

> **Note on Docker files**: `Dockerfile`, `docker-compose.yml`, and `requirements.txt` currently target a `python:3.11-slim` container with `faster-whisper`, whereas `app.py` uses `mlx` / `mlx_audio.stt` for native macOS Apple Silicon execution.

## Frontend Setup (Open WebUI)

The frontend is **Open WebUI** (`ghcr.io/open-webui/open-webui:main`) running in Docker:

- **Port mapping**: `3000:8080` (accessible at `http://localhost:3000`).
- **Host networking**: Uses `host.docker.internal:host-gateway` so the container can call services running on the macOS host.
- **OpenAPI Tool Server connection**:
  - Registered in Open WebUI (`tool_server.connections`) as an OpenAPI tool server pointing to `http://host.docker.internal:8000` (`openapi.json`, `auth_type: none`).
  - Open WebUI fetches `/openapi.json` from the FastAPI service and exposes `POST /transcript` and `GET /health` as callable tools (`server:0`).
- **Custom Model (`YouTube Learning Assistant`)**:
  - Configured with `toolIds: ["server:0"]` so the assistant automatically invokes the transcript API when given a YouTube URL.
  - Uses a system prompt tailored for conceptual explanation grounded in the returned transcript and segment timestamps.
  - Backed by your configured LLM provider (OpenAI API and/or local Ollama at `http://host.docker.internal:11434`).

## API Endpoints

### `GET /health`

Returns service status, backend type, model ID, MLX device, and whether the model is currently loaded in memory:

```json
{
  "status": "ok",
  "transcription": "mlx-whisper-apple-gpu",
  "model": "distil-whisper/distil-large-v3",
  "device": "Device(gpu, 0)",
  "model_loaded": false
}
```

### `POST /transcript`

Request body:

```json
{
  "url": "https://www.youtube.com/watch?v=VIDEO_ID"
}
```

Response body:

```json
{
  "video_id": "VIDEO_ID",
  "title": "Video Title",
  "language": "en",
  "transcript": "Full transcript text...",
  "segments": [
    { "start": 0.0, "end": 4.2, "text": "..." }
  ]
}
```

## Running Locally

```bash
# Install ffmpeg (macOS)
brew install ffmpeg

# Create and activate a virtual environment
python3 -m venv .venv-mlx
source .venv-mlx/bin/activate

# Install runtime dependencies
pip install fastapi uvicorn[standard] yt-dlp mlx mlx-audio mlx-whisper

# Start the API server
uvicorn app:app --host 0.0.0.0 --port 8000
```
