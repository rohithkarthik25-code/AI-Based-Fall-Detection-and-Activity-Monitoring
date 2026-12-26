"""
High-Performance FastAPI Web Server for Real-Time Fall Detection & 3D Skeleton Streaming.
Layer: Web Server & REST API Gateway
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Ensure project root and src subpackages are importable when invoked directly
_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC = _ROOT / "src"
for _p in [_ROOT, _SRC, _SRC / "core", _SRC / "web", _SRC / "alerts", _SRC / "visualization", _SRC / "utils"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from src.alerts.email_alert_service import (
    AuthPermissionError,
    SSRFValidationError,
    claim_and_send_email_alert,
)
from src.web.web_pipeline import WebVideoPipeline


# ------------------------------------------------------------------
# Security & Configuration Helpers
# ------------------------------------------------------------------

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_WEBCAM_INDEX = 15
DEFAULT_DEMO_VIDEO = "Demo Videos/Old_man_falling_from_chair_cd1e196a.mp4"


def get_allowed_origins() -> List[str]:
    """Reads CORS allowed origins from ALLOWED_ORIGINS env var, defaulting to localhost."""
    raw = os.environ.get("ALLOWED_ORIGINS", "").strip()
    if raw:
        origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
        if origins:
            return origins
    return [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]


def validate_video_source(source: str, root_dir: Path = _ROOT) -> Union[int, str]:
    """
    Validates a requested video source to prevent arbitrary filesystem reads or path traversal.
    Permits:
      - Webcam indices 0..15
      - Video files strictly inside `<root_dir>/Demo Videos/`
      - Optional rtsp/http(s) URLs only when ALLOW_STREAM_URLS=true
      - Optional arbitrary local video paths only when ALLOW_ARBITRARY_SOURCE_PATHS=true
    """
    raw = (source or "").strip()
    if not raw or "\x00" in raw:
        raise HTTPException(status_code=400, detail="Invalid video source.")

    if raw.isdigit():
        idx = int(raw)
        if 0 <= idx <= MAX_WEBCAM_INDEX:
            return idx
        raise HTTPException(
            status_code=400,
            detail=f"Webcam index must be between 0 and {MAX_WEBCAM_INDEX}.",
        )

    if raw.startswith(("rtsp://", "http://", "https://")):
        if os.environ.get("ALLOW_STREAM_URLS", "").lower() == "true":
            return raw
        raise HTTPException(
            status_code=400,
            detail="Remote stream URLs are disabled (set ALLOW_STREAM_URLS=true to enable).",
        )

    demo_dir = (root_dir / "Demo Videos").resolve()
    candidate = Path(raw)

    if demo_dir.exists():
        if not candidate.is_absolute():
            resolved = (root_dir / candidate).resolve()
            if not resolved.is_relative_to(demo_dir):
                resolved = (demo_dir / candidate).resolve()
        else:
            resolved = candidate.resolve()

        if resolved.is_relative_to(demo_dir):
            if resolved.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS or not resolved.is_file():
                raise HTTPException(status_code=400, detail="Requested demo video was not found.")
            return str(resolved)

    if os.environ.get("ALLOW_ARBITRARY_SOURCE_PATHS", "").lower() == "true":
        resolved_any = (candidate if candidate.is_absolute() else (root_dir / candidate)).resolve()
        if resolved_any.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS and resolved_any.is_file():
            return str(resolved_any)

    raise HTTPException(
        status_code=400,
        detail="Source must be a webcam index (0-15) or a valid clip inside 'Demo Videos/'.",
    )


def _resolve_frontend_dir(root_dir: Path = _ROOT) -> Path:
    frontend_dir = root_dir / "frontend"
    if frontend_dir.exists():
        return frontend_dir
    templates_dir = root_dir / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)
    return templates_dir


# ------------------------------------------------------------------
# Request & Response Models
# ------------------------------------------------------------------

class EmailAlertRequest(BaseModel):
    event_id: str


class FocusRequest(BaseModel):
    person_id: Optional[int] = None


class SourceRequest(BaseModel):
    source: str


# ------------------------------------------------------------------
# Server Setup & Lifespan
# ------------------------------------------------------------------

pipeline: Optional[WebVideoPipeline] = None
_FRONTEND_DIR = _resolve_frontend_dir()
templates = Jinja2Templates(directory=str(_FRONTEND_DIR))


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    if pipeline is not None:
        pipeline.start()
    yield
    if pipeline is not None:
        pipeline.stop()


app = FastAPI(
    title="AI Fall Detection & 3D Skeleton Monitoring API",
    description="Real-time multi-person pose estimation, activity recognition, fall detection, and 3D kinematics stream.",
    version="2.0.0",
    lifespan=lifespan,
)

# Restrict CORS origins explicitly (never pair wildcard '*' with allow_credentials=True)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

# Serve incident snapshots statically
_FALL_LOGS_DIR = _ROOT / "fall_logs"
_FALL_LOGS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/fall_logs", StaticFiles(directory=str(_FALL_LOGS_DIR)), name="fall_logs")

_DEMO_VIDEOS_DIR = _ROOT / "Demo Videos"
if _DEMO_VIDEOS_DIR.exists():
    app.mount("/Demo Videos", StaticFiles(directory=str(_DEMO_VIDEOS_DIR)), name="demo_videos_space")
    app.mount("/demo_videos", StaticFiles(directory=str(_DEMO_VIDEOS_DIR)), name="demo_videos")

if _FRONTEND_DIR.exists():
    app.mount("/frontend", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")


# ------------------------------------------------------------------
# Routes & Endpoints
# ------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
@app.get("/home", response_class=HTMLResponse)
@app.get("/home.html", response_class=HTMLResponse)
@app.get("/landing", response_class=HTMLResponse)
async def home_page(request: Request):
    """Serves the public marketing landing & hero page (Home Portal)."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/dashboard", response_class=HTMLResponse)
@app.get("/dashboard.html", response_class=HTMLResponse)
@app.get("/monitor", response_class=HTMLResponse)
@app.get("/app", response_class=HTMLResponse)
async def dashboard_page(request: Request):
    """Serves the main interactive monitoring dashboard."""
    return templates.TemplateResponse(request=request, name="dashboard.html")


@app.get("/config.js")
async def config_js():
    """Serves the central marketing & branding configuration script."""
    cfg_path = _FRONTEND_DIR / "config.js"
    if cfg_path.exists():
        return FileResponse(str(cfg_path.resolve()), media_type="application/javascript")
    raise HTTPException(status_code=404, detail="config.js not found")


@app.get("/video_feed")
async def video_feed(mode: str = "camera"):
    """
    Streams live video via MJPEG.
    mode="camera"   -> Clean live camera feed with 2D AI bounding boxes (paired with Three.js 3D viewport)
    mode="combined" -> Classic side-by-side feed (Camera + OpenCV Python 3D visualizer)
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    return StreamingResponse(
        pipeline.stream_mjpeg(mode=mode),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/telemetry")
async def websocket_telemetry(websocket: WebSocket):
    """Real-time zero-delay WebSocket stream of 3D metric landmarks & posture telemetry for Three.js."""
    await websocket.accept()
    last_sent_seq = -1
    try:
        while True:
            if pipeline is not None:
                telemetry = pipeline.get_telemetry()
                cur_seq = telemetry.get("frame_seq", 0)
                if cur_seq != last_sent_seq:
                    await websocket.send_json(telemetry)
                    last_sent_seq = cur_seq
            await asyncio.sleep(0.005)
    except (WebSocketDisconnect, Exception):
        pass


@app.get("/api/telemetry")
async def get_telemetry() -> Dict[str, Any]:
    """Returns real-time telemetry: FPS, fall states, posture labels, confidence, and 3D world landmarks."""
    if pipeline is None:
        return {"status": "OFFLINE"}
    return pipeline.get_telemetry()


@app.get("/api/sources")
async def list_sources() -> Dict[str, Any]:
    """Lists available demo video clips inside Demo Videos/."""
    clips: List[str] = []
    if _DEMO_VIDEOS_DIR.exists():
        clips = sorted(
            f"Demo Videos/{p.name}"
            for p in _DEMO_VIDEOS_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS
        )
    return {"demo_videos": clips}


@app.post("/api/focus")
async def set_focus(req: FocusRequest):
    """Selects which person ID to center in the interactive 3D skeleton side panel."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    pipeline.set_focus_person(req.person_id)
    return {"status": "ok", "focus_person_id": req.person_id}


@app.post("/api/source")
async def change_source(req: SourceRequest):
    """Switches active video source (validated webcam index 0-15 or Demo Videos clip)."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    validated_src = validate_video_source(req.source)
    success = pipeline.switch_source(validated_src)
    return {"status": "ok" if success else "error", "source": req.source}


@app.get("/api/incidents")
async def get_incidents():
    """Returns historical confirmed falls parsed from fall_events.csv."""
    csv_path = _ROOT / "fall_events.csv"
    if not csv_path.exists():
        return []

    incidents = []
    try:
        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                incidents.append(row)
    except Exception as e:
        print(f"[Error reading incidents CSV]: {e}")

    return incidents


@app.post("/api/test_alarm")
async def test_alarm():
    """Dispatches a manual test alarm notification to configured channels."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    pipeline.detector.alarm.trigger()
    pipeline.detector.alert_dispatcher.dispatch_fall_alert(
        frame=None,
        person_id=99,
        severity="SEVERE",
        score=0.99,
        duration=1.2,
        activity="Manual Web Test",
    )
    return {"status": "ok", "message": "Test alert successfully triggered across notification channels!"}


@app.post("/api/alerts/send-email")
async def send_email_alert_endpoint(req: EmailAlertRequest, request: Request):
    """
    Receives { event_id } from the authenticated frontend to trigger an emergency email alert.
    Validates JWT server-side via Supabase Auth, executes atomic DB claim, verifies ownership,
    fetches snapshot safely from Supabase Storage API, and dispatches email via SMTP.
    """
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Missing Authorization header")

    try:
        result = claim_and_send_email_alert(
            event_id=req.event_id,
            auth_token=auth_header,
        )
        return result
    except AuthPermissionError as e:
        status_code = 403 if "Forbidden" in str(e) else 401
        raise HTTPException(status_code=status_code, detail=str(e))
    except SSRFValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"[send_email_alert_endpoint] Server error: {e}")
        raise HTTPException(status_code=500, detail=f"Internal email service error: {e}")


# ------------------------------------------------------------------
# CLI Entrypoint
# ------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(description="AI Fall Detection Web Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host interface (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Web server port (default: 8000)")
    parser.add_argument("--source", default="0", help="Video source (webcam index or video path)")
    parser.add_argument("--no-3d", action="store_true", help="Disable 3D skeleton in stream")
    parser.add_argument("--no-activity", action="store_true", help="Disable activity recognition")
    parser.add_argument("--no-alerts", action="store_true", help="Disable email alerts")
    return parser.parse_args(argv)


def create_pipeline_from_args(args) -> WebVideoPipeline:
    src = int(args.source) if str(args.source).isdigit() else args.source
    return WebVideoPipeline(
        source=src,
        enable_3d=not args.no_3d,
        enable_activity=not args.no_activity,
        enable_alerts=not args.no_alerts,
    )


def cli_main(argv: Optional[List[str]] = None) -> None:
    global pipeline
    cli_args = parse_args(argv)
    pipeline = create_pipeline_from_args(cli_args)
    print("\n" + "=" * 65)
    print(f"🚀 AI Fall Detection Web Server launching on http://localhost:{cli_args.port}")
    print(f"📹 Active video input: {cli_args.source}")
    print(f"🌐 Access locally: http://localhost:{cli_args.port}")
    print(f"📱 Access on local network: http://<your-ip>:{cli_args.port}")
    print("=" * 65 + "\n")
    uvicorn.run(app, host=cli_args.host, port=cli_args.port, log_level="info")


if __name__ == "__main__":
    cli_main()
