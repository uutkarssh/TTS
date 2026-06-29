"""
api/main.py
===========
FastAPI service exposing the bilingual TTS engine.

Endpoints
---------
* POST /synthesize   — JSON body {text, language, speaker, speed} → WAV audio
* POST /clone-voice  — multipart (reference audio + speaker name) → 201
* GET  /speakers     — list registered speakers
* GET  /healthz      — liveness probe
* GET  /readyz       — readiness probe (model loaded)

Run
---
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1

(Workers > 1 will each load a full model copy — set `--workers 1` unless
 you have plenty of VRAM and use a per-worker CUDA stream.)
"""
from __future__ import annotations

import io
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from src.inference import BilingualTTS, ModelBackend

# =====================================================================
# Config
# =====================================================================
MODEL_PATH = os.environ.get("TTS_MODEL_PATH",
                             "tts_models/multilingual/multi-dataset/xtts_v2")
DEVICE     = os.environ.get("TTS_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
BACKEND    = os.environ.get("TTS_BACKEND", "xtts_v2")
MAX_TEXT   = int(os.environ.get("TTS_MAX_TEXT", "5000"))
MAX_UPLOAD_MB = int(os.environ.get("TTS_MAX_UPLOAD_MB", "25"))
CLONE_DIR  = Path(os.environ.get("TTS_CLONE_DIR", "./data/cloned_voices"))
CLONE_DIR.mkdir(parents=True, exist_ok=True)

# =====================================================================
# Lazy model loading (so the API can boot even before weights download)
# =====================================================================
_tts: Optional[BilingualTTS] = None


def get_tts() -> BilingualTTS:
    global _tts
    if _tts is None:
        print(f"[api] loading model: {MODEL_PATH} on {DEVICE} ({BACKEND})")
        t0 = time.perf_counter()
        _tts = BilingualTTS(MODEL_PATH, device=DEVICE, backend=BACKEND)
        print(f"[api] model loaded in {time.perf_counter()-t0:.1f}s")
    return _tts


# =====================================================================
# App
# =====================================================================
app = FastAPI(
    title="Bilingual (EN+HI) TTS",
    version="0.1.0",
    description="English + Hindi + code-switched TTS with voice cloning.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================================
# Schemas
# =====================================================================
class SynthRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT,
                      description="UTF-8 text. May mix English and Hindi.")
    language: str = Field("auto", pattern="^(auto|en|hi)$")
    speaker: str = Field("default",
                         description="A name returned by /speakers")
    speed: float = Field(1.0, gt=0, le=4.0)


class CloneResponse(BaseModel):
    speaker: str
    duration_sec: float


class SpeakersResponse(BaseModel):
    speakers: list[str]
    backend: str
    device: str


# =====================================================================
# Validation helpers
# =====================================================================
def _validate_text(text: str) -> None:
    if not text or not text.strip():
        raise HTTPException(400, "text must be non-empty")
    if len(text) > MAX_TEXT:
        raise HTTPException(413, f"text exceeds max length {MAX_TEXT}")
    # Reject control chars except newline/tab
    for ch in text:
        if ord(ch) < 0x20 and ch not in "\n\t":
            raise HTTPException(400, f"control character 0x{ord(ch):02x} not allowed")


# =====================================================================
# Routes
# =====================================================================
@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/readyz")
def readyz():
    ready = _tts is not None
    return {"ready": ready, "backend": BACKEND, "device": DEVICE}


@app.get("/speakers", response_model=SpeakersResponse)
def speakers():
    tts = get_tts()
    return SpeakersResponse(
        speakers=tts.list_speakers(),
        backend=BACKEND,
        device=DEVICE,
    )


@app.post("/synthesize")
def synthesize(req: SynthRequest):
    _validate_text(req.text)
    tts = get_tts()
    if req.speaker not in tts.list_speakers():
        raise HTTPException(404, f"speaker '{req.speaker}' not found. "
                                 f"Use one of {tts.list_speakers()}")
    try:
        wav_bytes = tts.synthesize(
            text=req.text,
            language=req.language,
            speaker=req.speaker,
            speed=req.speed,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"synthesis failed: {e}")

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "Content-Disposition": 'inline; filename="tts.wav"',
            "X-Audio-Sample-Rate": str(tts.sample_rate),
            "X-Audio-Channels": "1",
            "X-Backend": BACKEND,
        },
    )


@app.post("/clone-voice", response_model=CloneResponse)
async def clone_voice(
    speaker: str = Form(..., min_length=1, max_length=64),
    reference: UploadFile = File(...),
):
    if not get_tts()._backend.supports_cloning:
        raise HTTPException(400, f"backend {BACKEND} does not support voice cloning")
    # Reject obviously bad file types
    fname = (reference.filename or "").lower()
    if not fname.endswith((".wav", ".flac", ".mp3", ".ogg", ".m4a")):
        raise HTTPException(400, "reference must be a WAV/FLAC/MP3/OGG/M4A file")

    # Stream to disk with a size cap
    tmp_path = CLONE_DIR / f"{uuid.uuid4().hex}_{Path(fname).name}"
    written = 0
    try:
        with open(tmp_path, "wb") as out:
            while True:
                chunk = await reference.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(413, f"upload exceeds {MAX_UPLOAD_MB} MB")
                out.write(chunk)
    except HTTPException:
        tmp_path.unlink(missing_ok=True)
        raise

    # Probe duration before passing to the model
    try:
        info = sf.info(str(tmp_path))
        dur = info.duration
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(400, "could not read audio metadata")

    if dur < 3.0:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(400, f"reference too short ({dur:.1f}s); use 5–15 s")

    try:
        get_tts().clone_voice(str(tmp_path), speaker)
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(400, f"voice cloning failed: {e}")

    return CloneResponse(speaker=speaker, duration_sec=dur)


# =====================================================================
# Graceful shutdown
# =====================================================================
@app.on_event("shutdown")
def _shutdown():
    global _tts
    _tts = None
    if DEVICE.startswith("cuda"):
        torch.cuda.empty_cache()
