# =====================================================================
# Dockerfile for the bilingual (EN+HI) TTS service
# Multi-stage: builder (compiles heavy wheels) + runtime (smaller image)
# =====================================================================

# ---------- Stage 1: builder ----------------------------------------
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-venv python3-pip \
        git ffmpeg espeak-ng sox libsndfile1 \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3.10 /usr/local/bin/python && \
    ln -s /usr/bin/python3.10 /usr/local/bin/python3

# Install Python deps into a virtualenv we will copy in stage 2
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build
COPY requirements.txt .
RUN pip install --upgrade pip wheel setuptools && \
    pip install torch==2.2.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121 && \
    pip install -r requirements.txt

# ---------- Stage 2: runtime ----------------------------------------
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 libpython3.10 \
        ffmpeg espeak-ng sox libsndfile1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy the venv from the builder
COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY . /app/

# Default environment — override at runtime
ENV TTS_MODEL_PATH=tts_models/multilingual/multi-dataset/xtts_v2 \
    TTS_DEVICE=cuda \
    TTS_BACKEND=xtts_v2 \
    TTS_MAX_TEXT=5000 \
    TTS_MAX_UPLOAD_MB=25

EXPOSE 8000

# Healthcheck hits /healthz; model is lazy-loaded on first /synthesize
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request,sys; \
        sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz',timeout=3).status==200 else 1)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
