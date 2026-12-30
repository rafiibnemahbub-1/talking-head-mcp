# Universal remote MCP server — Hugging Face Docker Space (port 7860)
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    FILES_DIR=/app/files \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_XET=1 \
    XDG_CACHE_HOME=/app/.cache \
    PUPPETEER_EXECUTABLE_PATH=/usr/bin/chromium \
    CHROME_PATH=/usr/bin/chromium \
    CHROMIUM_PATH=/usr/bin/chromium \
    PUPPETEER_SKIP_DOWNLOAD=true

# System deps: ffmpeg (run_ffmpeg + HyperFrames), Node.js 22 + npm
# (HyperFrames CLI needs Node >= 22.19), Chromium (HyperFrames render),
# espeak-ng (Kokoro phonemes), git (some pip packages), curl/ca-certs.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg espeak-ng git curl ca-certificates gnupg \
        chromium fonts-liberation fonts-noto-core \
    && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# HyperFrames CLI
RUN npm install -g hyperframes && hyperframes --version || true

WORKDIR /app

COPY requirements.txt .
# CPU-only torch first: avoids multi-GB CUDA wheels on a free CPU Space.
RUN pip install --no-cache-dir "torch>=2.4,<2.9" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# SadTalker talking-head engine in its OWN venv (its dependency pins are
# old and must not break Kokoro/Whisper). Best-effort: if this layer
# fails, the other four tools still work and /health reports
# sadtalker_installed=false. MuseTalk is not bundled (needs a CUDA GPU
# + ~3.4 GB weights); mount a checkout at /opt/MuseTalk on GPU hosts.
ENV SADTALKER_DIR=/opt/SadTalker \
    SADTALKER_PYTHON=/opt/sadtalker-venv/bin/python \
    MUSETALK_DIR=/opt/MuseTalk \
    MUSETALK_PYTHON=/opt/musetalk-venv/bin/python
RUN git clone --depth 1 https://github.com/OpenTalker/SadTalker /opt/SadTalker \
    && python -m venv /opt/sadtalker-venv \
    && /opt/sadtalker-venv/bin/pip install --no-cache-dir torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cpu \
    && /opt/sadtalker-venv/bin/pip install --no-cache-dir -r /opt/SadTalker/requirements.txt \
    && cd /opt/SadTalker && bash scripts/download_models.sh \
    || echo "WARN: SadTalker install failed; avatar tool will report it"

# Body-movement engines: code only, NO weights (MimicMotion checkpoint +
# SVD base and Wan2.1 I2V 14B are multi-GB and need a GPU host). Mount
# weights at /opt/MimicMotion/models and /opt/Wan2.1/Wan2.1-I2V-14B-480P
# (or set the env vars); /health reports readiness. Best-effort clones.
ENV MIMICMOTION_DIR=/opt/MimicMotion \
    MIMICMOTION_PYTHON=/opt/mimicmotion-venv/bin/python \
    WAN_DIR=/opt/Wan2.1 \
    WAN_PYTHON=/opt/wan-venv/bin/python \
    WAN_CKPT_DIR=/opt/Wan2.1/Wan2.1-I2V-14B-480P
RUN git clone --depth 1 https://github.com/Tencent/MimicMotion /opt/MimicMotion \
    || echo "WARN: MimicMotion clone failed; body-movement tool will report it"
RUN git clone --depth 1 https://github.com/Wan-Video/Wan2.1 /opt/Wan2.1 \
    || echo "WARN: Wan2.1 clone failed; body-movement tool will report it"

COPY server.py .
COPY tests/ tests/

# Hugging Face Spaces run containers as user 1000; make /app writable.
RUN useradd -m -u 1000 user \
    && mkdir -p /app/files /app/.cache \
    && chown -R user:user /app
USER user

# Pre-download Whisper base (~140 MB) so the first transcription is fast.
# Kokoro weights download on first voiceover call.
RUN python -c "import whisper; whisper.load_model('base')" || true

EXPOSE 7860
CMD ["python", "server.py"]
