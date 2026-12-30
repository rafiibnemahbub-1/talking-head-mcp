"""Universal remote MCP server.

Tools:
  - generate_voiceover   Kokoro TTS -> WAV in /files
  - render_hyperframes   HyperFrames CLI (HTML composition) -> MP4 in /files
  - transcribe_subtitles OpenAI Whisper (base) -> text + SRT in /files
  - run_ffmpeg           FFmpeg with an argument list (no shell) -> file in /files
  - generate_talking_avatar  MuseTalk (GPU) / SadTalker (CPU/GPU) talking
                             head: portrait + audio-or-text -> MP4 in /files

Transport: Streamable HTTP, stateless, endpoint /mcp on port 7860.
Downloads: GET /files/{filename} serves files produced by the tools,
so mobile MCP clients can download rendered MP4s/WAVs/SRTs.

Optional protection: set MCP_API_KEY in the environment (e.g. a Hugging
Face Space secret). When set, every request must send
``Authorization: Bearer <MCP_API_KEY>``. Strongly recommended on a public
Space, because these tools run real compute (TTS/render/transcription).
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path

import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse

BASE_DIR = Path(__file__).resolve().parent
FILES_DIR = Path(os.environ.get("FILES_DIR", BASE_DIR / "files")).resolve()
FILES_DIR.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("PORT", "7860"))
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "").rstrip("/")
API_KEY = os.environ.get("MCP_API_KEY", "")

mcp = FastMCP(
    "universal-mcp-server",
    stateless_http=True,
    host="0.0.0.0",
    port=PORT,
    # The server is meant to be reached through a public HTTPS hostname
    # (e.g. *.hf.space); the SDK's localhost-only DNS-rebinding guard
    # would reject those Host headers. Access control is the optional
    # MCP_API_KEY bearer token below.
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=False
    ),
)

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def safe_filename(name: str | None, default_stem: str, suffix: str) -> str:
    """Return a traversal-proof filename inside FILES_DIR."""
    raw = Path(name).name if name else f"{default_stem}-{uuid.uuid4().hex[:8]}{suffix}"
    raw = _SAFE_NAME.sub("_", raw).strip("._") or f"{default_stem}{suffix}"
    if not raw.lower().endswith(suffix.lower()):
        raw += suffix
    return raw


def result_for(path: Path, **extra) -> dict:
    rel = f"/files/{path.name}"
    out = {
        "filename": path.name,
        "download_path": rel,
        "download_url": f"{PUBLIC_BASE_URL}{rel}" if PUBLIC_BASE_URL else rel,
        "size_bytes": path.stat().st_size if path.exists() else 0,
    }
    out.update(extra)
    return out


def resolve_input(filename: str) -> Path:
    """Resolve a tool input that must already live in FILES_DIR."""
    path = (FILES_DIR / Path(filename).name).resolve()
    if path.parent != FILES_DIR or not path.is_file():
        raise FileNotFoundError(
            f"{filename!r} not found in /files. Produce it with another tool "
            "first, or pass an https:// URL where the tool allows it."
        )
    return path


# ---------------------------------------------------------------- Kokoro TTS
_kokoro_pipelines: dict = {}
_kokoro_lock = threading.Lock()


def _kokoro_pipeline(lang_code: str):
    with _kokoro_lock:
        if lang_code not in _kokoro_pipelines:
            from kokoro import KPipeline

            _kokoro_pipelines[lang_code] = KPipeline(lang_code=lang_code)
        return _kokoro_pipelines[lang_code]


def _generate_voiceover(text: str, voice: str, lang_code: str, speed: float,
                        output_filename: str | None) -> dict:
    import numpy as np
    import soundfile as sf

    pipeline = _kokoro_pipeline(lang_code)
    chunks = []
    for _graphemes, _phonemes, audio in pipeline(text, voice=voice, speed=speed):
        chunks.append(np.asarray(audio, dtype=np.float32))
    if not chunks:
        raise RuntimeError("Kokoro produced no audio for this text.")
    audio = np.concatenate(chunks)
    out = FILES_DIR / safe_filename(output_filename, "voiceover", ".wav")
    sf.write(str(out), audio, 24000)
    return result_for(out, voice=voice, lang_code=lang_code,
                      duration_seconds=round(len(audio) / 24000, 2))


@mcp.tool()
async def generate_voiceover(text: str, voice: str = "af_heart",
                             lang_code: str = "a", speed: float = 1.0,
                             output_filename: str | None = None) -> dict:
    """Generate a voiceover WAV with Kokoro TTS.

    lang_code: 'a' American English, 'b' British English, 'e' Spanish,
    'f' French, 'h' Hindi, 'i' Italian, 'j' Japanese, 'p' Portuguese,
    'z' Mandarin. Voice must match the language (e.g. af_heart, am_adam
    for 'a'; bf_emma for 'b'). Returns a /files download path.
    """
    if not text.strip():
        raise ValueError("text must not be empty")
    if len(text) > 20000:
        raise ValueError("text too long (max 20000 characters per call)")
    return await asyncio.to_thread(
        _generate_voiceover, text, voice, lang_code, speed, output_filename)


# ------------------------------------------------------------- HyperFrames
def _render_hyperframes(html: str, output_filename: str | None,
                        quality: str) -> dict:
    if shutil.which("hyperframes") is None:
        raise RuntimeError(
            "hyperframes CLI not found on PATH. Install with: "
            "npm install -g hyperframes (Node >= 22.19, FFmpeg required).")
    project = FILES_DIR / f"hf-project-{uuid.uuid4().hex[:8]}"
    project.mkdir(parents=True)
    comp = project / "index.html"
    comp.write_text(html, encoding="utf-8")
    out = FILES_DIR / safe_filename(output_filename, "hyperframes", ".mp4")
    env = dict(os.environ)
    # HyperFrames renders need roomy temp space; /tmp is tiny on some hosts.
    tmp_dir = FILES_DIR / ".tmp"
    tmp_dir.mkdir(exist_ok=True)
    env.setdefault("TMPDIR", str(tmp_dir))
    hf_cache = FILES_DIR / ".hyperframes-cache"
    hf_cache.mkdir(exist_ok=True)
    env.setdefault("HYPERFRAMES_CACHE_DIR", str(hf_cache))
    for var in ("PUPPETEER_EXECUTABLE_PATH", "CHROME_PATH", "CHROMIUM_PATH"):
        if var not in env:
            for cand in ("/usr/bin/chromium", "/usr/bin/chromium-browser",
                         "/usr/bin/google-chrome", "/opt/meta-chromium/chrome"):
                if Path(cand).exists():
                    env[var] = cand
                    break
    cmd = ["hyperframes", "render", "-c", str(comp), "-o", str(out),
           "--quality", quality]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900,
                          cwd=str(project), env=env)
    if proc.returncode != 0 or not out.is_file():
        tail = (proc.stderr or proc.stdout or "")[-3000:]
        raise RuntimeError(f"hyperframes render failed:\n{tail}")
    return result_for(out, quality=quality)


@mcp.tool()
async def render_hyperframes(html: str, output_filename: str | None = None,
                             quality: str = "draft") -> dict:
    """Render a HyperFrames HTML composition to an MP4 with the CLI.

    Pass a complete HyperFrames composition HTML document. quality is
    'draft' (fast) or 'high'. Returns a /files download path for the MP4.
    """
    if len(html) > 2_000_000:
        raise ValueError("html too large (max 2 MB)")
    if quality not in ("draft", "high"):
        raise ValueError("quality must be 'draft' or 'high'")
    return await asyncio.to_thread(
        _render_hyperframes, html, output_filename, quality)


# ------------------------------------------------------------------ Whisper
_whisper_model = None
_whisper_lock = threading.Lock()


def _whisper():
    global _whisper_model
    with _whisper_lock:
        if _whisper_model is None:
            import whisper

            _whisper_model = whisper.load_model("base")
        return _whisper_model


def _srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _download(url: str, suffix: str) -> Path:
    if not url.lower().startswith("https://"):
        raise ValueError("only https:// URLs are accepted")
    dest = FILES_DIR / f"input-{uuid.uuid4().hex[:8]}{suffix}"
    req = urllib.request.Request(url, headers={"User-Agent": "universal-mcp/1.0"})
    total = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:
        while chunk := resp.read(1 << 20):
            total += len(chunk)
            if total > 200 * 1024 * 1024:
                dest.unlink(missing_ok=True)
                raise ValueError("remote file larger than 200 MB")
            fh.write(chunk)
    return dest


def _transcribe(source: str, language: str | None,
                output_filename: str | None) -> dict:
    if source.lower().startswith("https://"):
        suffix = Path(source.split("?")[0]).suffix or ".mp3"
        media = _download(source, suffix)
    else:
        media = resolve_input(source)
    model = _whisper()
    result = model.transcribe(str(media), language=language, fp16=False)
    srt = FILES_DIR / safe_filename(output_filename, "subtitles", ".srt")
    lines = []
    for i, seg in enumerate(result.get("segments", []), 1):
        lines += [str(i),
                  f"{_srt_time(seg['start'])} --> {_srt_time(seg['end'])}",
                  seg["text"].strip(), ""]
    srt.write_text("\n".join(lines), encoding="utf-8")
    return result_for(srt, text=result.get("text", "").strip(),
                      language=result.get("language"),
                      segments=len(result.get("segments", [])))


@mcp.tool()
async def transcribe_subtitles(source: str, language: str | None = None,
                               output_filename: str | None = None) -> dict:
    """Transcribe audio/video to subtitles with OpenAI Whisper (base).

    source is either a filename already in /files (e.g. a voiceover WAV
    from generate_voiceover) or an https:// URL to a media file.
    Returns the transcript text plus a downloadable .srt in /files.
    """
    return await asyncio.to_thread(
        _transcribe, source, language, output_filename)


# ------------------------------------------------------------------- FFmpeg
_BLOCKED_FFMPEG = ("-filter_complex_script", "-filter_script", "concat:",
                   "subfile:", "crypto:", "data:")


def _run_ffmpeg(arguments: list[str], output_filename: str) -> dict:
    if not arguments or not all(isinstance(a, str) for a in arguments):
        raise ValueError("arguments must be a non-empty list of strings")
    cleaned: list[str] = []
    for arg in arguments:
        low = arg.lower()
        if any(b in low for b in _BLOCKED_FFMPEG):
            raise ValueError(f"blocked ffmpeg argument: {arg!r}")
        if ".." in arg:
            raise ValueError(f"path traversal is not allowed: {arg!r}")
        if arg.startswith("/files/"):
            # Inputs produced by other tools are referenced as /files/name.
            cleaned.append(str(resolve_input(arg[len("/files/"):])))
        elif arg.startswith("/") and not arg.startswith(("/usr/", "/dev/null")):
            raise ValueError(
                f"absolute paths are not allowed, use /files/<name>: {arg!r}")
        else:
            cleaned.append(arg)
    suffix = Path(output_filename).suffix or ".mp4"
    out = FILES_DIR / safe_filename(output_filename, "ffmpeg-out", suffix)
    cmd = ["ffmpeg", "-y", *cleaned, str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(f"ffmpeg failed:\n{(proc.stderr or '')[-3000:]}")
    return result_for(out, command=" ".join(cmd))


@mcp.tool()
async def run_ffmpeg(arguments: list[str], output_filename: str) -> dict:
    """Run FFmpeg (no shell) and save the result into /files.

    Pass arguments WITHOUT the leading 'ffmpeg', WITHOUT '-y', and
    WITHOUT the output path — output_filename is appended for you.
    Reference inputs from other tools as /files/<name>, e.g.
    arguments=["-i", "/files/voiceover.wav", "-c:a", "libmp3lame"],
    output_filename="voiceover.mp3".
    """
    return await asyncio.to_thread(_run_ffmpeg, arguments, output_filename)


# ---------------------------------------------------------- Talking avatar
# Full pipeline: portrait image (or avatar video) + audio (or text, spoken
# by Kokoro first) -> lip-synced talking-head MP4 in /files.
# Engine "auto": MuseTalk when a MuseTalk checkout is configured
# (MUSETALK_DIR) and a CUDA GPU is present; otherwise SadTalker
# (SADTALKER_DIR, bundled in the Docker image), which also runs on CPU
# (slowly). Device is auto-detected; the result reports engine + device.
SADTALKER_DIR = Path(os.environ.get("SADTALKER_DIR", "/opt/SadTalker"))
SADTALKER_PYTHON = os.environ.get(
    "SADTALKER_PYTHON", "/opt/sadtalker-venv/bin/python")
MUSETALK_DIR = Path(os.environ.get("MUSETALK_DIR", "/opt/MuseTalk"))
MUSETALK_PYTHON = os.environ.get(
    "MUSETALK_PYTHON", "/opt/musetalk-venv/bin/python")


def _device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _resolve_media(source: str, default_suffix: str) -> Path:
    if source.lower().startswith("https://"):
        suffix = Path(source.split("?")[0]).suffix or default_suffix
        return _download(source, suffix)
    return resolve_input(source)


def _newest_mp4(directory: Path) -> Path | None:
    mp4s = sorted(directory.rglob("*.mp4"), key=lambda p: p.stat().st_mtime)
    return mp4s[-1] if mp4s else None


def _run_sadtalker(image: Path, audio: Path, device: str, size: int,
                   enhancer: bool, still: bool) -> Path:
    if not (SADTALKER_DIR / "inference.py").is_file():
        raise RuntimeError(
            f"SadTalker not installed at {SADTALKER_DIR}. The Docker image "
            "bundles it; locally clone https://github.com/OpenTalker/SadTalker, "
            "run scripts/download_models.sh, and set SADTALKER_DIR / "
            "SADTALKER_PYTHON.")
    python = SADTALKER_PYTHON if Path(SADTALKER_PYTHON).exists() else "python3"
    result_dir = FILES_DIR / f"sadtalker-{uuid.uuid4().hex[:8]}"
    result_dir.mkdir(parents=True)
    cmd = [python, "inference.py", "--driven_audio", str(audio),
           "--source_image", str(image), "--result_dir", str(result_dir),
           "--size", str(size), "--preprocess", "full"]
    if still:
        cmd.append("--still")
    if enhancer:
        cmd += ["--enhancer", "gfpgan"]
    if device == "cpu":
        cmd.append("--cpu")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600,
                          cwd=str(SADTALKER_DIR))
    out = _newest_mp4(result_dir)
    if proc.returncode != 0 or out is None:
        raise RuntimeError(
            f"SadTalker failed:\n{(proc.stderr or proc.stdout or '')[-3000:]}")
    return out


def _run_musetalk(image: Path, audio: Path, device: str) -> Path:
    if not (MUSETALK_DIR / "scripts" / "inference.py").is_file():
        raise RuntimeError(
            f"MuseTalk not installed at {MUSETALK_DIR}. Clone "
            "https://github.com/TMElyralab/MuseTalk, download the v1.5 "
            "models into models/, and set MUSETALK_DIR / MUSETALK_PYTHON. "
            "MuseTalk needs a CUDA GPU for practical speed.")
    python = MUSETALK_PYTHON if Path(MUSETALK_PYTHON).exists() else "python3"
    # MuseTalk wants 16 kHz mono WAV audio.
    audio16k = FILES_DIR / f"avatar-audio-{uuid.uuid4().hex[:8]}.wav"
    subprocess.run(["ffmpeg", "-y", "-i", str(audio), "-ar", "16000",
                    "-ac", "1", str(audio16k)],
                   capture_output=True, text=True, timeout=300, check=True)
    result_dir = FILES_DIR / f"musetalk-{uuid.uuid4().hex[:8]}"
    result_dir.mkdir(parents=True)
    config = result_dir / "task.yaml"
    config.write_text(
        "task_0:\n"
        f'  video_path: "{image}"\n'
        f'  audio_path: "{audio16k}"\n'
        "  bbox_shift: 0\n", encoding="utf-8")
    cmd = [python, "-m", "scripts.inference",
           "--inference_config", str(config),
           "--result_dir", str(result_dir),
           "--unet_model_path", "models/musetalkV15/unet.pth",
           "--unet_config", "models/musetalkV15/musetalk.json",
           "--version", "v15"]
    if device == "cuda":
        cmd.append("--use_float16")
    env = dict(os.environ, PYTHONPATH=str(MUSETALK_DIR))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600,
                          cwd=str(MUSETALK_DIR), env=env)
    out = _newest_mp4(result_dir)
    if proc.returncode != 0 or out is None:
        raise RuntimeError(
            f"MuseTalk failed:\n{(proc.stderr or proc.stdout or '')[-3000:]}")
    return out


def _generate_talking_avatar(image_source: str, audio_source: str | None,
                             text: str | None, voice: str, lang_code: str,
                             engine: str, size: int, enhancer: bool,
                             still: bool,
                             output_filename: str | None) -> dict:
    image = _resolve_media(image_source, ".png")
    if text:
        spoken = _generate_voiceover(text, voice, lang_code, 1.0, None)
        audio = FILES_DIR / spoken["filename"]
    elif audio_source:
        audio = _resolve_media(audio_source, ".wav")
    else:
        raise ValueError("pass either audio_source or text")
    device = _device()
    chosen = engine
    if chosen == "auto":
        musetalk_ready = (MUSETALK_DIR / "scripts" / "inference.py").is_file()
        chosen = "musetalk" if (device == "cuda" and musetalk_ready) \
            else "sadtalker"
    if chosen == "musetalk":
        produced = _run_musetalk(image, audio, device)
    elif chosen == "sadtalker":
        produced = _run_sadtalker(image, audio, device, size, enhancer, still)
    else:
        raise ValueError("engine must be 'auto', 'musetalk' or 'sadtalker'")
    out = FILES_DIR / safe_filename(output_filename, "talking-avatar", ".mp4")
    shutil.copyfile(produced, out)
    return result_for(out, engine=chosen, device=device,
                      audio_filename=audio.name)


@mcp.tool()
async def generate_talking_avatar(
        image_source: str, audio_source: str | None = None,
        text: str | None = None, voice: str = "af_heart",
        lang_code: str = "a", engine: str = "auto", size: int = 256,
        enhancer: bool = False, still: bool = True,
        output_filename: str | None = None) -> dict:
    """Make a talking-head avatar video (lip-synced MP4) from a portrait.

    image_source: portrait photo (or avatar video for MuseTalk) — a
    filename in /files (see POST /upload) or an https:// URL.
    Speech: pass audio_source (/files name or https URL), OR pass text
    and it is spoken first with Kokoro TTS (voice/lang_code as in
    generate_voiceover) — full text->voice->avatar pipeline in one call.
    engine: 'auto' (MuseTalk on CUDA GPU when installed, else SadTalker),
    'musetalk', or 'sadtalker'. SadTalker also runs on CPU, slowly;
    size 256 (fast) or 512, enhancer=True adds GFPGAN face enhancement.
    Returns a /files download path for the MP4.
    """
    if size not in (256, 512):
        raise ValueError("size must be 256 or 512")
    return await asyncio.to_thread(
        _generate_talking_avatar, image_source, audio_source, text, voice,
        lang_code, engine, size, enhancer, still, output_filename)


# ------------------------------------------------------------ HTTP download
@mcp.custom_route("/files/{filename}", methods=["GET"])
async def download_file(request: Request):
    name = Path(request.path_params["filename"]).name
    path = (FILES_DIR / name).resolve()
    if path.parent != FILES_DIR or not path.is_file():
        return JSONResponse({"error": "file not found"}, status_code=404)
    return FileResponse(path, filename=name)


@mcp.custom_route("/upload", methods=["POST"])
async def upload_file(request: Request):
    """Upload an input file (portrait/audio) into /files for the tools.

    Multipart form field 'file'. Returns the stored filename, which can
    then be passed to generate_talking_avatar / transcribe_subtitles.
    """
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse(
            {"error": "multipart form field 'file' is required"},
            status_code=400)
    suffix = Path(upload.filename or "upload.bin").suffix or ".bin"
    dest = FILES_DIR / safe_filename(upload.filename, "upload", suffix)
    total = 0
    with open(dest, "wb") as fh:
        while chunk := await upload.read(1 << 20):
            total += len(chunk)
            if total > 200 * 1024 * 1024:
                dest.unlink(missing_ok=True)
                return JSONResponse({"error": "file larger than 200 MB"},
                                    status_code=413)
            fh.write(chunk)
    return JSONResponse(result_for(dest))


@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request):
    return JSONResponse({
        "status": "ok",
        "service": "universal-mcp-server",
        "mcp_endpoint": "/mcp",
        "tools": ["generate_voiceover", "render_hyperframes",
                  "transcribe_subtitles", "run_ffmpeg",
                  "generate_talking_avatar"],
        "device": _device(),
        "sadtalker_installed": (SADTALKER_DIR / "inference.py").is_file(),
        "musetalk_installed": (MUSETALK_DIR / "scripts" / "inference.py").is_file(),
        "auth_required": bool(API_KEY),
        "time": int(time.time()),
    })


class BearerAuth(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if API_KEY and request.url.path != "/health":
            if request.headers.get("authorization") != f"Bearer {API_KEY}":
                return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)


app = mcp.streamable_http_app()
app.add_middleware(BearerAuth)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
