"""Universal remote MCP server.

Tools:
  - generate_voiceover   Kokoro TTS / edge-tts Bangla (bn-BD) -> WAV
  - create_video_from_images  Uploaded/URL images -> Ken Burns zoom/pan
                             + crossfade + captions + audio -> MP4
  - render_hyperframes   HyperFrames CLI (HTML composition) -> MP4 in /files
  - transcribe_subtitles OpenAI Whisper (base) -> text + SRT in /files
  - run_ffmpeg           FFmpeg with an argument list (no shell) -> file in /files
  - generate_talking_avatar  MuseTalk (GPU) / SadTalker (CPU/GPU) talking
                             head: portrait + audio-or-text -> MP4 in /files
  - generate_body_movement   Full-body movement: MimicMotion (photo +
                             pose/driving video) or Wan2.1 I2V (photo +
                             prompt) -> MP4 in /files. GPU-only in
                             practice; see the tool docstring for limits.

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


BANGLA_VOICES = {
    "bn-BD-NabanitaNeural": "bn-BD-NabanitaNeural",  # female, Bangladesh
    "bn-BD-PradeepNeural": "bn-BD-PradeepNeural",    # male, Bangladesh
    "bn-IN-TanishaaNeural": "bn-IN-TanishaaNeural",  # female, India
    "bn-IN-BashkarNeural": "bn-IN-BashkarNeural",    # male, India
    "nabanita": "bn-BD-NabanitaNeural",
    "pradeep": "bn-BD-PradeepNeural",
    "female": "bn-BD-NabanitaNeural",
    "male": "bn-BD-PradeepNeural",
}
_BANGLA_RE = re.compile(r"[\u0980-\u09FF]")


def _is_bangla(text: str, voice: str, lang_code: str,
               language: str | None) -> bool:
    if language and language.lower().startswith(("bn", "bangla", "bengali")):
        return True
    if lang_code and lang_code.lower().startswith(("bn", "bangla", "bengali")):
        return True
    if voice in BANGLA_VOICES or voice.lower().startswith("bn-"):
        return True
    # Auto-detect: any Bangla script in the text (Kokoro cannot speak it)
    return bool(_BANGLA_RE.search(text))


def _generate_voiceover_edge(text: str, voice: str, speed: float,
                             output_filename: str | None) -> dict:
    """Bangla (and any edge-tts voice) via free Microsoft neural TTS."""
    import edge_tts

    edge_voice = BANGLA_VOICES.get(voice, voice)
    if edge_voice in ("af_heart", "am_adam", "bf_emma"):
        edge_voice = "bn-BD-NabanitaNeural"
    rate = f"{int(round((speed - 1.0) * 100)):+d}%"
    mp3 = FILES_DIR / f"edge-{uuid.uuid4().hex[:8]}.mp3"

    proxy = (os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
             or os.environ.get("http_proxy") or None)

    async def _speak() -> None:
        cafile = os.environ.get("SSL_CERT_FILE")
        if cafile and Path(cafile).exists():
            # edge-tts hardcodes a certifi SSL context, ignoring
            # SSL_CERT_FILE (breaks behind TLS-intercepting proxies).
            import ssl

            import edge_tts.communicate as _comm

            _comm.SSL_CTX = ssl.create_default_context(cafile=cafile)
        await edge_tts.Communicate(
            text, edge_voice, rate=rate, proxy=proxy).save(str(mp3))

    asyncio.run(_speak())
    if not mp3.is_file() or mp3.stat().st_size == 0:
        raise RuntimeError("edge-tts produced no audio (network/voice?)")
    out = FILES_DIR / safe_filename(output_filename, "voiceover-bangla", ".wav")
    proc = subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp3), "-ar", "24000", "-ac", "1", str(out)],
        capture_output=True, text=True, timeout=300)
    mp3.unlink(missing_ok=True)
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(f"ffmpeg wav conversion failed:\n{(proc.stderr or '')[-2000:]}")
    dur = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(out)], capture_output=True, text=True)
    try:
        seconds = round(float(dur.stdout.strip()), 2)
    except ValueError:
        seconds = None
    return result_for(out, voice=edge_voice, lang_code="bn",
                      language="bn-BD", engine="edge-tts",
                      duration_seconds=seconds)


def _generate_voiceover(text: str, voice: str, lang_code: str, speed: float,
                        output_filename: str | None,
                        language: str | None = None,
                        engine: str = "auto") -> dict:
    if engine == "edge-tts" or (engine == "auto"
                                and _is_bangla(text, voice, lang_code, language)):
        return _generate_voiceover_edge(text, voice, speed, output_filename)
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
    return result_for(out, voice=voice, lang_code=lang_code, engine="kokoro",
                      duration_seconds=round(len(audio) / 24000, 2))


@mcp.tool()
async def generate_voiceover(text: str, voice: str = "af_heart",
                             lang_code: str = "a", speed: float = 1.0,
                             output_filename: str | None = None,
                             language: str | None = None,
                             engine: str = "auto") -> dict:
    """Generate a voiceover WAV. Bangla IS supported.

    Bangla: pass Bangla text (auto-detected), or language='bn-BD', or
    lang_code='bn'. Uses free edge-tts neural voices:
    'bn-BD-NabanitaNeural' (female, default), 'bn-BD-PradeepNeural'
    (male), 'bn-IN-TanishaaNeural', 'bn-IN-BashkarNeural'
    (aliases: nabanita/pradeep/female/male).
    Other languages use Kokoro: lang_code 'a' American English,
    'b' British, 'e' Spanish, 'f' French, 'h' Hindi, 'i' Italian,
    'j' Japanese, 'p' Portuguese, 'z' Mandarin; voice must match
    (e.g. af_heart for 'a'). engine: 'auto'|'kokoro'|'edge-tts'.
    Returns a /files download path.
    """
    if not text.strip():
        raise ValueError("text must not be empty")
    if len(text) > 20000:
        raise ValueError("text too long (max 20000 characters per call)")
    if engine not in ("auto", "kokoro", "edge-tts"):
        raise ValueError("engine must be 'auto', 'kokoro' or 'edge-tts'")
    return await asyncio.to_thread(
        _generate_voiceover, text, voice, lang_code, speed, output_filename,
        language, engine)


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


# ---------------------------------------------------------- Body movement
# Full-body movement, two free/open-source engines:
#   mimicmotion  Tencent MimicMotion: reference photo + pose/driving video
#                -> the person in the photo performs that movement.
#                Upstream validated on NVIDIA GPUs; 72-frame model needs
#                ~16 GB VRAM (16-frame U-Net min ~8 GB, VAE decode wants
#                16 GB). Not practical on CPU.
#   wan_i2v      Wan2.1 image-to-video 14B: photo + text prompt describing
#                the movement -> short clip (81 frames, ~5 s). 480P peak
#                ~16-18 GB VRAM, 720P ~24 GB. Not practical on CPU.
# Neither engine's weights are bundled in the Docker image (multi-GB);
# mount checkouts + weights and point the env vars at them. Device is
# auto-detected; without a CUDA GPU the tool fails with an honest error
# instead of pretending (set BODY_MOVEMENT_ALLOW_CPU=1 to attempt anyway).
MIMICMOTION_DIR = Path(os.environ.get("MIMICMOTION_DIR", "/opt/MimicMotion"))
MIMICMOTION_PYTHON = os.environ.get(
    "MIMICMOTION_PYTHON", "/opt/mimicmotion-venv/bin/python")
MIMICMOTION_CKPT = os.environ.get(
    "MIMICMOTION_CKPT", "models/MimicMotion_1-1.pth")
MIMICMOTION_BASE_MODEL = os.environ.get(
    "MIMICMOTION_BASE_MODEL",
    "stabilityai/stable-video-diffusion-img2vid-xt-1-1")
WAN_DIR = Path(os.environ.get("WAN_DIR", "/opt/Wan2.1"))
WAN_PYTHON = os.environ.get("WAN_PYTHON", "/opt/wan-venv/bin/python")
WAN_CKPT_DIR = Path(os.environ.get(
    "WAN_CKPT_DIR", "/opt/Wan2.1/Wan2.1-I2V-14B-480P"))
BODY_MOVEMENT_ALLOW_CPU = os.environ.get(
    "BODY_MOVEMENT_ALLOW_CPU", "").lower() in ("1", "true", "yes")


def _mimicmotion_ready() -> bool:
    ckpt = Path(MIMICMOTION_CKPT)
    if not ckpt.is_absolute():
        ckpt = MIMICMOTION_DIR / ckpt
    return (MIMICMOTION_DIR / "inference.py").is_file() and ckpt.is_file()


def _wan_ready() -> bool:
    return ((WAN_DIR / "generate.py").is_file()
            and WAN_CKPT_DIR.is_dir()
            and any(WAN_CKPT_DIR.iterdir()))


def _require_gpu(engine: str, device: str, vram_note: str) -> None:
    if device != "cuda" and not BODY_MOVEMENT_ALLOW_CPU:
        raise RuntimeError(
            f"{engine} needs an NVIDIA CUDA GPU ({vram_note}); this host "
            "reports CPU only, so body movement cannot run here. Run the "
            "server on a GPU host with the engine weights mounted, or set "
            "BODY_MOVEMENT_ALLOW_CPU=1 to attempt a CPU run anyway "
            "(upstream does not validate CPU; expect hours or failure).")


def _run_mimicmotion(image: Path, pose_video: Path, num_frames: int,
                     resolution: int, fps: int, steps: int, seed: int,
                     guidance_scale: float) -> Path:
    if not _mimicmotion_ready():
        raise RuntimeError(
            f"MimicMotion not installed at {MIMICMOTION_DIR} (needs "
            "inference.py plus checkpoint "
            f"{MIMICMOTION_CKPT}). Clone "
            "https://github.com/Tencent/MimicMotion, create its conda/venv "
            "environment, download DWPose models + MimicMotion_1-1.pth "
            "into models/, and set MIMICMOTION_DIR / MIMICMOTION_PYTHON.")
    python = MIMICMOTION_PYTHON if Path(MIMICMOTION_PYTHON).exists() \
        else "python3"
    work = FILES_DIR / f"mimicmotion-{uuid.uuid4().hex[:8]}"
    work.mkdir(parents=True)
    config = work / "task.yaml"
    config.write_text(
        f'base_model_path: "{MIMICMOTION_BASE_MODEL}"\n'
        f'ckpt_path: "{MIMICMOTION_CKPT}"\n'
        "test_case:\n"
        f'  - ref_video_path: "{pose_video}"\n'
        f'    ref_image_path: "{image}"\n'
        f"    num_frames: {num_frames}\n"
        f"    resolution: {resolution}\n"
        "    frames_overlap: 6\n"
        f"    num_inference_steps: {steps}\n"
        "    noise_aug_strength: 0\n"
        f"    guidance_scale: {guidance_scale}\n"
        "    sample_stride: 2\n"
        f"    fps: {fps}\n"
        f"    seed: {seed}\n", encoding="utf-8")
    env = dict(os.environ)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")
    proc = subprocess.run(
        [python, "inference.py", "--inference_config", str(config),
         "--output_dir", str(work)],
        capture_output=True, text=True, timeout=7200,
        cwd=str(MIMICMOTION_DIR), env=env)
    out = _newest_mp4(work)
    if proc.returncode != 0 or out is None:
        raise RuntimeError(
            f"MimicMotion failed:\n{(proc.stderr or proc.stdout or '')[-3000:]}")
    return out


def _run_wan_i2v(image: Path, prompt: str, size: str, frame_num: int,
                 sample_steps: int, seed: int) -> Path:
    if not _wan_ready():
        raise RuntimeError(
            f"Wan2.1 I2V not installed (needs {WAN_DIR}/generate.py plus "
            f"weights in {WAN_CKPT_DIR}). Clone "
            "https://github.com/Wan-Video/Wan2.1, download "
            "Wan-AI/Wan2.1-I2V-14B-480P (or -720P) weights, and set "
            "WAN_DIR / WAN_PYTHON / WAN_CKPT_DIR.")
    python = WAN_PYTHON if Path(WAN_PYTHON).exists() else "python3"
    out = FILES_DIR / f"wan-{uuid.uuid4().hex[:8]}.mp4"
    cmd = [python, "generate.py", "--task", "i2v-14B", "--size", size,
           "--ckpt_dir", str(WAN_CKPT_DIR), "--image", str(image),
           "--prompt", prompt, "--frame_num", str(frame_num),
           "--sample_steps", str(sample_steps), "--base_seed", str(seed),
           "--offload_model", "True", "--t5_cpu",
           "--save_file", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200,
                          cwd=str(WAN_DIR))
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(
            f"Wan I2V failed:\n{(proc.stderr or proc.stdout or '')[-3000:]}")
    return out


def _generate_body_movement(image_source: str, pose_video_source: str | None,
                            prompt: str | None, engine: str,
                            num_frames: int, resolution: int, fps: int,
                            steps: int, seed: int, guidance_scale: float,
                            size: str,
                            output_filename: str | None) -> dict:
    if not pose_video_source and not prompt:
        raise ValueError(
            "pass pose_video_source (MimicMotion: copy this movement) "
            "and/or prompt (Wan I2V: describe the movement)")
    image = _resolve_media(image_source, ".png")
    device = _device()
    chosen = engine
    if chosen == "auto":
        if pose_video_source and _mimicmotion_ready():
            chosen = "mimicmotion"
        elif prompt and _wan_ready():
            chosen = "wan_i2v"
        elif pose_video_source:
            chosen = "mimicmotion"
        else:
            chosen = "wan_i2v"
    if chosen == "mimicmotion":
        if not pose_video_source:
            raise ValueError(
                "mimicmotion needs pose_video_source: a video of the "
                "movement to copy (full body visible works best)")
        _require_gpu("MimicMotion", device,
                     "~16 GB VRAM for the 72-frame model")
        pose_video = _resolve_media(pose_video_source, ".mp4")
        produced = _run_mimicmotion(image, pose_video, num_frames,
                                    resolution, fps, steps, seed,
                                    guidance_scale)
    elif chosen == "wan_i2v":
        if not prompt:
            raise ValueError(
                "wan_i2v needs prompt: describe the body movement, "
                "e.g. 'the man walks forward and waves'")
        _require_gpu("Wan2.1 I2V 14B", device,
                     "~16-18 GB VRAM at 480P, ~24 GB at 720P")
        produced = _run_wan_i2v(image, prompt, size, num_frames, steps, seed)
    else:
        raise ValueError("engine must be 'auto', 'mimicmotion' or 'wan_i2v'")
    out = FILES_DIR / safe_filename(output_filename, "body-movement", ".mp4")
    shutil.copyfile(produced, out)
    return result_for(out, engine=chosen, device=device)


@mcp.tool()
async def generate_body_movement(
        image_source: str, pose_video_source: str | None = None,
        prompt: str | None = None, engine: str = "auto",
        num_frames: int = 72, resolution: int = 576, fps: int = 15,
        steps: int = 25, seed: int = 42, guidance_scale: float = 2.0,
        size: str = "832*480",
        output_filename: str | None = None) -> dict:
    """Animate full-body movement from a photo. GPU required in practice.

    Two free/open-source engines (weights not bundled; mount them and set
    the MIMICMOTION_* / WAN_* env vars — /health reports readiness):
    - 'mimicmotion': photo + pose_video_source (a video of someone doing
      the movement) -> the person in the photo copies it. Best for exact
      walking/dancing/action. Needs ~16 GB VRAM (72 frames, 576x1024).
    - 'wan_i2v': photo + prompt describing the movement -> short AI clip
      (~81 frames / 5 s at size '832*480'; '1280*720' needs 720P weights
      and ~24 GB VRAM). Movement is invented by the model, not copied,
      and face/identity can drift.
    engine 'auto' picks MimicMotion when a pose video is given and it is
    installed, else Wan I2V when a prompt is given and it is installed.
    On a CPU-only host this returns an honest error (no fake movement);
    it does not make long movies in one call — stitch clips with
    run_ffmpeg. image/pose sources: /files filename or https:// URL.
    Returns a /files download path for the MP4.
    """
    if engine not in ("auto", "mimicmotion", "wan_i2v"):
        raise ValueError("engine must be 'auto', 'mimicmotion' or 'wan_i2v'")
    if not 16 <= num_frames <= 241:
        raise ValueError("num_frames must be between 16 and 241")
    if resolution not in (384, 512, 576, 768):
        raise ValueError("resolution must be 384, 512, 576 or 768")
    if not re.fullmatch(r"\d{3,4}\*\d{3,4}", size):
        raise ValueError("size must look like '832*480' or '1280*720'")
    return await asyncio.to_thread(
        _generate_body_movement, image_source, pose_video_source, prompt,
        engine, num_frames, resolution, fps, steps, seed, guidance_scale,
        size, output_filename)


# ------------------------------------------- Images -> animated video
def _caption_font() -> str | None:
    for cand in (
            "/usr/share/fonts/truetype/noto/NotoSansBengali-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSerifBengali-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(cand).exists():
            return cand
    return None


def _media_duration(path: Path) -> float | None:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return None


def _create_video_from_images(images: list[str], seconds_per_image: float,
                              width: int, height: int, fps: int,
                              transition_seconds: float, zoom: bool,
                              captions: list[str] | None,
                              audio_source: str | None,
                              voiceover_text: str | None, voice: str,
                              output_filename: str | None) -> dict:
    import textwrap

    paths = [_resolve_media(src, ".png") for src in images]
    audio: Path | None = None
    if voiceover_text:
        spoken = _generate_voiceover(voiceover_text, voice, "bn", 1.0, None)
        audio = FILES_DIR / spoken["filename"]
        total_audio = _media_duration(audio)
        if total_audio:  # fit scenes to the narration
            seconds_per_image = max(
                seconds_per_image,
                (total_audio + transition_seconds * (len(paths) - 1))
                / len(paths))
    elif audio_source:
        audio = _resolve_media(audio_source, ".mp3")

    dur = seconds_per_image
    frames = max(1, int(round(dur * fps)))
    cmd: list[str] = ["ffmpeg", "-y"]
    for p in paths:
        cmd += ["-loop", "1", "-framerate", str(fps), "-t", f"{dur:.3f}",
                "-i", str(p)]
    if audio:
        cmd += ["-i", str(audio)]

    filters: list[str] = []
    font = _caption_font()
    for i in range(len(paths)):
        # Cover-crop at 2x, then Ken Burns zoom (alternate in/out).
        chain = (f"[{i}:v]scale={width * 2}:{height * 2}:"
                 f"force_original_aspect_ratio=increase,"
                 f"crop={width * 2}:{height * 2}")
        if zoom:
            if i % 2 == 0:
                z = f"1+0.18*on/{frames}"
            else:
                z = f"1.18-0.18*on/{frames}"
            chain += (f",zoompan=z='{z}':x='iw/2-(iw/zoom/2)':"
                      f"y='ih/2-(ih/zoom/2)':d=1:s={width}x{height}:fps={fps}")
        else:
            chain += f",scale={width}:{height}"
        chain += f",setsar=1,format=yuv420p"
        caption = captions[i].strip() if captions and i < len(captions) else ""
        if caption:
            wrapped = "\n".join(textwrap.wrap(caption, width=30) or [caption])
            cap_file = FILES_DIR / f"caption-{uuid.uuid4().hex[:8]}.txt"
            cap_file.write_text(wrapped, encoding="utf-8")
            font_arg = f"fontfile={font}:" if font else ""
            chain += (f",drawtext={font_arg}textfile={cap_file}:text_shaping=1:"
                      f"fontsize={max(28, width // 24)}:fontcolor=white:"
                      f"box=1:boxcolor=black@0.55:boxborderw=18:"
                      f"line_spacing=10:x=(w-text_w)/2:y=h*0.80")
        chain += f"[v{i}]"
        filters.append(chain)

    total = dur * len(paths) - transition_seconds * (len(paths) - 1)
    if len(paths) == 1:
        filters.append("[v0]null[vout]")
    elif transition_seconds > 0:
        prev, offset = "v0", dur - transition_seconds
        for i in range(1, len(paths)):
            label = "vout" if i == len(paths) - 1 else f"x{i}"
            filters.append(
                f"[{prev}][v{i}]xfade=transition=fade:"
                f"duration={transition_seconds:.3f}:offset={offset:.3f}[{label}]")
            prev, offset = label, offset + dur - transition_seconds
    else:
        joined = "".join(f"[v{i}]" for i in range(len(paths)))
        filters.append(f"{joined}concat=n={len(paths)}:v=1:a=0[vout]")

    out = FILES_DIR / safe_filename(output_filename, "images-video", ".mp4")
    cmd += ["-filter_complex", ";".join(filters), "-map", "[vout]"]
    if audio:
        cmd += ["-map", f"{len(paths)}:a", "-c:a", "aac", "-b:a", "160k",
                "-af", f"apad,atrim=0:{total:.3f}"]
    cmd += ["-t", f"{total:.3f}", "-r", str(fps), "-c:v", "libx264",
            "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0 or not out.is_file():
        raise RuntimeError(
            f"image video stitching failed:\n{(proc.stderr or '')[-3000:]}")
    return result_for(out, images=len(paths), width=width, height=height,
                      duration_seconds=round(_media_duration(out) or total, 2),
                      audio=bool(audio), captions=bool(captions))


@mcp.tool()
async def create_video_from_images(
        images: list[str], seconds_per_image: float = 5.0,
        width: int = 1080, height: int = 1920, fps: int = 30,
        transition_seconds: float = 0.7, zoom: bool = True,
        captions: list[str] | None = None,
        audio_source: str | None = None,
        voiceover_text: str | None = None, voice: str = "bn-BD-NabanitaNeural",
        output_filename: str | None = None) -> dict:
    """Animate and stitch images into one MP4 (Ken Burns + crossfade).

    images: 1-30 items, each a /files filename (upload first via
    POST /upload) or a public https:// image URL — e.g. 4 scenes at
    seconds_per_image=15 gives a ~60s vertical video.
    captions: optional per-image text burned in (Bangla supported,
    Noto Sans Bengali font). Sound: pass audio_source (/files name or
    https URL) OR voiceover_text — Bangla text is spoken automatically
    with a bn-BD neural voice and scenes stretch to fit the narration.
    Default 1080x1920 (vertical); use 1920x1080 for landscape.
    Returns a /files download path for the MP4.
    """
    if not 1 <= len(images) <= 30:
        raise ValueError("images must contain 1-30 items")
    if not 1 <= seconds_per_image <= 60:
        raise ValueError("seconds_per_image must be 1-60")
    if width % 2 or height % 2 or not (240 <= width <= 3840) \
            or not (240 <= height <= 3840):
        raise ValueError("width/height must be even, 240-3840")
    if not 0 <= transition_seconds < seconds_per_image:
        raise ValueError("transition_seconds must be < seconds_per_image")
    return await asyncio.to_thread(
        _create_video_from_images, images, seconds_per_image, width, height,
        fps, transition_seconds, zoom, captions, audio_source,
        voiceover_text, voice, output_filename)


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
        "tools": ["generate_voiceover", "create_video_from_images",
                  "render_hyperframes",
                  "transcribe_subtitles", "run_ffmpeg",
                  "generate_talking_avatar", "generate_body_movement"],
        "bangla_tts": True,
        "bangla_voices": ["bn-BD-NabanitaNeural", "bn-BD-PradeepNeural",
                          "bn-IN-TanishaaNeural", "bn-IN-BashkarNeural"],
        "device": _device(),
        "sadtalker_installed": (SADTALKER_DIR / "inference.py").is_file(),
        "musetalk_installed": (MUSETALK_DIR / "scripts" / "inference.py").is_file(),
        "mimicmotion_installed": _mimicmotion_ready(),
        "wan_i2v_installed": _wan_ready(),
        "body_movement_requires_gpu": not BODY_MOVEMENT_ALLOW_CPU,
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
