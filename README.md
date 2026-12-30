---
title: Universal MCP Server
emoji: 🛠️
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# Universal Remote MCP Server

One remote MCP endpoint wrapping seven media tools, built with Python
FastMCP (`stateless_http=True`, Streamable HTTP) on port **7860**:

| Tool | What it does | Output |
|---|---|---|
| `generate_voiceover` | Kokoro TTS + **Bangla** edge-tts (`bn-BD-NabanitaNeural`/`bn-BD-PradeepNeural`, auto-detected from Bangla text) | `.wav` in `/files` |
| `create_video_from_images` | Images (`/files` upload or https URL) → Ken Burns zoom/pan, crossfade, burned Bangla captions, audio or Bangla voiceover text | `.mp4` in `/files` |
| `render_hyperframes` | HyperFrames CLI renders an HTML composition | `.mp4` in `/files` |
| `transcribe_subtitles` | OpenAI Whisper **base** transcription | text + `.srt` in `/files` |
| `run_ffmpeg` | FFmpeg with an argument list (no shell) | any file in `/files` |
| `generate_talking_avatar` | Talking-head avatar: portrait + audio **or text** (Kokoro speaks it first). Engine `auto`: MuseTalk on a CUDA GPU when installed, otherwise SadTalker (bundled in the Docker image, CPU or GPU) | lip-synced `.mp4` in `/files` |
| `generate_body_movement` | Full-body movement from a photo. Engine `auto`: MimicMotion (photo + pose/driving video, copies the movement) or Wan2.1 I2V (photo + prompt, invents the movement) | `.mp4` in `/files` |

Plus `GET /files/{filename}` so mobile MCP clients can download the
rendered MP4/WAV/SRT, `POST /upload` (multipart `file`) to put a
portrait/audio into `/files` for the tools, and `GET /health`
(reports device CPU/GPU and which avatar engines are installed).

Body movement (GPU host only — see honest limits):

```json
{"image_source": "full-body.png", "pose_video_source": "walking.mp4", "engine": "mimicmotion"}
{"image_source": "full-body.png", "prompt": "the man walks forward and waves", "engine": "wan_i2v"}
```

Talking-avatar pipeline in one call:

```json
{
  "image_source": "portrait.png",
  "text": "Hello, I am your avatar.",
  "engine": "auto"
}
```

`image_source`/`audio_source` accept a `/files` filename or an
`https://` URL. SadTalker on a free CPU Space is slow (minutes per
short clip); MuseTalk needs a GPU Space plus a MuseTalk checkout
mounted at `/opt/MuseTalk` (not bundled — ~3.4 GB weights).

## Connect

MCP endpoint (Streamable HTTP):

```
https://<username>-<space>.hf.space/mcp
```

Example — Claude Code:

```bash
claude mcp add --transport http universal https://<username>-<space>.hf.space/mcp
```

Downloads: `https://<username>-<space>.hf.space/files/<filename>`

## Protect it (recommended)

These tools run real compute. Set a Space **secret** named
`MCP_API_KEY`; then every request must send
`Authorization: Bearer <MCP_API_KEY>`. Without it the Space is public
and anyone who finds the URL can render/transcribe on your quota.

Optionally set `PUBLIC_BASE_URL=https://<username>-<space>.hf.space`
so tool results contain absolute download URLs.

## Run locally

```bash
pip install -r requirements.txt   # plus: npm install -g hyperframes
python server.py                  # http://localhost:7860/mcp
python tests/test_client.py       # smoke test against the running server
```

Or with Docker:

```bash
docker build -t universal-mcp .
docker run -p 7860:7860 universal-mcp
```

## Notes / honest limits

- Free Hugging Face CPU Spaces sleep when idle; the first call after a
  sleep is slow (container start + model load). Kokoro and Whisper run
  on CPU — short clips are fine, long renders/transcriptions are slow.
- Files in `/files` live on the Space's ephemeral disk and disappear
  on restart/rebuild. Download what you need.
- **Body movement needs a GPU.** MimicMotion (72 frames) wants ~16 GB
  VRAM; Wan2.1 I2V 14B wants ~16–18 GB at 480P / ~24 GB at 720P. Their
  weights (multi-GB) are **not** bundled in the Docker image — clone
  [Tencent/MimicMotion](https://github.com/Tencent/MimicMotion) /
  [Wan-Video/Wan2.1](https://github.com/Wan-Video/Wan2.1), download the
  weights, mount them, and set `MIMICMOTION_DIR`/`MIMICMOTION_PYTHON` or
  `WAN_DIR`/`WAN_PYTHON`/`WAN_CKPT_DIR`. `/health` reports
  `mimicmotion_installed` / `wan_i2v_installed`. On a CPU-only host the
  tool returns an honest error instead of fake movement
  (`BODY_MOVEMENT_ALLOW_CPU=1` forces an attempt; upstream does not
  validate CPU). Clips are short (seconds); stitch with `run_ffmpeg`.
  Wan movement is invented and identity can drift; MimicMotion copies a
  real pose video and keeps identity better.
- `run_ffmpeg` takes an argument **list** (never a shell string),
  inputs must be referenced as `/files/<name>`, and path traversal /
  script-filter arguments are rejected.
