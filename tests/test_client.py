"""Smoke test against a running universal-mcp-server.

Usage: python tests/test_client.py [base_url]   (default http://127.0.0.1:7860)
Set MCP_API_KEY in the environment if the server requires it.
Checks: /health, MCP initialize + tools/list, run_ffmpeg end-to-end,
and the /files/{filename} download endpoint.
"""
import asyncio
import json
import os
import sys
import urllib.request

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

# Some environments export a malformed NO_PROXY (e.g. "[::1]") that
# httpx cannot parse; normalize it for local testing.
for _var in ("NO_PROXY", "no_proxy"):
    if os.environ.get(_var):
        os.environ[_var] = "127.0.0.1,localhost"

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860").rstrip("/")
HEADERS = {}
if os.environ.get("MCP_API_KEY"):
    HEADERS["Authorization"] = f"Bearer {os.environ['MCP_API_KEY']}"


async def main() -> None:
    req = urllib.request.Request(f"{BASE}/health", headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        health = json.load(r)
    print("health:", health)
    assert health["status"] == "ok"

    async with streamablehttp_client(f"{BASE}/mcp", headers=HEADERS) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = [t.name for t in (await session.list_tools()).tools]
            print("tools:", tools)
            for expected in ("generate_voiceover", "create_video_from_images",
                             "render_hyperframes",
                             "transcribe_subtitles", "run_ffmpeg",
                             "generate_talking_avatar",
                             "generate_body_movement"):
                assert expected in tools, f"missing tool {expected}"

            result = await session.call_tool("run_ffmpeg", {
                "arguments": ["-f", "lavfi", "-i",
                              "testsrc=duration=2:size=320x240:rate=15",
                              "-c:v", "libx264", "-pix_fmt", "yuv420p"],
                "output_filename": "smoke-test.mp4",
            })
            text = "".join(c.text for c in result.content if hasattr(c, "text"))
            print("run_ffmpeg:", text)
            assert not result.isError

    req = urllib.request.Request(f"{BASE}/files/smoke-test.mp4", headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read()
    print(f"download /files/smoke-test.mp4: {len(data)} bytes")
    assert len(data) > 1000 and data[4:8] == b"ftyp", "not a valid MP4"
    print("SMOKE TEST PASS")


if __name__ == "__main__":
    asyncio.run(main())
