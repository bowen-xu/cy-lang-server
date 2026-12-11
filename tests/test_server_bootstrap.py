"""Unit tests for language server startup and protocol handshake."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from cy_lang_server import SERVER_NAME, SERVER_VERSION, create_language_server


def _encode_lsp_frame(payload: dict[str, object]) -> bytes:
    body = json.dumps(payload).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    return header + body


def _decode_lsp_frames(raw: bytes) -> list[dict[str, object]]:
    messages: list[dict[str, object]] = []
    offset = 0
    while offset < len(raw):
        header_end = raw.find(b"\r\n\r\n", offset)
        if header_end < 0:
            break
        header_text = raw[offset:header_end].decode("ascii")
        content_length = 0
        for line in header_text.split("\r\n"):
            if line.lower().startswith("content-length:"):
                content_length = int(line.split(":", 1)[1].strip())
        body_start = header_end + 4
        body_end = body_start + content_length
        messages.append(json.loads(raw[body_start:body_end].decode("utf-8")))
        offset = body_end
    return messages


def test_create_language_server_preserves_metadata(tmp_path: Path) -> None:
    server = create_language_server(compiler_root=tmp_path)
    assert server.name == SERVER_NAME
    assert server.version == SERVER_VERSION
    assert server.compiler_root == tmp_path


def test_stdio_initialize_and_shutdown_handshake() -> None:
    lsp_root = Path(__file__).resolve().parents[1]
    request_stream = b"".join(
        [
            _encode_lsp_frame(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"capabilities": {}, "rootUri": None},
                }
            ),
            _encode_lsp_frame(
                {
                    "jsonrpc": "2.0",
                    "method": "initialized",
                    "params": {},
                }
            ),
            _encode_lsp_frame(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "shutdown",
                    "params": None,
                }
            ),
            _encode_lsp_frame(
                {
                    "jsonrpc": "2.0",
                    "method": "exit",
                    "params": None,
                }
            ),
        ]
    )
    env_pythonpath = f"{lsp_root / 'src'}:{lsp_root.parent}"
    completed = subprocess.run(
        [sys.executable, "-m", "cy_lang_server", "--stdio"],
        input=request_stream,
        capture_output=True,
        cwd=lsp_root,
        env={"PYTHONPATH": env_pythonpath, "PATH": ""},
        timeout=10,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")
    responses = _decode_lsp_frames(completed.stdout)
    init_response = next(msg for msg in responses if msg.get("id") == 1)
    result = init_response["result"]
    assert isinstance(result, dict)
    server_info = result.get("serverInfo")
    assert isinstance(server_info, dict)
    assert server_info.get("name") == SERVER_NAME
    shutdown_response = next(msg for msg in responses if msg.get("id") == 2)
    assert "result" in shutdown_response
