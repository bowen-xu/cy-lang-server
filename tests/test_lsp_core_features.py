"""Unit tests for Cy LSP query index, diagnostics, hover narrowing, definition, and outline."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import cast

from lsprotocol import types as lsp_types

from cy_lang_server import (
    WorkspaceDocumentAnalyzer,
    path_to_uri,
    uri_to_path,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def test_multi_error_diagnostics_and_memory_overlay(tmp_path: Path) -> None:
    """Multiple semantic errors in an unsaved overlay should all be reported without halting."""

    analyzer = WorkspaceDocumentAnalyzer(compiler_root=_repo_root())
    virtual_file = tmp_path / "unsaved_editor.cy"
    uri = path_to_uri(virtual_file)
    source = """\
def broken_one() -> int64:
    x: int64 = missing_symbol_a
    return x

def broken_two() -> int64:
    y: int64 = "not-an-int"
    return y

def healthy(v: int64) -> int64:
    res: int64 = v + 1
    return res
"""
    snap = analyzer.open_or_update_document(uri, source)
    assert len(snap.diagnostics) >= 2
    messages = "\n".join(d.message for d in snap.diagnostics)
    assert "missing_symbol_a" in messages
    # The healthy function still completes type inference despite earlier errors.
    assert snap.index is not None
    hover = snap.index.hover_at(10, 5)
    assert hover is not None
    hover_md = cast(lsp_types.MarkupContent, hover.contents).value
    assert "(variable) res: int64" in hover_md


def test_hover_narrowing_overload_cross_module_definition_and_references(
    tmp_path: Path,
) -> None:
    """Verify cross-module definition, overload hover, isinstance narrowing, refs, and outline."""

    helper_file = tmp_path / "geom.cy"
    _ = helper_file.write_text(
        """\
class Vector:
    x: int64
    y: int64

    def __init__(self, x: int64, y: int64) -> None:
        self.x = x
        self.y = y

    def norm1(self) -> int64:
        return self.x + self.y
""",
        encoding="utf-8",
    )

    main_file = tmp_path / "app.cy"
    main_uri = path_to_uri(main_file)
    main_source = """\
from geom import Vector

def combine(a: int64) -> int64:
    return a + 1

def combine(a: str) -> int64:
    return len(a)

def check(item: variant[int64, str]) -> int64:
    vec = Vector(3, 4)
    n1 = vec.norm1()
    c1 = combine("abc")
    if isinstance(item, str):
        return len(item) + n1 + c1
    else:
        return item + n1 + c1
"""
    analyzer = WorkspaceDocumentAnalyzer(compiler_root=_repo_root())
    analyzer.set_workspace_roots([tmp_path])
    snap = analyzer.open_or_update_document(main_uri, main_source)
    assert snap.diagnostics == ()
    assert snap.index is not None
    idx = snap.index

    # 1. Cross-module definition: line 10 Vector(3, 4) -> geom.cy class Vector (or __init__).
    vec_def = idx.definition_at(10, 12)
    assert vec_def is not None
    assert uri_to_path(vec_def.uri) == helper_file.resolve()

    # 2. Method call definition and hover: line 11 vec.norm1() -> geom.cy line 9 def norm1.
    norm_def = idx.definition_at(11, 15)
    assert norm_def is not None
    assert uri_to_path(norm_def.uri) == helper_file.resolve()
    assert norm_def.range.start.line == 8  # 0-based line 8 == 1-based line 9

    norm_hover = idx.hover_at(11, 15)
    assert norm_hover is not None
    assert "def Vector.norm1(self) -> int64" in cast(
        lsp_types.MarkupContent, norm_hover.contents
    ).value

    # 3. Exact overload resolution: line 12 combine("abc") -> 2nd overload def combine(a: str).
    comb_def = idx.definition_at(12, 11)
    assert comb_def is not None
    assert comb_def.range.start.line == 5  # 0-based line 5 == 1-based line 6
    comb_hover = idx.hover_at(12, 11)
    assert comb_hover is not None
    comb_md = cast(lsp_types.MarkupContent, comb_hover.contents).value
    assert "def combine(a: str) -> int64" in comb_md
    assert "Resolved overload" in comb_md

    # 4. Flow-sensitive narrowing hover in isinstance branch: line 14 item should show str.
    narrow_hover = idx.hover_at(14, 21)
    assert narrow_hover is not None
    narrow_md = cast(lsp_types.MarkupContent, narrow_hover.contents).value
    assert "(parameter) item: str" in narrow_md
    assert "Narrowed from" in narrow_md

    # 5. References: line 11 n1 (declaration + 2 uses = 3 locations).
    n1_refs = idx.references_at(11, 5, include_declaration=True)
    assert len(n1_refs) == 3
    n1_refs_no_decl = idx.references_at(11, 5, include_declaration=False)
    assert len(n1_refs_no_decl) == 2

    # 6. Document outline and semantic tokens.
    symbols = idx.document_symbols()
    sym_names = [s.name for s in symbols]
    assert sym_names.count("combine") == 2
    assert "check" in sym_names

    tokens = idx.semantic_tokens()
    assert len(tokens.data) >= 25
    assert len(tokens.data) % 5 == 0


def test_stdio_lsp_end_to_end_hover_and_diagnostics(tmp_path: Path) -> None:
    """Verify didOpen diagnostics and hover via a real ``python -m cy_lang_server --stdio`` run."""

    lsp_root = Path(__file__).resolve().parents[1]
    repo_root = lsp_root.parent
    sample_uri = path_to_uri(tmp_path / "stdio_demo.cy")

    def _frame(obj: dict[str, object]) -> bytes:
        raw = json.dumps(obj).encode("utf-8")
        return f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw

    requests = b"".join(
        [
            _frame(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"capabilities": {}, "rootUri": path_to_uri(tmp_path)},
                }
            ),
            _frame({"jsonrpc": "2.0", "method": "initialized", "params": {}}),
            _frame(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didOpen",
                    "params": {
                        "textDocument": {
                            "uri": sample_uri,
                            "languageId": "cy",
                            "version": 1,
                            "text": (
                                "def calc(n: int64) -> int64:\n"
                                "    val = n * 2\n"
                                "    return val\n"
                            ),
                        }
                    },
                }
            ),
            _frame(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "textDocument/hover",
                    "params": {
                        "textDocument": {"uri": sample_uri},
                        "position": {"line": 1, "character": 5},
                    },
                }
            ),
            _frame({"jsonrpc": "2.0", "id": 3, "method": "shutdown", "params": None}),
            _frame({"jsonrpc": "2.0", "method": "exit", "params": None}),
        ]
    )

    completed = subprocess.run(
        [sys.executable, "-m", "cy_lang_server", "--stdio"],
        input=requests,
        capture_output=True,
        cwd=str(repo_root),
        env={"PYTHONPATH": f"{lsp_root / 'src'}:{repo_root}", "PATH": ""},
        timeout=15,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", errors="replace")

    # Parse all returned frames.
    raw_out = completed.stdout
    offset = 0
    frames: list[dict[str, object]] = []
    while offset < len(raw_out):
        hend = raw_out.find(b"\r\n\r\n", offset)
        if hend < 0:
            break
        clen = 0
        for hline in raw_out[offset:hend].decode("ascii").split("\r\n"):
            if hline.lower().startswith("content-length:"):
                clen = int(hline.split(":", 1)[1].strip())
        bstart = hend + 4
        frames.append(json.loads(raw_out[bstart : bstart + clen].decode("utf-8")))
        offset = bstart + clen

    diag_notif = next(
        f for f in frames if f.get("method") == "textDocument/publishDiagnostics"
    )
    diag_params = cast(dict[str, object], diag_notif["params"])
    assert diag_params["uri"] == sample_uri
    assert diag_params["diagnostics"] == []

    hover_resp = next(f for f in frames if f.get("id") == 2)
    hover_res = cast(dict[str, object], hover_resp["result"])
    contents = cast(dict[str, object], hover_res["contents"])
    assert "(variable) val: int64" in str(contents["value"])
