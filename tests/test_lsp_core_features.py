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


def test_stdlib_container_str_slice_hover_and_definition(tmp_path: Path) -> None:
    """Verify hover and stdlib/std.cyi definitions for list, dict, set, str, and slice."""

    source = """\
def inspect_stdlib() -> None:
    nums: list[int64] = [1, 2, 3]
    scores: dict[str, int64] = {"a": 1}
    seen: set[int64] = {1, 2}
    title: str = "hello"
    sl: slice = slice(0, 2)
    nums.append(4)
    dict_ok: bool = scores.remove("a")
    set_ok: bool = seen.remove(1)
    first_byte: uint8 = title.byte_at(0)
    sl_begin: int64 = sl.start
    vals = scores.values()
"""
    analyzer = WorkspaceDocumentAnalyzer(compiler_root=_repo_root())
    doc_path = tmp_path / "stdlib_hover_def.cy"
    uri = path_to_uri(doc_path)
    snap = analyzer.open_or_update_document(uri, source)
    assert snap.diagnostics == ()
    assert snap.index is not None
    idx = snap.index

    std_cyi_path = (_repo_root() / "stdlib" / "std.cyi").resolve()
    std_cyi_lines = std_cyi_path.read_text(encoding="utf-8").splitlines()
    source_lines = source.splitlines()

    def _assert_hover_and_std_def(
        line_1based: int,
        token: str,
        expected_hover_substr: str,
        expected_cyi_substr: str,
    ) -> None:
        col = source_lines[line_1based - 1].index(token)
        hover = idx.hover_at(line_1based, col)
        assert hover is not None, f"missing hover for {token!r} on line {line_1based}"
        hover_md = cast(lsp_types.MarkupContent, hover.contents).value
        assert expected_hover_substr in hover_md

        location = idx.definition_at(line_1based, col)
        assert location is not None, f"missing definition for {token!r} on line {line_1based}"
        assert uri_to_path(location.uri) == std_cyi_path
        target_line_text = std_cyi_lines[location.range.start.line]
        assert expected_cyi_substr in target_line_text

    # Variable hovers expand instantiated generic containers to readable source syntax.
    for line_no, var_name, expected_type in (
        (2, "nums", "list[int64]"),
        (3, "scores", "dict[str, int64]"),
        (4, "seen", "set[int64]"),
        (5, "title", "str"),
        (6, "sl", "slice"),
    ):
        var_col = source_lines[line_no - 1].index(var_name)
        var_hover = idx.hover_at(line_no, var_col)
        assert var_hover is not None
        assert f"(variable) {var_name}: {expected_type}" in cast(
            lsp_types.MarkupContent, var_hover.contents
        ).value

    # Type annotations jump straight to class definitions in stdlib/std.cyi.
    _assert_hover_and_std_def(2, "list", "class list[T]", "class list[T]:")
    _assert_hover_and_std_def(3, "dict", "class dict[K, V]", "class dict[K: Hashable, V]:")
    _assert_hover_and_std_def(4, "set", "class set[T]", "class set[T: Hashable]:")
    _assert_hover_and_std_def(5, "str", "class str", "class str:")
    _assert_hover_and_std_def(6, "slice", "class slice", "class slice:")

    # Member accesses show source-level signatures and jump straight to stdlib/std.cyi members.
    _assert_hover_and_std_def(
        7,
        "append",
        "def list[int64].append(self, value: int64) -> None",
        "def append(",
    )
    _assert_hover_and_std_def(
        8,
        "remove",
        "def dict[str, int64].remove(self, key: cref[str]) -> bool",
        "def remove(",
    )
    _assert_hover_and_std_def(
        9,
        "remove",
        "def set[int64].remove(self, elem: cref[int64]) -> bool",
        "def remove(",
    )
    _assert_hover_and_std_def(
        10,
        "byte_at",
        "def str.byte_at(self, index: int64) -> uint8",
        "def byte_at(",
    )
    _assert_hover_and_std_def(
        11,
        "start",
        "(field) start: int64",
        "start: int64",
    )
    _assert_hover_and_std_def(
        12,
        "values",
        "def dict[str, int64].values(self) -> dict_values[str, int64]",
        "def values(",
    )


def test_typed_assignment_target_hover_definition_and_references(tmp_path: Path) -> None:
    """Verify hover, definition, refs, and tokens on typed assignment target annotations."""

    source = """\
class Payload:
    value: int64

    def __init__(self, v: int64) -> None:
        self.value = v

class Holder:
    item: Payload

    def __init__(self, x: Payload) -> None:
        self.item: Payload = x
"""
    analyzer = WorkspaceDocumentAnalyzer(compiler_root=_repo_root())
    doc_path = tmp_path / "typed_assign.cy"
    uri = path_to_uri(doc_path)
    snap = analyzer.open_or_update_document(uri, source)
    assert snap.diagnostics == ()
    assert snap.index is not None
    idx = snap.index

    lines = source.splitlines()
    # Line 11: `        self.item: Payload = x`
    assign_line = 11
    payload_col = lines[assign_line - 1].index("Payload")

    hover = idx.hover_at(assign_line, payload_col)
    assert hover is not None
    assert "class Payload" in cast(lsp_types.MarkupContent, hover.contents).value

    location = idx.definition_at(assign_line, payload_col)
    assert location is not None
    assert uri_to_path(location.uri) == doc_path.resolve()
    assert location.range.start.line == 0

    refs = idx.references_at(assign_line, payload_col, include_declaration=True)
    ref_lines_1based = {loc.range.start.line + 1 for loc in refs}
    assert {1, 8, 10, 11} <= ref_lines_1based

    # Ensure the semantic tokens stream covers the `Payload` type annotation on line 11.
    tokens = idx.semantic_tokens().data
    decoded_positions: list[tuple[int, int, int]] = []
    cur_line = 0
    cur_char = 0
    for i in range(0, len(tokens), 5):
        delta_line, delta_start, length = tokens[i], tokens[i + 1], tokens[i + 2]
        cur_line += delta_line
        cur_char = delta_start if delta_line > 0 else cur_char + delta_start
        decoded_positions.append((cur_line + 1, cur_char, length))
    assert (assign_line, payload_col, len("Payload")) in decoded_positions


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
