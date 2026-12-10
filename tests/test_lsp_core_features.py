"""Cy LSP 查询索引层与核心协议服务（多错误诊断、悬停收窄、跨模块跳转、引用、大纲）快速单测。"""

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
    """未落盘内存文档中同时存在多个独立语义错误时，应一次性收集全部诊断并继续分析其余函数。"""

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
    # healthy 函数在前面存在错误时仍然完成了类型推导！
    assert snap.index is not None
    hover = snap.index.hover_at(10, 5)
    assert hover is not None
    hover_md = cast(lsp_types.MarkupContent, hover.contents).value
    assert "(variable) res: int64" in hover_md


def test_hover_narrowing_overload_cross_module_definition_and_references(
    tmp_path: Path,
) -> None:
    """验证跨模块跳转定义、重载签名悬停、isinstance 分支收窄类型、引用查找与大纲。"""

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

    # 1. 跨模块跳转定义：第 10 行 Vector(3, 4) -> 跳到 geom.cy 的 class Vector (或 __init__)
    vec_def = idx.definition_at(10, 12)
    assert vec_def is not None
    assert uri_to_path(vec_def.uri) == helper_file.resolve()

    # 2. 方法调用跳转定义与悬停：第 11 行 vec.norm1() -> geom.cy 第 9 行 def norm1
    norm_def = idx.definition_at(11, 15)
    assert norm_def is not None
    assert uri_to_path(norm_def.uri) == helper_file.resolve()
    assert norm_def.range.start.line == 8  # 0-based line 8 == 第 9 行

    norm_hover = idx.hover_at(11, 15)
    assert norm_hover is not None
    assert "def Vector.norm1(self) -> int64" in cast(
        lsp_types.MarkupContent, norm_hover.contents
    ).value

    # 3. 重载精准解析：第 12 行 combine("abc") -> 命中第二个重载 def combine(a: str) (第 6 行)
    comb_def = idx.definition_at(12, 11)
    assert comb_def is not None
    assert comb_def.range.start.line == 5  # 0-based line 5 == 第 6 行
    comb_hover = idx.hover_at(12, 11)
    assert comb_hover is not None
    comb_md = cast(lsp_types.MarkupContent, comb_hover.contents).value
    assert "def combine(a: str) -> int64" in comb_md
    assert "Resolved overload" in comb_md

    # 4. isinstance 分支内流敏感收窄悬停：第 14 行 len(item) 中的 item 应显示 str 并注明收窄来源！
    narrow_hover = idx.hover_at(14, 21)
    assert narrow_hover is not None
    narrow_md = cast(lsp_types.MarkupContent, narrow_hover.contents).value
    assert "(parameter) item: str" in narrow_md
    assert "Narrowed from" in narrow_md

    # 5. 引用查找：第 11 行 n1（声明 + 2 处使用 = 3 处位置）
    n1_refs = idx.references_at(11, 5, include_declaration=True)
    assert len(n1_refs) == 3
    n1_refs_no_decl = idx.references_at(11, 5, include_declaration=False)
    assert len(n1_refs_no_decl) == 2

    # 6. 文档大纲与语义 Token
    symbols = idx.document_symbols()
    sym_names = [s.name for s in symbols]
    assert sym_names.count("combine") == 2
    assert "check" in sym_names

    tokens = idx.semantic_tokens()
    assert len(tokens.data) >= 25
    assert len(tokens.data) % 5 == 0


def test_stdio_lsp_end_to_end_hover_and_diagnostics(tmp_path: Path) -> None:
    """通过真实 ``python -m cy_lang_server --stdio`` 子进程验证 didOpen 诊断推送与 hover 请求。"""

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

    # 解析所有返回帧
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
