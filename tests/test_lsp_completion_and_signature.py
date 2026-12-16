"""Unit tests for fault-tolerant ``completion`` and overload ``signatureHelp`` in Cy LSP."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from cyc.hir.nodes import HirArrayType, HirPrimitiveType, HirTupleType, PrimitiveKind
from lsprotocol import types as lsp_types

from cy_lang_server import (
    WorkspaceDocumentAnalyzer,
    path_to_uri,
    provide_completions,
    provide_signature_help,
)
from cy_lang_server.builtin_member_specs import (
    CY_BUILTIN_TYPES,
    builtin_container_or_primitive_methods,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _send_lsp_frame(proc: subprocess.Popen[bytes], payload: dict[str, object]) -> None:
    body = json.dumps(payload).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    assert proc.stdin is not None
    _ = proc.stdin.write(header + body)
    proc.stdin.flush()


def _read_lsp_frame(proc: subprocess.Popen[bytes]) -> dict[str, object]:
    assert proc.stdout is not None
    content_len = 0
    while True:
        line = proc.stdout.readline()
        if not line:
            raise AssertionError("LSP stdout closed unexpectedly")
        text = line.decode("ascii").strip()
        if not text:
            break
        if text.lower().startswith("content-length:"):
            content_len = int(text.split(":", 1)[1].strip())
    raw = proc.stdout.read(content_len)
    return json.loads(raw.decode("utf-8"))


def test_incomplete_dot_completion_for_class_narrowing_and_cref(tmp_path: Path) -> None:
    """Incomplete ``vec.``, ``print(vec.sc``, and narrowed ``v.`` should complete exact members."""

    analyzer = WorkspaceDocumentAnalyzer(compiler_root=_repo_root())
    doc_path = tmp_path / "dot_case.cy"
    uri = path_to_uri(doc_path)

    # 1. Trailing bare dot `    vec.` (incomplete syntax) and cref read-only method filtering.
    source_1 = """\
class Vec2:
    x: int64
    y: int64

    def __init__(self, x: int64, y: int64) -> None:
        self.x = x
        self.y = y

    def mutate(self, dx: int64) -> None:
        self.x = self.x + dx

    @const
    def length_sq(self) -> int64:
        return self.x * self.x + self.y * self.y

def demo() -> None:
    vec = Vec2(3, 4)
    vec.
"""
    _ = analyzer.open_or_update_document(uri, source_1)
    comp_1 = provide_completions(analyzer, uri, lsp_types.Position(line=17, character=8))
    labels_1 = {item.label for item in comp_1.items}
    assert {"x", "y", "mutate", "length_sq"} <= labels_1
    assert "__init__" not in labels_1

    # 2. Unclosed paren with prefix `    print(ro.le` on cref[Vec2] (fields and @const methods).
    source_2 = """\
class Vec2:
    x: int64
    y: int64

    def __init__(self, x: int64, y: int64) -> None:
        self.x = x
        self.y = y

    def mutate(self, dx: int64) -> None:
        self.x = self.x + dx

    @const
    def length_sq(self) -> int64:
        return self.x * self.x + self.y * self.y

def demo_const(ro: cref[Vec2]) -> None:
    print(ro.
"""
    _ = analyzer.open_or_update_document(uri, source_2)
    comp_2 = provide_completions(analyzer, uri, lsp_types.Position(line=16, character=13))
    labels_2 = {item.label for item in comp_2.items}
    assert "length_sq" in labels_2
    assert "x" in labels_2
    assert "mutate" not in labels_2

    # 3. Dot completion after flow-sensitive isinstance branch narrowing.
    source_3 = """\
class Boxed:
    payload: int64
    def __init__(self, p: int64) -> None:
        self.payload = p
    def doubled(self) -> int64:
        return self.payload * 2

def inspect_item(v: variant[Boxed, str]) -> None:
    if isinstance(v, Boxed):
        v.
"""
    _ = analyzer.open_or_update_document(uri, source_3)
    comp_3 = provide_completions(analyzer, uri, lsp_types.Position(line=9, character=10))
    labels_3 = {item.label for item in comp_3.items}
    assert {"payload", "doubled"} <= labels_3

    # 4. Unnarrowed variant[A, B] dot completion intersects common members across branches.
    source_4 = """\
class Cat:
    age: int64
    def __init__(self, a: int64) -> None:
        self.age = a
    def speak(self) -> str:
        return "meow"
    def purr(self) -> None:
        pass

class Dog:
    age: int64
    def __init__(self, a: int64) -> None:
        self.age = a
    def speak(self) -> str:
        return "woof"

def greet(pet: variant[Cat, Dog]) -> None:
    pet.
"""
    _ = analyzer.open_or_update_document(uri, source_4)
    comp_4 = provide_completions(analyzer, uri, lsp_types.Position(line=17, character=8))
    labels_4 = {item.label for item in comp_4.items}
    assert labels_4 == {"age", "speak"}


def test_container_primitive_import_and_lexical_completions(tmp_path: Path) -> None:
    """Verify container/str method, import module/symbol, and lexical-scope completions."""

    helper_file = tmp_path / "math_ext.cy"
    _ = helper_file.write_text(
        """\
PI_APPROX: int64 = 3

def clamp_val(v: int64, lo: int64, hi: int64) -> int64:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v

class Accumulator:
    total: int64
    def __init__(self, t: int64) -> None:
        self.total = t
""",
        encoding="utf-8",
    )

    analyzer = WorkspaceDocumentAnalyzer(compiler_root=_repo_root())
    main_path = tmp_path / "main_comp.cy"
    uri = path_to_uri(main_path)

    # 1. `import ma` module completion and `from math_ext import ` exported symbol completion.
    _ = analyzer.open_or_update_document(uri, "import ma\n")
    mod_comp = provide_completions(analyzer, uri, lsp_types.Position(line=0, character=9))
    assert "math_ext" in {item.label for item in mod_comp.items}

    _ = analyzer.open_or_update_document(uri, "from math_ext import \n")
    sym_comp = provide_completions(analyzer, uri, lsp_types.Position(line=0, character=21))
    assert {"PI_APPROX", "clamp_val", "Accumulator"} <= {
        item.label for item in sym_comp.items
    }

    # 2. Namespace `math_ext.`, list/dict/str dot completions, and local lexical completions.
    body_source = """\
import math_ext

def work(input_count: int64) -> None:
    nums: list[int64] = [1, 2, 3]
    scores: dict[str, int64] = {"a": 1}
    title: str = "hello"
    local_counter: int64 = input_count + 1
    math_ext.
"""
    _ = analyzer.open_or_update_document(uri, body_source)
    ns_comp = provide_completions(analyzer, uri, lsp_types.Position(line=7, character=13))
    assert {"PI_APPROX", "clamp_val", "Accumulator"} <= {
        item.label for item in ns_comp.items
    }

    list_src = body_source.replace("    math_ext.", "    nums.")
    _ = analyzer.open_or_update_document(uri, list_src)
    list_labels = {
        item.label
        for item in provide_completions(
            analyzer, uri, lsp_types.Position(line=7, character=9)
        ).items
    }
    assert list_labels == {"append", "contains"}

    dict_src = body_source.replace("    math_ext.", "    scores.")
    _ = analyzer.open_or_update_document(uri, dict_src)
    dict_labels = {
        item.label
        for item in provide_completions(
            analyzer, uri, lsp_types.Position(line=7, character=11)
        ).items
    }
    assert dict_labels == {"contains", "remove", "values", "items"}

    str_src = body_source.replace("    math_ext.", "    title.")
    _ = analyzer.open_or_update_document(uri, str_src)
    str_labels = {
        item.label
        for item in provide_completions(
            analyzer, uri, lsp_types.Position(line=7, character=10)
        ).items
    }
    assert {
        "byte_at",
        "byte_slice",
        "codepoint_at",
        "codepoint_len",
        "grapheme_len",
    } <= str_labels

    lex_src = body_source.replace("    math_ext.", "    loc")
    _ = analyzer.open_or_update_document(uri, lex_src)
    lex_labels = {
        item.label
        for item in provide_completions(
            analyzer, uri, lsp_types.Position(line=7, character=7)
        ).items
    }
    assert "local_counter" in lex_labels


def test_stdlib_container_str_slice_completions_and_signature_help(tmp_path: Path) -> None:
    """Verify stdlib prelude class completion, cref filtering, and accurate signature help."""

    # Stdlib prelude classes should not be duplicated in the builtin scalar/constructor table.
    assert {"str", "list", "dict", "set", "slice"}.isdisjoint(CY_BUILTIN_TYPES)

    # Language-level aggregates keep builtin `.contains()` specs; scalar primitives remain intact.
    array_specs = builtin_container_or_primitive_methods(
        HirArrayType(inner=HirPrimitiveType(PrimitiveKind.INT64), size=3),
        is_cref=False,
    )
    assert [spec.signature_label("array[int64, 3]") for spec in array_specs] == [
        "def array[int64, 3].contains(item: int64) -> bool"
    ]
    tuple_specs = builtin_container_or_primitive_methods(
        HirTupleType(elements=[HirPrimitiveType(PrimitiveKind.INT64)]),
        is_cref=True,
    )
    assert [spec.signature_label("tuple[int64]") for spec in tuple_specs] == [
        "def tuple[int64].contains(item) -> bool"
    ]

    analyzer = WorkspaceDocumentAnalyzer(compiler_root=_repo_root())
    doc_path = tmp_path / "stdlib_comp.cy"
    uri = path_to_uri(doc_path)

    base = """\
def check_stdlib(
    ro_nums: cref[list[int64]],
    ro_scores: cref[dict[str, int64]],
    ro_seen: cref[set[int64]],
    arr: array[int64, 3],
    tup: tuple[int64, str]
) -> None:
    nums: list[int64] = [1, 2, 3]
    scores: dict[str, int64] = {"a": 1}
    seen: set[int64] = {1, 2}
    title: str = "hello"
    sl: slice = slice(0, 2)
"""
    cursor_line = len(base.splitlines())

    def _dot_items(expr: str) -> dict[str, lsp_types.CompletionItem]:
        _ = analyzer.open_or_update_document(uri, base + f"    {expr}.\n")
        comp = provide_completions(
            analyzer,
            uri,
            lsp_types.Position(line=cursor_line, character=4 + len(expr) + 1),
        )
        return {item.label: item for item in comp.items}

    # Mutable stdlib containers, str, and slice resolve directly from std.cylib HirClass defs.
    nums_items = _dot_items("nums")
    assert set(nums_items) == {"append", "contains"}
    assert nums_items["append"].detail == "def list[int64].append(self, value: int64) -> None"

    scores_items = _dot_items("scores")
    assert set(scores_items) == {"contains", "remove", "values", "items"}
    assert scores_items["remove"].detail == (
        "def dict[str, int64].remove(self, key: cref[str]) -> bool"
    )
    assert scores_items["values"].detail == (
        "def dict[str, int64].values(self) -> dict_values[str, int64]"
    )

    seen_items = _dot_items("seen")
    assert set(seen_items) == {"add", "contains", "remove"}
    assert seen_items["remove"].detail == (
        "def set[int64].remove(self, elem: cref[int64]) -> bool"
    )

    str_items = _dot_items("title")
    assert {
        "byte_at",
        "byte_slice",
        "codepoint_at",
        "codepoint_len",
        "grapheme_len",
    } <= set(str_items)

    slice_items = _dot_items("sl")
    assert set(slice_items) == {"start", "stop", "step", "has_start", "has_stop", "has_step"}

    # Readonly cref receivers expose only @const methods from std.cylib classes.
    assert set(_dot_items("ro_nums")) == {"contains"}
    assert set(_dot_items("ro_scores")) == {"contains", "values", "items"}
    assert set(_dot_items("ro_seen")) == {"contains"}

    # Builtin array/tuple `.contains()` completion still works alongside stdlib classes.
    assert set(_dot_items("arr")) == {"contains"}
    assert set(_dot_items("tup")) == {"contains"}

    # Signature help aligns with stdlib definitions (notably dict.remove/set.remove -> bool).
    def _sig_labels(call_prefix: str) -> list[str]:
        _ = analyzer.open_or_update_document(uri, base + f"    {call_prefix}\n")
        sig_help = provide_signature_help(
            analyzer,
            uri,
            lsp_types.Position(line=cursor_line, character=4 + len(call_prefix)),
        )
        assert sig_help is not None
        return [sig.label for sig in sig_help.signatures]

    assert _sig_labels("nums.append(") == ["def list[int64].append(value: int64) -> None"]
    assert _sig_labels("scores.remove(") == [
        "def dict[str, int64].remove(key: cref[str]) -> bool"
    ]
    assert _sig_labels("scores.values(") == [
        "def dict[str, int64].values() -> dict_values[str, int64]"
    ]
    assert _sig_labels("seen.remove(") == [
        "def set[int64].remove(elem: cref[int64]) -> bool"
    ]
    assert _sig_labels("seen.add(") == ["def set[int64].add(elem: cref[int64]) -> None"]
    assert _sig_labels("title.byte_at(") == ["def str.byte_at(index: int64) -> uint8"]
    assert _sig_labels("arr.contains(") == [
        "def array[int64, 3].contains(item: int64) -> bool"
    ]
    assert _sig_labels("tup.contains(") == [
        "def tuple[int64, str].contains(item) -> bool"
    ]

    # Lexical scope includes stdlib prelude classes once each, with Class kind and no duplicates.
    _ = analyzer.open_or_update_document(uri, base + "    \n")
    lex_comp = provide_completions(
        analyzer,
        uri,
        lsp_types.Position(line=cursor_line, character=4),
    )
    all_labels = [item.label for item in lex_comp.items]
    assert len(all_labels) == len(set(all_labels))
    by_label = {item.label: item for item in lex_comp.items}
    for std_name in ("str", "list", "dict", "set", "slice"):
        assert std_name in by_label
        assert by_label[std_name].kind == lsp_types.CompletionItemKind.Class


def test_cross_module_container_completions_and_signature_help(tmp_path: Path) -> None:
    """Verify cross-module exports format generic stdlib container types without mangling."""

    helper_file = tmp_path / "container_api.cy"
    _ = helper_file.write_text(
        """\
DEFAULT_IDS: list[int64] = [1, 2]

def index_items(xs: list[int64]) -> dict[str, list[int64]]:
    return {"ids": xs}

class Registry:
    buckets: dict[str, list[int64]]

    def __init__(self, buckets: dict[str, list[int64]]) -> None:
        self.buckets = buckets
""",
        encoding="utf-8",
    )

    analyzer = WorkspaceDocumentAnalyzer(compiler_root=_repo_root())
    analyzer.set_workspace_roots([tmp_path])
    main_path = tmp_path / "consumer.cy"
    uri = path_to_uri(main_path)

    # 1. `from container_api import ` completion formats exported function/variable containers.
    _ = analyzer.open_or_update_document(uri, "from container_api import \n")
    from_comp = provide_completions(analyzer, uri, lsp_types.Position(line=0, character=26))
    from_by_label = {item.label: item for item in from_comp.items}
    assert from_by_label["index_items"].detail == (
        "def index_items(xs: list[int64]) -> dict[str, list[int64]]"
    )
    assert from_by_label["DEFAULT_IDS"].detail == "DEFAULT_IDS: list[int64]"

    # 2. Namespace `container_api.` completion formats exported container signatures cleanly.
    base = """\
import container_api

def run() -> None:
"""
    cursor_line = len(base.splitlines())
    _ = analyzer.open_or_update_document(uri, base + "    container_api.\n")
    ns_comp = provide_completions(
        analyzer,
        uri,
        lsp_types.Position(line=cursor_line, character=18),
    )
    ns_by_label = {item.label: item for item in ns_comp.items}
    assert ns_by_label["index_items"].detail == (
        "def index_items(xs: list[int64]) -> dict[str, list[int64]]"
    )
    assert ns_by_label["DEFAULT_IDS"].detail == "DEFAULT_IDS: list[int64]"

    # 3. Module-qualified function and constructor signatureHelp expand nested generic containers.
    _ = analyzer.open_or_update_document(uri, base + "    container_api.index_items(\n")
    fn_sig = provide_signature_help(
        analyzer,
        uri,
        lsp_types.Position(line=cursor_line, character=30),
    )
    assert fn_sig is not None
    assert [s.label for s in fn_sig.signatures] == [
        "def container_api.index_items(xs: list[int64]) -> dict[str, list[int64]]"
    ]

    _ = analyzer.open_or_update_document(uri, base + "    container_api.Registry(\n")
    ctor_sig = provide_signature_help(
        analyzer,
        uri,
        lsp_types.Position(line=cursor_line, character=27),
    )
    assert ctor_sig is not None
    assert [s.label for s in ctor_sig.signatures] == [
        "Registry(buckets: dict[str, list[int64]]) -> Registry"
    ]


def test_overload_and_method_signature_help(tmp_path: Path) -> None:
    """Verify signatureHelp and active parameter tracking for overloads, ctors, and methods."""

    analyzer = WorkspaceDocumentAnalyzer(compiler_root=_repo_root())
    doc_path = tmp_path / "sig_case.cy"
    uri = path_to_uri(doc_path)

    base = """\
class Point:
    x: int64
    y: int64

    def __init__(self, v: int64) -> None:
        self.x = v
        self.y = v

    @overload
    def __init__(self, x: int64, y: int64) -> None:
        self.x = x
        self.y = y

    def shift(self, dx: int64, dy: int64) -> int64:
        return self.x + dx + self.y + dy

def merge(a: int64, b: int64) -> int64:
    return a + b

@overload
def merge(a: str, b: str, sep: str) -> str:
    return a + sep + b

def helper(n: int64) -> int64:
    return n * 2

def caller() -> None:
    pt = Point(1, 2)
    merge(helper(1), 
"""
    _ = analyzer.open_or_update_document(uri, base)
    # In `    merge(helper(1), `, helper(1) is closed; cursor is on merge's 2nd param (index 1).
    sig_merge = provide_signature_help(analyzer, uri, lsp_types.Position(line=28, character=21))
    assert sig_merge is not None
    assert len(sig_merge.signatures) == 2
    assert sig_merge.active_parameter == 1
    sig_labels = [s.label for s in sig_merge.signatures]
    assert "def merge(a: int64, b: int64) -> int64" in sig_labels
    assert "def merge(a: str, b: str, sep: str) -> str" in sig_labels

    # Automatically switch to the 3-parameter overload on the 3rd argument.
    src_arg3 = base.replace("    merge(helper(1), ", '    merge("a", "b", ')
    _ = analyzer.open_or_update_document(uri, src_arg3)
    sig_merge_3 = provide_signature_help(
        analyzer, uri, lsp_types.Position(line=28, character=20)
    )
    assert sig_merge_3 is not None
    assert sig_merge_3.active_parameter == 2
    assert sig_merge_3.active_signature is not None
    assert (
        sig_merge_3.signatures[sig_merge_3.active_signature].label
        == "def merge(a: str, b: str, sep: str) -> str"
    )

    # Overloaded constructor `Point(10, ` (with self stripped).
    src_ctor = base.replace("    merge(helper(1), ", "    Point(10, ")
    _ = analyzer.open_or_update_document(uri, src_ctor)
    sig_ctor = provide_signature_help(analyzer, uri, lsp_types.Position(line=28, character=14))
    assert sig_ctor is not None
    assert len(sig_ctor.signatures) == 2
    assert sig_ctor.active_parameter == 1
    ctor_labels = [s.label for s in sig_ctor.signatures]
    assert "Point(v: int64) -> Point" in ctor_labels
    assert "Point(x: int64, y: int64) -> Point" in ctor_labels

    # Instance method `pt.shift(5, ` (with self stripped).
    src_method = base.replace("    merge(helper(1), ", "    pt.shift(5, ")
    _ = analyzer.open_or_update_document(uri, src_method)
    sig_method = provide_signature_help(
        analyzer, uri, lsp_types.Position(line=28, character=16)
    )
    assert sig_method is not None
    assert len(sig_method.signatures) == 1
    assert sig_method.signatures[0].label == "def Point.shift(dx: int64, dy: int64) -> int64"
    assert sig_method.active_parameter == 1


def test_stdio_completion_and_signature_help_roundtrip(tmp_path: Path) -> None:
    """Verify completion/signatureHelp capabilities and JSON-RPC roundtrip over ``--stdio``."""

    repo = _repo_root()
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": f"{repo / 'lsp' / 'src'}:{repo}",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "cy_lang_server", "--stdio"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    try:
        _send_lsp_frame(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "processId": None,
                    "rootUri": path_to_uri(tmp_path),
                    "capabilities": {},
                },
            },
        )
        init_resp = _read_lsp_frame(proc)
        result_obj = init_resp["result"]
        assert isinstance(result_obj, dict)
        caps = result_obj["capabilities"]
        assert isinstance(caps, dict)
        assert "completionProvider" in caps
        assert "signatureHelpProvider" in caps

        _send_lsp_frame(proc, {"jsonrpc": "2.0", "method": "initialized", "params": {}})

        doc_uri = path_to_uri(tmp_path / "live_edit.cy")
        live_code = """\
def calc(x: int64, y: int64) -> int64:
    return x + y

def entry() -> None:
    nums: list[int64] = [1, 2]
    nums.
"""
        _send_lsp_frame(
            proc,
            {
                "jsonrpc": "2.0",
                "method": "textDocument/didOpen",
                "params": {
                    "textDocument": {
                        "uri": doc_uri,
                        "languageId": "cy",
                        "version": 1,
                        "text": live_code,
                    }
                },
            },
        )
        # Read the initial publishDiagnostics notification before requesting completion.
        first_msg = _read_lsp_frame(proc)
        assert first_msg.get("method") == "textDocument/publishDiagnostics"

        _send_lsp_frame(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "textDocument/completion",
                "params": {
                    "textDocument": {"uri": doc_uri},
                    "position": {"line": 5, "character": 9},
                },
            },
        )
        comp_resp = _read_lsp_frame(proc)
        comp_res = comp_resp["result"]
        assert isinstance(comp_res, dict)
        comp_items = comp_res["items"]
        assert isinstance(comp_items, list)
        assert {it["label"] for it in comp_items} == {"append", "contains"}

        # Update document to test signatureHelp inside an unclosed call.
        live_code_2 = live_code.replace("    nums.", "    calc(42, ")
        _send_lsp_frame(
            proc,
            {
                "jsonrpc": "2.0",
                "method": "textDocument/didChange",
                "params": {
                    "textDocument": {"uri": doc_uri, "version": 2},
                    "contentChanges": [{"text": live_code_2}],
                },
            },
        )
        diag_msg_2 = _read_lsp_frame(proc)
        assert diag_msg_2.get("method") == "textDocument/publishDiagnostics"

        _send_lsp_frame(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "textDocument/signatureHelp",
                "params": {
                    "textDocument": {"uri": doc_uri},
                    "position": {"line": 5, "character": 13},
                },
            },
        )
        sig_resp = _read_lsp_frame(proc)
        sig_res = sig_resp["result"]
        assert isinstance(sig_res, dict)
        assert sig_res["activeParameter"] == 1
        sigs = sig_res["signatures"]
        assert isinstance(sigs, list) and len(sigs) == 1
        assert sigs[0]["label"] == "def calc(x: int64, y: int64) -> int64"

        _send_lsp_frame(proc, {"jsonrpc": "2.0", "id": 4, "method": "shutdown", "params": None})
        _ = _read_lsp_frame(proc)
        _send_lsp_frame(proc, {"jsonrpc": "2.0", "method": "exit", "params": None})
        _ = proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
