"""输入期未闭合表达式容错补全（``completion``）与重载签名提示（``signatureHelp``）。"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from cyc.exceptions import BUILTIN_EXCEPTIONS
from cyc.features.exceptions import (
    EXCEPTION_RECORD_FIELDS,
    is_exception_record_type,
)
from cyc.grounding.primitive_types import PRIMITIVE_TYPES
from cyc.hir.call_resolution import class_hierarchy, lookup_method_overloads
from cyc.hir.decorators import (
    decorators_mark_const_method,
    decorators_mark_staticmethod,
)
from cyc.hir.module_imports import iter_exported_decls
from cyc.hir.nodes import (
    HirArrayType,
    HirCall,
    HirClass,
    HirCrefType,
    HirDictType,
    HirExpression,
    HirFunction,
    HirGenericClassType,
    HirListType,
    HirModule,
    HirNameRef,
    HirNode,
    HirParam,
    HirPrimitiveType,
    HirProtocol,
    HirProtocolMethod,
    HirRefType,
    HirSetType,
    HirTupleType,
    HirType,
    HirTypeAlias,
    HirTypeObjectType,
    HirUnresolvedType,
    HirVarDecl,
    HirVariantType,
    HirVrefType,
)
from cyc.hir.semantic_analysis.call_contract import BUILTIN_CALL_NAMES
from cyc.hir.source_location import SourcePosition
from cyc.hir.type_identity import format_cy_source_type
from lsprotocol import types as lsp_types

from cy_lang_server.document_store import DocumentSnapshot, WorkspaceDocumentAnalyzer
from cy_lang_server.hir_index import (
    HirQueryIndex,
    canonical_declaration,
    format_function_signature,
    is_specialized_function_instance,
)
from cy_lang_server.uri_coords import lsp_position_to_source_position

__all__: list[str] = [
    "provide_completions",
    "provide_signature_help",
]

_CY_KEYWORDS: Final[tuple[str, ...]] = (
    "def",
    "class",
    "protocol",
    "return",
    "if",
    "elif",
    "else",
    "for",
    "while",
    "match",
    "case",
    "try",
    "except",
    "finally",
    "raise",
    "import",
    "from",
    "as",
    "type",
    "True",
    "False",
    "None",
    "and",
    "or",
    "not",
    "in",
    "pass",
    "break",
    "continue",
)

_CY_BUILTIN_TYPES: Final[tuple[str, ...]] = (
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float32",
    "float64",
    "bool",
    "str",
    "list",
    "dict",
    "set",
    "tuple",
    "array",
    "variant",
    "callable",
    "ref",
    "cref",
    "vref",
    "uref",
)

_CY_SPECIAL_CALL_FORMS: Final[dict[str, tuple[tuple[str, tuple[str, ...], str], ...]]] = {
    "len": (("def len(collection) -> int64", ("collection",), "返回容器、字符串或序列元素个数。"),),
    "range": (
        ("def range(stop: int64) -> range", ("stop: int64",), "生成 [0, stop) 整数序列。"),
        (
            "def range(start: int64, stop: int64) -> range",
            ("start: int64", "stop: int64"),
            "生成 [start, stop) 整数序列。",
        ),
        (
            "def range(start: int64, stop: int64, step: int64) -> range",
            ("start: int64", "stop: int64", "step: int64"),
            "按步长 step 生成 [start, stop) 整数序列。",
        ),
    ),
    "enumerate": (
        (
            "def enumerate(iterable) -> enumerate",
            ("iterable",),
            "产出 (index, element) 枚举迭代视图。",
        ),
    ),
    "iter": (("def iter(iterable) -> iterator", ("iterable",), "构造可迭代对象的迭代器。"),),
    "alloc": (
        ("def alloc[T](count: int64) -> ref[T]", ("count: int64",), "分配连续堆内存块。"),
    ),
    "dealloc": (("def dealloc(ptr: ref[T]) -> None", ("ptr: ref[T]",), "释放 alloc 堆内存。"),),
    "isinstance": (
        (
            "def isinstance(value, target_type) -> bool",
            ("value", "target_type"),
            "运行时判断 variant / vref / 异常实例的具体类型，并触发流敏感类型收窄。",
        ),
    ),
    "hasattr": (
        (
            "def hasattr(value, attr_name: str) -> bool",
            ("value", "attr_name: str"),
            "判断对象是否包含指定属性或方法。",
        ),
    ),
    "unsafe_cast": (
        (
            "def unsafe_cast[ref[T]](ptr) -> ref[T]",
            ("ptr",),
            "将 uref / vref 强转为具体 ref[T] 指针。",
        ),
    ),
}

_FROM_IMPORT_NAMES_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:@\w+\s+)?from\s+([A-Za-z_][A-Za-z0-9_.]*)\s+import\s+([A-Za-z0-9_,\s]*)$"
)
_IMPORT_MODULE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:@\w+\s+)?(?:import|from)\s+([A-Za-z0-9_.]*)$"
)
_TRAILING_DOT_RE: Final[re.Pattern[str]] = re.compile(
    r"\.([A-Za-z_][A-Za-z0-9_]*)?$"
)
_TRAILING_IDENT_RE: Final[re.Pattern[str]] = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)$"
)
_FLOAT_BEFORE_DOT_RE: Final[re.Pattern[str]] = re.compile(r"(?:^|[^A-Za-z0-9_])\d+$")


@dataclass(frozen=True, slots=True)
class _DotContext:
    """描述光标前紧邻的成员访问上下文 ``<receiver_text>.<member_prefix>``。"""

    dot_col: int
    receiver_start_col: int
    receiver_end_col: int
    receiver_text: str
    member_prefix: str


@dataclass(frozen=True, slots=True)
class _ResolvedReceiver:
    """保存容错恢复后解析出的点号左侧接收者实体与类型。"""

    module_target: HirModule | None
    expr_type: HirType | None
    is_exception_binding: bool
    index: HirQueryIndex


@dataclass(frozen=True, slots=True)
class _CallCursorContext:
    """描述光标所在的最内层未闭合函数或方法调用帧。"""

    open_paren_line: int
    open_paren_col: int
    comma_count: int
    receiver_text: str | None
    dot_line: int | None
    dot_col: int | None
    callee_name: str


@dataclass(frozen=True, slots=True)
class _MethodSpec:
    """描述容器或基础类型内建方法的补全与签名结构。"""

    name: str
    params: tuple[str, ...]
    return_type: str
    doc: str = ""

    def signature_label(self, owner: str | None = None) -> str:
        prefix = f"{owner}.{self.name}" if owner else self.name
        return f"def {prefix}({', '.join(self.params)}) -> {self.return_type}"


def provide_completions(
    analyzer: WorkspaceDocumentAnalyzer,
    uri: str,
    lsp_pos: lsp_types.Position,
) -> lsp_types.CompletionList:
    """根据光标上下文提供导入补全、未闭合点号成员补全或词法作用域补全。"""

    snap = analyzer.analyze_uri(uri)
    src_pos = lsp_position_to_source_position(lsp_pos, snap.source_lines)
    line_idx = src_pos.line - 1
    line_text = (
        snap.source_lines[line_idx]
        if 0 <= line_idx < len(snap.source_lines)
        else ""
    )
    col = min(max(src_pos.column, 0), len(line_text))
    line_prefix = line_text[:col]

    # 1. import <mod> / from <mod> import <symbol> 补全
    import_ctx = _detect_import_context(line_prefix)
    if import_ctx is not None:
        kind, mod_name, partial = import_ctx
        if kind == "module":
            items = _complete_module_names(analyzer, snap.path, partial)
        else:
            items = _complete_imported_symbols(analyzer, snap, mod_name, partial)
        return lsp_types.CompletionList(is_incomplete=False, items=items)

    # 2. <receiver>.<member_prefix> 点号成员容错补全
    dot_ctx = _detect_dot_context(line_prefix)
    if dot_ctx is not None:
        resolved = _resolve_dot_receiver(
            analyzer=analyzer,
            snap=snap,
            line_1based=src_pos.line,
            cursor_col=col,
            dot_ctx=dot_ctx,
        )
        if resolved is not None:
            items = _complete_members_for_receiver(resolved, dot_ctx.member_prefix)
            return lsp_types.CompletionList(is_incomplete=False, items=items)
        return lsp_types.CompletionList(is_incomplete=False, items=[])

    # 3. 局部/类/模块/内建词法作用域补全
    ident_match = _TRAILING_IDENT_RE.search(line_prefix)
    ident_prefix = ident_match.group(1) if ident_match is not None else ""
    active_index = _best_index_for_incomplete_line(analyzer, snap, src_pos.line)
    items = _complete_lexical_scope(
        index=active_index,
        line_1based=src_pos.line,
        ident_prefix=ident_prefix,
    )
    return lsp_types.CompletionList(is_incomplete=False, items=items)


def provide_signature_help(
    analyzer: WorkspaceDocumentAnalyzer,
    uri: str,
    lsp_pos: lsp_types.Position,
) -> lsp_types.SignatureHelp | None:
    """解析光标外围未闭合调用，展示全部重载签名并高亮当前活跃参数。"""

    snap = analyzer.analyze_uri(uri)
    if not snap.source_lines:
        return None
    src_pos = lsp_position_to_source_position(lsp_pos, snap.source_lines)
    call_ctx = _scan_enclosing_call(snap.source_lines, src_pos.line, src_pos.column)
    if call_ctx is None:
        return None

    signatures: list[lsp_types.SignatureInformation] = []
    preferred_func: HirNode | None = _resolved_call_target_if_complete(
        snap.index,
        call_ctx.open_paren_line,
        call_ctx.open_paren_col,
    )
    candidate_nodes: list[HirNode | None] = []

    if (
        call_ctx.receiver_text is not None
        and call_ctx.dot_line is not None
        and call_ctx.dot_col is not None
    ):
        dot_line_text = snap.source_lines[call_ctx.dot_line - 1]
        rec_end = call_ctx.dot_col - 1
        while rec_end >= 0 and dot_line_text[rec_end].isspace():
            rec_end -= 1
        rec_start = max(0, rec_end - len(call_ctx.receiver_text) + 1)
        dot_ctx = _DotContext(
            dot_col=call_ctx.dot_col,
            receiver_start_col=rec_start,
            receiver_end_col=rec_end,
            receiver_text=call_ctx.receiver_text,
            member_prefix=call_ctx.callee_name,
        )
        resolved = _resolve_dot_receiver(
            analyzer=analyzer,
            snap=snap,
            line_1based=call_ctx.dot_line,
            cursor_col=call_ctx.open_paren_col,
            dot_ctx=dot_ctx,
            strip_to_eol=True,
        )
        if resolved is not None:
            signatures, candidate_nodes = _signatures_for_member_call(
                resolved,
                call_ctx.callee_name,
            )
    else:
        active_index = _best_index_for_incomplete_line(
            analyzer,
            snap,
            call_ctx.open_paren_line,
        )
        signatures, candidate_nodes = _signatures_for_name_call(
            active_index,
            call_ctx.callee_name,
        )

    if not signatures:
        return None

    active_sig = _select_active_signature(
        signatures=signatures,
        candidate_nodes=candidate_nodes,
        preferred_target=preferred_func,
        comma_count=call_ctx.comma_count,
    )
    chosen_params = signatures[active_sig].parameters or []
    if chosen_params:
        last_label = str(chosen_params[-1].label)
        if last_label.startswith("*") and not last_label.startswith("**"):
            active_param = min(call_ctx.comma_count, len(chosen_params) - 1)
        else:
            active_param = min(call_ctx.comma_count, len(chosen_params) - 1)
    else:
        active_param = 0

    return lsp_types.SignatureHelp(
        signatures=signatures,
        active_signature=active_sig,
        active_parameter=active_param,
    )


# ---------------------------------------------------------------------------
# 1. 行内语法扫描器（import / 点号接收者 / 未闭合调用括号）
# ---------------------------------------------------------------------------


def _strip_line_comment_preserving_len(line: str) -> str:
    """将行尾注释替换为等长空格，同时将字符串内部字符遮罩为空格以简化括号配对。"""

    chars = list(line)
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(chars):
        if in_quote is not None:
            if escaped:
                escaped = False
                chars[idx] = " "
                continue
            if ch == "\\":
                escaped = True
                chars[idx] = " "
                continue
            if ch == in_quote:
                in_quote = None
            else:
                chars[idx] = " "
            continue
        if ch in ('"', "'"):
            in_quote = ch
            continue
        if ch == "#":
            for j in range(idx, len(chars)):
                chars[j] = " "
            break
    return "".join(chars)


def _is_inside_string_or_comment(line_prefix: str) -> bool:
    """判断当前光标前缀末尾是否处于未闭合字符串字面量或 ``#`` 注释内。"""

    in_quote: str | None = None
    escaped = False
    for ch in line_prefix:
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "#":
            return True
    return in_quote is not None


def _detect_import_context(line_prefix: str) -> tuple[str, str, str] | None:
    if _is_inside_string_or_comment(line_prefix):
        return None
    from_match = _FROM_IMPORT_NAMES_RE.match(line_prefix)
    if from_match is not None:
        mod_name = from_match.group(1)
        names_tail = from_match.group(2)
        last_piece = names_tail.rsplit(",", 1)[-1].strip()
        return ("from_names", mod_name, last_piece)
    imp_match = _IMPORT_MODULE_RE.match(line_prefix)
    if imp_match is not None:
        return ("module", "", imp_match.group(1).strip())
    return None


def _extract_receiver_before_dot(line_text: str, dot_col: int) -> tuple[int, int, str] | None:
    """从 ``dot_col`` 向左跳过空白并按配对括号提取完整接收者后缀表达式。"""

    end_idx = dot_col - 1
    while end_idx >= 0 and line_text[end_idx].isspace():
        end_idx -= 1
    if end_idx < 0:
        return None
    if line_text[end_idx] == ".":
        return None
    if _FLOAT_BEFORE_DOT_RE.search(line_text[: end_idx + 1]):
        return None

    idx = end_idx
    paren_depth = 0
    bracket_depth = 0
    in_quote: str | None = None

    while idx >= 0:
        ch = line_text[idx]
        if in_quote is not None:
            if ch == in_quote and (idx == 0 or line_text[idx - 1] != "\\"):
                in_quote = None
            idx -= 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
            idx -= 1
            continue
        if ch == ")":
            paren_depth += 1
            idx -= 1
            continue
        if ch == "]":
            bracket_depth += 1
            idx -= 1
            continue
        if ch == "(":
            if paren_depth > 0:
                paren_depth -= 1
                idx -= 1
                continue
            break
        if ch == "[":
            if bracket_depth > 0:
                bracket_depth -= 1
                idx -= 1
                continue
            break
        if paren_depth > 0 or bracket_depth > 0:
            idx -= 1
            continue
        if ch.isalnum() or ch in ("_", "."):
            idx -= 1
            continue
        break

    start_idx = idx + 1
    receiver = line_text[start_idx : end_idx + 1].strip()
    if not receiver:
        return None
    return (start_idx, end_idx, receiver)


def _detect_dot_context(line_prefix: str) -> _DotContext | None:
    if _is_inside_string_or_comment(line_prefix):
        return None
    match = _TRAILING_DOT_RE.search(line_prefix)
    if match is None:
        return None
    dot_col = match.start()
    member_prefix = match.group(1) or ""
    extracted = _extract_receiver_before_dot(line_prefix, dot_col)
    if extracted is None:
        return None
    rec_start, rec_end, rec_text = extracted
    return _DotContext(
        dot_col=dot_col,
        receiver_start_col=rec_start,
        receiver_end_col=rec_end,
        receiver_text=rec_text,
        member_prefix=member_prefix,
    )


def _close_unmatched_brackets(prefix: str) -> str:
    """为单行未闭合的 ``(`` 或 ``[`` 自动补齐右括号，以便虚拟源码顺利通过语法分析。"""

    masked = _strip_line_comment_preserving_len(prefix)
    stack: list[str] = []
    matching = {"(": ")", "[": "]", "{": "}"}
    closing = {")": "(", "]": "[", "}": "{"}
    for ch in masked:
        if ch in matching:
            stack.append(matching[ch])
        elif ch in closing and stack and stack[-1] == ch:
            stack.pop()
    return prefix + "".join(reversed(stack))


def _scan_enclosing_call(
    lines: Sequence[str],
    line_1based: int,
    col_0based: int,
) -> _CallCursorContext | None:
    """自光标向左回溯（最多跨 20 行）定位最内层未闭合调用 ``(`` 及顶层逗号计数。"""

    start_line_idx = min(max(line_1based - 1, 0), len(lines) - 1)
    first_line = lines[start_line_idx]
    clamped_col = min(max(col_0based, 0), len(first_line))
    if _is_inside_string_or_comment(first_line[:clamped_col]):
        return None

    min_line_idx = max(0, start_line_idx - 20)
    paren_depth = 0
    bracket_depth = 0
    brace_depth = 0
    comma_count = 0
    open_line_idx = -1
    open_col = -1

    for l_idx in range(start_line_idx, min_line_idx - 1, -1):
        raw_segment = lines[l_idx][:clamped_col] if l_idx == start_line_idx else lines[l_idx]
        masked = _strip_line_comment_preserving_len(raw_segment)
        for c_idx in range(len(masked) - 1, -1, -1):
            ch = masked[c_idx]
            if ch == ")":
                paren_depth += 1
            elif ch == "]":
                bracket_depth += 1
            elif ch == "}":
                brace_depth += 1
            elif ch == "]":
                bracket_depth += 1
            elif ch == "[":
                if bracket_depth > 0:
                    bracket_depth -= 1
            elif ch == "{":
                if brace_depth > 0:
                    brace_depth -= 1
            elif ch == ",":
                if paren_depth == 0 and bracket_depth == 0 and brace_depth == 0:
                    comma_count += 1
            elif ch == "(":
                if paren_depth > 0:
                    paren_depth -= 1
                elif bracket_depth == 0 and brace_depth == 0:
                    open_line_idx = l_idx
                    open_col = c_idx
                    break
        if open_line_idx >= 0:
            break

    if open_line_idx < 0:
        return None

    callee_line = lines[open_line_idx]
    idx = open_col - 1
    while idx >= 0 and callee_line[idx].isspace():
        idx -= 1
    if idx < 0:
        return None

    # 跳过可选泛型实参后缀，如 identity[int64]( 或 Box[str](
    if callee_line[idx] == "]":
        b_depth = 1
        idx -= 1
        while idx >= 0 and b_depth > 0:
            if callee_line[idx] == "]":
                b_depth += 1
            elif callee_line[idx] == "[":
                b_depth -= 1
            idx -= 1
        while idx >= 0 and callee_line[idx].isspace():
            idx -= 1
        if idx < 0:
            return None

    ident_end = idx
    while idx >= 0 and (callee_line[idx].isalnum() or callee_line[idx] == "_"):
        idx -= 1
    callee_name = callee_line[idx + 1 : ident_end + 1]
    if not callee_name or callee_name in _CY_KEYWORDS:
        return None

    while idx >= 0 and callee_line[idx].isspace():
        idx -= 1

    if idx >= 0 and callee_line[idx] == ".":
        dot_col = idx
        extracted = _extract_receiver_before_dot(callee_line, dot_col)
        if extracted is not None:
            _, _, rec_text = extracted
            return _CallCursorContext(
                open_paren_line=open_line_idx + 1,
                open_paren_col=open_col,
                comma_count=comma_count,
                receiver_text=rec_text,
                dot_line=open_line_idx + 1,
                dot_col=dot_col,
                callee_name=callee_name,
            )

    return _CallCursorContext(
        open_paren_line=open_line_idx + 1,
        open_paren_col=open_col,
        comma_count=comma_count,
        receiver_text=None,
        dot_line=None,
        dot_col=None,
        callee_name=callee_name,
    )


# ---------------------------------------------------------------------------
# 2. 虚拟源码修补与接收者类型恢复
# ---------------------------------------------------------------------------


def _leading_indent(line: str) -> str:
    idx = 0
    while idx < len(line) and line[idx] in (" ", "\t"):
        idx += 1
    return line[:idx]


def _best_index_for_incomplete_line(
    analyzer: WorkspaceDocumentAnalyzer,
    snap: DocumentSnapshot,
    line_1based: int,
) -> HirQueryIndex | None:
    """在当前行存在半成品语法错误时，尝试以虚拟 ``pass`` 占位行恢复最新语义索引。"""

    if snap.hir_module is not None and snap.index is not None and not snap.has_syntax_error:
        return snap.index
    line_idx = line_1based - 1
    if 0 <= line_idx < len(snap.source_lines):
        patched_lines = list(snap.source_lines)
        indent = _leading_indent(patched_lines[line_idx])
        patched_lines[line_idx] = f"{indent}pass"
        _, v_idx = analyzer.analyze_virtual_source(snap.uri, "\n".join(patched_lines) + "\n")
        if v_idx is not None:
            return v_idx
    return snap.index or analyzer.last_good_index_for(snap.uri)


def _extract_receiver_from_index(
    idx: HirQueryIndex,
    line_1based: int,
    rec_start_col: int,
    rec_end_col: int,
) -> _ResolvedReceiver | None:
    """在已构建的 ``HirQueryIndex`` 中按接收者起止列提取匹配的模块或表达式类型。"""

    chain = idx.node_chain_at(line_1based, rec_end_col)
    if not chain:
        return None

    expected_end = SourcePosition(line=line_1based, column=rec_end_col + 1)
    best_expr: HirExpression | None = None
    for candidate in reversed(chain):
        if not isinstance(candidate, HirExpression) or candidate.span is None:
            continue
        if (
            candidate.span.end == expected_end
            and candidate.span.start.line == line_1based
            and candidate.span.start.column >= rec_start_col
        ):
            best_expr = candidate
            break
    if best_expr is None:
        best_expr = next((n for n in chain if isinstance(n, HirExpression)), None)
    if best_expr is None:
        return None

    if isinstance(best_expr, HirNameRef):
        if isinstance(best_expr.resolved_def, HirModule):
            return _ResolvedReceiver(
                module_target=best_expr.resolved_def,
                expr_type=None,
                is_exception_binding=False,
                index=idx,
            )
        if isinstance(best_expr.resolved_def, (HirClass, HirProtocol)):
            return _ResolvedReceiver(
                module_target=None,
                expr_type=HirTypeObjectType(
                    inner=HirUnresolvedType(name=best_expr.resolved_def.name)
                ),
                is_exception_binding=False,
                index=idx,
            )
        if (
            isinstance(best_expr.resolved_def, HirVarDecl)
            and best_expr.resolved_def.is_exception_binding
        ):
            return _ResolvedReceiver(
                module_target=None,
                expr_type=best_expr.resolved_type,
                is_exception_binding=True,
                index=idx,
            )

    if best_expr.resolved_type is not None:
        return _ResolvedReceiver(
            module_target=None,
            expr_type=best_expr.resolved_type,
            is_exception_binding=False,
            index=idx,
        )
    return None


def _resolve_dot_receiver(
    *,
    analyzer: WorkspaceDocumentAnalyzer,
    snap: DocumentSnapshot,
    line_1based: int,
    cursor_col: int,
    dot_ctx: _DotContext,
    strip_to_eol: bool = False,
) -> _ResolvedReceiver | None:
    """通过两阶段内存虚拟行修补 + 最近成功索引回退，解析点号左侧接收者类型。"""

    line_idx = line_1based - 1
    if not (0 <= line_idx < len(snap.source_lines)):
        return None
    orig_line = snap.source_lines[line_idx]
    tail_after_cursor = "" if strip_to_eol else orig_line[cursor_col:]

    # 阶段 1：保留当前缩进与分支作用域，用 `<indent>(<receiver>)` 避免裸标识符被解析为变量声明
    indent = _leading_indent(orig_line)
    patched_lines_1 = list(snap.source_lines)
    patched_lines_1[line_idx] = f"{indent}({dot_ctx.receiver_text})"
    _, idx_1 = analyzer.analyze_virtual_source(snap.uri, "\n".join(patched_lines_1) + "\n")
    if idx_1 is not None:
        rec_start_1 = len(indent) + 1
        rec_end_1 = rec_start_1 + len(dot_ctx.receiver_text) - 1
        found_1 = _extract_receiver_from_index(
            idx_1,
            line_1based,
            rec_start_1,
            rec_end_1,
        )
        if found_1 is not None:
            return found_1

    # 阶段 2：剥离 `.<member_prefix>` 并补齐当前行未闭合括号（保留同行前序表达式上下文）
    patched_lines_2 = list(snap.source_lines)
    prefix_before_dot = orig_line[: dot_ctx.dot_col]
    if not tail_after_cursor.strip():
        patched_lines_2[line_idx] = _close_unmatched_brackets(prefix_before_dot)
    else:
        patched_lines_2[line_idx] = prefix_before_dot + tail_after_cursor
    _, idx_2 = analyzer.analyze_virtual_source(snap.uri, "\n".join(patched_lines_2) + "\n")
    if idx_2 is not None:
        found_2 = _extract_receiver_from_index(
            idx_2,
            line_1based,
            dot_ctx.receiver_start_col,
            dot_ctx.receiver_end_col,
        )
        if found_2 is not None:
            return found_2

    # 阶段 3：回退到最近一次有效索引按简单标识符查找（抵御前序行的语法残缺）
    fallback_idx = snap.index or analyzer.last_good_index_for(snap.uri)
    if fallback_idx is not None:
        return _fallback_lookup_receiver_by_name(
            fallback_idx,
            line_1based,
            dot_ctx.receiver_text,
        )
    return None


def _fallback_lookup_receiver_by_name(
    idx: HirQueryIndex,
    line_1based: int,
    receiver_text: str,
) -> _ResolvedReceiver | None:
    if not receiver_text.isidentifier():
        return None
    for decl in idx.hir_module.declarations:
        if isinstance(decl, HirModule) and decl.name == receiver_text:
            return _ResolvedReceiver(decl, None, False, idx)
    for imp in idx.hir_module.imports:
        for mod in imp.import_metadata.resolved_modules:
            if isinstance(mod, HirModule) and mod.name == receiver_text:
                return _ResolvedReceiver(mod, None, False, idx)
    if receiver_text in idx.classes_by_name():
        return _ResolvedReceiver(
            None,
            HirTypeObjectType(inner=HirUnresolvedType(name=receiver_text)),
            False,
            idx,
        )
    enclosing_fn, enclosing_cls = _find_enclosing_function_and_class(idx, line_1based)
    if receiver_text == "self" and enclosing_cls is not None:
        return _ResolvedReceiver(
            None,
            HirUnresolvedType(name=enclosing_cls.name),
            False,
            idx,
        )
    if enclosing_fn is not None:
        for param in enclosing_fn.params:
            if param.name == receiver_text:
                p_type = param.resolved_type or param.type_annotation
                if p_type is not None:
                    return _ResolvedReceiver(None, p_type, False, idx)
        for local_var in _collect_function_locals(enclosing_fn, line_1based):
            if local_var.name == receiver_text:
                v_type = local_var.resolved_type or local_var.type_annotation
                if v_type is not None:
                    return _ResolvedReceiver(
                        None,
                        v_type,
                        local_var.is_exception_binding,
                        idx,
                    )
    for decl in idx.hir_module.declarations:
        if isinstance(decl, HirVarDecl) and decl.name == receiver_text:
            v_type = decl.resolved_type or decl.type_annotation
            if v_type is not None:
                return _ResolvedReceiver(None, v_type, False, idx)
    return None


# ---------------------------------------------------------------------------
# 3. 补全候选组装（模块 / 点号成员 / 词法作用域）
# ---------------------------------------------------------------------------


def _matches_prefix(name: str, prefix: str) -> bool:
    if not prefix:
        return True
    return name.lower().startswith(prefix.lower())


def _complete_module_names(
    analyzer: WorkspaceDocumentAnalyzer,
    doc_path: Path,
    partial: str,
) -> list[lsp_types.CompletionItem]:
    seen: set[str] = set()
    items: list[lsp_types.CompletionItem] = []
    search_dirs: list[tuple[Path, str]] = [(analyzer.builtins_dir, "builtin module")]
    for raw_dir in analyzer.search_paths_for(doc_path):
        search_dirs.append((Path(raw_dir), "workspace module"))

    resolved_self = doc_path.resolve()
    for folder, tag in search_dirs:
        if not folder.is_dir():
            continue
        for cy_file in sorted(folder.glob("*.cy")):
            if cy_file.resolve() == resolved_self:
                continue
            stem = cy_file.stem
            if stem in seen or stem.startswith("_") or not _matches_prefix(stem, partial):
                continue
            seen.add(stem)
            items.append(
                lsp_types.CompletionItem(
                    label=stem,
                    kind=lsp_types.CompletionItemKind.Module,
                    detail=f"module {stem} ({tag})",
                )
            )
    return items


def _export_decls_to_completion_items(
    exported: Iterable[tuple[str, HirNode]],
    prefix: str,
) -> list[lsp_types.CompletionItem]:
    grouped_funcs: dict[str, list[HirFunction]] = {}
    other_decls: list[tuple[str, HirNode]] = []
    for pub_name, decl in exported:
        if not _matches_prefix(pub_name, prefix):
            continue
        if isinstance(decl, HirFunction):
            if not is_specialized_function_instance(decl):
                grouped_funcs.setdefault(pub_name, []).append(decl)
        else:
            other_decls.append((pub_name, decl))

    items: list[lsp_types.CompletionItem] = []
    seen: set[str] = set()
    for fn_name, overloads in grouped_funcs.items():
        seen.add(fn_name)
        primary = format_function_signature(overloads[0])
        suffix = f" (+{len(overloads) - 1} overloads)" if len(overloads) > 1 else ""
        doc_lines = "\n".join(format_function_signature(fn) for fn in overloads)
        items.append(
            lsp_types.CompletionItem(
                label=fn_name,
                kind=lsp_types.CompletionItemKind.Function,
                detail=f"{primary}{suffix}",
                documentation=lsp_types.MarkupContent(
                    kind=lsp_types.MarkupKind.Markdown,
                    value=f"```cy\n{doc_lines}\n```",
                ),
            )
        )
    for pub_name, decl in other_decls:
        if pub_name in seen:
            continue
        seen.add(pub_name)
        if isinstance(decl, HirClass):
            items.append(
                lsp_types.CompletionItem(
                    label=pub_name,
                    kind=lsp_types.CompletionItemKind.Class,
                    detail=f"class {decl.name}",
                )
            )
        elif isinstance(decl, HirProtocol):
            items.append(
                lsp_types.CompletionItem(
                    label=pub_name,
                    kind=lsp_types.CompletionItemKind.Interface,
                    detail=f"protocol {decl.name}",
                )
            )
        elif isinstance(decl, HirTypeAlias):
            items.append(
                lsp_types.CompletionItem(
                    label=pub_name,
                    kind=lsp_types.CompletionItemKind.Struct,
                    detail=f"type {decl.name} = {format_cy_source_type(decl.target_type)}",
                )
            )
        elif isinstance(decl, HirVarDecl):
            v_type = format_cy_source_type(decl.resolved_type or decl.type_annotation)
            items.append(
                lsp_types.CompletionItem(
                    label=pub_name,
                    kind=lsp_types.CompletionItemKind.Variable,
                    detail=f"{pub_name}: {v_type}",
                )
            )
    return items


def _complete_imported_symbols(
    analyzer: WorkspaceDocumentAnalyzer,
    snap: DocumentSnapshot,
    module_name: str,
    partial: str,
) -> list[lsp_types.CompletionItem]:
    target_mod: HirModule | None = None
    active_mod = snap.hir_module
    if active_mod is not None:
        for imp in active_mod.imports:
            if imp.module == module_name:
                for mod in imp.import_metadata.resolved_modules:
                    if isinstance(mod, HirModule):
                        target_mod = mod
                        break
    if target_mod is None:
        target_mod = analyzer.load_imported_module(snap.path, module_name)
    if target_mod is None:
        return []
    return _export_decls_to_completion_items(iter_exported_decls(target_mod), partial)


def _builtin_container_or_primitive_methods(
    inner_type: HirType,
    *,
    is_cref: bool,
) -> list[_MethodSpec]:
    """按 Cy 语义分析器支持的精确内建成员列表返回容器或基础类型方法规格。"""

    if isinstance(inner_type, HirListType):
        elem = format_cy_source_type(inner_type.inner)
        specs: list[_MethodSpec] = []
        if not is_cref:
            specs.append(
                _MethodSpec("append", (f"item: {elem}",), "None", "在列表尾部追加元素。")
            )
        specs.append(
            _MethodSpec(
                "contains",
                (f"item: {elem}",),
                "bool",
                "判断列表是否包含指定元素。",
            )
        )
        return specs

    if isinstance(inner_type, HirArrayType):
        elem = format_cy_source_type(inner_type.inner)
        return [
            _MethodSpec(
                "contains",
                (f"item: {elem}",),
                "bool",
                "判断定长数组是否包含指定元素。",
            )
        ]

    if isinstance(inner_type, HirTupleType):
        return [_MethodSpec("contains", ("item",), "bool", "判断元组是否包含指定元素。")]

    if isinstance(inner_type, HirSetType):
        elem = format_cy_source_type(inner_type.inner)
        specs = []
        if not is_cref:
            specs.append(_MethodSpec("add", (f"item: {elem}",), "None", "向集合插入元素。"))
            specs.append(_MethodSpec("remove", (f"item: {elem}",), "None", "从集合移除元素。"))
        specs.append(
            _MethodSpec(
                "contains",
                (f"item: {elem}",),
                "bool",
                "判断集合是否包含指定元素。",
            )
        )
        return specs

    if isinstance(inner_type, HirDictType):
        k_str = format_cy_source_type(inner_type.key)
        v_str = format_cy_source_type(inner_type.value)
        specs = [
            _MethodSpec("contains", (f"key: {k_str}",), "bool", "判断字典是否包含指定键。"),
        ]
        if not is_cref:
            specs.append(
                _MethodSpec("remove", (f"key: {k_str}",), "None", "删除字典中的指定键。")
            )
        specs.append(
            _MethodSpec(
                "values",
                (),
                f"dict.values[{k_str}, {v_str}]",
                "返回字典值迭代视图。",
            )
        )
        specs.append(
            _MethodSpec(
                "items",
                (),
                f"dict.items[{k_str}, {v_str}]",
                "返回字典键值对迭代视图。",
            )
        )
        return specs

    if isinstance(inner_type, HirPrimitiveType):
        kind_name = inner_type.kind.name.lower()
        grounded_type = PRIMITIVE_TYPES.get(kind_name)
        if grounded_type is None:
            return []
        prim_specs: list[_MethodSpec] = []
        for m_name, overloads in sorted(grounded_type.methods.items()):
            if m_name.startswith("_"):
                continue
            for gf in overloads:
                # GroundedFunction.params 首项是接收者自身类型（self），跳过首项展示调用参数
                arg_types = gf.params[1:] if len(gf.params) >= 1 else ()
                param_labels = tuple(
                    f"arg{i + 1}: {t_name}" for i, t_name in enumerate(arg_types)
                )
                prim_specs.append(
                    _MethodSpec(
                        name=m_name,
                        params=param_labels,
                        return_type=gf.return_type,
                    )
                )
        return prim_specs

    return []


def _unwrap_receiver_type(
    raw_type: HirType,
    index: HirQueryIndex,
) -> tuple[HirType, bool, bool]:
    """解包 ``ref``/``cref``/``vref`` 及类型别名，返回 ``(inner_type, is_cref, is_vref)``。"""

    is_cref = isinstance(raw_type, HirCrefType)
    is_vref = isinstance(raw_type, HirVrefType)
    current = raw_type
    if isinstance(current, (HirRefType, HirCrefType, HirVrefType)):
        current = current.inner
    if isinstance(current, HirUnresolvedType) and current.name in index.type_aliases_by_name():
        alias_target = index.type_aliases_by_name()[current.name].target_type
        if alias_target is not None:
            current = alias_target
    return (current, is_cref, is_vref)


def _complete_members_for_receiver(
    resolved: _ResolvedReceiver,
    member_prefix: str,
) -> list[lsp_types.CompletionItem]:
    if resolved.module_target is not None:
        return _export_decls_to_completion_items(
            iter_exported_decls(resolved.module_target),
            member_prefix,
        )

    items: list[lsp_types.CompletionItem] = []
    if resolved.is_exception_binding or (
        resolved.expr_type is not None and is_exception_record_type(resolved.expr_type)
    ):
        for exc_field in EXCEPTION_RECORD_FIELDS:
            if _matches_prefix(exc_field.name, member_prefix):
                f_type = format_cy_source_type(exc_field.type)
                items.append(
                    lsp_types.CompletionItem(
                        label=exc_field.name,
                        kind=lsp_types.CompletionItemKind.Field,
                        detail=f"(exception field) {exc_field.name}: {f_type}",
                    )
                )
        return items

    if resolved.expr_type is None:
        return []

    inner_type, is_cref, is_vref = _unwrap_receiver_type(resolved.expr_type, resolved.index)

    # 类型对象（如 Point.）只暴露 @staticmethod 静态方法
    if isinstance(inner_type, HirTypeObjectType):
        target_inner = inner_type.inner
        if isinstance(target_inner, (HirUnresolvedType, HirGenericClassType)):
            cls = resolved.index.classes_by_name().get(target_inner.name)
            if cls is not None:
                return _complete_class_members(
                    cls=cls,
                    classes_map=resolved.index.classes_by_name(),
                    member_prefix=member_prefix,
                    is_cref=False,
                    is_vref=False,
                    static_only=True,
                )
        return []

    # slice 内建结构体字段
    if isinstance(inner_type, HirUnresolvedType) and inner_type.name == "slice":
        slice_fields = (
            ("start", "int64"),
            ("stop", "int64"),
            ("step", "int64"),
            ("has_start", "bool"),
            ("has_stop", "bool"),
            ("has_step", "bool"),
        )
        for f_name, f_type in slice_fields:
            if _matches_prefix(f_name, member_prefix):
                items.append(
                    lsp_types.CompletionItem(
                        label=f_name,
                        kind=lsp_types.CompletionItemKind.Field,
                        detail=f"slice.{f_name}: {f_type}",
                    )
                )
        return items

    # variant 联合类型：取各成员分支公共可用成员的交集
    if isinstance(inner_type, HirVariantType) and inner_type.members:
        branch_maps: list[dict[str, lsp_types.CompletionItem]] = []
        for branch_t in inner_type.members:
            sub_resolved = _ResolvedReceiver(
                module_target=None,
                expr_type=HirCrefType(inner=branch_t) if is_cref else branch_t,
                is_exception_binding=False,
                index=resolved.index,
            )
            sub_items = _complete_members_for_receiver(sub_resolved, member_prefix)
            branch_maps.append({it.label: it for it in sub_items})
        common_keys = set(branch_maps[0])
        for bmap in branch_maps[1:]:
            common_keys &= set(bmap)
        return [branch_maps[0][k] for k in sorted(common_keys)]

    # 类与协议实例成员
    if isinstance(inner_type, (HirUnresolvedType, HirGenericClassType)):
        cls = resolved.index.classes_by_name().get(inner_type.name)
        if cls is not None:
            return _complete_class_members(
                cls=cls,
                classes_map=resolved.index.classes_by_name(),
                member_prefix=member_prefix,
                is_cref=is_cref,
                is_vref=is_vref,
                static_only=False,
            )
        proto = resolved.index.protocols_by_name().get(inner_type.name)
        if proto is not None:
            return _complete_protocol_members(proto, member_prefix)

    # 内建容器与基础类型方法
    seen_methods: dict[str, list[_MethodSpec]] = {}
    for spec in _builtin_container_or_primitive_methods(inner_type, is_cref=is_cref):
        if _matches_prefix(spec.name, member_prefix):
            seen_methods.setdefault(spec.name, []).append(spec)

    owner_label = format_cy_source_type(inner_type)
    for m_name, overloads in seen_methods.items():
        primary = overloads[0].signature_label(owner_label)
        suffix = f" (+{len(overloads) - 1} overloads)" if len(overloads) > 1 else ""
        doc_code = "\n".join(ov.signature_label(owner_label) for ov in overloads)
        doc_extra = f"\n\n{overloads[0].doc}" if overloads[0].doc else ""
        items.append(
            lsp_types.CompletionItem(
                label=m_name,
                kind=lsp_types.CompletionItemKind.Method,
                detail=f"{primary}{suffix}",
                documentation=lsp_types.MarkupContent(
                    kind=lsp_types.MarkupKind.Markdown,
                    value=f"```cy\n{doc_code}\n```{doc_extra}",
                ),
            )
        )
    return items


def _complete_class_members(
    *,
    cls: HirClass,
    classes_map: dict[str, HirClass],
    member_prefix: str,
    is_cref: bool,
    is_vref: bool,
    static_only: bool,
) -> list[lsp_types.CompletionItem]:
    items: list[lsp_types.CompletionItem] = []
    seen_fields: set[str] = set()
    method_groups: dict[str, list[HirFunction]] = {}
    lineage = class_hierarchy(cls, classes_map) or [cls]

    if not is_vref and not static_only:
        merged_fields: dict[str, HirType | None] = {}
        for ancestor in lineage:
            for fname, ftype in ancestor.declared_field_types.items():
                merged_fields[fname] = ftype
            for fname, ftype in ancestor.field_types.items():
                merged_fields[fname] = ftype
            for member in ancestor.members:
                if isinstance(member, HirVarDecl):
                    merged_fields.setdefault(
                        member.name,
                        member.resolved_type or member.type_annotation,
                    )
        for fname, ftype in merged_fields.items():
            if fname in seen_fields or not _matches_prefix(fname, member_prefix):
                continue
            if fname.startswith("__") and not member_prefix.startswith("_"):
                continue
            seen_fields.add(fname)
            items.append(
                lsp_types.CompletionItem(
                    label=fname,
                    kind=lsp_types.CompletionItemKind.Field,
                    detail=f"{cls.name}.{fname}: {format_cy_source_type(ftype)}",
                )
            )

    allow_dunder = member_prefix.startswith("_")
    for ancestor in reversed(lineage):
        for member in ancestor.members:
            if not isinstance(member, HirFunction) or is_specialized_function_instance(member):
                continue
            m_name = member.symbol_identity.source_name or member.name
            if not _matches_prefix(m_name, member_prefix):
                continue
            if m_name.startswith("__") and not allow_dunder:
                continue
            is_static = decorators_mark_staticmethod(member.decorator_calls)
            if static_only and not is_static:
                continue
            if is_vref and (not member.is_interface_abi or is_static):
                continue
            if is_cref and not (
                is_static or decorators_mark_const_method(member.decorator_calls)
            ):
                continue
            bucket = method_groups.setdefault(m_name, [])
            if member not in bucket:
                bucket.append(member)

    for m_name, overloads in method_groups.items():
        primary = format_function_signature(overloads[0], owner_name=cls.name)
        suffix = f" (+{len(overloads) - 1} overloads)" if len(overloads) > 1 else ""
        doc_lines = "\n".join(
            format_function_signature(fn, owner_name=cls.name) for fn in overloads
        )
        items.append(
            lsp_types.CompletionItem(
                label=m_name,
                kind=lsp_types.CompletionItemKind.Method,
                detail=f"{primary}{suffix}",
                documentation=lsp_types.MarkupContent(
                    kind=lsp_types.MarkupKind.Markdown,
                    value=f"```cy\n{doc_lines}\n```",
                ),
            )
        )
    return items


def _complete_protocol_members(
    proto: HirProtocol,
    member_prefix: str,
) -> list[lsp_types.CompletionItem]:
    items: list[lsp_types.CompletionItem] = []
    grouped: dict[str, list[HirProtocolMethod]] = {}
    for pm in proto.methods:
        if _matches_prefix(pm.name, member_prefix):
            grouped.setdefault(pm.name, []).append(pm)
    for m_name, overloads in grouped.items():
        primary = format_function_signature(overloads[0], owner_name=proto.name)
        suffix = f" (+{len(overloads) - 1} overloads)" if len(overloads) > 1 else ""
        items.append(
            lsp_types.CompletionItem(
                label=m_name,
                kind=lsp_types.CompletionItemKind.Method,
                detail=f"{primary}{suffix}",
            )
        )
    return items


def _find_enclosing_function_and_class(
    idx: HirQueryIndex,
    line_1based: int,
) -> tuple[HirFunction | None, HirClass | None]:
    enclosing_cls: HirClass | None = None
    enclosing_fn: HirFunction | None = None
    for decl in idx.hir_module.declarations:
        if decl.span is None or decl.span.is_synthetic:
            continue
        if isinstance(decl, HirClass) and not decl.is_generic_class_instance:
            if decl.span.start.line <= line_1based <= decl.span.end.line:
                enclosing_cls = decl
                for member in decl.members:
                    if (
                        isinstance(member, HirFunction)
                        and not is_specialized_function_instance(member)
                        and member.span is not None
                        and member.span.start.line <= line_1based <= member.span.end.line
                    ):
                        enclosing_fn = member
        elif (
            isinstance(decl, HirFunction)
            and not is_specialized_function_instance(decl)
            and not decl.symbol_identity.owner_name
        ):
            if decl.span.start.line <= line_1based <= decl.span.end.line:
                enclosing_fn = decl
    return (enclosing_fn, enclosing_cls)


def _collect_function_locals(func: HirFunction, max_line_1based: int) -> list[HirVarDecl]:
    """遍历函数体语句收集在光标行及之前声明的用户局部变量。"""

    results: list[HirVarDecl] = []
    seen_names: set[str] = set()

    def _visit(obj: object) -> None:
        if isinstance(obj, HirVarDecl):
            if (
                not obj.is_implicit_assignment_helper
                and not obj.is_synthetic_call_unpack_temp
                and obj.parameter_declaration is None
                and not obj.name.startswith("__")
                and (obj.span is None or obj.span.start.line <= max_line_1based)
                and obj.name not in seen_names
            ):
                seen_names.add(obj.name)
                results.append(obj)
            if obj.initializer is not None:
                _visit(obj.initializer)
            return
        if isinstance(obj, HirFunction):
            return
        if isinstance(obj, (list, tuple)):
            for item in obj:
                _visit(item)
            return
        if isinstance(obj, dict):
            for val in obj.values():
                _visit(val)
            return
        if isinstance(obj, HirNode):
            child_attrs = (
                "body",
                "then_body",
                "else_body",
                "cases",
                "handlers",
                "final_body",
                "target",
                "iter",
            )
            for attr_name in child_attrs:
                child = getattr(obj, attr_name, None)  # noqa: B009
                if child is not None:
                    _visit(child)

    _visit(func.body)
    return results


def _complete_lexical_scope(
    *,
    index: HirQueryIndex | None,
    line_1based: int,
    ident_prefix: str,
) -> list[lsp_types.CompletionItem]:
    items: list[lsp_types.CompletionItem] = []
    seen: set[str] = set()

    def _add(item: lsp_types.CompletionItem) -> None:
        if item.label in seen or not _matches_prefix(item.label, ident_prefix):
            return
        seen.add(item.label)
        items.append(item)

    if index is not None:
        enclosing_fn, enclosing_cls = _find_enclosing_function_and_class(index, line_1based)
        if enclosing_fn is not None:
            for param in enclosing_fn.params:
                p_type = param.resolved_type or param.type_annotation
                t_str = format_cy_source_type(p_type)
                _add(
                    lsp_types.CompletionItem(
                        label=param.name,
                        kind=lsp_types.CompletionItemKind.Variable,
                        detail=f"(parameter) {param.name}: {t_str}",
                        sort_text=f"0_{param.name}",
                    )
                )
            for local_var in _collect_function_locals(enclosing_fn, line_1based):
                v_type = local_var.resolved_type or local_var.type_annotation
                _add(
                    lsp_types.CompletionItem(
                        label=local_var.name,
                        kind=lsp_types.CompletionItemKind.Variable,
                        detail=f"(local) {local_var.name}: {format_cy_source_type(v_type)}",
                        sort_text=f"0_{local_var.name}",
                    )
                )
        elif enclosing_cls is not None:
            for fname, ftype in enclosing_cls.declared_field_types.items():
                _add(
                    lsp_types.CompletionItem(
                        label=fname,
                        kind=lsp_types.CompletionItemKind.Field,
                        detail=f"{enclosing_cls.name}.{fname}: {format_cy_source_type(ftype)}",
                        sort_text=f"0_{fname}",
                    )
                )

        # 导入的模块命名空间
        for decl in index.hir_module.declarations:
            if isinstance(decl, HirModule):
                _add(
                    lsp_types.CompletionItem(
                        label=decl.name,
                        kind=lsp_types.CompletionItemKind.Module,
                        detail=f"module {decl.name}",
                        sort_text=f"1_{decl.name}",
                    )
                )
        for imp in index.hir_module.imports:
            for mod in imp.import_metadata.resolved_modules:
                if isinstance(mod, HirModule):
                    _add(
                        lsp_types.CompletionItem(
                            label=mod.name,
                            kind=lsp_types.CompletionItemKind.Module,
                            detail=f"module {mod.name}",
                            sort_text=f"1_{mod.name}",
                        )
                    )

        # 顶层与导入/builtins 函数、类、协议、类型别名、全局变量
        for fn_name, overloads in index.functions_by_name().items():
            free_overloads = [
                fn for fn in overloads if not fn.symbol_identity.owner_name
            ]
            if not free_overloads or (
                fn_name.startswith("__") and not ident_prefix.startswith("_")
            ):
                continue
            primary = format_function_signature(free_overloads[0])
            suffix = (
                f" (+{len(free_overloads) - 1} overloads)"
                if len(free_overloads) > 1
                else ""
            )
            _add(
                lsp_types.CompletionItem(
                    label=fn_name,
                    kind=lsp_types.CompletionItemKind.Function,
                    detail=f"{primary}{suffix}",
                    sort_text=f"1_{fn_name}",
                )
            )

        for cls_name, cls in index.classes_by_name().items():
            if not cls.is_generic_class_instance:
                _add(
                    lsp_types.CompletionItem(
                        label=cls_name,
                        kind=lsp_types.CompletionItemKind.Class,
                        detail=f"class {cls_name}",
                        sort_text=f"1_{cls_name}",
                    )
                )

        for proto_name in index.protocols_by_name():
            _add(
                lsp_types.CompletionItem(
                    label=proto_name,
                    kind=lsp_types.CompletionItemKind.Interface,
                    detail=f"protocol {proto_name}",
                    sort_text=f"1_{proto_name}",
                )
            )

        for alias_name, alias_decl in index.type_aliases_by_name().items():
            _add(
                lsp_types.CompletionItem(
                    label=alias_name,
                    kind=lsp_types.CompletionItemKind.Struct,
                    detail=f"type {alias_name} = {format_cy_source_type(alias_decl.target_type)}",
                    sort_text=f"1_{alias_name}",
                )
            )

        for decl in index.hir_module.declarations:
            if isinstance(decl, HirVarDecl) and not decl.name.startswith("__"):
                v_type = decl.resolved_type or decl.type_annotation
                _add(
                    lsp_types.CompletionItem(
                        label=decl.name,
                        kind=lsp_types.CompletionItemKind.Variable,
                        detail=f"{decl.name}: {format_cy_source_type(v_type)}",
                        sort_text=f"1_{decl.name}",
                    )
                )

    for b_call in sorted(set(BUILTIN_CALL_NAMES) | set(_CY_SPECIAL_CALL_FORMS)):
        sigs = _CY_SPECIAL_CALL_FORMS.get(b_call)
        detail = sigs[0][0] if sigs else f"builtin {b_call}(...)"
        _add(
            lsp_types.CompletionItem(
                label=b_call,
                kind=lsp_types.CompletionItemKind.Function,
                detail=detail,
                sort_text=f"2_{b_call}",
            )
        )

    for exc_name in sorted(BUILTIN_EXCEPTIONS):
        _add(
            lsp_types.CompletionItem(
                label=exc_name,
                kind=lsp_types.CompletionItemKind.Class,
                detail=f"exception {exc_name}",
                sort_text=f"2_{exc_name}",
            )
        )

    for t_name in _CY_BUILTIN_TYPES:
        _add(
            lsp_types.CompletionItem(
                label=t_name,
                kind=lsp_types.CompletionItemKind.TypeParameter,
                detail=f"type {t_name}",
                sort_text=f"3_{t_name}",
            )
        )

    for kw in _CY_KEYWORDS:
        _add(
            lsp_types.CompletionItem(
                label=kw,
                kind=lsp_types.CompletionItemKind.Keyword,
                detail="keyword",
                sort_text=f"4_{kw}",
            )
        )

    return items


# ---------------------------------------------------------------------------
# 4. 重载签名提示（signatureHelp）构造器
# ---------------------------------------------------------------------------


def _format_param_label(param: HirParam) -> str:
    star = "**" if param.is_kwargs else "*" if param.is_args else ""
    p_type = param.resolved_type or param.type_annotation
    if p_type is not None:
        return f"{star}{param.name}: {format_cy_source_type(p_type)}"
    return f"{star}{param.name}"


def _build_hir_signature_info(
    func: HirFunction | HirProtocolMethod,
    *,
    display_name: str | None = None,
    skip_self: bool = False,
    return_override: str | None = None,
) -> lsp_types.SignatureInformation:
    """将 ``HirFunction`` / ``HirProtocolMethod`` 转换为带独立参数槽的 ``SignatureInformation``。"""

    params_slice: Sequence[HirParam] = func.params
    if (
        skip_self
        and params_slice
        and params_slice[0].name == "self"
        and not (
            isinstance(func, HirFunction)
            and decorators_mark_staticmethod(func.decorator_calls)
        )
    ):
        params_slice = params_slice[1:]

    param_labels = [_format_param_label(p) for p in params_slice]
    gparams = (
        f"[{', '.join(gp.name for gp in func.generic_params)}]"
        if func.generic_params
        else ""
    )
    name = display_name or (
        func.symbol_identity.source_name
        if isinstance(func, HirFunction) and func.symbol_identity.source_name
        else func.name
    )
    ret_text = return_override or format_cy_source_type(func.return_type)
    prefix = "" if return_override is not None else "def "
    label = f"{prefix}{name}{gparams}({', '.join(param_labels)}) -> {ret_text}"
    return lsp_types.SignatureInformation(
        label=label,
        parameters=[lsp_types.ParameterInformation(label=pl) for pl in param_labels],
    )


def _method_spec_to_signature_info(
    spec: _MethodSpec,
    owner: str | None = None,
) -> lsp_types.SignatureInformation:
    doc = (
        lsp_types.MarkupContent(kind=lsp_types.MarkupKind.Markdown, value=spec.doc)
        if spec.doc
        else None
    )
    return lsp_types.SignatureInformation(
        label=spec.signature_label(owner),
        documentation=doc,
        parameters=[lsp_types.ParameterInformation(label=p) for p in spec.params],
    )


def _signatures_for_class_constructor(
    cls: HirClass,
    classes_map: dict[str, HirClass],
) -> tuple[list[lsp_types.SignatureInformation], list[HirNode | None]]:
    overloads = lookup_method_overloads(cls, "__init__", classes_map)
    init_funcs: list[HirFunction] = []
    if overloads is not None:
        init_funcs = [
            fn for fn in overloads.funcs if not is_specialized_function_instance(fn)
        ]
    if not init_funcs:
        for member in cls.members:
            if (
                isinstance(member, HirFunction)
                and (member.symbol_identity.source_name or member.name) == "__init__"
                and not is_specialized_function_instance(member)
            ):
                init_funcs.append(member)

    if init_funcs:
        sigs = [
            _build_hir_signature_info(
                fn,
                display_name=cls.name,
                skip_self=True,
                return_override=cls.name,
            )
            for fn in init_funcs
        ]
        return (sigs, [canonical_declaration(fn) for fn in init_funcs])

    return (
        [
            lsp_types.SignatureInformation(
                label=f"{cls.name}() -> {cls.name}",
                parameters=[],
            )
        ],
        [cls],
    )


def _signatures_for_name_call(
    index: HirQueryIndex | None,
    callee_name: str,
) -> tuple[list[lsp_types.SignatureInformation], list[HirNode | None]]:
    if index is not None:
        cls = index.classes_by_name().get(callee_name)
        if cls is None and callee_name in index.type_aliases_by_name():
            target_t = index.type_aliases_by_name()[callee_name].target_type
            if isinstance(target_t, (HirUnresolvedType, HirGenericClassType)):
                cls = index.classes_by_name().get(target_t.name)
        if cls is not None:
            return _signatures_for_class_constructor(cls, index.classes_by_name())

        fn_overloads = [
            fn
            for fn in index.functions_by_name().get(callee_name, ())
            if not fn.symbol_identity.owner_name and not is_specialized_function_instance(fn)
        ]
        if fn_overloads:
            return (
                [_build_hir_signature_info(fn, display_name=callee_name) for fn in fn_overloads],
                [canonical_declaration(fn) for fn in fn_overloads],
            )

    special = _CY_SPECIAL_CALL_FORMS.get(callee_name)
    if special is not None:
        sigs = [
            lsp_types.SignatureInformation(
                label=sig_label,
                documentation=doc,
                parameters=[lsp_types.ParameterInformation(label=p) for p in params],
            )
            for sig_label, params, doc in special
        ]
        return (sigs, [None] * len(sigs))

    if callee_name in BUILTIN_EXCEPTIONS:
        return (
            [
                lsp_types.SignatureInformation(
                    label=f"{callee_name}(message: str) -> {callee_name}",
                    parameters=[lsp_types.ParameterInformation(label="message: str")],
                ),
                lsp_types.SignatureInformation(
                    label=f"{callee_name}() -> {callee_name}",
                    parameters=[],
                ),
            ],
            [None, None],
        )

    return ([], [])


def _signatures_for_member_call(
    resolved: _ResolvedReceiver,
    method_name: str,
) -> tuple[list[lsp_types.SignatureInformation], list[HirNode | None]]:
    if resolved.module_target is not None:
        mod_funcs: list[HirFunction] = []
        mod_classes: dict[str, HirClass] = {}
        for pub_name, decl in iter_exported_decls(resolved.module_target):
            if isinstance(decl, HirClass):
                mod_classes[decl.name] = decl
            if pub_name != method_name:
                continue
            if isinstance(decl, HirClass):
                return _signatures_for_class_constructor(decl, mod_classes)
            if isinstance(decl, HirFunction) and not is_specialized_function_instance(decl):
                mod_funcs.append(decl)
        if mod_funcs:
            qname = f"{resolved.module_target.name}.{method_name}"
            return (
                [_build_hir_signature_info(fn, display_name=qname) for fn in mod_funcs],
                [canonical_declaration(fn) for fn in mod_funcs],
            )
        return ([], [])

    if resolved.expr_type is None:
        return ([], [])

    inner_type, is_cref, _ = _unwrap_receiver_type(resolved.expr_type, resolved.index)
    static_only = False
    if isinstance(inner_type, HirTypeObjectType):
        inner_type = inner_type.inner
        static_only = True

    if isinstance(inner_type, (HirUnresolvedType, HirGenericClassType)):
        cls = resolved.index.classes_by_name().get(inner_type.name)
        if cls is not None:
            overloads = lookup_method_overloads(
                cls,
                method_name,
                resolved.index.classes_by_name(),
            )
            methods: list[HirFunction] = []
            if overloads is not None:
                methods = [
                    fn for fn in overloads.funcs if not is_specialized_function_instance(fn)
                ]
            if not methods:
                for ancestor in reversed(
                    class_hierarchy(cls, resolved.index.classes_by_name()) or [cls]
                ):
                    for member in ancestor.members:
                        if (
                            isinstance(member, HirFunction)
                            and (member.symbol_identity.source_name or member.name) == method_name
                            and not is_specialized_function_instance(member)
                            and member not in methods
                        ):
                            methods.append(member)
            if static_only:
                methods = [
                    fn for fn in methods if decorators_mark_staticmethod(fn.decorator_calls)
                ]
            if methods:
                qname = f"{cls.name}.{method_name}"
                return (
                    [
                        _build_hir_signature_info(fn, display_name=qname, skip_self=True)
                        for fn in methods
                    ],
                    [canonical_declaration(fn) for fn in methods],
                )

        proto = resolved.index.protocols_by_name().get(inner_type.name)
        if proto is not None:
            p_methods = [pm for pm in proto.methods if pm.name == method_name]
            if p_methods:
                qname = f"{proto.name}.{method_name}"
                return (
                    [
                        _build_hir_signature_info(pm, display_name=qname, skip_self=True)
                        for pm in p_methods
                    ],
                    list(p_methods),
                )

    specs = [
        sp
        for sp in _builtin_container_or_primitive_methods(inner_type, is_cref=is_cref)
        if sp.name == method_name
    ]
    if specs:
        owner_label = format_cy_source_type(inner_type)
        return (
            [_method_spec_to_signature_info(sp, owner_label) for sp in specs],
            [None] * len(specs),
        )

    return ([], [])


def _resolved_call_target_if_complete(
    index: HirQueryIndex | None,
    open_paren_line: int,
    open_paren_col: int,
) -> HirNode | None:
    """若当前调用表达式已闭合且成功重载决议，提取其权威目标函数用于高亮最佳重载。"""

    if index is None:
        return None
    chain = index.node_chain_at(open_paren_line, open_paren_col)
    for node in chain:
        if isinstance(node, HirCall):
            target = node.resolved_func or node.resolved_ctor
            if target is not None:
                return canonical_declaration(target)
    return None


def _select_active_signature(
    *,
    signatures: Sequence[lsp_types.SignatureInformation],
    candidate_nodes: Sequence[HirNode | None],
    preferred_target: HirNode | None,
    comma_count: int,
) -> int:
    if preferred_target is not None:
        for idx, cand in enumerate(candidate_nodes):
            if cand is preferred_target:
                return idx

    needed_arity = comma_count + 1
    for idx, sig in enumerate(signatures):
        params = sig.parameters or []
        if len(params) >= needed_arity:
            return idx
        if params and str(params[-1].label).startswith("*"):
            return idx
    return 0
