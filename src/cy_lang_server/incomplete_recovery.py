"""Inline scanning, virtual source patching, and dot-receiver recovery for incomplete edits."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from cyc.hir.nodes import (
    HirClass,
    HirExpression,
    HirFunction,
    HirModule,
    HirNameRef,
    HirNode,
    HirProtocol,
    HirType,
    HirTypeObjectType,
    HirUnresolvedType,
    HirVarDecl,
)
from cyc.hir.source_location import SourcePosition

from cy_lang_server.builtin_member_specs import CY_KEYWORDS
from cy_lang_server.document_store import DocumentSnapshot, WorkspaceDocumentAnalyzer
from cy_lang_server.hir_index import HirQueryIndex, is_specialized_function_instance

__all__: list[str] = [
    "TRAILING_IDENT_RE",
    "CallCursorContext",
    "DotContext",
    "ResolvedReceiver",
    "best_index_for_incomplete_line",
    "collect_function_locals",
    "detect_dot_context",
    "detect_import_context",
    "find_enclosing_function_and_class",
    "resolve_dot_receiver",
    "scan_enclosing_call",
]

_FROM_IMPORT_NAMES_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:@\w+\s+)?from\s+([A-Za-z_][A-Za-z0-9_.]*)\s+import\s+([A-Za-z0-9_,\s]*)$"
)
_IMPORT_MODULE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:@\w+\s+)?(?:import|from)\s+([A-Za-z0-9_.]*)$"
)
_TRAILING_DOT_RE: Final[re.Pattern[str]] = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)?$")
TRAILING_IDENT_RE: Final[re.Pattern[str]] = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)$")
_FLOAT_BEFORE_DOT_RE: Final[re.Pattern[str]] = re.compile(r"(?:^|[^A-Za-z0-9_])\d+$")


@dataclass(frozen=True, slots=True)
class DotContext:
    """Describe a member-access context ``<receiver_text>.<member_prefix>`` before the cursor."""

    dot_col: int
    receiver_start_col: int
    receiver_end_col: int
    receiver_text: str
    member_prefix: str


@dataclass(frozen=True, slots=True)
class ResolvedReceiver:
    """Hold the receiver entity and type resolved after fault-tolerant recovery."""

    module_target: HirModule | None
    expr_type: HirType | None
    is_exception_binding: bool
    index: HirQueryIndex


@dataclass(frozen=True, slots=True)
class CallCursorContext:
    """Describe the innermost unclosed function or method call frame enclosing the cursor."""

    open_paren_line: int
    open_paren_col: int
    comma_count: int
    receiver_text: str | None
    dot_line: int | None
    dot_col: int | None
    callee_name: str


def _strip_line_comment_preserving_len(line: str) -> str:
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


def detect_import_context(line_prefix: str) -> tuple[str, str, str] | None:
    """Detect an ``import <mod>`` or ``from <mod> import <sym>`` completion context."""

    if _is_inside_string_or_comment(line_prefix):
        return None
    from_match = _FROM_IMPORT_NAMES_RE.match(line_prefix)
    if from_match is not None:
        mod_name = from_match.group(1)
        last_piece = from_match.group(2).rsplit(",", 1)[-1].strip()
        return ("from_names", mod_name, last_piece)
    imp_match = _IMPORT_MODULE_RE.match(line_prefix)
    if imp_match is not None:
        return ("module", "", imp_match.group(1).strip())
    return None


def _extract_receiver_before_dot(line_text: str, dot_col: int) -> tuple[int, int, str] | None:
    end_idx = dot_col - 1
    while end_idx >= 0 and line_text[end_idx].isspace():
        end_idx -= 1
    if end_idx < 0 or line_text[end_idx] == ".":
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
        elif ch == "]":
            bracket_depth += 1
        elif ch == "(":
            if paren_depth > 0:
                paren_depth -= 1
            else:
                break
        elif ch == "[":
            if bracket_depth > 0:
                bracket_depth -= 1
            else:
                break
        elif paren_depth == 0 and bracket_depth == 0 and not (ch.isalnum() or ch in ("_", ".")):
            break
        idx -= 1

    start_idx = idx + 1
    receiver = line_text[start_idx : end_idx + 1].strip()
    return (start_idx, end_idx, receiver) if receiver else None


def detect_dot_context(line_prefix: str) -> DotContext | None:
    """Detect a ``<receiver>.<member_prefix>`` member access immediately before the cursor."""

    if _is_inside_string_or_comment(line_prefix):
        return None
    match = _TRAILING_DOT_RE.search(line_prefix)
    if match is None:
        return None
    dot_col = match.start()
    extracted = _extract_receiver_before_dot(line_prefix, dot_col)
    if extracted is None:
        return None
    rec_start, rec_end, rec_text = extracted
    return DotContext(
        dot_col=dot_col,
        receiver_start_col=rec_start,
        receiver_end_col=rec_end,
        receiver_text=rec_text,
        member_prefix=match.group(1) or "",
    )


def _close_unmatched_brackets(prefix: str) -> str:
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


def scan_enclosing_call(
    lines: Sequence[str],
    line_1based: int,
    col_0based: int,
) -> CallCursorContext | None:
    """Scan backward from the cursor to find the innermost unclosed ``(``, receiver, and commas."""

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
            elif ch == "[":
                bracket_depth = max(0, bracket_depth - 1)
            elif ch == "{":
                brace_depth = max(0, brace_depth - 1)
            elif ch == "," and paren_depth == 0 and bracket_depth == 0 and brace_depth == 0:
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
    if not callee_name or callee_name in CY_KEYWORDS:
        return None

    while idx >= 0 and callee_line[idx].isspace():
        idx -= 1
    if idx >= 0 and callee_line[idx] == ".":
        dot_col = idx
        extracted = _extract_receiver_before_dot(callee_line, dot_col)
        if extracted is not None:
            return CallCursorContext(
                open_paren_line=open_line_idx + 1,
                open_paren_col=open_col,
                comma_count=comma_count,
                receiver_text=extracted[2],
                dot_line=open_line_idx + 1,
                dot_col=dot_col,
                callee_name=callee_name,
            )

    return CallCursorContext(
        open_paren_line=open_line_idx + 1,
        open_paren_col=open_col,
        comma_count=comma_count,
        receiver_text=None,
        dot_line=None,
        dot_col=None,
        callee_name=callee_name,
    )


def _leading_indent(line: str) -> str:
    idx = 0
    while idx < len(line) and line[idx] in (" ", "\t"):
        idx += 1
    return line[:idx]


def best_index_for_incomplete_line(
    analyzer: WorkspaceDocumentAnalyzer,
    snap: DocumentSnapshot,
    line_1based: int,
) -> HirQueryIndex | None:
    """Recover a fresh semantic index by replacing an incomplete cursor line with ``pass``."""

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
) -> ResolvedReceiver | None:
    chain = idx.node_chain_at(line_1based, rec_end_col)
    if not chain:
        return None
    expected_end = SourcePosition(line=line_1based, column=rec_end_col + 1)
    best_expr = next(
        (
            cand
            for cand in reversed(chain)
            if isinstance(cand, HirExpression)
            and cand.span is not None
            and cand.span.end == expected_end
            and cand.span.start.line == line_1based
            and cand.span.start.column >= rec_start_col
        ),
        None,
    )
    if best_expr is None:
        best_expr = next((n for n in chain if isinstance(n, HirExpression)), None)
    if best_expr is None:
        return None

    if isinstance(best_expr, HirNameRef):
        if isinstance(best_expr.resolved_def, HirModule):
            return ResolvedReceiver(best_expr.resolved_def, None, False, idx)
        if isinstance(best_expr.resolved_def, (HirClass, HirProtocol)):
            return ResolvedReceiver(
                None,
                HirTypeObjectType(inner=HirUnresolvedType(name=best_expr.resolved_def.name)),
                False,
                idx,
            )
        if (
            isinstance(best_expr.resolved_def, HirVarDecl)
            and best_expr.resolved_def.is_exception_binding
        ):
            return ResolvedReceiver(None, best_expr.resolved_type, True, idx)

    if best_expr.resolved_type is not None:
        return ResolvedReceiver(None, best_expr.resolved_type, False, idx)
    return None


def resolve_dot_receiver(
    *,
    analyzer: WorkspaceDocumentAnalyzer,
    snap: DocumentSnapshot,
    line_1based: int,
    cursor_col: int,
    dot_ctx: DotContext,
    strip_to_eol: bool = False,
) -> ResolvedReceiver | None:
    """Resolve the dot receiver type via two-stage virtual line patching and fallback index."""

    line_idx = line_1based - 1
    if not (0 <= line_idx < len(snap.source_lines)):
        return None
    orig_line = snap.source_lines[line_idx]
    tail_after_cursor = "" if strip_to_eol else orig_line[cursor_col:]

    # Stage 1: preserve indent and branch scope; wrap in parens so bare idents are not var decls.
    indent = _leading_indent(orig_line)
    patched_1 = list(snap.source_lines)
    patched_1[line_idx] = f"{indent}({dot_ctx.receiver_text})"
    _, idx_1 = analyzer.analyze_virtual_source(snap.uri, "\n".join(patched_1) + "\n")
    if idx_1 is not None:
        rec_start_1 = len(indent) + 1
        found_1 = _extract_receiver_from_index(
            idx_1,
            line_1based,
            rec_start_1,
            rec_start_1 + len(dot_ctx.receiver_text) - 1,
        )
        if found_1 is not None:
            return found_1

    # Stage 2: strip `.<member_prefix>` and close any unclosed delimiters on the current line.
    patched_2 = list(snap.source_lines)
    prefix_before_dot = orig_line[: dot_ctx.dot_col]
    patched_2[line_idx] = (
        _close_unmatched_brackets(prefix_before_dot)
        if not tail_after_cursor.strip()
        else prefix_before_dot + tail_after_cursor
    )
    _, idx_2 = analyzer.analyze_virtual_source(snap.uri, "\n".join(patched_2) + "\n")
    if idx_2 is not None:
        found_2 = _extract_receiver_from_index(
            idx_2,
            line_1based,
            dot_ctx.receiver_start_col,
            dot_ctx.receiver_end_col,
        )
        if found_2 is not None:
            return found_2

    fallback_idx = snap.index or analyzer.last_good_index_for(snap.uri)
    if fallback_idx is not None:
        return _fallback_lookup_receiver_by_name(
            fallback_idx,
            line_1based,
            dot_ctx.receiver_text,
        )
    return None


def find_enclosing_function_and_class(
    idx: HirQueryIndex,
    line_1based: int,
) -> tuple[HirFunction | None, HirClass | None]:
    """Locate the innermost user function and class declaration containing a 1-based line."""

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
            and decl.span.start.line <= line_1based <= decl.span.end.line
        ):
            enclosing_fn = decl
    return (enclosing_fn, enclosing_cls)


def collect_function_locals(func: HirFunction, max_line_1based: int) -> list[HirVarDecl]:
    """Walk a function body to collect user locals declared on or before the cursor line."""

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
            for attr_name in (
                "body",
                "then_body",
                "else_body",
                "cases",
                "handlers",
                "final_body",
                "target",
                "iter",
            ):
                child = getattr(obj, attr_name, None)  # noqa: B009
                if child is not None:
                    _visit(child)

    _visit(func.body)
    return results


def _fallback_lookup_receiver_by_name(
    idx: HirQueryIndex,
    line_1based: int,
    receiver_text: str,
) -> ResolvedReceiver | None:
    if not receiver_text.isidentifier():
        return None
    for decl in idx.hir_module.declarations:
        if isinstance(decl, HirModule) and decl.name == receiver_text:
            return ResolvedReceiver(decl, None, False, idx)
    for imp in idx.hir_module.imports:
        for mod in imp.import_metadata.resolved_modules:
            if isinstance(mod, HirModule) and mod.name == receiver_text:
                return ResolvedReceiver(mod, None, False, idx)
    if receiver_text in idx.classes_by_name():
        return ResolvedReceiver(
            None,
            HirTypeObjectType(inner=HirUnresolvedType(name=receiver_text)),
            False,
            idx,
        )
    enclosing_fn, enclosing_cls = find_enclosing_function_and_class(idx, line_1based)
    if receiver_text == "self" and enclosing_cls is not None:
        return ResolvedReceiver(None, HirUnresolvedType(name=enclosing_cls.name), False, idx)
    if enclosing_fn is not None:
        for param in enclosing_fn.params:
            if param.name == receiver_text:
                p_type = param.resolved_type or param.type_annotation
                if p_type is not None:
                    return ResolvedReceiver(None, p_type, False, idx)
        for local_var in collect_function_locals(enclosing_fn, line_1based):
            if local_var.name == receiver_text:
                v_type = local_var.resolved_type or local_var.type_annotation
                if v_type is not None:
                    return ResolvedReceiver(None, v_type, local_var.is_exception_binding, idx)
    for decl in idx.hir_module.declarations:
        if isinstance(decl, HirVarDecl) and decl.name == receiver_text:
            v_type = decl.resolved_type or decl.type_annotation
            if v_type is not None:
                return ResolvedReceiver(None, v_type, False, idx)
    return None
