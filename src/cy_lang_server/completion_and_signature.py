"""Entry points for fault-tolerant ``completion`` and overload ``signatureHelp``."""

from __future__ import annotations

from cyc.hir.nodes import HirNode
from lsprotocol import types as lsp_types

from cy_lang_server.completion_items import (
    complete_imported_symbols,
    complete_lexical_scope,
    complete_members_for_receiver,
    complete_module_names,
)
from cy_lang_server.document_store import WorkspaceDocumentAnalyzer
from cy_lang_server.incomplete_recovery import (
    TRAILING_IDENT_RE,
    DotContext,
    best_index_for_incomplete_line,
    detect_dot_context,
    detect_import_context,
    resolve_dot_receiver,
    scan_enclosing_call,
)
from cy_lang_server.signature_help import (
    resolved_call_target_if_complete,
    select_active_signature,
    signatures_for_member_call,
    signatures_for_name_call,
)
from cy_lang_server.uri_coords import lsp_position_to_source_position

__all__: list[str] = [
    "provide_completions",
    "provide_signature_help",
]


def provide_completions(
    analyzer: WorkspaceDocumentAnalyzer,
    uri: str,
    lsp_pos: lsp_types.Position,
) -> lsp_types.CompletionList:
    """Provide import, incomplete dot-member, or lexical-scope completions at the cursor."""

    snap = analyzer.analyze_uri(uri)
    src_pos = lsp_position_to_source_position(lsp_pos, snap.source_lines)
    line_idx = src_pos.line - 1
    line_text = (
        snap.source_lines[line_idx] if 0 <= line_idx < len(snap.source_lines) else ""
    )
    col = min(max(src_pos.column, 0), len(line_text))
    line_prefix = line_text[:col]

    import_ctx = detect_import_context(line_prefix)
    if import_ctx is not None:
        kind, mod_name, partial = import_ctx
        items = (
            complete_module_names(analyzer, snap.path, partial)
            if kind == "module"
            else complete_imported_symbols(analyzer, snap, mod_name, partial)
        )
        return lsp_types.CompletionList(is_incomplete=False, items=items)

    dot_ctx = detect_dot_context(line_prefix)
    if dot_ctx is not None:
        resolved = resolve_dot_receiver(
            analyzer=analyzer,
            snap=snap,
            line_1based=src_pos.line,
            cursor_col=col,
            dot_ctx=dot_ctx,
        )
        items = (
            complete_members_for_receiver(resolved, dot_ctx.member_prefix)
            if resolved is not None
            else []
        )
        return lsp_types.CompletionList(is_incomplete=False, items=items)

    ident_match = TRAILING_IDENT_RE.search(line_prefix)
    ident_prefix = ident_match.group(1) if ident_match is not None else ""
    active_index = best_index_for_incomplete_line(analyzer, snap, src_pos.line)
    items = complete_lexical_scope(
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
    """Resolve the enclosing call at the cursor and return overload signatures with active param."""

    snap = analyzer.analyze_uri(uri)
    if not snap.source_lines:
        return None
    src_pos = lsp_position_to_source_position(lsp_pos, snap.source_lines)
    call_ctx = scan_enclosing_call(snap.source_lines, src_pos.line, src_pos.column)
    if call_ctx is None:
        return None

    signatures: list[lsp_types.SignatureInformation] = []
    preferred_func: HirNode | None = resolved_call_target_if_complete(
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
        dot_ctx = DotContext(
            dot_col=call_ctx.dot_col,
            receiver_start_col=rec_start,
            receiver_end_col=rec_end,
            receiver_text=call_ctx.receiver_text,
            member_prefix=call_ctx.callee_name,
        )
        resolved = resolve_dot_receiver(
            analyzer=analyzer,
            snap=snap,
            line_1based=call_ctx.dot_line,
            cursor_col=call_ctx.open_paren_col,
            dot_ctx=dot_ctx,
            strip_to_eol=True,
        )
        if resolved is not None:
            signatures, candidate_nodes = signatures_for_member_call(
                resolved,
                call_ctx.callee_name,
            )
    else:
        active_index = best_index_for_incomplete_line(
            analyzer,
            snap,
            call_ctx.open_paren_line,
        )
        signatures, candidate_nodes = signatures_for_name_call(
            active_index,
            call_ctx.callee_name,
        )

    if not signatures:
        return None

    active_sig = select_active_signature(
        signatures=signatures,
        candidate_nodes=candidate_nodes,
        preferred_target=preferred_func,
        comma_count=call_ctx.comma_count,
    )
    chosen_params = signatures[active_sig].parameters or []
    active_param = (
        min(call_ctx.comma_count, len(chosen_params) - 1) if chosen_params else 0
    )
    return lsp_types.SignatureHelp(
        signatures=signatures,
        active_signature=active_sig,
        active_parameter=active_param,
    )
