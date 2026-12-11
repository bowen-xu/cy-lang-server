"""Pure helpers for LSP URI paths and SourceSpan (Unicode code point) <-> UTF-16 coordinates."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import unquote, urlparse

from cyc.hir.diagnostics import CompilerDiagnostic
from cyc.hir.source_location import (
    SourcePosition,
    SourceSpan,
    unicode_column_to_utf16_offset,
    utf16_offset_to_unicode_column,
)
from lsprotocol import types as lsp_types

__all__: list[str] = [
    "compiler_diagnostic_to_lsp",
    "lsp_position_to_source_position",
    "path_to_uri",
    "source_span_to_lsp_location",
    "source_span_to_lsp_range",
    "uri_to_path",
]


def uri_to_path(uri: str) -> Path:
    """Normalize a ``file://`` URI or local path string to an absolute ``Path``."""

    if uri.startswith("file://"):
        parsed = urlparse(uri)
        raw_path = unquote(parsed.path)
        return Path(os.path.abspath(raw_path))
    return Path(os.path.abspath(uri))


def path_to_uri(path: str | Path) -> str:
    """Convert a local filesystem path to a standard ``file://`` URI."""

    return Path(os.path.abspath(str(path))).as_uri()


def lsp_position_to_source_position(
    position: lsp_types.Position,
    source_lines: Sequence[str],
) -> SourcePosition:
    """Convert a 0-based UTF-16 LSP position to a 1-based line and 0-based code-point column."""

    line_idx = max(0, position.line)
    line_text = source_lines[line_idx] if line_idx < len(source_lines) else ""
    unicode_col = utf16_offset_to_unicode_column(line_text, max(0, position.character))
    return SourcePosition(line=line_idx + 1, column=unicode_col)


def source_span_to_lsp_range(
    span: SourceSpan | None,
    source_lines: Sequence[str],
) -> lsp_types.Range:
    """Convert a compiler ``SourceSpan`` to a 0-based UTF-16 ``lsp_types.Range``."""

    if span is None or span.is_synthetic or span.start.line <= 0:
        zero = lsp_types.Position(line=0, character=0)
        return lsp_types.Range(start=zero, end=zero)

    start_line_0 = max(0, span.start.line - 1)
    end_line_0 = max(start_line_0, span.end.line - 1)

    start_text = source_lines[start_line_0] if start_line_0 < len(source_lines) else ""
    end_text = source_lines[end_line_0] if end_line_0 < len(source_lines) else ""

    start_char = unicode_column_to_utf16_offset(start_text, max(0, span.start.column))
    end_char = unicode_column_to_utf16_offset(end_text, max(0, span.end.column))
    if end_line_0 == start_line_0 and end_char <= start_char:
        end_char = min(
            unicode_column_to_utf16_offset(start_text, len(start_text)),
            start_char + 1,
        )

    return lsp_types.Range(
        start=lsp_types.Position(line=start_line_0, character=start_char),
        end=lsp_types.Position(line=end_line_0, character=end_char),
    )


def source_span_to_lsp_location(
    target_path: str | Path,
    span: SourceSpan | None,
    source_lines: Sequence[str] | None = None,
) -> lsp_types.Location:
    """Convert a target file path and ``SourceSpan`` to an ``lsp_types.Location``."""

    resolved = Path(os.path.abspath(str(target_path)))
    lines = source_lines
    if lines is None:
        try:
            lines = resolved.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = ()
    return lsp_types.Location(
        uri=path_to_uri(resolved),
        range=source_span_to_lsp_range(span, lines),
    )


def compiler_diagnostic_to_lsp(
    diag: CompilerDiagnostic,
    source_lines: Sequence[str],
) -> lsp_types.Diagnostic:
    """Map a ``CompilerDiagnostic`` to an editor ``lsp_types.Diagnostic``."""

    severity_map: dict[str, lsp_types.DiagnosticSeverity] = {
        "error": lsp_types.DiagnosticSeverity.Error,
        "warning": lsp_types.DiagnosticSeverity.Warning,
        "information": lsp_types.DiagnosticSeverity.Information,
        "hint": lsp_types.DiagnosticSeverity.Hint,
    }
    return lsp_types.Diagnostic(
        range=source_span_to_lsp_range(diag.span, source_lines),
        message=diag.message,
        severity=severity_map.get(diag.severity, lsp_types.DiagnosticSeverity.Error),
        source=f"cy ({diag.stage})",
    )
