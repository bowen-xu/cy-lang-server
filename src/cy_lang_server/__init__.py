"""Public package exports for the Cy language server."""

from __future__ import annotations

from cy_lang_server.completion_and_signature import (
    provide_completions,
    provide_signature_help,
)
from cy_lang_server.document_store import DocumentSnapshot, WorkspaceDocumentAnalyzer
from cy_lang_server.hir_index import (
    SEMANTIC_TOKEN_MODIFIERS,
    SEMANTIC_TOKEN_TYPES,
    HirQueryIndex,
    ResolvedSymbolInfo,
    build_hir_query_index,
    format_function_signature,
)
from cy_lang_server.server import (
    SERVER_NAME,
    SERVER_VERSION,
    CyLanguageServer,
    create_language_server,
)
from cy_lang_server.uri_coords import (
    compiler_diagnostic_to_lsp,
    lsp_position_to_source_position,
    path_to_uri,
    source_span_to_lsp_location,
    source_span_to_lsp_range,
    uri_to_path,
)

__all__: list[str] = [
    "SEMANTIC_TOKEN_MODIFIERS",
    "SEMANTIC_TOKEN_TYPES",
    "SERVER_NAME",
    "SERVER_VERSION",
    "CyLanguageServer",
    "DocumentSnapshot",
    "HirQueryIndex",
    "ResolvedSymbolInfo",
    "WorkspaceDocumentAnalyzer",
    "build_hir_query_index",
    "compiler_diagnostic_to_lsp",
    "create_language_server",
    "format_function_signature",
    "lsp_position_to_source_position",
    "path_to_uri",
    "provide_completions",
    "provide_signature_help",
    "source_span_to_lsp_location",
    "source_span_to_lsp_range",
    "uri_to_path",
]
