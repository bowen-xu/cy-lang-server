"""Cy language server class and core LSP feature registrations."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Final, cast

from lsprotocol import types as lsp_types
from pygls.lsp.server import LanguageServer

from cy_lang_server.completion_and_signature import (
    provide_completions,
    provide_signature_help,
)
from cy_lang_server.document_store import DocumentSnapshot, WorkspaceDocumentAnalyzer
from cy_lang_server.hir_index import SEMANTIC_TOKEN_MODIFIERS, SEMANTIC_TOKEN_TYPES
from cy_lang_server.uri_coords import lsp_position_to_source_position, uri_to_path

__all__: list[str] = [
    "SERVER_NAME",
    "SERVER_VERSION",
    "CyLanguageServer",
    "create_language_server",
]

SERVER_NAME: Final[str] = "cy-lang-server"
SERVER_VERSION: Final[str] = "0.1.0"


class CyLanguageServer(LanguageServer):
    """Encapsulate Cy language server session state, overlay analyzer, and workspace context."""

    compiler_root: Path | None
    analyzer: WorkspaceDocumentAnalyzer

    def __init__(
        self,
        *,
        name: str = SERVER_NAME,
        version: str = SERVER_VERSION,
        compiler_root: Path | None = None,
    ) -> None:
        super().__init__(
            name=name,
            version=version,
            text_document_sync_kind=lsp_types.TextDocumentSyncKind.Full,
        )
        self.compiler_root = compiler_root
        self.analyzer = WorkspaceDocumentAnalyzer(compiler_root=compiler_root)

    def publish_snapshot_diagnostics(self, snapshot: DocumentSnapshot) -> None:
        """Publish ``publishDiagnostics`` to the client when the active transport is ready."""

        try:
            self.text_document_publish_diagnostics(
                lsp_types.PublishDiagnosticsParams(
                    uri=snapshot.uri,
                    diagnostics=list(snapshot.diagnostics),
                )
            )
        except RuntimeError:
            # Allow skipping publication in direct unit tests without a JSON-RPC transport.
            return


def _apply_client_settings(server: CyLanguageServer, raw_settings: object) -> None:
    if not isinstance(raw_settings, Mapping):
        return
    settings_map = cast(Mapping[str, object], raw_settings)
    if "typeflowDiagnostics" in settings_map:
        server.analyzer.typeflow_diagnostics_enabled = bool(
            settings_map["typeflowDiagnostics"]
        )
    cy_section = settings_map.get("cy")
    if isinstance(cy_section, Mapping):
        analysis_sec = cast(Mapping[str, object], cy_section).get("analysis")
        if isinstance(analysis_sec, Mapping):
            tf_flag = cast(Mapping[str, object], analysis_sec).get("typeflowDiagnostics")
            if isinstance(tf_flag, bool):
                server.analyzer.typeflow_diagnostics_enabled = tf_flag


def create_language_server(*, compiler_root: Path | None = None) -> CyLanguageServer:
    """Create a ``CyLanguageServer`` instance with core LSP features registered."""

    server = CyLanguageServer(compiler_root=compiler_root)

    @server.feature(lsp_types.INITIALIZE)
    def _on_initialize(  # pyright: ignore[reportUnusedFunction]
        params: lsp_types.InitializeParams,
    ) -> None:
        roots: list[Path] = []
        if params.workspace_folders:
            for folder in params.workspace_folders:
                roots.append(uri_to_path(folder.uri))
        elif params.root_uri:
            roots.append(uri_to_path(params.root_uri))
        if roots:
            server.analyzer.set_workspace_roots(roots)
        _apply_client_settings(server, params.initialization_options)

    @server.feature(lsp_types.WORKSPACE_DID_CHANGE_CONFIGURATION)
    def _on_did_change_config(  # pyright: ignore[reportUnusedFunction]
        params: lsp_types.DidChangeConfigurationParams,
    ) -> None:
        _apply_client_settings(server, params.settings)

    @server.feature(lsp_types.TEXT_DOCUMENT_DID_OPEN)
    def _on_did_open(  # pyright: ignore[reportUnusedFunction]
        params: lsp_types.DidOpenTextDocumentParams,
    ) -> None:
        snap = server.analyzer.open_or_update_document(
            params.text_document.uri,
            params.text_document.text,
        )
        server.publish_snapshot_diagnostics(snap)

    @server.feature(lsp_types.TEXT_DOCUMENT_DID_CHANGE)
    def _on_did_change(  # pyright: ignore[reportUnusedFunction]
        params: lsp_types.DidChangeTextDocumentParams,
    ) -> None:
        if not params.content_changes:
            return
        last_change = params.content_changes[-1]
        text = getattr(last_change, "text", None)  # noqa: B009
        if isinstance(text, str):
            snap = server.analyzer.open_or_update_document(
                params.text_document.uri,
                text,
            )
            server.publish_snapshot_diagnostics(snap)

    @server.feature(lsp_types.TEXT_DOCUMENT_DID_SAVE)
    def _on_did_save(  # pyright: ignore[reportUnusedFunction]
        params: lsp_types.DidSaveTextDocumentParams,
    ) -> None:
        if params.text is not None:
            _ = server.analyzer.open_or_update_document(
                params.text_document.uri,
                params.text,
            )
        snap = server.analyzer.analyze_uri(
            params.text_document.uri,
            include_typeflow=True,
        )
        server.publish_snapshot_diagnostics(snap)

    @server.feature(lsp_types.TEXT_DOCUMENT_DID_CLOSE)
    def _on_did_close(  # pyright: ignore[reportUnusedFunction]
        params: lsp_types.DidCloseTextDocumentParams,
    ) -> None:
        uri = params.text_document.uri
        server.analyzer.close_document(uri)
        try:
            server.text_document_publish_diagnostics(
                lsp_types.PublishDiagnosticsParams(uri=uri, diagnostics=[])
            )
        except RuntimeError:
            return

    @server.feature(lsp_types.TEXT_DOCUMENT_HOVER)
    def _on_hover(  # pyright: ignore[reportUnusedFunction]
        params: lsp_types.HoverParams,
    ) -> lsp_types.Hover | None:
        snap = server.analyzer.analyze_uri(params.text_document.uri)
        if snap.index is None:
            return None
        pos = lsp_position_to_source_position(params.position, snap.source_lines)
        return snap.index.hover_at(pos.line, pos.column)

    @server.feature(lsp_types.TEXT_DOCUMENT_DEFINITION)
    def _on_definition(  # pyright: ignore[reportUnusedFunction]
        params: lsp_types.DefinitionParams,
    ) -> lsp_types.Location | None:
        snap = server.analyzer.analyze_uri(params.text_document.uri)
        if snap.index is None:
            return None
        pos = lsp_position_to_source_position(params.position, snap.source_lines)
        return snap.index.definition_at(pos.line, pos.column)

    @server.feature(lsp_types.TEXT_DOCUMENT_REFERENCES)
    def _on_references(  # pyright: ignore[reportUnusedFunction]
        params: lsp_types.ReferenceParams,
    ) -> list[lsp_types.Location]:
        snap = server.analyzer.analyze_uri(params.text_document.uri)
        if snap.index is None:
            return []
        pos = lsp_position_to_source_position(params.position, snap.source_lines)
        return snap.index.references_at(
            pos.line,
            pos.column,
            include_declaration=params.context.include_declaration,
        )

    @server.feature(lsp_types.TEXT_DOCUMENT_DOCUMENT_SYMBOL)
    def _on_document_symbols(  # pyright: ignore[reportUnusedFunction]
        params: lsp_types.DocumentSymbolParams,
    ) -> list[lsp_types.DocumentSymbol]:
        snap = server.analyzer.analyze_uri(params.text_document.uri)
        if snap.index is None:
            return []
        return snap.index.document_symbols()

    @server.feature(
        lsp_types.TEXT_DOCUMENT_COMPLETION,
        lsp_types.CompletionOptions(trigger_characters=[".", " "]),
    )
    def _on_completion(  # pyright: ignore[reportUnusedFunction]
        params: lsp_types.CompletionParams,
    ) -> lsp_types.CompletionList:
        return provide_completions(
            server.analyzer,
            params.text_document.uri,
            params.position,
        )

    @server.feature(
        lsp_types.TEXT_DOCUMENT_SIGNATURE_HELP,
        lsp_types.SignatureHelpOptions(
            trigger_characters=["(", ","],
            retrigger_characters=[","],
        ),
    )
    def _on_signature_help(  # pyright: ignore[reportUnusedFunction]
        params: lsp_types.SignatureHelpParams,
    ) -> lsp_types.SignatureHelp | None:
        return provide_signature_help(
            server.analyzer,
            params.text_document.uri,
            params.position,
        )

    @server.feature(
        lsp_types.TEXT_DOCUMENT_SEMANTIC_TOKENS_FULL,
        lsp_types.SemanticTokensRegistrationOptions(
            legend=lsp_types.SemanticTokensLegend(
                token_types=list(SEMANTIC_TOKEN_TYPES),
                token_modifiers=list(SEMANTIC_TOKEN_MODIFIERS),
            ),
            full=True,
        ),
    )
    def _on_semantic_tokens_full(  # pyright: ignore[reportUnusedFunction]
        params: lsp_types.SemanticTokensParams,
    ) -> lsp_types.SemanticTokens:
        snap = server.analyzer.analyze_uri(params.text_document.uri)
        if snap.index is None:
            return lsp_types.SemanticTokens(data=[])
        return snap.index.semantic_tokens()

    return server
