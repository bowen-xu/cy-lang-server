"""In-memory document overlay, two-level SHA-256 HIR cache, and optional TypeFlow diagnostics."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from cyc.hir.diagnostics import CompilerDiagnostic, DiagnosticSink
from cyc.hir.modules import BUILTINS_DIR, ModuleLoadError, load_semantic_hir
from cyc.hir.nodes import HirModule
from lsprotocol import types as lsp_types

from cy_lang_server.hir_index import HirQueryIndex, build_hir_query_index
from cy_lang_server.uri_coords import (
    compiler_diagnostic_to_lsp,
    uri_to_path,
)

__all__: list[str] = [
    "DocumentSnapshot",
    "WorkspaceDocumentAnalyzer",
]


@dataclass(frozen=True, slots=True)
class DocumentSnapshot:
    """Hold source lines, HIR, reverse query index, and LSP diagnostics for a snapshot."""

    uri: str
    path: Path
    source_text: str
    source_lines: tuple[str, ...]
    hir_module: HirModule | None
    index: HirQueryIndex | None
    diagnostics: tuple[lsp_types.Diagnostic, ...]
    has_syntax_error: bool = False


class WorkspaceDocumentAnalyzer:
    """Manage workspace in-memory document overlays and two-level cross-module semantic caches."""

    compiler_root: Path
    builtins_dir: Path
    workspace_roots: list[Path]
    typeflow_diagnostics_enabled: bool
    _overlays: dict[str, str]
    _shared_hir_cache: dict[str, object]
    _snapshot_cache: dict[str, tuple[str, DocumentSnapshot]]
    _last_good_index: dict[str, tuple[HirModule, HirQueryIndex]]

    def __init__(
        self,
        *,
        compiler_root: Path | None = None,
        typeflow_diagnostics_enabled: bool = False,
    ) -> None:
        resolved_root = (
            compiler_root.resolve()
            if compiler_root is not None
            else Path(BUILTINS_DIR).resolve().parent
        )
        self.compiler_root = resolved_root
        builtins_candidate = resolved_root / "builtins"
        self.builtins_dir = (
            builtins_candidate if builtins_candidate.is_dir() else Path(BUILTINS_DIR)
        )
        self.workspace_roots = []
        self.typeflow_diagnostics_enabled = typeflow_diagnostics_enabled
        self._overlays = {}
        self._shared_hir_cache = {}
        self._snapshot_cache = {}
        self._last_good_index = {}

    def set_workspace_roots(self, roots: list[Path]) -> None:
        """Register client workspace root paths for cross-directory ``import`` lookup."""

        self.workspace_roots = [r.resolve() for r in roots]

    def open_or_update_document(self, uri: str, text: str) -> DocumentSnapshot:
        """Store unsaved in-memory text and run incremental frontend analysis immediately."""

        doc_path = uri_to_path(uri)
        abs_key = str(doc_path)
        self._overlays[abs_key] = text
        return self.analyze_uri(uri)

    def close_document(self, uri: str) -> None:
        """Remove the in-memory overlay for a closed document and fall back to disk."""

        abs_key = str(uri_to_path(uri))
        _ = self._overlays.pop(abs_key, None)
        _ = self._snapshot_cache.pop(abs_key, None)

    def current_text(self, uri: str) -> str:
        """Return the active source text for a URI, preferring the in-memory overlay."""

        doc_path = uri_to_path(uri)
        abs_key = str(doc_path)
        if abs_key in self._overlays:
            return self._overlays[abs_key]
        try:
            return doc_path.read_text(encoding="utf-8")
        except OSError:
            return ""

    def last_good_index_for(self, uri: str) -> HirQueryIndex | None:
        """Return the last successfully built ``HirQueryIndex`` for incomplete-edit fallback."""

        abs_key = str(uri_to_path(uri))
        cached = self._last_good_index.get(abs_key)
        return cached[1] if cached is not None else None

    def analyze_virtual_source(
        self,
        uri: str,
        virtual_text: str,
    ) -> tuple[HirModule | None, HirQueryIndex | None]:
        """Analyze a patched virtual source copy for completion without polluting diagnostics."""

        doc_path = uri_to_path(uri)
        abs_key = str(doc_path)
        temp_overrides = dict(self._overlays)
        temp_overrides[abs_key] = virtual_text
        sink = DiagnosticSink(default_source_path=abs_key)
        try:
            hir_mod = load_semantic_hir(
                abs_key,
                search_paths=self._search_paths_for(doc_path),
                compiled=dict(self._shared_hir_cache),
                include_entry_declarations=True,
                source_overrides=temp_overrides,
                diagnostic_sink=sink,
            )
        except ModuleLoadError:
            return (None, None)

        if any(d.stage in ("lexer", "parser") for d in sink.diagnostics):
            return (None, None)

        v_lines = tuple(virtual_text.splitlines())
        idx = build_hir_query_index(
            target_path=abs_key,
            source_lines=v_lines,
            hir_module=hir_mod,
            builtins_dir=self.builtins_dir,
        )
        return (hir_mod, idx)

    def analyze_uri(
        self,
        uri: str,
        *,
        include_typeflow: bool = False,
    ) -> DocumentSnapshot:
        """Run cached multi-error frontend analysis and build a reverse query index for a URI."""

        doc_path = uri_to_path(uri)
        abs_key = str(doc_path)
        text = self.current_text(uri)
        digest = self._state_digest(
            abs_key,
            text,
            include_typeflow=include_typeflow and self.typeflow_diagnostics_enabled,
        )
        cached = self._snapshot_cache.get(abs_key)
        if cached is not None and cached[0] == digest:
            return cached[1]

        lines = tuple(text.splitlines())
        sink = DiagnosticSink(default_source_path=abs_key)
        overrides = dict(self._overlays)
        overrides.setdefault(abs_key, text)

        hir_module: HirModule | None = None
        try:
            hir_module = load_semantic_hir(
                abs_key,
                search_paths=self._search_paths_for(doc_path),
                compiled=self._shared_hir_cache,
                include_entry_declarations=True,
                source_overrides=overrides,
                diagnostic_sink=sink,
            )
        except ModuleLoadError as err:
            if not sink.diagnostics:
                sink.record_exception(err, stage="parser", source_path=abs_key)

        file_diags: list[CompilerDiagnostic] = [
            d
            for d in sink.diagnostics
            if d.source_path is None or os.path.abspath(d.source_path) == abs_key
        ]
        has_syntax_error = any(d.stage in ("lexer", "parser") for d in file_diags)

        query_index: HirQueryIndex | None = None
        if hir_module is not None and not has_syntax_error:
            query_index = build_hir_query_index(
                target_path=abs_key,
                source_lines=lines,
                hir_module=hir_module,
                builtins_dir=self.builtins_dir,
            )
            self._last_good_index[abs_key] = (hir_module, query_index)
        elif abs_key in self._last_good_index:
            _, query_index = self._last_good_index[abs_key]
        elif hir_module is not None:
            query_index = build_hir_query_index(
                target_path=abs_key,
                source_lines=lines,
                hir_module=hir_module,
                builtins_dir=self.builtins_dir,
            )

        lsp_diags = [compiler_diagnostic_to_lsp(d, lines) for d in file_diags]
        if (
            include_typeflow
            and self.typeflow_diagnostics_enabled
            and hir_module is not None
            and not sink.has_errors
        ):
            lsp_diags.extend(self._collect_typeflow_diagnostics(hir_module, lines))

        snapshot = DocumentSnapshot(
            uri=uri,
            path=doc_path,
            source_text=text,
            source_lines=lines,
            hir_module=hir_module,
            index=query_index,
            diagnostics=tuple(lsp_diags),
            has_syntax_error=has_syntax_error,
        )
        self._snapshot_cache[abs_key] = (digest, snapshot)
        return snapshot

    def _collect_typeflow_diagnostics(
        self,
        hir_module: HirModule,
        lines: tuple[str, ...],
    ) -> list[lsp_types.Diagnostic]:
        """Run TypeFlow static audit when ``cy.analysis.typeflowDiagnostics`` is enabled."""

        from cyc.hir.nodes import HirFunction
        from typeflow.cy_bridge import CyTypeFlowBridgeError, run_cy_typeflow_return_gate

        from cy_lang_server.uri_coords import source_span_to_lsp_range

        extra: list[lsp_types.Diagnostic] = []
        try:
            gate_result = run_cy_typeflow_return_gate(hir_module, mode="audit")
        except CyTypeFlowBridgeError as err:
            extra.append(
                lsp_types.Diagnostic(
                    range=source_span_to_lsp_range(None, lines),
                    message=f"TypeFlow: {err}",
                    severity=lsp_types.DiagnosticSeverity.Warning,
                    source="cy (typeflow)",
                )
            )
            return extra

        if gate_result is None or (
            gate_result.violation_count == 0 and gate_result.failure_count == 0
        ):
            return extra

        funcs_by_name = {
            (decl.symbol_identity.source_name or decl.name): decl
            for decl in hir_module.declarations
            if isinstance(decl, HirFunction) and decl.provenance.builtin_module is None
        }
        for decision in gate_result.enforcement_plan.decisions:
            if not decision.is_violation:
                continue
            label = str(decision.label)
            target_fn = next(
                (fn for fname, fn in funcs_by_name.items() if fname in label),
                None,
            )
            sp = (target_fn.name_span or target_fn.span) if target_fn is not None else None
            msg = (
                f"TypeFlow ({decision.enforcement_status}): {label} "
                f"(current={decision.current_type}, inferred={decision.typeflow_type})"
            )
            extra.append(
                lsp_types.Diagnostic(
                    range=source_span_to_lsp_range(sp, lines),
                    message=msg,
                    severity=lsp_types.DiagnosticSeverity.Warning,
                    source="cy (typeflow)",
                )
            )
        return extra

    def search_paths_for(self, doc_path: Path) -> list[str]:
        """Return module search paths for a document (doc dir, workspace roots, compiler root)."""

        paths: list[str] = [str(doc_path.parent)]
        for root in self.workspace_roots:
            r_str = str(root)
            if r_str not in paths:
                paths.append(r_str)
        c_root = str(self.compiler_root)
        if c_root not in paths:
            paths.append(c_root)
        return paths

    def load_imported_module(
        self,
        doc_path: Path,
        module_name: str,
    ) -> HirModule | None:
        """Locate and load an imported module's HIR for incomplete ``from m import`` completion."""

        rel_parts = module_name.split(".")
        rel_file = Path(*rel_parts).with_suffix(".cy")
        candidates: list[Path] = [self.builtins_dir / rel_file]
        for sp in self.search_paths_for(doc_path):
            candidates.append(Path(sp) / rel_file)

        target_file = next((cand.resolve() for cand in candidates if cand.is_file()), None)
        if target_file is None:
            return None

        target_str = str(target_file)
        sink = DiagnosticSink(default_source_path=target_str)
        try:
            return load_semantic_hir(
                target_str,
                search_paths=self.search_paths_for(target_file),
                compiled=dict(self._shared_hir_cache),
                include_entry_declarations=True,
                source_overrides=dict(self._overlays),
                diagnostic_sink=sink,
            )
        except ModuleLoadError:
            return None

    def _search_paths_for(self, doc_path: Path) -> list[str]:
        return self.search_paths_for(doc_path)

    def _state_digest(
        self,
        abs_key: str,
        text: str,
        *,
        include_typeflow: bool,
    ) -> str:
        hasher = hashlib.sha256()
        hasher.update(abs_key.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(text.encode("utf-8"))
        hasher.update(b"\0tf=" + (b"1" if include_typeflow else b"0"))
        for k in sorted(self._overlays):
            if k == abs_key:
                continue
            hasher.update(b"\0ov:")
            hasher.update(k.encode("utf-8"))
            hasher.update(b"=")
            hasher.update(self._overlays[k].encode("utf-8"))
        return hasher.hexdigest()
