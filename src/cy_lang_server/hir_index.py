"""LSP-side reverse source-span index, symbol reference table, and semantic token builder."""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Final

from cyc.hir.nodes import (
    HirAttr,
    HirCall,
    HirClass,
    HirCrefType,
    HirExpression,
    HirFunction,
    HirGenericClassType,
    HirImport,
    HirModule,
    HirNameRef,
    HirNode,
    HirParam,
    HirProtocol,
    HirProtocolMethod,
    HirRefType,
    HirType,
    HirTypeAlias,
    HirUnresolvedType,
    HirVarDecl,
    HirVrefType,
)
from cyc.hir.source_location import SourcePosition, SourceSpan
from lsprotocol import types as lsp_types

from cy_lang_server.hir_symbol_views import (
    canonical_declaration,
    decl_to_document_symbol,
    declaration_location,
    format_function_signature,
    format_hover_markdown,
    format_type_for_display,
    is_specialized_function_instance,
    origin_template_function,
    token_kind_for_target,
)
from cy_lang_server.uri_coords import (
    source_span_to_lsp_location,
    source_span_to_lsp_range,
)

__all__: list[str] = [
    "SEMANTIC_TOKEN_MODIFIERS",
    "SEMANTIC_TOKEN_TYPES",
    "HirQueryIndex",
    "ResolvedSymbolInfo",
    "build_hir_query_index",
    "canonical_declaration",
    "format_function_signature",
    "is_specialized_function_instance",
]

SEMANTIC_TOKEN_TYPES: Final[tuple[str, ...]] = (
    "namespace",
    "type",
    "class",
    "interface",
    "typeParameter",
    "parameter",
    "variable",
    "property",
    "function",
    "method",
)

SEMANTIC_TOKEN_MODIFIERS: Final[tuple[str, ...]] = (
    "declaration",
    "readonly",
    "defaultLibrary",
)

_TOKEN_TYPE_INDEX: Final[dict[str, int]] = {
    name: idx for idx, name in enumerate(SEMANTIC_TOKEN_TYPES)
}
_TOKEN_MOD_BIT: Final[dict[str, int]] = {
    name: (1 << idx) for idx, name in enumerate(SEMANTIC_TOKEN_MODIFIERS)
}

_NON_TREE_FIELD_NAMES: Final[frozenset[str]] = frozenset(
    {
        "provenance",
        "scope",
        "global_scope",
        "resolved_def",
        "resolved_type",
        "resolved_func",
        "resolved_ctor",
        "type_object_actual_type",
        "class_field_types",
        "declared_field_types",
        "direct_field_types",
        "field_types",
        "generic_type_args",
        "class_assign_function",
        "class_assign_arguments",
        "cref_protocol_receiver",
        "protocol_return_type",
        "protocol_annotation",
        "redefined_target",
        "parameter_declaration",
        "declaration",
        "class_alias_target",
        "function_alias_target",
        "type_alias_target",
        "generic_class_template",
        "lambda_enclosing_function",
        "lambda_enclosing_scope",
        "module_metadata",
        "import_metadata",
        "specialization",
        "call_metadata",
        "runtime_dispatch",
        "membership_dispatch",
        "type_alias_constructor_class",
        "type_object_constructor_class",
        "function_value_target",
        "resolved_operator_function",
        "resolved_getitem_function",
        "resolved_setitem",
    }
)


@dataclass(frozen=True, slots=True)
class _SpanRecord:
    """Record an HIR node for a source span together with its inner-to-outer ancestor chain."""

    span: SourceSpan
    node: HirNode
    ancestors: tuple[HirNode, ...]


@dataclass(frozen=True, slots=True)
class ResolvedSymbolInfo:
    """Describe a resolved symbol's declaration target, hover Markdown, and exact source span."""

    canonical_target: HirNode | None
    hover_markdown: str
    hover_span: SourceSpan
    definition_path: str | None
    definition_span: SourceSpan | None


class HirQueryIndex:
    """Provide coordinate lookup, definition, refs, outline, and tokens for a ``HirModule``."""

    target_path: str
    source_lines: tuple[str, ...]
    hir_module: HirModule
    builtins_dir: Path
    _records: list[_SpanRecord]
    _classes_by_name: dict[str, HirClass]
    _protocols_by_name: dict[str, HirProtocol]
    _type_aliases_by_name: dict[str, HirTypeAlias]
    _functions_by_name: dict[str, list[HirFunction]]
    _owner_of_member_id: dict[int, str]
    _references_by_decl_id: dict[int, list[tuple[str, SourceSpan]]]
    _semantic_tokens_raw: list[tuple[int, int, int, int, int]]

    def __init__(
        self,
        *,
        target_path: str,
        source_lines: Sequence[str],
        hir_module: HirModule,
        builtins_dir: Path,
    ) -> None:
        self.target_path = os.path.abspath(target_path)
        self.source_lines = tuple(source_lines)
        self.hir_module = hir_module
        self.builtins_dir = builtins_dir
        self._records = []
        self._classes_by_name = {}
        self._protocols_by_name = {}
        self._type_aliases_by_name = {}
        self._functions_by_name = {}
        self._owner_of_member_id = {}
        self._references_by_decl_id = {}
        self._semantic_tokens_raw = []
        self._build()

    def classes_by_name(self) -> dict[str, HirClass]:
        """Return all module-visible ``HirClass`` definitions (for completion/signatureHelp)."""

        return self._classes_by_name

    def protocols_by_name(self) -> dict[str, HirProtocol]:
        """Return all module-visible ``HirProtocol`` definitions."""

        return self._protocols_by_name

    def functions_by_name(self) -> dict[str, list[HirFunction]]:
        """Return overload candidate lists grouped by source function name."""

        return self._functions_by_name

    def type_aliases_by_name(self) -> dict[str, HirTypeAlias]:
        """Return all module-visible ``HirTypeAlias`` definitions."""

        return self._type_aliases_by_name

    def node_chain_at(self, line: int, column: int) -> tuple[HirNode, ...]:
        """Return the innermost node and ancestors covering ``(1-based line, 0-based col)``."""

        matches = [rec for rec in self._records if rec.span.contains(line, column)]
        if not matches and column > 0:
            matches = [rec for rec in self._records if rec.span.contains(line, column - 1)]
        if not matches:
            return ()
        best = min(matches, key=lambda rec: (rec.span.size_key(), -len(rec.ancestors)))
        return (best.node, *best.ancestors)

    def resolve_symbol_at(self, line: int, column: int) -> ResolvedSymbolInfo | None:
        """Resolve hover description and definition location for the symbol at a cursor position."""

        for probe_col in (column, column - 1 if column > 0 else column):
            chain = self.node_chain_at(line, probe_col)
            if not chain:
                continue
            resolved = self._resolve_from_chain(chain, line, probe_col)
            if resolved is not None:
                return resolved
        return None

    def hover_at(self, line: int, column: int) -> lsp_types.Hover | None:
        """Build an LSP ``Hover`` response for the symbol at the cursor."""

        info = self.resolve_symbol_at(line, column)
        if info is None:
            return None
        return lsp_types.Hover(
            contents=lsp_types.MarkupContent(
                kind=lsp_types.MarkupKind.Markdown,
                value=info.hover_markdown,
            ),
            range=source_span_to_lsp_range(info.hover_span, self.source_lines),
        )

    def definition_at(self, line: int, column: int) -> lsp_types.Location | None:
        """Build an LSP ``Location`` go-to-definition response for the cursor."""

        info = self.resolve_symbol_at(line, column)
        if info is None or not info.definition_path or info.definition_span is None:
            return None
        target_lines = (
            self.source_lines
            if os.path.abspath(info.definition_path) == self.target_path
            else None
        )
        return source_span_to_lsp_location(
            info.definition_path,
            info.definition_span,
            target_lines,
        )

    def references_at(
        self,
        line: int,
        column: int,
        *,
        include_declaration: bool = True,
    ) -> list[lsp_types.Location]:
        """Return all reference (and optional declaration) locations in the loaded module graph."""

        info = self.resolve_symbol_at(line, column)
        if info is None or info.canonical_target is None:
            return []
        canonical = canonical_declaration(info.canonical_target)
        decl_path, decl_span = declaration_location(
            canonical,
            target_path=self.target_path,
            builtins_dir=self.builtins_dir,
        )

        seen: set[tuple[str, SourceSpan]] = set()
        locations: list[lsp_types.Location] = []

        def _append(path_str: str, sp: SourceSpan) -> None:
            norm = os.path.abspath(path_str)
            key = (norm, sp)
            if key in seen or sp.is_synthetic or sp.start.line <= 0:
                return
            seen.add(key)
            lines = self.source_lines if norm == self.target_path else None
            locations.append(source_span_to_lsp_location(norm, sp, lines))

        if include_declaration and decl_path and decl_span is not None:
            _append(decl_path, decl_span)

        for ref_path, ref_span in self._references_by_decl_id.get(id(canonical), ()):
            if (
                not include_declaration
                and decl_path
                and decl_span == ref_span
                and os.path.abspath(ref_path) == os.path.abspath(decl_path)
            ):
                continue
            _append(ref_path, ref_span)
        return locations

    def document_symbols(self) -> list[lsp_types.DocumentSymbol]:
        """Extract hierarchical document outline symbols (Class, Protocol, Function, Var)."""

        symbols: list[lsp_types.DocumentSymbol] = []
        seen_spans: set[tuple[str, SourceSpan]] = set()
        for decl in self.hir_module.declarations:
            if not self._belongs_to_target_file(decl):
                continue
            if isinstance(decl, HirFunction) and (
                is_specialized_function_instance(decl) or decl.symbol_identity.owner_name
            ):
                continue
            sym = decl_to_document_symbol(
                decl,
                source_lines=self.source_lines,
                owner_of_member_id=self._owner_of_member_id,
                classes=self._classes_by_name,
            )
            if sym is None or decl.span is None:
                continue
            key = (sym.name, decl.span)
            if key not in seen_spans:
                seen_spans.add(key)
                symbols.append(sym)
        return symbols

    def semantic_tokens(self) -> lsp_types.SemanticTokens:
        """Generate sorted, deduplicated delta-encoded ``SemanticTokens`` per the LSP spec."""

        ordered = sorted(set(self._semantic_tokens_raw), key=lambda t: (t[0], t[1]))
        data: list[int] = []
        prev_line = 0
        prev_char = 0
        last_end_line = -1
        last_end_char = -1
        for line_0, start_char, length, token_type, token_mods in ordered:
            if length <= 0 or (line_0 == last_end_line and start_char < last_end_char):
                continue
            delta_line = line_0 - prev_line
            delta_start = start_char - prev_char if delta_line == 0 else start_char
            data.extend([delta_line, delta_start, length, token_type, token_mods])
            prev_line = line_0
            prev_char = start_char
            last_end_line = line_0
            last_end_char = start_char + length
        return lsp_types.SemanticTokens(data=data)

    def _build(self) -> None:
        for decl in self.hir_module.declarations:
            if isinstance(decl, HirClass):
                self._classes_by_name.setdefault(decl.name, decl)
                for member in decl.members:
                    self._owner_of_member_id[id(member)] = decl.name
            elif isinstance(decl, HirProtocol):
                self._protocols_by_name.setdefault(decl.name, decl)
                for m in decl.methods:
                    self._owner_of_member_id[id(m)] = decl.name
            elif isinstance(decl, HirTypeAlias):
                self._type_aliases_by_name.setdefault(decl.name, decl)
            elif isinstance(decl, HirFunction):
                if not is_specialized_function_instance(decl):
                    key = decl.symbol_identity.source_name or decl.name
                    self._functions_by_name.setdefault(key, []).append(decl)
            if isinstance(decl, (HirClass, HirProtocol, HirTypeAlias, HirFunction, HirVarDecl)):
                self._register_declaration_ref(canonical_declaration(decl))

        # Index instantiated generic classes from resolved imports for type display/member lookup.
        self._index_imported_generic_class_instances(self.hir_module, set())

        visited: set[int] = set()
        walked_template_ids: set[int] = set()
        for imp in self.hir_module.imports:
            if self._belongs_to_target_file(imp):
                self._walk_node(imp, (), visited)
        for decl in self.hir_module.declarations:
            if not self._belongs_to_target_file(decl):
                continue
            if isinstance(decl, HirFunction) and is_specialized_function_instance(decl):
                tmpl = origin_template_function(decl)
                if tmpl is None or id(tmpl) in walked_template_ids:
                    continue
                walked_template_ids.add(id(tmpl))
            self._walk_node(decl, (), visited)
        for stmt in self.hir_module.body:
            if self._belongs_to_target_file(stmt):
                self._walk_node(stmt, (), visited)

    def _index_imported_generic_class_instances(
        self,
        module: HirModule,
        seen_modules: set[int],
    ) -> None:
        for dep in module.module_metadata.resolved_import_modules:
            if not isinstance(dep, HirModule) or id(dep) in seen_modules:
                continue
            seen_modules.add(id(dep))
            for decl in dep.declarations:
                if isinstance(decl, HirClass) and decl.is_generic_class_instance:
                    self._classes_by_name.setdefault(decl.name, decl)
            self._index_imported_generic_class_instances(dep, seen_modules)

    def _register_declaration_ref(self, decl: HirNode) -> None:
        sp = decl.name_span or decl.span
        path_str, _ = declaration_location(
            decl,
            target_path=self.target_path,
            builtins_dir=self.builtins_dir,
        )
        if path_str and sp is not None and not sp.is_synthetic and sp.start.line > 0:
            bucket = self._references_by_decl_id.setdefault(id(decl), [])
            entry = (path_str, sp)
            if entry not in bucket:
                bucket.append(entry)

    def _walk_node(
        self,
        node: HirNode,
        ancestors: tuple[HirNode, ...],
        visited: set[int],
    ) -> None:
        nid = id(node)
        if nid in visited:
            return
        visited.add(nid)

        if isinstance(node, HirModule) and node is not self.hir_module:
            ns_span = node.name_span or node.span
            if ns_span is not None and not ns_span.is_synthetic and ns_span.start.line > 0:
                self._records.append(
                    _SpanRecord(span=ns_span, node=node, ancestors=ancestors)
                )
                self._emit_token(ns_span, "namespace", ("declaration",))
            return

        # Skip nodes whose provenance explicitly points to another file (e.g. stdlib/std.cyi).
        origin = node.provenance.origin_source_path
        if origin is not None and os.path.abspath(origin) != self.target_path:
            return

        if node.span is not None and not node.span.is_synthetic and node.span.start.line > 0:
            self._records.append(_SpanRecord(span=node.span, node=node, ancestors=ancestors))
        if (
            node.name_span is not None
            and not node.name_span.is_synthetic
            and node.name_span.start.line > 0
            and node.name_span != node.span
        ):
            self._records.append(
                _SpanRecord(span=node.name_span, node=node, ancestors=ancestors)
            )

        self._index_node_semantics(node, ancestors)
        if not is_dataclass(node):
            return
        next_ancestors = (node, *ancestors)
        for f in fields(node):
            if f.name not in _NON_TREE_FIELD_NAMES:
                self._walk_field_value(getattr(node, f.name), next_ancestors, visited)

    def _walk_field_value(
        self,
        val: object,
        ancestors: tuple[HirNode, ...],
        visited: set[int],
    ) -> None:
        if isinstance(val, HirNode):
            self._walk_node(val, ancestors, visited)
        elif isinstance(val, (list, tuple)):
            for item in val:
                self._walk_field_value(item, ancestors, visited)
        elif isinstance(val, dict):
            for v in val.values():
                self._walk_field_value(v, ancestors, visited)

    def _index_node_semantics(self, node: HirNode, ancestors: tuple[HirNode, ...]) -> None:
        if isinstance(node, HirClass):
            self._emit_token(node.name_span, "class", ("declaration",))
            for gp in node.generic_params:
                self._emit_token(gp.name_span or gp.span, "typeParameter", ("declaration",))
        elif isinstance(node, HirProtocol):
            self._emit_token(node.name_span, "interface", ("declaration",))
            for gp in node.generic_params:
                self._emit_token(gp.name_span or gp.span, "typeParameter", ("declaration",))
        elif isinstance(node, HirProtocolMethod):
            self._emit_token(node.name_span, "method", ("declaration",))
        elif isinstance(node, HirFunction):
            owner = self._owner_of_member_id.get(id(node)) or node.symbol_identity.owner_name
            self._emit_token(node.name_span, "method" if owner else "function", ("declaration",))
            for gp in node.generic_params:
                self._emit_token(gp.name_span or gp.span, "typeParameter", ("declaration",))
        elif isinstance(node, HirParam):
            self._register_declaration_ref(canonical_declaration(node))
            self._emit_token(node.name_span or node.span, "parameter", ("declaration",))
        elif isinstance(node, HirVarDecl):
            if not node.is_implicit_assignment_helper and not node.is_synthetic_call_unpack_temp:
                self._register_declaration_ref(canonical_declaration(node))
                in_class = any(isinstance(a, HirClass) for a in ancestors) and not any(
                    isinstance(a, HirFunction) for a in ancestors
                )
                mods = ("declaration", "readonly") if node.is_const else ("declaration",)
                self._emit_token(node.name_span, "property" if in_class else "variable", mods)
        elif isinstance(node, HirTypeAlias):
            self._emit_token(node.name_span, "type", ("declaration",))
        elif isinstance(node, HirImport):
            self._index_import_node(node, ancestors)
        elif isinstance(node, (HirUnresolvedType, HirGenericClassType)):
            target_decl = (
                self._classes_by_name.get(node.name)
                or self._protocols_by_name.get(node.name)
                or self._type_aliases_by_name.get(node.name)
            )
            if target_decl is not None:
                self._record_reference(target_decl, node.name_span or node.span)
                tk = (
                    "class"
                    if isinstance(target_decl, HirClass)
                    else "interface"
                    if isinstance(target_decl, HirProtocol)
                    else "type"
                )
                self._emit_token(node.name_span or node.span, tk, ())
        elif isinstance(node, HirNameRef):
            target = self._effective_target_for_expr(node, ancestors)
            if target is not None:
                canonical = canonical_declaration(target)
                self._record_reference(canonical, node.name_span or node.span)
                tk, mods = token_kind_for_target(
                    canonical, owner_of_member_id=self._owner_of_member_id
                )
                self._emit_token(node.name_span or node.span, tk, mods)
        elif isinstance(node, HirAttr):
            target = self._resolve_attr_target(node, ancestors)
            if target is not None:
                canonical = canonical_declaration(target)
                self._record_reference(canonical, node.name_span)
                tk, mods = token_kind_for_target(
                    canonical,
                    owner_of_member_id=self._owner_of_member_id,
                    is_member=True,
                )
                self._emit_token(node.name_span, tk, mods)

    def _index_import_node(
        self,
        node: HirImport,
        ancestors: tuple[HirNode, ...],
    ) -> None:
        if node.name_span is not None:
            self._emit_token(node.name_span, "namespace", ())
        if node.span is None or node.span.is_synthetic or node.span.start.line <= 0:
            return

        start_l = max(1, node.span.start.line)
        end_l = min(len(self.source_lines), max(start_l, node.span.end.line))
        import_line_num = 0
        line_text = ""
        for lnum in range(start_l, end_l + 1):
            candidate = self.source_lines[lnum - 1]
            if re.match(r"^\s*(?:from|import)\b", candidate):
                import_line_num = lnum
                line_text = candidate
                break
        if import_line_num == 0:
            return

        from_match = re.match(
            r"^\s*from\s+([A-Za-z_][A-Za-z0-9_.]*)\s+import\s+(.*)$",
            line_text,
        )
        if from_match is not None:
            mod_span = SourceSpan(
                start=SourcePosition(line=import_line_num, column=from_match.start(1)),
                end=SourcePosition(line=import_line_num, column=from_match.end(1)),
            )
            self._emit_token(mod_span, "namespace", ())
            clause = from_match.group(2).split("#", 1)[0]
            clause_offset = from_match.start(2)
            for orig_name, alias_name in node.names:
                target_decl = self._find_imported_decl(node, orig_name, alias_name)
                orig_m = re.search(rf"\b({re.escape(orig_name)})\b", clause)
                if orig_m is not None:
                    orig_span = SourceSpan(
                        start=SourcePosition(
                            line=import_line_num,
                            column=clause_offset + orig_m.start(1),
                        ),
                        end=SourcePosition(
                            line=import_line_num,
                            column=clause_offset + orig_m.end(1),
                        ),
                    )
                    self._bind_imported_symbol_span(target_decl, orig_span, ancestors)
                if alias_name:
                    alias_m = re.search(
                        rf"\b{re.escape(orig_name)}\s+as\s+({re.escape(alias_name)})\b",
                        clause,
                    )
                    if alias_m is not None:
                        alias_span = SourceSpan(
                            start=SourcePosition(
                                line=import_line_num,
                                column=clause_offset + alias_m.start(1),
                            ),
                            end=SourcePosition(
                                line=import_line_num,
                                column=clause_offset + alias_m.end(1),
                            ),
                        )
                        self._bind_imported_symbol_span(target_decl, alias_span, ancestors)
            return

        imp_match = re.match(
            r"^\s*import\s+([A-Za-z_][A-Za-z0-9_.]*)(?:\s+as\s+([A-Za-z_][A-Za-z0-9_]*))?",
            line_text,
        )
        if imp_match is not None:
            mod_span = SourceSpan(
                start=SourcePosition(line=import_line_num, column=imp_match.start(1)),
                end=SourcePosition(line=import_line_num, column=imp_match.end(1)),
            )
            self._emit_token(mod_span, "namespace", ())
            if imp_match.group(2):
                alias_span = SourceSpan(
                    start=SourcePosition(line=import_line_num, column=imp_match.start(2)),
                    end=SourcePosition(line=import_line_num, column=imp_match.end(2)),
                )
                self._emit_token(alias_span, "namespace", ("declaration",))

    def _find_imported_decl(
        self,
        imp: HirImport,
        orig_name: str,
        alias_name: str | None,
    ) -> HirNode | None:
        for resolved in imp.import_metadata.resolved_imports:
            if resolved.source_name == orig_name:
                for decl in resolved.imported_module.declarations:
                    if isinstance(
                        decl, (HirFunction, HirClass, HirProtocol, HirVarDecl, HirTypeAlias)
                    ):
                        dname = (
                            decl.symbol_identity.source_name
                            if isinstance(decl, HirFunction)
                            and decl.symbol_identity.source_name
                            else decl.name
                        )
                        if dname == orig_name:
                            return canonical_declaration(decl)
        key = alias_name or orig_name
        funcs = self._functions_by_name.get(key)
        if funcs:
            return canonical_declaration(funcs[0])
        return (
            self._classes_by_name.get(key)
            or self._protocols_by_name.get(key)
            or self._type_aliases_by_name.get(key)
        )

    def _bind_imported_symbol_span(
        self,
        target_decl: HirNode | None,
        span: SourceSpan,
        ancestors: tuple[HirNode, ...],
    ) -> None:
        if target_decl is None:
            return
        canonical = canonical_declaration(target_decl)
        self._records.append(_SpanRecord(span=span, node=canonical, ancestors=ancestors))
        self._record_reference(canonical, span)
        tk, mods = token_kind_for_target(
            canonical, owner_of_member_id=self._owner_of_member_id
        )
        self._emit_token(span, tk, mods)

    def _record_reference(self, target: HirNode, span: SourceSpan | None) -> None:
        if span is None or span.is_synthetic or span.start.line <= 0:
            return
        canonical = canonical_declaration(target)
        bucket = self._references_by_decl_id.setdefault(id(canonical), [])
        entry = (self.target_path, span)
        if entry not in bucket:
            bucket.append(entry)

    def _emit_token(
        self,
        span: SourceSpan | None,
        token_type: str,
        modifiers: Sequence[str],
    ) -> None:
        if span is None or span.is_synthetic or span.start.line <= 0:
            return
        if span.start.line != span.end.line:
            return
        rng = source_span_to_lsp_range(span, self.source_lines)
        length = rng.end.character - rng.start.character
        type_idx = _TOKEN_TYPE_INDEX.get(token_type)
        if length <= 0 or type_idx is None:
            return
        mod_bits = 0
        for m in modifiers:
            mod_bits |= _TOKEN_MOD_BIT.get(m, 0)
        self._semantic_tokens_raw.append(
            (rng.start.line, rng.start.character, length, type_idx, mod_bits)
        )

    def _effective_target_for_expr(
        self,
        expr: HirExpression,
        ancestors: Sequence[HirNode],
    ) -> HirNode | None:
        if ancestors and isinstance(ancestors[0], HirCall) and ancestors[0].callee is expr:
            chosen = ancestors[0].resolved_func or ancestors[0].resolved_ctor
            if chosen is not None:
                if isinstance(chosen, HirFunction):
                    return origin_template_function(chosen) or chosen
                return chosen
        return expr.resolved_def or expr.function_value_target

    def _resolve_attr_target(
        self,
        attr: HirAttr,
        ancestors: Sequence[HirNode],
    ) -> HirNode | None:
        via_call = self._effective_target_for_expr(attr, ancestors)
        if via_call is not None:
            return via_call
        if isinstance(attr.obj, HirNameRef) and isinstance(attr.obj.resolved_def, HirModule):
            for decl in attr.obj.resolved_def.declarations:
                if isinstance(
                    decl, (HirFunction, HirClass, HirProtocol, HirVarDecl, HirTypeAlias)
                ):
                    dname = (
                        decl.symbol_identity.source_name
                        if isinstance(decl, HirFunction) and decl.symbol_identity.source_name
                        else decl.name
                    )
                    if dname == attr.name:
                        return decl
        return self._find_member_on_type(attr.obj.resolved_type, attr.name)

    def _find_member_on_type(self, hir_type: HirType | None, member_name: str) -> HirNode | None:
        if hir_type is None:
            return None
        unwrapped = hir_type
        while isinstance(unwrapped, (HirRefType, HirCrefType, HirVrefType)):
            unwrapped = unwrapped.inner
        if not isinstance(unwrapped, (HirUnresolvedType, HirGenericClassType)):
            return None
        cls = self._classes_by_name.get(unwrapped.name)
        if cls is not None:
            return self._find_class_member_recursive(cls, member_name, set())
        proto = self._protocols_by_name.get(unwrapped.name)
        if proto is not None:
            return next((m for m in proto.methods if m.name == member_name), None)
        return None

    def _find_class_member_recursive(
        self,
        cls: HirClass,
        member_name: str,
        seen: set[str],
    ) -> HirNode | None:
        if cls.name in seen:
            return None
        seen.add(cls.name)
        for member in cls.members:
            if isinstance(member, HirVarDecl) and member.name == member_name:
                return member
            if isinstance(member, HirFunction):
                if (member.symbol_identity.source_name or member.name) == member_name:
                    return origin_template_function(member) or member
        bases = list(cls.base_types) or ([cls.base_type] if cls.base_type is not None else [])
        for base in bases:
            if isinstance(base, (HirUnresolvedType, HirGenericClassType)):
                base_cls = self._classes_by_name.get(base.name)
                if base_cls is not None:
                    found = self._find_class_member_recursive(base_cls, member_name, seen)
                    if found is not None:
                        return found
        return None

    def _resolve_from_chain(
        self,
        chain: Sequence[HirNode],
        line: int,
        col: int,
    ) -> ResolvedSymbolInfo | None:
        for idx, node in enumerate(chain):
            ancestors = chain[idx + 1 :]
            if isinstance(node, HirNameRef):
                return self._build_symbol_info(
                    target=self._effective_target_for_expr(node, ancestors),
                    site_name=node.name,
                    site_type=node.resolved_type,
                    hover_span=node.name_span or node.span,
                )
            if isinstance(node, HirAttr):
                if node.name_span is not None and node.name_span.contains(line, col):
                    return self._build_symbol_info(
                        target=self._resolve_attr_target(node, ancestors),
                        site_name=node.name,
                        site_type=node.resolved_type,
                        hover_span=node.name_span,
                        is_member=True,
                    )
            if isinstance(node, (HirUnresolvedType, HirGenericClassType)):
                target_decl = (
                    self._classes_by_name.get(node.name)
                    or self._protocols_by_name.get(node.name)
                    or self._type_aliases_by_name.get(node.name)
                )
                sp = node.name_span or node.span
                if sp is not None:
                    if target_decl is not None:
                        return self._build_symbol_info(
                            target=target_decl,
                            site_name=node.name,
                            site_type=node,
                            hover_span=sp,
                        )
                    return ResolvedSymbolInfo(
                        canonical_target=None,
                        hover_markdown=(
                            f"```cy\n(type) "
                            f"{format_type_for_display(node, self._classes_by_name)}\n```"
                        ),
                        hover_span=sp,
                        definition_path=None,
                        definition_span=None,
                    )
            if isinstance(node, HirImport):
                return self._resolve_import_info(node)
            if isinstance(
                node,
                (
                    HirFunction,
                    HirClass,
                    HirProtocol,
                    HirProtocolMethod,
                    HirParam,
                    HirVarDecl,
                    HirTypeAlias,
                ),
            ):
                decl_sp = node.name_span or node.span
                if decl_sp is not None and decl_sp.contains(line, col):
                    return self._build_symbol_info(
                        target=node,
                        site_name=node.name,
                        site_type=(
                            node.resolved_type
                            if isinstance(node, (HirVarDecl, HirParam, HirTypeAlias))
                            else None
                        ),
                        hover_span=decl_sp,
                    )
        return None

    def _resolve_import_info(self, imp: HirImport) -> ResolvedSymbolInfo | None:
        sp = imp.name_span or imp.span
        if sp is None:
            return None
        target_mod: HirModule | None = (
            imp.import_metadata.resolved_modules[0]
            if imp.import_metadata.resolved_modules
            else None
        )
        top_span = SourceSpan(
            start=SourcePosition(line=1, column=0),
            end=SourcePosition(line=1, column=0),
        )
        if target_mod is not None and target_mod.source_path:
            def_path = os.path.abspath(target_mod.source_path)
            return ResolvedSymbolInfo(
                canonical_target=target_mod,
                hover_markdown=f"```cy\n(module) {imp.module}\n```\n\n`{def_path}`",
                hover_span=sp,
                definition_path=def_path,
                definition_span=top_span,
            )
        builtin_candidate = self.builtins_dir / f"{imp.module}.cy"
        if builtin_candidate.is_file():
            return ResolvedSymbolInfo(
                canonical_target=None,
                hover_markdown=f"```cy\n(builtin module) {imp.module}\n```",
                hover_span=sp,
                definition_path=str(builtin_candidate.resolve()),
                definition_span=top_span,
            )
        return None

    def _build_symbol_info(
        self,
        *,
        target: HirNode | None,
        site_name: str,
        site_type: HirType | None,
        hover_span: SourceSpan | None,
        is_member: bool = False,
    ) -> ResolvedSymbolInfo | None:
        if hover_span is None:
            return None
        if target is None:
            if site_type is None:
                return None
            label = "property" if is_member else "expression"
            t_str = format_type_for_display(site_type, self._classes_by_name)
            return ResolvedSymbolInfo(
                canonical_target=None,
                hover_markdown=f"```cy\n({label}) {site_name}: {t_str}\n```",
                hover_span=hover_span,
                definition_path=None,
                definition_span=None,
            )

        canonical = canonical_declaration(target)
        def_path, def_span = declaration_location(
            canonical,
            target_path=self.target_path,
            builtins_dir=self.builtins_dir,
        )
        md = format_hover_markdown(
            target=target,
            canonical=canonical,
            site_name=site_name,
            site_type=site_type,
            is_member=is_member,
            owner_of_member_id=self._owner_of_member_id,
            functions_by_name=self._functions_by_name,
            classes=self._classes_by_name,
        )
        return ResolvedSymbolInfo(
            canonical_target=canonical,
            hover_markdown=md,
            hover_span=hover_span,
            definition_path=def_path,
            definition_span=def_span,
        )

    def _belongs_to_target_file(self, node: HirNode) -> bool:
        if node.provenance.builtin_module is not None:
            return False
        origin = node.provenance.origin_source_path
        if origin is not None and os.path.abspath(origin) != self.target_path:
            return False
        sp = node.span
        return sp is not None and not sp.is_synthetic and sp.start.line > 0


def build_hir_query_index(
    *,
    target_path: str,
    source_lines: Sequence[str],
    hir_module: HirModule,
    builtins_dir: Path,
) -> HirQueryIndex:
    """Build a ``HirQueryIndex`` over an immutable source view for the target module."""

    return HirQueryIndex(
        target_path=target_path,
        source_lines=source_lines,
        hir_module=hir_module,
        builtins_dir=builtins_dir,
    )
