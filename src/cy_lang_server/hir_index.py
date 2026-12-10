"""纯粹位于 ``lsp/`` 侧的 HIR 反向位置索引、符号解析、语义高亮、悬停与引用表。"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Final

from cyc.hir.function_specialization import FunctionSpecializationKind
from cyc.hir.nodes import (
    HirAttr,
    HirCall,
    HirClass,
    HirCrefType,
    HirExpression,
    HirFunction,
    HirGenericClassType,
    HirGenericParam,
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
from cyc.hir.type_identity import format_cy_source_type
from lsprotocol import types as lsp_types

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
        "resolved_func",
        "resolved_ctor",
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


def format_function_signature(
    func: HirFunction | HirProtocolMethod,
    *,
    owner_name: str | None = None,
) -> str:
    """将 ``HirFunction`` 或 ``HirProtocolMethod`` 格式化为可读 Cy 函数签名。"""

    raw_name = (
        func.symbol_identity.source_name
        if isinstance(func, HirFunction) and func.symbol_identity.source_name
        else func.name
    )
    prefix_owner = owner_name
    if prefix_owner is None and isinstance(func, HirFunction):
        prefix_owner = func.symbol_identity.owner_name
    if prefix_owner is None and isinstance(func, HirProtocolMethod):
        prefix_owner = func.declaring_protocol_name
    qualified = f"{prefix_owner}.{raw_name}" if prefix_owner else raw_name

    gparams = (
        f"[{', '.join(gp.name for gp in func.generic_params)}]"
        if func.generic_params
        else ""
    )
    param_texts: list[str] = []
    for idx, param in enumerate(func.params):
        star = "**" if param.is_kwargs else "*" if param.is_args else ""
        if idx == 0 and param.name == "self" and prefix_owner:
            param_texts.append("self")
            continue
        p_type = param.resolved_type or param.type_annotation
        if p_type is not None:
            param_texts.append(f"{star}{param.name}: {format_cy_source_type(p_type)}")
        else:
            param_texts.append(f"{star}{param.name}")

    ret_text = format_cy_source_type(func.return_type)
    return f"def {qualified}{gparams}({', '.join(param_texts)}) -> {ret_text}"


def _origin_template_function(func: HirFunction) -> HirFunction | None:
    """若 ``HirFunction`` 为特化实例或接口封闭槽，则返回其原始模板函数。"""

    if func.specialization.interface_slot is not None:
        return func.specialization.interface_slot.template
    for kind in FunctionSpecializationKind:
        tmpl = func.specialization.template_for(kind)
        if tmpl is not None:
            return tmpl
    return None


def _is_specialized_instance(func: HirFunction) -> bool:
    """判断 ``HirFunction`` 是否为编译期克隆出的特化实例。"""

    if func.specialization.interface_slot is not None:
        return True
    return any(
        func.specialization.is_instance(kind) for kind in FunctionSpecializationKind
    )


def _canonical_decl(node: HirNode) -> HirNode:
    """将参数包装 ``HirVarDecl`` 或重定义节点收敛至权威声明节点，以对齐所有引用。"""

    current = node
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, HirVarDecl):
            if current.parameter_declaration is not None:
                current = current.parameter_declaration
                continue
            if current.redefined_target is not None:
                current = current.redefined_target
                continue
            if current.class_alias_target is not None:
                current = current.class_alias_target
                continue
            if current.function_alias_target is not None:
                current = current.function_alias_target
                continue
        if isinstance(current, HirFunction):
            tmpl = _origin_template_function(current)
            if tmpl is not None and tmpl is not current:
                current = tmpl
                continue
        break
    return current


def is_specialized_function_instance(func: HirFunction) -> bool:
    """判断 ``HirFunction`` 是否为编译期克隆出的特化实例。"""

    return _is_specialized_instance(func)


def canonical_declaration(node: HirNode) -> HirNode:
    """将参数包装、变量重定义或特化实例函数收敛至原始声明节点。"""

    return _canonical_decl(node)


@dataclass(frozen=True, slots=True)
class _SpanRecord:
    """记录单个源码区间对应的节点及其自内向外的祖先链。"""

    span: SourceSpan
    node: HirNode
    ancestors: tuple[HirNode, ...]


@dataclass(frozen=True, slots=True)
class ResolvedSymbolInfo:
    """描述光标命中符号的声明目标、可读悬停 Markdown 与精确源码区间。"""

    canonical_target: HirNode | None
    hover_markdown: str
    hover_span: SourceSpan
    definition_path: str | None
    definition_span: SourceSpan | None


class HirQueryIndex:
    """提供对单份已解析 ``HirModule`` 的坐标查询、跳转、引用、大纲与语义高亮服务。"""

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
        """返回模块可见的全部 ``HirClass`` 映射（供补全/签名提示复用）。"""

        return self._classes_by_name

    def protocols_by_name(self) -> dict[str, HirProtocol]:
        """返回模块可见的全部 ``HirProtocol`` 映射。"""

        return self._protocols_by_name

    def functions_by_name(self) -> dict[str, list[HirFunction]]:
        """返回按源码函数名分组的重载候选列表。"""

        return self._functions_by_name

    def type_aliases_by_name(self) -> dict[str, HirTypeAlias]:
        """返回模块可见的全部 ``HirTypeAlias`` 映射。"""

        return self._type_aliases_by_name

    def node_chain_at(self, line: int, column: int) -> tuple[HirNode, ...]:
        """返回覆盖 ``(1-based line, 0-based unicode col)`` 的最内层节点及外层祖先链。"""

        matches: list[_SpanRecord] = [
            rec for rec in self._records if rec.span.contains(line, column)
        ]
        if not matches and column > 0:
            matches = [
                rec for rec in self._records if rec.span.contains(line, column - 1)
            ]
        if not matches:
            return ()
        best = min(
            matches,
            key=lambda rec: (rec.span.size_key(), -len(rec.ancestors)),
        )
        return (best.node, *best.ancestors)

    def resolve_symbol_at(self, line: int, column: int) -> ResolvedSymbolInfo | None:
        """解析指定光标坐标处的符号悬停描述与定义跳转位置。"""

        for probe_col in (column, column - 1 if column > 0 else column):
            chain = self.node_chain_at(line, probe_col)
            if not chain:
                continue
            resolved = self._resolve_from_chain(chain, line, probe_col)
            if resolved is not None:
                return resolved
        return None

    def hover_at(self, line: int, column: int) -> lsp_types.Hover | None:
        """构造光标处的 LSP ``Hover`` 响应。"""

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
        """构造光标处的 LSP ``Location`` 定义跳转响应。"""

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
        """返回光标处符号在已加载模块图中的全部引用（与可选声明）位置列表。"""

        info = self.resolve_symbol_at(line, column)
        if info is None or info.canonical_target is None:
            return []
        canonical = _canonical_decl(info.canonical_target)
        decl_path, decl_span = self._declaration_location(canonical)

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
        """提取当前文档的层级化大纲符号（Class / Protocol / Function / Variable）。"""

        symbols: list[lsp_types.DocumentSymbol] = []
        seen_spans: set[tuple[str, SourceSpan]] = set()
        for decl in self.hir_module.declarations:
            if not self._belongs_to_target_file(decl):
                continue
            if isinstance(decl, HirFunction) and (
                _is_specialized_instance(decl)
                or decl.symbol_identity.owner_name
            ):
                continue
            sym = self._decl_to_document_symbol(decl)
            if sym is None or decl.span is None:
                continue
            key = (sym.name, decl.span)
            if key in seen_spans:
                continue
            seen_spans.add(key)
            symbols.append(sym)
        return symbols

    def semantic_tokens(self) -> lsp_types.SemanticTokens:
        """按 LSP 规范生成排序去重后的增量编码 ``SemanticTokens``。"""

        ordered = sorted(set(self._semantic_tokens_raw), key=lambda t: (t[0], t[1]))
        data: list[int] = []
        prev_line = 0
        prev_char = 0
        last_end_line = -1
        last_end_char = -1
        for line_0, start_char, length, token_type, token_mods in ordered:
            if length <= 0:
                continue
            if line_0 == last_end_line and start_char < last_end_char:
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
                if not _is_specialized_instance(decl):
                    key = decl.symbol_identity.source_name or decl.name
                    self._functions_by_name.setdefault(key, []).append(decl)
            if isinstance(decl, (HirClass, HirProtocol, HirTypeAlias, HirFunction, HirVarDecl)):
                self._register_declaration_ref(_canonical_decl(decl))

        visited: set[int] = set()
        walked_template_ids: set[int] = set()
        for imp in self.hir_module.imports:
            if self._belongs_to_target_file(imp):
                self._walk_node(imp, (), visited)
        for decl in self.hir_module.declarations:
            if not self._belongs_to_target_file(decl):
                continue
            if isinstance(decl, HirFunction) and _is_specialized_instance(decl):
                tmpl = _origin_template_function(decl)
                if tmpl is None or id(tmpl) in walked_template_ids:
                    continue
                walked_template_ids.add(id(tmpl))
            self._walk_node(decl, (), visited)
        for stmt in self.hir_module.body:
            if self._belongs_to_target_file(stmt):
                self._walk_node(stmt, (), visited)

    def _register_declaration_ref(self, decl: HirNode) -> None:
        sp = decl.name_span or decl.span
        path_str, _ = self._declaration_location(decl)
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
            if f.name in _NON_TREE_FIELD_NAMES:
                continue
            val = getattr(node, f.name)
            self._walk_field_value(val, next_ancestors, visited)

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

    def _index_node_semantics(
        self,
        node: HirNode,
        ancestors: tuple[HirNode, ...],
    ) -> None:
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
            tk = "method" if owner else "function"
            self._emit_token(node.name_span, tk, ("declaration",))
            for gp in node.generic_params:
                self._emit_token(gp.name_span or gp.span, "typeParameter", ("declaration",))
        elif isinstance(node, HirParam):
            self._register_declaration_ref(_canonical_decl(node))
            self._emit_token(node.name_span or node.span, "parameter", ("declaration",))
        elif isinstance(node, HirVarDecl):
            if (
                not node.is_implicit_assignment_helper
                and not node.is_synthetic_call_unpack_temp
            ):
                canonical = _canonical_decl(node)
                self._register_declaration_ref(canonical)
                in_class = any(isinstance(a, HirClass) for a in ancestors) and not any(
                    isinstance(a, HirFunction) for a in ancestors
                )
                tk = "property" if in_class else "variable"
                mods = ("declaration", "readonly") if node.is_const else ("declaration",)
                self._emit_token(node.name_span, tk, mods)
        elif isinstance(node, HirTypeAlias):
            self._emit_token(node.name_span, "type", ("declaration",))
        elif isinstance(node, HirImport):
            self._emit_token(node.name_span, "namespace", ())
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
                canonical = _canonical_decl(target)
                self._record_reference(canonical, node.name_span or node.span)
                tk, mods = self._token_kind_for_target(canonical)
                self._emit_token(node.name_span or node.span, tk, mods)
        elif isinstance(node, HirAttr):
            target = self._resolve_attr_target(node, ancestors)
            if target is not None:
                canonical = _canonical_decl(target)
                self._record_reference(canonical, node.name_span)
                tk, mods = self._token_kind_for_target(canonical, is_member=True)
                self._emit_token(node.name_span, tk, mods)

    def _record_reference(self, target: HirNode, span: SourceSpan | None) -> None:
        if span is None or span.is_synthetic or span.start.line <= 0:
            return
        canonical = _canonical_decl(target)
        bucket = self._references_by_decl_id.setdefault(id(canonical), [])
        entry = (self.target_path, span)
        if entry not in bucket:
            bucket.append(entry)

    def _token_kind_for_target(
        self,
        target: HirNode,
        *,
        is_member: bool = False,
    ) -> tuple[str, tuple[str, ...]]:
        mods: list[str] = []
        if target.provenance.builtin_module is not None:
            mods.append("defaultLibrary")
        if isinstance(target, HirClass):
            return ("class", tuple(mods))
        if isinstance(target, HirProtocol):
            return ("interface", tuple(mods))
        if isinstance(target, HirTypeAlias):
            return ("type", tuple(mods))
        if isinstance(target, HirGenericParam):
            return ("typeParameter", tuple(mods))
        if isinstance(target, HirProtocolMethod):
            return ("method", tuple(mods))
        if isinstance(target, HirFunction):
            is_m = bool(
                is_member
                or target.symbol_identity.owner_name
                or id(target) in self._owner_of_member_id
            )
            return ("method" if is_m else "function", tuple(mods))
        if isinstance(target, HirParam):
            return ("parameter", tuple(mods))
        if isinstance(target, HirModule):
            return ("namespace", tuple(mods))
        if isinstance(target, HirVarDecl):
            if target.is_const:
                mods.append("readonly")
            if is_member or id(target) in self._owner_of_member_id:
                return ("property", tuple(mods))
            return ("variable", tuple(mods))
        return ("variable", tuple(mods))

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
        if length <= 0:
            return
        type_idx = _TOKEN_TYPE_INDEX.get(token_type)
        if type_idx is None:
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
            call = ancestors[0]
            chosen = call.resolved_func or call.resolved_ctor
            if chosen is not None:
                if isinstance(chosen, HirFunction):
                    return _origin_template_function(chosen) or chosen
                return chosen
        if expr.resolved_def is not None:
            return expr.resolved_def
        return expr.function_value_target

    def _resolve_attr_target(
        self,
        attr: HirAttr,
        ancestors: Sequence[HirNode],
    ) -> HirNode | None:
        via_call = self._effective_target_for_expr(attr, ancestors)
        if via_call is not None:
            return via_call
        if isinstance(attr.obj, HirNameRef) and isinstance(attr.obj.resolved_def, HirModule):
            mod = attr.obj.resolved_def
            for decl in mod.declarations:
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
        recv_type = attr.obj.resolved_type
        return self._find_member_on_type(recv_type, attr.name)

    def _find_member_on_type(self, hir_type: HirType | None, member_name: str) -> HirNode | None:
        if hir_type is None:
            return None
        unwrapped = hir_type
        while isinstance(unwrapped, (HirRefType, HirCrefType, HirVrefType)):
            unwrapped = unwrapped.inner
        type_name: str | None = None
        if isinstance(unwrapped, (HirUnresolvedType, HirGenericClassType)):
            type_name = unwrapped.name
        if not type_name:
            return None

        cls = self._classes_by_name.get(type_name)
        if cls is not None:
            return self._find_class_member_recursive(cls, member_name, set())
        proto = self._protocols_by_name.get(type_name)
        if proto is not None:
            for m in proto.methods:
                if m.name == member_name:
                    return m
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
                mname = member.symbol_identity.source_name or member.name
                if mname == member_name:
                    return _origin_template_function(member) or member
        bases = list(cls.base_types)
        if not bases and cls.base_type is not None:
            bases.append(cls.base_type)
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
                target = self._effective_target_for_expr(node, ancestors)
                site_type = node.resolved_type
                return self._build_symbol_info(
                    target=target,
                    site_name=node.name,
                    site_type=site_type,
                    hover_span=node.name_span or node.span,
                )
            if isinstance(node, HirAttr):
                if node.name_span is not None and node.name_span.contains(line, col):
                    target = self._resolve_attr_target(node, ancestors)
                    return self._build_symbol_info(
                        target=target,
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
                        hover_markdown=f"```cy\n(type) {format_cy_source_type(node)}\n```",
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
        if target_mod is not None and target_mod.source_path:
            def_path = os.path.abspath(target_mod.source_path)
            top_span = SourceSpan(
                start=SourcePosition(line=1, column=0),
                end=SourcePosition(line=1, column=0),
            )
            return ResolvedSymbolInfo(
                canonical_target=target_mod,
                hover_markdown=f"```cy\n(module) {imp.module}\n```\n\n`{def_path}`",
                hover_span=sp,
                definition_path=def_path,
                definition_span=top_span,
            )
        builtin_candidate = self.builtins_dir / f"{imp.module}.cy"
        if builtin_candidate.is_file():
            top_span = SourceSpan(
                start=SourcePosition(line=1, column=0),
                end=SourcePosition(line=1, column=0),
            )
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
            md = f"```cy\n({label}) {site_name}: {format_cy_source_type(site_type)}\n```"
            return ResolvedSymbolInfo(
                canonical_target=None,
                hover_markdown=md,
                hover_span=hover_span,
                definition_path=None,
                definition_span=None,
            )

        canonical = _canonical_decl(target)
        def_path, def_span = self._declaration_location(canonical)
        md = self._format_hover_for_target(
            target=target,
            canonical=canonical,
            site_name=site_name,
            site_type=site_type,
            is_member=is_member,
        )
        return ResolvedSymbolInfo(
            canonical_target=canonical,
            hover_markdown=md,
            hover_span=hover_span,
            definition_path=def_path,
            definition_span=def_span,
        )

    def _format_hover_for_target(
        self,
        *,
        target: HirNode,
        canonical: HirNode,
        site_name: str,
        site_type: HirType | None,
        is_member: bool,
    ) -> str:
        if isinstance(target, HirFunction):
            owner = self._owner_of_member_id.get(id(canonical)) or target.symbol_identity.owner_name
            kind = "method" if (owner or is_member) else "function"
            sig = format_function_signature(target, owner_name=owner)
            base_name = target.symbol_identity.source_name or target.name
            overloads = self._functions_by_name.get(base_name, [])
            extra = ""
            if not owner and len(overloads) > 1:
                extra = f"\n\n_Resolved overload (1 of {len(overloads)} overloads)_"
            return f"```cy\n({kind}) {sig}\n```{extra}"
        if isinstance(canonical, HirProtocolMethod):
            owner = self._owner_of_member_id.get(id(canonical)) or canonical.declaring_protocol_name
            sig = format_function_signature(canonical, owner_name=owner)
            return f"```cy\n(protocol method) {sig}\n```"
        if isinstance(canonical, HirClass):
            field_lines = [
                f"    {m.name}: {format_cy_source_type(m.resolved_type or m.type_annotation)}"
                for m in canonical.members
                if isinstance(m, HirVarDecl)
            ]
            body = "\n" + "\n".join(field_lines) if field_lines else ""
            return f"```cy\nclass {canonical.name}{body}\n```"
        if isinstance(canonical, HirProtocol):
            return f"```cy\nprotocol {canonical.name}\n```"
        if isinstance(canonical, HirTypeAlias):
            aliased = format_cy_source_type(canonical.resolved_type or canonical.target_type)
            return f"```cy\ntype {canonical.name} = {aliased}\n```"
        if isinstance(canonical, HirModule):
            return f"```cy\n(module) {canonical.name}\n```"
        if isinstance(canonical, HirParam):
            decl_t = canonical.resolved_type or canonical.type_annotation
            shown_t = site_type or decl_t
            shown_str = format_cy_source_type(shown_t)
            decl_str = format_cy_source_type(decl_t) if decl_t is not None else shown_str
            narrowed = (
                f"\n\n_Narrowed from `{decl_str}`_"
                if decl_t is not None and shown_str != decl_str
                else ""
            )
            return f"```cy\n(parameter) {canonical.name}: {shown_str}\n```{narrowed}"
        if isinstance(canonical, HirVarDecl):
            decl_t = canonical.resolved_type or canonical.type_annotation
            shown_t = site_type or decl_t
            shown_str = format_cy_source_type(shown_t)
            decl_str = format_cy_source_type(decl_t) if decl_t is not None else shown_str
            role = (
                "field"
                if (is_member or id(canonical) in self._owner_of_member_id)
                else "const"
                if canonical.is_const
                else "variable"
            )
            narrowed = (
                f"\n\n_Narrowed from `{decl_str}`_"
                if decl_t is not None and shown_str != decl_str
                else ""
            )
            return f"```cy\n({role}) {canonical.name}: {shown_str}\n```{narrowed}"
        shown_str = format_cy_source_type(site_type)
        return f"```cy\n{site_name}: {shown_str}\n```"

    def _declaration_location(
        self,
        decl: HirNode,
    ) -> tuple[str | None, SourceSpan | None]:
        if isinstance(decl, HirModule) and decl.source_path:
            top = SourceSpan(
                start=SourcePosition(line=1, column=0),
                end=SourcePosition(line=1, column=0),
            )
            return (os.path.abspath(decl.source_path), top)

        sp = decl.name_span or decl.span
        if decl.provenance.origin_source_path:
            return (os.path.abspath(decl.provenance.origin_source_path), sp)
        if decl.provenance.builtin_module:
            bpath = self.builtins_dir / f"{decl.provenance.builtin_module}.cy"
            if bpath.is_file():
                resolved_sp = sp
                if resolved_sp is None or resolved_sp.is_synthetic or resolved_sp.start.line <= 0:
                    resolved_sp = self._find_symbol_span_in_file(bpath, decl)
                return (str(bpath.resolve()), resolved_sp)
        if sp is not None and not sp.is_synthetic and sp.start.line > 0:
            return (self.target_path, sp)
        return (None, None)

    def _find_symbol_span_in_file(self, file_path: Path, decl: HirNode) -> SourceSpan | None:
        sym_name = (
            decl.symbol_identity.source_name
            if isinstance(decl, HirFunction) and decl.symbol_identity.source_name
            else getattr(decl, "name", "")  # noqa: B009
        )
        if not isinstance(sym_name, str) or not sym_name:
            return SourceSpan(
                start=SourcePosition(line=1, column=0),
                end=SourcePosition(line=1, column=0),
            )
        try:
            lines = file_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for idx, text in enumerate(lines, start=1):
            for prefix in (f"def {sym_name}", f"class {sym_name}", f"protocol {sym_name}"):
                col = text.find(prefix)
                if col >= 0:
                    name_col = col + len(prefix) - len(sym_name)
                    return SourceSpan(
                        start=SourcePosition(line=idx, column=name_col),
                        end=SourcePosition(line=idx, column=name_col + len(sym_name)),
                    )
        return SourceSpan(
            start=SourcePosition(line=1, column=0),
            end=SourcePosition(line=1, column=0),
        )

    def _belongs_to_target_file(self, node: HirNode) -> bool:
        if node.provenance.builtin_module is not None:
            return False
        origin = node.provenance.origin_source_path
        if origin is not None and os.path.abspath(origin) != self.target_path:
            return False
        sp = node.span
        return sp is not None and not sp.is_synthetic and sp.start.line > 0

    def _decl_to_document_symbol(self, decl: HirNode) -> lsp_types.DocumentSymbol | None:
        if decl.span is None or decl.span.is_synthetic:
            return None
        full_range = source_span_to_lsp_range(decl.span, self.source_lines)
        sel_range = source_span_to_lsp_range(
            decl.name_span or decl.span,
            self.source_lines,
        )
        if (
            sel_range.start.line < full_range.start.line
            or sel_range.end.line > full_range.end.line
        ):
            sel_range = full_range

        if isinstance(decl, HirClass):
            children: list[lsp_types.DocumentSymbol] = []
            for m in decl.members:
                child = self._decl_to_document_symbol(m)
                if child is not None:
                    children.append(child)
            return lsp_types.DocumentSymbol(
                name=decl.name,
                kind=lsp_types.SymbolKind.Class,
                range=full_range,
                selection_range=sel_range,
                children=children,
            )
        if isinstance(decl, HirProtocol):
            p_children: list[lsp_types.DocumentSymbol] = []
            for pm in decl.methods:
                child = self._decl_to_document_symbol(pm)
                if child is not None:
                    p_children.append(child)
            return lsp_types.DocumentSymbol(
                name=decl.name,
                kind=lsp_types.SymbolKind.Interface,
                range=full_range,
                selection_range=sel_range,
                children=p_children,
            )
        if isinstance(decl, HirProtocolMethod):
            return lsp_types.DocumentSymbol(
                name=decl.name,
                detail=format_function_signature(decl),
                kind=lsp_types.SymbolKind.Method,
                range=full_range,
                selection_range=sel_range,
            )
        if isinstance(decl, HirFunction):
            fname = decl.symbol_identity.source_name or decl.name
            is_method = bool(
                decl.symbol_identity.owner_name or id(decl) in self._owner_of_member_id
            )
            sk = (
                lsp_types.SymbolKind.Constructor
                if is_method and fname == "__init__"
                else lsp_types.SymbolKind.Method
                if is_method
                else lsp_types.SymbolKind.Function
            )
            return lsp_types.DocumentSymbol(
                name=fname,
                detail=format_function_signature(decl),
                kind=sk,
                range=full_range,
                selection_range=sel_range,
            )
        if isinstance(decl, HirVarDecl):
            if decl.name.startswith("__"):
                return None
            in_cls = id(decl) in self._owner_of_member_id
            sk = (
                lsp_types.SymbolKind.Field
                if in_cls
                else lsp_types.SymbolKind.Constant
                if decl.is_const
                else lsp_types.SymbolKind.Variable
            )
            vtype = format_cy_source_type(decl.resolved_type or decl.type_annotation)
            return lsp_types.DocumentSymbol(
                name=decl.name,
                detail=vtype,
                kind=sk,
                range=full_range,
                selection_range=sel_range,
            )
        if isinstance(decl, HirTypeAlias):
            return lsp_types.DocumentSymbol(
                name=decl.name,
                detail=format_cy_source_type(decl.resolved_type or decl.target_type),
                kind=lsp_types.SymbolKind.TypeParameter,
                range=full_range,
                selection_range=sel_range,
            )
        return None


def build_hir_query_index(
    *,
    target_path: str,
    source_lines: Sequence[str],
    hir_module: HirModule,
    builtins_dir: Path,
) -> HirQueryIndex:
    """为目标模块构造一份不可变源码视图上的 ``HirQueryIndex``。"""

    return HirQueryIndex(
        target_path=target_path,
        source_lines=source_lines,
        hir_module=hir_module,
        builtins_dir=builtins_dir,
    )
