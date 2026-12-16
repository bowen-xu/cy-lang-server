"""Completion item builders for imports, dot-member access, and lexical scope."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from cyc.exceptions import BUILTIN_EXCEPTIONS
from cyc.features.exceptions import (
    EXCEPTION_RECORD_FIELDS,
    is_exception_record_type,
)
from cyc.hir.call_resolution import class_hierarchy
from cyc.hir.decorators import (
    decorators_mark_const_method,
    decorators_mark_staticmethod,
)
from cyc.hir.module_imports import iter_exported_decls
from cyc.hir.nodes import (
    HirClass,
    HirCrefType,
    HirFunction,
    HirGenericClassType,
    HirModule,
    HirNode,
    HirProtocol,
    HirProtocolMethod,
    HirType,
    HirTypeAlias,
    HirTypeObjectType,
    HirUnresolvedType,
    HirVarDecl,
    HirVariantType,
)
from cyc.hir.semantic_analysis.call_contract import BUILTIN_CALL_NAMES
from lsprotocol import types as lsp_types

from cy_lang_server.builtin_member_specs import (
    CY_BUILTIN_TYPES,
    CY_KEYWORDS,
    CY_SPECIAL_CALL_FORMS,
    MethodSpec,
    builtin_container_or_primitive_methods,
    unwrap_receiver_type,
)
from cy_lang_server.document_store import DocumentSnapshot, WorkspaceDocumentAnalyzer
from cy_lang_server.hir_index import (
    HirQueryIndex,
    format_function_signature,
    is_specialized_function_instance,
)
from cy_lang_server.hir_symbol_views import (
    collect_module_classes,
    format_owner_display_name,
    format_type_for_display,
)
from cy_lang_server.incomplete_recovery import (
    ResolvedReceiver,
    collect_function_locals,
    find_enclosing_function_and_class,
)

__all__: list[str] = [
    "complete_imported_symbols",
    "complete_lexical_scope",
    "complete_members_for_receiver",
    "complete_module_names",
]


def _matches_prefix(name: str, prefix: str) -> bool:
    return True if not prefix else name.lower().startswith(prefix.lower())


def complete_module_names(
    analyzer: WorkspaceDocumentAnalyzer,
    doc_path: Path,
    partial: str,
) -> list[lsp_types.CompletionItem]:
    """Scan ``builtins/`` and module search paths to build importable module name completions."""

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
    *,
    classes: Mapping[str, HirClass] | None = None,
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
        primary = format_function_signature(overloads[0], classes=classes)
        suffix = f" (+{len(overloads) - 1} overloads)" if len(overloads) > 1 else ""
        doc_lines = "\n".join(
            format_function_signature(fn, classes=classes) for fn in overloads
        )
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
            alias_target = format_type_for_display(decl.target_type, classes)
            items.append(
                lsp_types.CompletionItem(
                    label=pub_name,
                    kind=lsp_types.CompletionItemKind.Struct,
                    detail=f"type {decl.name} = {alias_target}",
                )
            )
        elif isinstance(decl, HirVarDecl):
            v_type = format_type_for_display(
                decl.resolved_type or decl.type_annotation,
                classes,
            )
            items.append(
                lsp_types.CompletionItem(
                    label=pub_name,
                    kind=lsp_types.CompletionItemKind.Variable,
                    detail=f"{pub_name}: {v_type}",
                )
            )
    return items


def complete_imported_symbols(
    analyzer: WorkspaceDocumentAnalyzer,
    snap: DocumentSnapshot,
    module_name: str,
    partial: str,
) -> list[lsp_types.CompletionItem]:
    """Provide public exported symbol completions for ``from <module_name> import <partial>``."""

    target_mod: HirModule | None = None
    if snap.hir_module is not None:
        for imp in snap.hir_module.imports:
            if imp.module == module_name:
                for mod in imp.import_metadata.resolved_modules:
                    if isinstance(mod, HirModule):
                        target_mod = mod
                        break
    if target_mod is None:
        target_mod = analyzer.load_imported_module(snap.path, module_name)
    if target_mod is None:
        return []
    extra_classes = snap.index.classes_by_name() if snap.index is not None else None
    classes_map = collect_module_classes(
        target_mod,
        extra_classes,
        host_module=snap.hir_module,
    )
    return _export_decls_to_completion_items(
        iter_exported_decls(target_mod),
        partial,
        classes=classes_map,
    )


def complete_members_for_receiver(
    resolved: ResolvedReceiver,
    member_prefix: str,
) -> list[lsp_types.CompletionItem]:
    """Provide member completions for a resolved namespace, class, protocol, variant, or builtin."""

    if resolved.module_target is not None:
        classes_map = collect_module_classes(
            resolved.module_target,
            resolved.index.classes_by_name(),
            host_module=resolved.index.hir_module,
        )
        return _export_decls_to_completion_items(
            iter_exported_decls(resolved.module_target),
            member_prefix,
            classes=classes_map,
        )

    items: list[lsp_types.CompletionItem] = []
    classes_map = resolved.index.classes_by_name()
    if resolved.is_exception_binding or (
        resolved.expr_type is not None and is_exception_record_type(resolved.expr_type)
    ):
        for exc_field in EXCEPTION_RECORD_FIELDS:
            if _matches_prefix(exc_field.name, member_prefix):
                f_type = format_type_for_display(exc_field.type, classes_map)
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

    inner_type, is_cref, is_vref = unwrap_receiver_type(resolved.expr_type, resolved.index)

    if isinstance(inner_type, HirTypeObjectType):
        target_inner = inner_type.inner
        if isinstance(target_inner, (HirUnresolvedType, HirGenericClassType)):
            cls = classes_map.get(target_inner.name)
            if cls is not None:
                return _complete_class_members(
                    cls=cls,
                    classes_map=classes_map,
                    member_prefix=member_prefix,
                    is_cref=False,
                    is_vref=False,
                    static_only=True,
                )
        return []

    if isinstance(inner_type, HirVariantType) and inner_type.members:
        branch_maps: list[dict[str, lsp_types.CompletionItem]] = []
        for branch_t in inner_type.members:
            sub_resolved = ResolvedReceiver(
                module_target=None,
                expr_type=HirCrefType(inner=branch_t) if is_cref else branch_t,
                is_exception_binding=False,
                index=resolved.index,
            )
            sub_items = complete_members_for_receiver(sub_resolved, member_prefix)
            branch_maps.append({it.label: it for it in sub_items})
        common_keys = set(branch_maps[0])
        for bmap in branch_maps[1:]:
            common_keys &= set(bmap)
        return [branch_maps[0][k] for k in sorted(common_keys)]

    if isinstance(inner_type, (HirUnresolvedType, HirGenericClassType)):
        cls = classes_map.get(inner_type.name)
        if cls is not None:
            return _complete_class_members(
                cls=cls,
                classes_map=classes_map,
                member_prefix=member_prefix,
                is_cref=is_cref,
                is_vref=is_vref,
                static_only=False,
            )
        proto = resolved.index.protocols_by_name().get(inner_type.name)
        if proto is not None:
            return _complete_protocol_members(proto, member_prefix, classes_map=classes_map)

    seen_methods: dict[str, list[MethodSpec]] = {}
    for spec in builtin_container_or_primitive_methods(
        inner_type,
        is_cref=is_cref,
        classes=classes_map,
    ):
        if _matches_prefix(spec.name, member_prefix):
            seen_methods.setdefault(spec.name, []).append(spec)

    owner_label = format_type_for_display(inner_type, classes_map)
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
    owner_display = format_owner_display_name(cls.name, classes_map) or cls.name
    lineage = class_hierarchy(cls, classes_map) or [cls]

    if not is_vref and not static_only:
        merged_fields: dict[str, HirType | None] = {}
        for ancestor in lineage:
            merged_fields.update(ancestor.declared_field_types)
            merged_fields.update(ancestor.field_types)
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
            f_display = format_type_for_display(ftype, classes_map)
            items.append(
                lsp_types.CompletionItem(
                    label=fname,
                    kind=lsp_types.CompletionItemKind.Field,
                    detail=f"{owner_display}.{fname}: {f_display}",
                )
            )

    allow_dunder = member_prefix.startswith("_")
    for ancestor in reversed(lineage):
        for member in ancestor.members:
            if not isinstance(member, HirFunction) or is_specialized_function_instance(member):
                continue
            m_name = member.symbol_identity.source_name or member.name
            if not _matches_prefix(m_name, member_prefix) or (
                m_name.startswith("__") and not allow_dunder
            ):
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
        primary = format_function_signature(
            overloads[0], owner_name=owner_display, classes=classes_map
        )
        suffix = f" (+{len(overloads) - 1} overloads)" if len(overloads) > 1 else ""
        doc_lines = "\n".join(
            format_function_signature(fn, owner_name=owner_display, classes=classes_map)
            for fn in overloads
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
    *,
    classes_map: Mapping[str, HirClass] | None = None,
) -> list[lsp_types.CompletionItem]:
    items: list[lsp_types.CompletionItem] = []
    grouped: dict[str, list[HirProtocolMethod]] = {}
    for pm in proto.methods:
        if _matches_prefix(pm.name, member_prefix):
            grouped.setdefault(pm.name, []).append(pm)
    for m_name, overloads in grouped.items():
        primary = format_function_signature(
            overloads[0], owner_name=proto.name, classes=classes_map
        )
        suffix = f" (+{len(overloads) - 1} overloads)" if len(overloads) > 1 else ""
        items.append(
            lsp_types.CompletionItem(
                label=m_name,
                kind=lsp_types.CompletionItemKind.Method,
                detail=f"{primary}{suffix}",
            )
        )
    return items


def complete_lexical_scope(
    *,
    index: HirQueryIndex | None,
    line_1based: int,
    ident_prefix: str,
) -> list[lsp_types.CompletionItem]:
    """Build lexical-scope completions ordered by locals, module symbols, builtins, and keywords."""

    items: list[lsp_types.CompletionItem] = []
    seen: set[str] = set()

    def _add(item: lsp_types.CompletionItem) -> None:
        if item.label not in seen and _matches_prefix(item.label, ident_prefix):
            seen.add(item.label)
            items.append(item)

    if index is not None:
        classes_map = index.classes_by_name()
        enclosing_fn, enclosing_cls = find_enclosing_function_and_class(index, line_1based)
        if enclosing_fn is not None:
            for param in enclosing_fn.params:
                p_type = param.resolved_type or param.type_annotation
                _add(
                    lsp_types.CompletionItem(
                        label=param.name,
                        kind=lsp_types.CompletionItemKind.Variable,
                        detail=(
                            f"(parameter) {param.name}: "
                            f"{format_type_for_display(p_type, classes_map)}"
                        ),
                        sort_text=f"0_{param.name}",
                    )
                )
            for local_var in collect_function_locals(enclosing_fn, line_1based):
                v_type = local_var.resolved_type or local_var.type_annotation
                _add(
                    lsp_types.CompletionItem(
                        label=local_var.name,
                        kind=lsp_types.CompletionItemKind.Variable,
                        detail=(
                            f"(local) {local_var.name}: "
                            f"{format_type_for_display(v_type, classes_map)}"
                        ),
                        sort_text=f"0_{local_var.name}",
                    )
                )
        elif enclosing_cls is not None:
            for fname, ftype in enclosing_cls.declared_field_types.items():
                _add(
                    lsp_types.CompletionItem(
                        label=fname,
                        kind=lsp_types.CompletionItemKind.Field,
                        detail=(
                            f"{enclosing_cls.name}.{fname}: "
                            f"{format_type_for_display(ftype, classes_map)}"
                        ),
                        sort_text=f"0_{fname}",
                    )
                )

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

        for fn_name, overloads in index.functions_by_name().items():
            free_overloads = [fn for fn in overloads if not fn.symbol_identity.owner_name]
            if not free_overloads or (
                fn_name.startswith("__") and not ident_prefix.startswith("_")
            ):
                continue
            primary = format_function_signature(free_overloads[0], classes=classes_map)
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

        for cls_name, cls in classes_map.items():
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
                    detail=(
                        f"type {alias_name} = "
                        f"{format_type_for_display(alias_decl.target_type, classes_map)}"
                    ),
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
                        detail=f"{decl.name}: {format_type_for_display(v_type, classes_map)}",
                        sort_text=f"1_{decl.name}",
                    )
                )

    for b_call in sorted(set(BUILTIN_CALL_NAMES) | set(CY_SPECIAL_CALL_FORMS)):
        sigs = CY_SPECIAL_CALL_FORMS.get(b_call)
        _add(
            lsp_types.CompletionItem(
                label=b_call,
                kind=lsp_types.CompletionItemKind.Function,
                detail=sigs[0][0] if sigs else f"builtin {b_call}(...)",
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

    for t_name in CY_BUILTIN_TYPES:
        _add(
            lsp_types.CompletionItem(
                label=t_name,
                kind=lsp_types.CompletionItemKind.TypeParameter,
                detail=f"type {t_name}",
                sort_text=f"3_{t_name}",
            )
        )

    for kw in CY_KEYWORDS:
        _add(
            lsp_types.CompletionItem(
                label=kw,
                kind=lsp_types.CompletionItemKind.Keyword,
                detail="keyword",
                sort_text=f"4_{kw}",
            )
        )

    return items
