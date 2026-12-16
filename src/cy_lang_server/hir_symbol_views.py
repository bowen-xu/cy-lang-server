"""HIR declaration normalization, signature formatting, hover Markdown, and outline views."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from cyc.hir.function_specialization import FunctionSpecializationKind
from cyc.hir.nodes import (
    HirClass,
    HirFunction,
    HirGenericParam,
    HirModule,
    HirNode,
    HirParam,
    HirProtocol,
    HirProtocolMethod,
    HirType,
    HirTypeAlias,
    HirUnresolvedType,
    HirVarDecl,
)
from cyc.hir.source_location import SourcePosition, SourceSpan
from cyc.hir.type_identity import format_cy_source_type, format_cy_source_type_with_classes
from lsprotocol import types as lsp_types

from cy_lang_server.uri_coords import source_span_to_lsp_range

__all__: list[str] = [
    "canonical_declaration",
    "collect_module_classes",
    "decl_to_document_symbol",
    "declaration_location",
    "format_function_signature",
    "format_hover_markdown",
    "format_owner_display_name",
    "format_type_for_display",
    "is_specialized_function_instance",
    "origin_template_function",
    "token_kind_for_target",
]


def collect_module_classes(
    hir_module: HirModule,
    extra_classes: Mapping[str, HirClass] | None = None,
    *,
    host_module: HirModule | None = None,
) -> dict[str, HirClass]:
    """Collect all ``HirClass`` declarations (including generic instances) for a module."""

    classes: dict[str, HirClass] = dict(extra_classes) if extra_classes is not None else {}
    target_path = os.path.abspath(hir_module.source_path) if hir_module.source_path else None
    visited_full: set[int] = set()
    visited_instances: set[int] = set()

    def _matches_target(mod: HirModule) -> bool:
        if mod is hir_module:
            return True
        if target_path is not None and mod.source_path:
            return os.path.abspath(mod.source_path) == target_path
        return mod.name == hir_module.name

    def _collect_from_graph(mod: HirModule, *, include_non_instances: bool) -> None:
        mid = id(mod)
        if include_non_instances:
            if mid in visited_full:
                return
            visited_full.add(mid)
        else:
            if mid in visited_full or mid in visited_instances:
                return
            visited_instances.add(mid)
        for decl in mod.declarations:
            if isinstance(decl, HirClass):
                if include_non_instances or decl.is_generic_class_instance:
                    classes[decl.name] = decl
        for dep in mod.module_metadata.resolved_import_modules:
            if isinstance(dep, HirModule):
                _collect_from_graph(
                    dep,
                    include_non_instances=include_non_instances or _matches_target(dep),
                )

    if host_module is not None:
        _collect_from_graph(host_module, include_non_instances=False)
    _collect_from_graph(hir_module, include_non_instances=True)
    return classes


def format_type_for_display(
    hir_type: HirType | None,
    classes: Mapping[str, HirClass] | None = None,
) -> str:
    """Format an HIR type for IDE display, expanding generic class instances to source syntax."""

    if classes is not None:
        return format_cy_source_type_with_classes(hir_type, classes)
    return format_cy_source_type(hir_type)


def format_owner_display_name(
    owner_name: str | None,
    classes: Mapping[str, HirClass] | None = None,
) -> str | None:
    """Format a class/protocol owner name using source generic syntax when instantiated."""

    if not owner_name or classes is None:
        return owner_name
    cls = classes.get(owner_name)
    if (
        cls is not None
        and cls.is_generic_class_instance
        and cls.generic_class_template is not None
        and cls.generic_type_args
    ):
        return format_cy_source_type_with_classes(HirUnresolvedType(name=owner_name), classes)
    return owner_name


def format_function_signature(
    func: HirFunction | HirProtocolMethod,
    *,
    owner_name: str | None = None,
    classes: Mapping[str, HirClass] | None = None,
) -> str:
    """Format a ``HirFunction`` or ``HirProtocolMethod`` as a readable Cy signature."""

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
    display_owner = format_owner_display_name(prefix_owner, classes)
    qualified = f"{display_owner}.{raw_name}" if display_owner else raw_name

    gparams = (
        f"[{', '.join(gp.name for gp in func.generic_params)}]"
        if func.generic_params
        else ""
    )
    param_texts: list[str] = []
    for idx, param in enumerate(func.params):
        star = "**" if param.is_kwargs else "*" if param.is_args else ""
        if idx == 0 and param.name == "self" and display_owner:
            param_texts.append("self")
            continue
        p_type = param.resolved_type or param.type_annotation
        if p_type is not None:
            param_texts.append(
                f"{star}{param.name}: {format_type_for_display(p_type, classes)}"
            )
        else:
            param_texts.append(f"{star}{param.name}")

    ret_text = format_type_for_display(func.return_type, classes)
    return f"def {qualified}{gparams}({', '.join(param_texts)}) -> {ret_text}"


def origin_template_function(func: HirFunction) -> HirFunction | None:
    """Return the original template function if ``func`` is a specialization or protocol thunk."""

    if func.specialization.interface_slot is not None:
        return func.specialization.interface_slot.template
    for kind in FunctionSpecializationKind:
        tmpl = func.specialization.template_for(kind)
        if tmpl is not None:
            return tmpl
    return None


def is_specialized_function_instance(func: HirFunction) -> bool:
    """Return whether ``func`` is a compiler-cloned specialized function instance."""

    if func.specialization.interface_slot is not None:
        return True
    return any(func.specialization.is_instance(kind) for kind in FunctionSpecializationKind)


def canonical_declaration(node: HirNode) -> HirNode:
    """Normalize parameter wrappers, variable redeclarations, or specializations to their origin."""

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
            tmpl = origin_template_function(current)
            if tmpl is not None and tmpl is not current:
                current = tmpl
                continue
        break
    return current


def token_kind_for_target(
    target: HirNode,
    *,
    owner_of_member_id: Mapping[int, str],
    is_member: bool = False,
) -> tuple[str, tuple[str, ...]]:
    """Determine the LSP semantic token type and modifier names for a declaration node."""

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
            or id(target) in owner_of_member_id
        )
        return ("method" if is_m else "function", tuple(mods))
    if isinstance(target, HirParam):
        return ("parameter", tuple(mods))
    if isinstance(target, HirModule):
        return ("namespace", tuple(mods))
    if isinstance(target, HirVarDecl):
        if target.is_const:
            mods.append("readonly")
        if is_member or id(target) in owner_of_member_id:
            return ("property", tuple(mods))
        return ("variable", tuple(mods))
    return ("variable", tuple(mods))


def format_hover_markdown(
    *,
    target: HirNode,
    canonical: HirNode,
    site_name: str,
    site_type: HirType | None,
    is_member: bool,
    owner_of_member_id: Mapping[int, str],
    functions_by_name: Mapping[str, Sequence[HirFunction]],
    classes: Mapping[str, HirClass] | None = None,
) -> str:
    """Build hover Markdown with overload hints and flow-sensitive narrowing details."""

    if isinstance(target, HirFunction):
        owner = owner_of_member_id.get(id(canonical)) or target.symbol_identity.owner_name
        kind = "method" if (owner or is_member) else "function"
        sig = format_function_signature(target, owner_name=owner, classes=classes)
        base_name = target.symbol_identity.source_name or target.name
        overloads = functions_by_name.get(base_name, ())
        extra = ""
        if not owner and len(overloads) > 1:
            extra = f"\n\n_Resolved overload (1 of {len(overloads)} overloads)_"
        return f"```cy\n({kind}) {sig}\n```{extra}"
    if isinstance(canonical, HirProtocolMethod):
        owner = owner_of_member_id.get(id(canonical)) or canonical.declaring_protocol_name
        sig = format_function_signature(canonical, owner_name=owner, classes=classes)
        return f"```cy\n(protocol method) {sig}\n```"
    if isinstance(canonical, HirClass):
        display_name = format_owner_display_name(canonical.name, classes) or canonical.name
        gparams = (
            f"[{', '.join(gp.name for gp in canonical.generic_params)}]"
            if canonical.generic_params and not canonical.is_generic_class_instance
            else ""
        )
        field_lines = [
            (
                f"    {m.name}: "
                f"{format_type_for_display(m.resolved_type or m.type_annotation, classes)}"
            )
            for m in canonical.members
            if isinstance(m, HirVarDecl)
        ]
        body = "\n" + "\n".join(field_lines) if field_lines else ""
        return f"```cy\nclass {display_name}{gparams}{body}\n```"
    if isinstance(canonical, HirProtocol):
        return f"```cy\nprotocol {canonical.name}\n```"
    if isinstance(canonical, HirTypeAlias):
        aliased = format_type_for_display(
            canonical.resolved_type or canonical.target_type, classes
        )
        return f"```cy\ntype {canonical.name} = {aliased}\n```"
    if isinstance(canonical, HirModule):
        return f"```cy\n(module) {canonical.name}\n```"
    if isinstance(canonical, HirParam):
        decl_t = canonical.resolved_type or canonical.type_annotation
        shown_t = site_type or decl_t
        shown_str = format_type_for_display(shown_t, classes)
        decl_str = format_type_for_display(decl_t, classes) if decl_t is not None else shown_str
        narrowed = (
            f"\n\n_Narrowed from `{decl_str}`_"
            if decl_t is not None and shown_str != decl_str
            else ""
        )
        return f"```cy\n(parameter) {canonical.name}: {shown_str}\n```{narrowed}"
    if isinstance(canonical, HirVarDecl):
        decl_t = canonical.resolved_type or canonical.type_annotation
        shown_t = site_type or decl_t
        shown_str = format_type_for_display(shown_t, classes)
        decl_str = format_type_for_display(decl_t, classes) if decl_t is not None else shown_str
        role = (
            "field"
            if (is_member or id(canonical) in owner_of_member_id)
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
    return f"```cy\n{site_name}: {format_type_for_display(site_type, classes)}\n```"


def declaration_location(
    decl: HirNode,
    *,
    target_path: str,
    builtins_dir: Path,
) -> tuple[str | None, SourceSpan | None]:
    """Locate the canonical source file path and span for a declaration (including builtins)."""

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
        bpath = builtins_dir / f"{decl.provenance.builtin_module}.cy"
        if bpath.is_file():
            resolved_sp = sp
            if resolved_sp is None or resolved_sp.is_synthetic or resolved_sp.start.line <= 0:
                resolved_sp = _find_symbol_span_in_file(bpath, decl)
            return (str(bpath.resolve()), resolved_sp)
    if sp is not None and not sp.is_synthetic and sp.start.line > 0:
        return (target_path, sp)
    return (None, None)


def _find_symbol_span_in_file(file_path: Path, decl: HirNode) -> SourceSpan:
    sym_name = (
        decl.symbol_identity.source_name
        if isinstance(decl, HirFunction) and decl.symbol_identity.source_name
        else getattr(decl, "name", "")  # noqa: B009
    )
    top = SourceSpan(
        start=SourcePosition(line=1, column=0),
        end=SourcePosition(line=1, column=0),
    )
    if not isinstance(sym_name, str) or not sym_name:
        return top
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
    return top


def decl_to_document_symbol(
    decl: HirNode,
    *,
    source_lines: Sequence[str],
    owner_of_member_id: Mapping[int, str],
    classes: Mapping[str, HirClass] | None = None,
) -> lsp_types.DocumentSymbol | None:
    """Recursively convert a top-level or member HIR declaration to an LSP ``DocumentSymbol``."""

    if decl.span is None or decl.span.is_synthetic:
        return None
    full_range = source_span_to_lsp_range(decl.span, source_lines)
    sel_range = source_span_to_lsp_range(decl.name_span or decl.span, source_lines)
    if (
        sel_range.start.line < full_range.start.line
        or sel_range.end.line > full_range.end.line
    ):
        sel_range = full_range

    if isinstance(decl, HirClass):
        children = [
            child
            for m in decl.members
            if (
                child := decl_to_document_symbol(
                    m,
                    source_lines=source_lines,
                    owner_of_member_id=owner_of_member_id,
                    classes=classes,
                )
            )
            is not None
        ]
        return lsp_types.DocumentSymbol(
            name=decl.name,
            kind=lsp_types.SymbolKind.Class,
            range=full_range,
            selection_range=sel_range,
            children=children,
        )
    if isinstance(decl, HirProtocol):
        p_children = [
            child
            for pm in decl.methods
            if (
                child := decl_to_document_symbol(
                    pm,
                    source_lines=source_lines,
                    owner_of_member_id=owner_of_member_id,
                    classes=classes,
                )
            )
            is not None
        ]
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
            detail=format_function_signature(decl, classes=classes),
            kind=lsp_types.SymbolKind.Method,
            range=full_range,
            selection_range=sel_range,
        )
    if isinstance(decl, HirFunction):
        fname = decl.symbol_identity.source_name or decl.name
        is_method = bool(decl.symbol_identity.owner_name or id(decl) in owner_of_member_id)
        sk = (
            lsp_types.SymbolKind.Constructor
            if is_method and fname == "__init__"
            else lsp_types.SymbolKind.Method
            if is_method
            else lsp_types.SymbolKind.Function
        )
        return lsp_types.DocumentSymbol(
            name=fname,
            detail=format_function_signature(decl, classes=classes),
            kind=sk,
            range=full_range,
            selection_range=sel_range,
        )
    if isinstance(decl, HirVarDecl):
        if decl.name.startswith("__"):
            return None
        in_cls = id(decl) in owner_of_member_id
        sk = (
            lsp_types.SymbolKind.Field
            if in_cls
            else lsp_types.SymbolKind.Constant
            if decl.is_const
            else lsp_types.SymbolKind.Variable
        )
        return lsp_types.DocumentSymbol(
            name=decl.name,
            detail=format_type_for_display(decl.resolved_type or decl.type_annotation, classes),
            kind=sk,
            range=full_range,
            selection_range=sel_range,
        )
    if isinstance(decl, HirTypeAlias):
        return lsp_types.DocumentSymbol(
            name=decl.name,
            detail=format_type_for_display(decl.resolved_type or decl.target_type, classes),
            kind=lsp_types.SymbolKind.TypeParameter,
            range=full_range,
            selection_range=sel_range,
        )
    return None
