"""Build ``signatureHelp`` entries for functions, constructors, methods, and builtins."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from cyc.exceptions import BUILTIN_EXCEPTIONS
from cyc.hir.call_resolution import class_hierarchy, lookup_method_overloads
from cyc.hir.decorators import decorators_mark_staticmethod
from cyc.hir.module_imports import iter_exported_decls
from cyc.hir.nodes import (
    HirCall,
    HirClass,
    HirFunction,
    HirGenericClassType,
    HirNode,
    HirParam,
    HirProtocolMethod,
    HirTypeObjectType,
    HirUnresolvedType,
)
from lsprotocol import types as lsp_types

from cy_lang_server.builtin_member_specs import (
    CY_SPECIAL_CALL_FORMS,
    MethodSpec,
    builtin_container_or_primitive_methods,
    unwrap_receiver_type,
)
from cy_lang_server.hir_index import (
    HirQueryIndex,
    canonical_declaration,
    is_specialized_function_instance,
)
from cy_lang_server.hir_symbol_views import (
    collect_module_classes,
    format_owner_display_name,
    format_type_for_display,
)
from cy_lang_server.incomplete_recovery import ResolvedReceiver

__all__: list[str] = [
    "resolved_call_target_if_complete",
    "select_active_signature",
    "signatures_for_member_call",
    "signatures_for_name_call",
]


def _format_param_label(
    param: HirParam,
    classes: Mapping[str, HirClass] | None = None,
) -> str:
    star = "**" if param.is_kwargs else "*" if param.is_args else ""
    p_type = param.resolved_type or param.type_annotation
    if p_type is not None:
        return f"{star}{param.name}: {format_type_for_display(p_type, classes)}"
    return f"{star}{param.name}"


def _build_hir_signature_info(
    func: HirFunction | HirProtocolMethod,
    *,
    display_name: str | None = None,
    skip_self: bool = False,
    return_override: str | None = None,
    classes: Mapping[str, HirClass] | None = None,
) -> lsp_types.SignatureInformation:
    params_slice: Sequence[HirParam] = func.params
    if (
        skip_self
        and params_slice
        and params_slice[0].name == "self"
        and not (
            isinstance(func, HirFunction)
            and decorators_mark_staticmethod(func.decorator_calls)
        )
    ):
        params_slice = params_slice[1:]

    param_labels = [_format_param_label(p, classes) for p in params_slice]
    gparams = (
        f"[{', '.join(gp.name for gp in func.generic_params)}]"
        if func.generic_params
        else ""
    )
    name = display_name or (
        func.symbol_identity.source_name
        if isinstance(func, HirFunction) and func.symbol_identity.source_name
        else func.name
    )
    ret_text = return_override or format_type_for_display(func.return_type, classes)
    prefix = "" if return_override is not None else "def "
    label = f"{prefix}{name}{gparams}({', '.join(param_labels)}) -> {ret_text}"
    return lsp_types.SignatureInformation(
        label=label,
        parameters=[lsp_types.ParameterInformation(label=pl) for pl in param_labels],
    )


def _method_spec_to_signature_info(
    spec: MethodSpec,
    owner: str | None = None,
) -> lsp_types.SignatureInformation:
    doc = (
        lsp_types.MarkupContent(kind=lsp_types.MarkupKind.Markdown, value=spec.doc)
        if spec.doc
        else None
    )
    return lsp_types.SignatureInformation(
        label=spec.signature_label(owner),
        documentation=doc,
        parameters=[lsp_types.ParameterInformation(label=p) for p in spec.params],
    )


def _signatures_for_class_constructor(
    cls: HirClass,
    classes_map: dict[str, HirClass],
) -> tuple[list[lsp_types.SignatureInformation], list[HirNode | None]]:
    overloads = lookup_method_overloads(cls, "__init__", classes_map)
    init_funcs: list[HirFunction] = []
    if overloads is not None:
        init_funcs = [
            fn for fn in overloads.funcs if not is_specialized_function_instance(fn)
        ]
    if not init_funcs:
        for member in cls.members:
            if (
                isinstance(member, HirFunction)
                and (member.symbol_identity.source_name or member.name) == "__init__"
                and not is_specialized_function_instance(member)
            ):
                init_funcs.append(member)

    display_cls = format_owner_display_name(cls.name, classes_map) or cls.name
    if init_funcs:
        sigs = [
            _build_hir_signature_info(
                fn,
                display_name=display_cls,
                skip_self=True,
                return_override=display_cls,
                classes=classes_map,
            )
            for fn in init_funcs
        ]
        return (sigs, [canonical_declaration(fn) for fn in init_funcs])

    return (
        [lsp_types.SignatureInformation(label=f"{display_cls}() -> {display_cls}", parameters=[])],
        [cls],
    )


def signatures_for_name_call(
    index: HirQueryIndex | None,
    callee_name: str,
) -> tuple[list[lsp_types.SignatureInformation], list[HirNode | None]]:
    """Collect all overload signatures for a free function, class constructor, or builtin call."""

    if index is not None:
        classes_map = index.classes_by_name()
        cls = classes_map.get(callee_name)
        if cls is None and callee_name in index.type_aliases_by_name():
            target_t = index.type_aliases_by_name()[callee_name].target_type
            if isinstance(target_t, (HirUnresolvedType, HirGenericClassType)):
                cls = classes_map.get(target_t.name)
        if cls is not None:
            return _signatures_for_class_constructor(cls, classes_map)

        fn_overloads = [
            fn
            for fn in index.functions_by_name().get(callee_name, ())
            if not fn.symbol_identity.owner_name and not is_specialized_function_instance(fn)
        ]
        if fn_overloads:
            return (
                [
                    _build_hir_signature_info(
                        fn, display_name=callee_name, classes=classes_map
                    )
                    for fn in fn_overloads
                ],
                [canonical_declaration(fn) for fn in fn_overloads],
            )

    special = CY_SPECIAL_CALL_FORMS.get(callee_name)
    if special is not None:
        sigs = [
            lsp_types.SignatureInformation(
                label=sig_label,
                documentation=doc,
                parameters=[lsp_types.ParameterInformation(label=p) for p in params],
            )
            for sig_label, params, doc in special
        ]
        return (sigs, [None] * len(sigs))

    if callee_name in BUILTIN_EXCEPTIONS:
        return (
            [
                lsp_types.SignatureInformation(
                    label=f"{callee_name}(message: str) -> {callee_name}",
                    parameters=[lsp_types.ParameterInformation(label="message: str")],
                ),
                lsp_types.SignatureInformation(
                    label=f"{callee_name}() -> {callee_name}",
                    parameters=[],
                ),
            ],
            [None, None],
        )

    return ([], [])


def signatures_for_member_call(
    resolved: ResolvedReceiver,
    method_name: str,
) -> tuple[list[lsp_types.SignatureInformation], list[HirNode | None]]:
    """Collect all overload signatures for a module-qualified, class/protocol, or builtin method."""

    if resolved.module_target is not None:
        mod_classes = collect_module_classes(
            resolved.module_target,
            resolved.index.classes_by_name(),
            host_module=resolved.index.hir_module,
        )
        exported = list(iter_exported_decls(resolved.module_target))
        for _, decl in exported:
            if isinstance(decl, HirClass):
                mod_classes.setdefault(decl.name, decl)
        mod_funcs: list[HirFunction] = []
        for pub_name, decl in exported:
            if pub_name != method_name:
                continue
            if isinstance(decl, HirClass):
                return _signatures_for_class_constructor(decl, mod_classes)
            if isinstance(decl, HirFunction) and not is_specialized_function_instance(decl):
                mod_funcs.append(decl)
        if mod_funcs:
            qname = f"{resolved.module_target.name}.{method_name}"
            return (
                [
                    _build_hir_signature_info(
                        fn, display_name=qname, classes=mod_classes
                    )
                    for fn in mod_funcs
                ],
                [canonical_declaration(fn) for fn in mod_funcs],
            )
        return ([], [])

    if resolved.expr_type is None:
        return ([], [])

    classes_map = resolved.index.classes_by_name()
    inner_type, is_cref, _ = unwrap_receiver_type(resolved.expr_type, resolved.index)
    static_only = False
    if isinstance(inner_type, HirTypeObjectType):
        inner_type = inner_type.inner
        static_only = True

    if isinstance(inner_type, (HirUnresolvedType, HirGenericClassType)):
        cls = classes_map.get(inner_type.name)
        if cls is not None:
            overloads = lookup_method_overloads(cls, method_name, classes_map)
            methods: list[HirFunction] = []
            if overloads is not None:
                methods = [
                    fn for fn in overloads.funcs if not is_specialized_function_instance(fn)
                ]
            if not methods:
                for ancestor in reversed(class_hierarchy(cls, classes_map) or [cls]):
                    for member in ancestor.members:
                        if (
                            isinstance(member, HirFunction)
                            and (member.symbol_identity.source_name or member.name) == method_name
                            and not is_specialized_function_instance(member)
                            and member not in methods
                        ):
                            methods.append(member)
            if static_only:
                methods = [
                    fn for fn in methods if decorators_mark_staticmethod(fn.decorator_calls)
                ]
            if methods:
                owner_display = format_owner_display_name(cls.name, classes_map) or cls.name
                qname = f"{owner_display}.{method_name}"
                return (
                    [
                        _build_hir_signature_info(
                            fn,
                            display_name=qname,
                            skip_self=True,
                            classes=classes_map,
                        )
                        for fn in methods
                    ],
                    [canonical_declaration(fn) for fn in methods],
                )

        proto = resolved.index.protocols_by_name().get(inner_type.name)
        if proto is not None:
            p_methods = [pm for pm in proto.methods if pm.name == method_name]
            if p_methods:
                qname = f"{proto.name}.{method_name}"
                return (
                    [
                        _build_hir_signature_info(
                            pm,
                            display_name=qname,
                            skip_self=True,
                            classes=classes_map,
                        )
                        for pm in p_methods
                    ],
                    list(p_methods),
                )

    specs = [
        sp
        for sp in builtin_container_or_primitive_methods(
            inner_type,
            is_cref=is_cref,
            classes=classes_map,
        )
        if sp.name == method_name
    ]
    if specs:
        owner_label = format_type_for_display(inner_type, classes_map)
        return (
            [_method_spec_to_signature_info(sp, owner_label) for sp in specs],
            [None] * len(specs),
        )

    return ([], [])


def resolved_call_target_if_complete(
    index: HirQueryIndex | None,
    open_paren_line: int,
    open_paren_col: int,
) -> HirNode | None:
    """Extract the resolved target function when complete to highlight the best overload."""

    if index is None:
        return None
    for node in index.node_chain_at(open_paren_line, open_paren_col):
        if isinstance(node, HirCall):
            target = node.resolved_func or node.resolved_ctor
            if target is not None:
                return canonical_declaration(target)
    return None


def select_active_signature(
    *,
    signatures: Sequence[lsp_types.SignatureInformation],
    candidate_nodes: Sequence[HirNode | None],
    preferred_target: HirNode | None,
    comma_count: int,
) -> int:
    """Select the best matching active signature index from resolved target and comma count."""

    if preferred_target is not None:
        for idx, cand in enumerate(candidate_nodes):
            if cand is preferred_target:
                return idx

    needed_arity = comma_count + 1
    for idx, sig in enumerate(signatures):
        params = sig.parameters or []
        if len(params) >= needed_arity:
            return idx
        if params and str(params[-1].label).startswith("*"):
            return idx
    return 0
