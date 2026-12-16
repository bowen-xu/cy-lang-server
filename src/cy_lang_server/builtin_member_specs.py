"""Completion and signature specs for Cy keywords, builtin types, and aggregate/scalar methods."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from cyc.grounding.primitive_types import PRIMITIVE_TYPES
from cyc.hir.nodes import (
    HirArrayType,
    HirClass,
    HirCrefType,
    HirPrimitiveType,
    HirRefType,
    HirTupleType,
    HirType,
    HirUnresolvedType,
    HirVrefType,
)
from cyc.hir.type_identity import format_cy_source_type, format_cy_source_type_with_classes

from cy_lang_server.hir_index import HirQueryIndex

__all__: list[str] = [
    "CY_BUILTIN_TYPES",
    "CY_KEYWORDS",
    "CY_SPECIAL_CALL_FORMS",
    "MethodSpec",
    "builtin_container_or_primitive_methods",
    "unwrap_receiver_type",
]

CY_KEYWORDS: Final[tuple[str, ...]] = (
    "def",
    "class",
    "protocol",
    "return",
    "if",
    "elif",
    "else",
    "for",
    "while",
    "match",
    "case",
    "try",
    "except",
    "finally",
    "raise",
    "import",
    "from",
    "as",
    "type",
    "True",
    "False",
    "None",
    "and",
    "or",
    "not",
    "in",
    "pass",
    "break",
    "continue",
)

CY_BUILTIN_TYPES: Final[tuple[str, ...]] = (
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float32",
    "float64",
    "bool",
    "tuple",
    "array",
    "variant",
    "callable",
    "ref",
    "cref",
    "vref",
    "uref",
)

CY_SPECIAL_CALL_FORMS: Final[dict[str, tuple[tuple[str, tuple[str, ...], str], ...]]] = {
    "len": (("def len(collection) -> int64", ("collection",), "返回容器、字符串或序列元素个数。"),),
    "range": (
        ("def range(stop: int64) -> range", ("stop: int64",), "生成 [0, stop) 整数序列。"),
        (
            "def range(start: int64, stop: int64) -> range",
            ("start: int64", "stop: int64"),
            "生成 [start, stop) 整数序列。",
        ),
        (
            "def range(start: int64, stop: int64, step: int64) -> range",
            ("start: int64", "stop: int64", "step: int64"),
            "按步长 step 生成 [start, stop) 整数序列。",
        ),
    ),
    "enumerate": (
        (
            "def enumerate(iterable) -> enumerate",
            ("iterable",),
            "产出 (index, element) 枚举迭代视图。",
        ),
    ),
    "iter": (("def iter(iterable) -> iterator", ("iterable",), "构造可迭代对象的迭代器。"),),
    "alloc": (
        ("def alloc[T](count: int64) -> ref[T]", ("count: int64",), "分配连续堆内存块。"),
    ),
    "dealloc": (("def dealloc(ptr: ref[T]) -> None", ("ptr: ref[T]",), "释放 alloc 堆内存。"),),
    "isinstance": (
        (
            "def isinstance(value, target_type) -> bool",
            ("value", "target_type"),
            "运行时判断 variant / vref / 异常实例的具体类型，并触发流敏感类型收窄。",
        ),
    ),
    "hasattr": (
        (
            "def hasattr(value, attr_name: str) -> bool",
            ("value", "attr_name: str"),
            "判断对象是否包含指定属性或方法。",
        ),
    ),
    "unsafe_cast": (
        (
            "def unsafe_cast[ref[T]](ptr) -> ref[T]",
            ("ptr",),
            "将 uref / vref 强转为具体 ref[T] 指针。",
        ),
    ),
}


@dataclass(frozen=True, slots=True)
class MethodSpec:
    """Completion and signature specification for a builtin container or primitive method."""

    name: str
    params: tuple[str, ...]
    return_type: str
    doc: str = ""

    def signature_label(self, owner: str | None = None) -> str:
        """Return a readable method signature qualified with an optional receiver."""

        prefix = f"{owner}.{self.name}" if owner else self.name
        return f"def {prefix}({', '.join(self.params)}) -> {self.return_type}"


def builtin_container_or_primitive_methods(
    inner_type: HirType,
    *,
    is_cref: bool,
    classes: Mapping[str, HirClass] | None = None,
) -> list[MethodSpec]:
    """Return builtin method specs for language-level aggregates and true scalar primitives.

    Standard library classes (``str``, ``list``, ``dict``, ``set``, ``slice``) resolve their
    members uniformly from ``std.cylib`` prelude ``HirClass`` definitions instead of this table.
    """

    # Retained in the public signature so callers can pass receiver constness uniformly.
    _ = is_cref

    if isinstance(inner_type, HirArrayType):
        elem = (
            format_cy_source_type_with_classes(inner_type.inner, classes)
            if classes is not None
            else format_cy_source_type(inner_type.inner)
        )
        return [
            MethodSpec("contains", (f"item: {elem}",), "bool", "判断定长数组是否包含指定元素。")
        ]

    if isinstance(inner_type, HirTupleType):
        return [MethodSpec("contains", ("item",), "bool", "判断元组是否包含指定元素。")]

    if isinstance(inner_type, HirPrimitiveType):
        prim_name = inner_type.kind.name.lower()
        # ``str`` is a stdlib prelude class; never fall back to legacy grounding tables for it.
        if prim_name == "str":
            return []
        grounded_type = PRIMITIVE_TYPES.get(prim_name)
        if grounded_type is None:
            return []
        prim_specs: list[MethodSpec] = []
        for m_name, overloads in sorted(grounded_type.methods.items()):
            if m_name.startswith("_"):
                continue
            for gf in overloads:
                arg_types = gf.params[1:] if len(gf.params) >= 1 else ()
                param_labels = tuple(
                    f"arg{i + 1}: {t_name}" for i, t_name in enumerate(arg_types)
                )
                prim_specs.append(
                    MethodSpec(name=m_name, params=param_labels, return_type=gf.return_type)
                )
        return prim_specs

    return []


def unwrap_receiver_type(
    raw_type: HirType,
    index: HirQueryIndex,
) -> tuple[HirType, bool, bool]:
    """Unwrap ``ref``/``cref``/``vref`` and type aliases into ``(inner_type, is_cref, is_vref)``."""

    is_cref = isinstance(raw_type, HirCrefType)
    is_vref = isinstance(raw_type, HirVrefType)
    current = raw_type
    if isinstance(current, (HirRefType, HirCrefType, HirVrefType)):
        current = current.inner
    if isinstance(current, HirUnresolvedType) and current.name in index.type_aliases_by_name():
        alias_target = index.type_aliases_by_name()[current.name].target_type
        if alias_target is not None:
            current = alias_target
    return (current, is_cref, is_vref)
