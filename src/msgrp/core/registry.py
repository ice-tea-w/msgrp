"""各可插拔组件共用的“名称 -> 工厂”注册表。

设计动机
--------
研究框架会不断积累可互换的策略（代价模型、实例生成器、聚类器、吸盘分配器、
各类下界、搜索算法）。把其中某一种硬编码进流水线，会让每一次消融实验都变成
一次代码改动。因此，每个策略族各自持有一个模块级 :class:`Registry`，各策略
通过装饰器自行注册，而实验则在配置文件中按*名称*引用它们。

示例
-------
>>> from msgrp.core.registry import Registry
>>> COST_MODELS = Registry("cost model")
>>> @COST_MODELS("euclidean")
... class EuclideanCost: ...
>>> COST_MODELS.build("euclidean").__class__.__name__
'EuclideanCost'
>>> COST_MODELS.build({"name": "euclidean"}) is not None
True

``build`` 接受三种形式：

* ``"name"``                      -> ``factory()``
* ``{"name": ..., "params": {...}}``（或内联的额外键）-> ``factory(**params)``
* 任意可调用对象                   -> ``callable(**params)``

可调用对象这一形式让实验能够注入闭包（例如某个捕获当前最优解的目标函数），
而不必污染注册表。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Generic, Iterator, List, Mapping, Optional, TypeVar

__all__ = ["Registry", "RegistryError", "Factory"]

T = TypeVar("T")
Factory = Callable[..., T]

_RESERVED_KEYS = ("name", "params", "doc")


class RegistryError(KeyError):
    """组件名称未知或注册冲突时抛出。"""


class Registry(Generic[T]):
    """一个小巧、带类型、无外部依赖的组件注册表。"""

    def __init__(self, kind: str) -> None:
        if not kind:
            raise ValueError("Registry kind must be a non-empty string")
        self._kind = kind
        self._factories: Dict[str, Factory[T]] = {}
        self._docs: Dict[str, str] = {}

    # ------------------------------------------------------------------ 信息
    @property
    def kind(self) -> str:
        """人类可读的策略族名称，例如 ``"cost model"``。"""
        return self._kind

    def names(self) -> List[str]:
        """按插入顺序返回已注册的名称。"""
        return list(self._factories)

    def summary(self) -> Dict[str, str]:
        """``名称 -> 文档`` 的映射，便于 CLI 自省。"""
        return {name: self._docs.get(name, "") for name in self._factories}

    def __contains__(self, name: object) -> bool:
        return name in self._factories

    def __len__(self) -> int:
        return len(self._factories)

    def __iter__(self) -> Iterator[str]:
        return iter(self._factories)

    # ------------------------------------------------------------ 注册
    def add(
        self,
        name: str,
        factory: Factory[T],
        *,
        doc: Optional[str] = None,
        override: bool = False,
    ) -> Factory[T]:
        """把 ``factory`` 注册到 ``name`` 之下。

        参数
        ----------
        name:
            本注册表族内唯一的键。
        factory:
            由 :meth:`build` 以 ``factory(**params)`` 形式调用的可调用对象。
        doc:
            简短说明；默认取工厂 docstring 的摘要行。
        override:
            替换已有注册时必须为 ``True``。静默覆盖某个策略是实验不可复现的
            常见根源，因此默认拒绝。
        """
        if not isinstance(name, str) or not name:
            raise RegistryError(f"{self._kind}: name must be a non-empty string")
        if name in self._factories and not override:
            raise RegistryError(
                f"{self._kind}: '{name}' is already registered "
                f"(pass override=True to replace it)"
            )
        if not callable(factory):
            raise RegistryError(f"{self._kind}: factory for '{name}' is not callable")
        self._factories[name] = factory
        self._docs[name] = doc if doc is not None else _first_doc_line(factory)
        return factory

    def __call__(
        self, name: str, *, doc: Optional[str] = None, override: bool = False
    ) -> Callable[[Factory[T]], Factory[T]]:
        """:meth:`add` 的装饰器形式。"""

        def decorator(factory: Factory[T]) -> Factory[T]:
            return self.add(name, factory, doc=doc, override=override)

        return decorator

    # --------------------------------------------------------------- 创建
    def get_factory(self, name: str) -> Factory[T]:
        """返回已注册的工厂；名称未知时抛出带提示的错误。"""
        try:
            return self._factories[name]
        except KeyError:
            available = ", ".join(self.names()) or "<none>"
            raise RegistryError(
                f"unknown {self._kind} '{name}'; available: {available}"
            ) from None

    def create(self, name: str, /, **params: Any) -> T:
        """实例化注册在 ``name`` 之下的策略。"""
        return self.get_factory(name)(**params)

    def build(self, spec: Any, /, **overrides: Any) -> T:
        """由配置规格实例化（参见模块 docstring）。"""
        if isinstance(spec, str):
            return self.create(spec, **overrides)

        if isinstance(spec, Mapping):
            params = dict(spec.get("params") or {})
            params.update({k: v for k, v in spec.items() if k not in _RESERVED_KEYS})
            params.update(overrides)
            if "name" not in spec:
                raise RegistryError(
                    f"{self._kind}: spec {dict(spec)!r} has no 'name' key"
                )
            return self.create(spec["name"], **params)

        if callable(spec):
            if overrides:
                return spec(**overrides)
            return spec()

        raise RegistryError(
            f"{self._kind}: cannot build from spec of type {type(spec).__name__}"
        )


def _first_doc_line(factory: Any) -> str:
    doc = getattr(factory, "__doc__", None) or ""
    for line in doc.strip().splitlines():
        line = line.strip()
        if line:
            return line
    return ""
