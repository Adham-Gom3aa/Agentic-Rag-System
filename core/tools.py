"""
core/tools.py  -  Owner: M3

Custom tool registry (required by the brief). A tool is a plain Python
function plus a ToolSpec describing its parameters. Calls are validated
before they run, and always return a ToolResult (never raise).

Register (M4 does this for retrieval in rag/ or agents/retriever.py):

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="hybrid_search",
            description="Semantic + keyword search over the rulebooks",
            params=[ToolParam("query", "str"), ToolParam("top_k", "int", required=False)],
        ),
        hybrid_search_function,
    )

Call (inside an agent):

    result = self.tools.call(ToolCall("hybrid_search", {"query": "UNO wild card", "top_k": 10}))
    if result.status == Status.OK:
        chunks = result.data
    else:
        ... result.error ...
"""

from __future__ import annotations

import time
from typing import Any, Callable

from core.contracts import Status, ToolCall, ToolParam, ToolResult, ToolSpec

_TYPES: dict[str, tuple[type, ...]] = {
    "str": (str,),
    "int": (int,),
    "float": (int, float),
    "bool": (bool,),
    "list": (list, tuple),
    "dict": (dict,),
    "any": (object,),
}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolSpec, Callable[..., Any]]] = {}

    # ------------------------------------------------------------------
    def register(self, spec: ToolSpec, func: Callable[..., Any]) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool '{spec.name}' is already registered.")
        for p in spec.params:
            if p.type not in _TYPES:
                raise ValueError(f"Tool '{spec.name}': unknown param type '{p.type}' for '{p.name}'.")
        self._tools[spec.name] = (spec, func)

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def has(self, name: str) -> bool:
        return name in self._tools

    def list_specs(self) -> list[ToolSpec]:
        return [spec for spec, _ in self._tools.values()]

    # ------------------------------------------------------------------
    def validate(self, call: ToolCall) -> list[str]:
        """Return a list of problems with the call (empty = valid)."""
        if call.tool not in self._tools:
            return [f"Unknown tool '{call.tool}'. Available: {', '.join(self._tools) or 'none'}."]
        spec, _ = self._tools[call.tool]
        params = call.params or {}
        known = {p.name for p in spec.params}
        errors = [f"Unknown parameter '{k}'." for k in params if k not in known]
        for p in spec.params:
            if p.name not in params or params[p.name] is None:
                if p.required:
                    errors.append(f"Missing required parameter '{p.name}'.")
                continue
            value = params[p.name]
            # bool is a subclass of int in Python: don't accept True as an int
            if p.type in ("int", "float") and isinstance(value, bool):
                errors.append(f"Parameter '{p.name}' must be {p.type}, got bool.")
            elif not isinstance(value, _TYPES[p.type]):
                errors.append(f"Parameter '{p.name}' must be {p.type}, got {type(value).__name__}.")
            elif p.type == "str" and not value.strip():
                errors.append(f"Parameter '{p.name}' must not be empty.")
        return errors

    def call(self, call: ToolCall) -> ToolResult:
        start = time.perf_counter()
        errors = self.validate(call)
        if errors:
            return ToolResult(tool=call.tool, status=Status.ERROR, error=" ".join(errors),
                              duration_ms=0.0)
        _, func = self._tools[call.tool]
        try:
            data = func(**(call.params or {}))
            status, error = Status.OK, None
        except Exception as exc:  # noqa: BLE001 - tools return errors, never raise
            data, status, error = None, Status.ERROR, f"{type(exc).__name__}: {exc}"
        return ToolResult(tool=call.tool, status=status, data=data, error=error,
                          duration_ms=round((time.perf_counter() - start) * 1000, 1))


__all__ = ["ToolRegistry", "ToolCall", "ToolParam", "ToolResult", "ToolSpec"]
