"""Register and call tool functions by name with invocation tracking.

Provides a lightweight registry of callable tools, each identified by a
string name.  The registry records every call (success or error) and
exposes per-tool invocation counts and error rates.

Example::

    from agent_tool_registry import AgentToolRegistry

    registry = AgentToolRegistry()

    @registry.register("add")
    def add(a: int, b: int) -> int:
        return a + b

    result = registry.call("add", a=2, b=3)  # 5
    print(registry.call_count("add"))         # 1
    print(registry.tool_names())             # ["add"]
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable


class ToolNotFoundError(KeyError):
    """Raised when calling or querying a tool that is not registered."""


@dataclass
class ToolRecord:
    """Metadata for a registered tool."""

    name: str
    description: str
    fn: Callable[..., Any]
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Invocation:
    name: str
    success: bool
    latency_ms: float
    error: str | None


class AgentToolRegistry:
    """Registry of callable tool functions.

    Tools are registered by name and can be called by name.  The registry
    tracks invocation counts, error counts, and per-call latency.

    Args:
        strict: When ``True``, :meth:`call` raises :class:`ToolNotFoundError`
                for unknown tool names.  When ``False``, raises anyway —
                ``strict`` is here for API symmetry and future use.
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolRecord] = {}
        self._invocations: list[_Invocation] = []

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        name: str,
        fn: Callable[..., Any] | None = None,
        *,
        description: str = "",
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        """Register a tool function.

        Can be used as a plain call or as a decorator::

            # plain call
            registry.register("add", lambda a, b: a + b, description="Add two ints")

            # decorator
            @registry.register("search", description="Search the web")
            def search(query: str) -> str:
                ...

        Args:
            name:        Unique tool name.
            fn:          Callable to register.  When ``None``, returns a
                         decorator that registers the decorated function.
            description: Human-readable description of the tool.
            tags:        Optional list of string tags.
            metadata:    Optional extra metadata.

        Returns:
            When *fn* is provided: the registry (``self``) for chaining.
            When *fn* is ``None``: a decorator that registers and returns the
            function.

        Raises:
            ValueError: If *name* is already registered.
        """
        if fn is None:
            # Used as decorator factory
            def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
                self._add(name, func, description, tags or [], metadata or {})
                return func

            return decorator
        self._add(name, fn, description, tags or [], metadata or {})
        return self

    def unregister(self, name: str) -> AgentToolRegistry:
        """Remove a tool from the registry.

        Raises:
            ToolNotFoundError: If *name* is not registered.
        """
        self._require(name)
        del self._tools[name]
        return self

    # ------------------------------------------------------------------
    # Calling
    # ------------------------------------------------------------------

    def call(self, name: str, /, **kwargs: Any) -> Any:
        """Call the tool named *name* with keyword arguments.

        Args:
            name:   Registered tool name.
            kwargs: Keyword arguments forwarded to the tool function.

        Returns:
            Whatever the tool function returns.

        Raises:
            ToolNotFoundError: If *name* is not registered.
            Any exception raised by the tool function is re-raised after
            recording the failure.
        """
        record = self._require(name)
        t0 = time.monotonic()
        try:
            result = record.fn(**kwargs)
        except Exception as exc:
            latency = (time.monotonic() - t0) * 1000
            self._invocations.append(
                _Invocation(
                    name=name, success=False, latency_ms=latency, error=str(exc)
                )
            )
            raise
        latency = (time.monotonic() - t0) * 1000
        self._invocations.append(
            _Invocation(name=name, success=True, latency_ms=latency, error=None)
        )
        return result

    def safe_call(
        self,
        name: str,
        /,
        *,
        default: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Like :meth:`call` but returns *default* on error instead of raising.

        The invocation is still recorded as a failure.
        """
        try:
            return self.call(name, **kwargs)
        except ToolNotFoundError:
            raise
        except Exception:
            return default

    # ------------------------------------------------------------------
    # Queries — tools
    # ------------------------------------------------------------------

    def has(self, name: str) -> bool:
        """Return ``True`` if *name* is registered."""
        return name in self._tools

    def tool_names(self) -> list[str]:
        """Return sorted list of registered tool names."""
        return sorted(self._tools.keys())

    def tool_count(self) -> int:
        """Return the number of registered tools."""
        return len(self._tools)

    def is_empty(self) -> bool:
        """Return ``True`` if no tools are registered."""
        return len(self._tools) == 0

    def get_record(self, name: str) -> ToolRecord:
        """Return the :class:`ToolRecord` for *name*.

        Raises:
            ToolNotFoundError: If *name* is not registered.
        """
        return self._require(name)

    def by_tag(self, tag: str) -> list[str]:
        """Return sorted names of tools tagged with *tag*."""
        return sorted(n for n, r in self._tools.items() if tag in r.tags)

    # ------------------------------------------------------------------
    # Queries — invocations
    # ------------------------------------------------------------------

    def call_count(self, name: str | None = None) -> int:
        """Return total calls, or calls for a specific tool if *name* given."""
        if name is None:
            return len(self._invocations)
        return sum(1 for inv in self._invocations if inv.name == name)

    def error_count(self, name: str | None = None) -> int:
        """Return error count across all tools or for a specific tool."""
        if name is None:
            return sum(1 for inv in self._invocations if not inv.success)
        return sum(
            1 for inv in self._invocations if inv.name == name and not inv.success
        )

    def success_count(self, name: str | None = None) -> int:
        """Return success count across all tools or for a specific tool."""
        total = self.call_count(name)
        return total - self.error_count(name)

    def error_rate(self, name: str | None = None) -> float:
        """Return error rate [0.0, 1.0].  Returns 0.0 if no calls."""
        total = self.call_count(name)
        if total == 0:
            return 0.0
        return self.error_count(name) / total

    def avg_latency_ms(self, name: str | None = None) -> float:
        """Return average latency in milliseconds.  Returns 0.0 if no calls."""
        invs = (
            [inv for inv in self._invocations if inv.name == name]
            if name is not None
            else list(self._invocations)
        )
        if not invs:
            return 0.0
        return sum(inv.latency_ms for inv in invs) / len(invs)

    def call_counts_by_tool(self) -> dict[str, int]:
        """Return ``{tool_name: call_count}`` for every registered tool."""
        result: dict[str, int] = {n: 0 for n in self._tools}
        for inv in self._invocations:
            if inv.name in result:
                result[inv.name] += 1
        return dict(sorted(result.items()))

    def reset_stats(self) -> AgentToolRegistry:
        """Clear invocation history without removing registered tools."""
        self._invocations.clear()
        return self

    def summary(self) -> dict[str, Any]:
        """Return an overview dict."""
        return {
            "tools": self.tool_count(),
            "total_calls": self.call_count(),
            "total_errors": self.error_count(),
            "error_rate": round(self.error_rate(), 4),
            "avg_latency_ms": round(self.avg_latency_ms(), 3),
            "by_tool": self.call_counts_by_tool(),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _add(
        self,
        name: str,
        fn: Callable[..., Any],
        description: str,
        tags: list[str],
        metadata: dict[str, Any],
    ) -> None:
        if name in self._tools:
            raise ValueError(f"Tool {name!r} is already registered")
        self._tools[name] = ToolRecord(
            name=name, description=description, fn=fn, tags=tags, metadata=metadata
        )

    def _require(self, name: str) -> ToolRecord:
        if name not in self._tools:
            raise ToolNotFoundError(name)
        return self._tools[name]

    def __repr__(self) -> str:
        return (
            f"AgentToolRegistry(tools={self.tool_count()}, calls={self.call_count()})"
        )
