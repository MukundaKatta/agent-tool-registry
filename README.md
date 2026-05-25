# agent-tool-registry

Register and call tool functions by name with invocation tracking.

```python
from agent_tool_registry import AgentToolRegistry

registry = AgentToolRegistry()

@registry.register("add", description="Add two integers")
def add(a: int, b: int) -> int:
    return a + b

registry.register("greet", lambda name: f"Hello, {name}", tags=["io"])

result = registry.call("add", a=2, b=3)    # 5
safe   = registry.safe_call("add", a=1, b=2, default=0)  # 1

print(registry.tool_names())              # ["add", "greet"]
print(registry.call_count("add"))         # 1
print(registry.error_rate())             # 0.0
print(registry.summary())
```

## Install

```bash
pip install agent-tool-registry
```

## Features

- Register by name: plain call or `@registry.register("name")` decorator
- `call(name, **kwargs)` — invoke by name, re-raises tool errors
- `safe_call(name, default=..., **kwargs)` — returns default on error
- Invocation tracking: call count, error count, success count, error rate, avg latency
- Per-tool and aggregate stats
- `by_tag(tag)` — find tools by tag
- `unregister(name)`, `reset_stats()` — lifecycle management
- `summary()` — single-dict overview
- `call_counts_by_tool()` — per-tool breakdown
- Zero dependencies

## API

```python
r = AgentToolRegistry()

r.register(name, fn=None, *, description="", tags=None, metadata=None) -> self | decorator
r.unregister(name)   -> self
r.call(name, **kwargs)              -> Any
r.safe_call(name, *, default=None, **kwargs) -> Any

r.has(name)          -> bool
r.tool_names()       -> list[str]
r.tool_count()       -> int
r.is_empty()         -> bool
r.get_record(name)   -> ToolRecord
r.by_tag(tag)        -> list[str]

r.call_count(name=None)     -> int
r.error_count(name=None)    -> int
r.success_count(name=None)  -> int
r.error_rate(name=None)     -> float
r.avg_latency_ms(name=None) -> float
r.call_counts_by_tool()     -> dict[str, int]
r.reset_stats()             -> self
r.summary()                 -> dict
```

## License

MIT
