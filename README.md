# agent-tool-registry

Register and call tool functions by name, with built-in invocation tracking
(call counts, error rates, and per-call latency). Handy for LLM/agent
"function calling" loops where you dispatch tools by name and want to keep an
eye on how often each one is used and how often it fails. Pure standard
library, zero dependencies.

```python
from agent_tool_registry import AgentToolRegistry

registry = AgentToolRegistry()

# Register via decorator...
@registry.register("add", description="Add two integers")
def add(a: int, b: int) -> int:
    return a + b

# ...or via a plain call (chainable).
registry.register("greet", lambda name: f"Hello, {name}", tags=["io"])

# call() forwards keyword args and re-raises any error the tool raises.
result = registry.call("add", a=2, b=3)                   # 5

# safe_call() swallows tool errors and returns `default` instead.
safe = registry.safe_call("add", a=1, b=2, default=0)     # 3

print(registry.tool_names())       # ['add', 'greet']
print(registry.call_count("add"))  # 2
print(registry.error_rate())       # 0.0
print(registry.summary())
# {'tools': 2, 'total_calls': 2, 'total_errors': 0,
#  'error_rate': 0.0, 'avg_latency_ms': ..., 'by_tool': {'add': 2, 'greet': 0}}
```

> Note: calling or querying a name that was never registered raises
> `ToolNotFoundError` (a subclass of `KeyError`) — including from
> `safe_call`, since an unknown tool is a programming error rather than a
> runtime tool failure.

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

## Development

The test suite uses only the Python standard library (`unittest`), so no
test runner needs to be installed:

```bash
python3 -m unittest discover -s tests
```

Linting and formatting use [ruff](https://docs.astral.sh/ruff/):

```bash
pip install ".[dev]"
ruff check src tests
ruff format --check src tests
```

## License

MIT
