"""Tests for agent_tool_registry."""

from __future__ import annotations

import pytest

from agent_tool_registry import AgentToolRegistry, ToolNotFoundError, ToolRecord


def _add(a: int, b: int) -> int:
    return a + b


def _fail() -> None:
    raise RuntimeError("boom")


# ---------------------------------------------------------------------------
# Constructor / repr
# ---------------------------------------------------------------------------


def test_repr():
    r = AgentToolRegistry()
    assert "tools=0" in repr(r)
    assert "calls=0" in repr(r)


def test_initial_empty():
    r = AgentToolRegistry()
    assert r.is_empty() is True
    assert r.tool_count() == 0
    assert r.tool_names() == []


# ---------------------------------------------------------------------------
# register — plain call
# ---------------------------------------------------------------------------


def test_register_plain_call_returns_self():
    r = AgentToolRegistry()
    assert r.register("add", _add) is r


def test_register_plain_adds_tool():
    r = AgentToolRegistry()
    r.register("add", _add)
    assert r.has("add") is True


def test_register_duplicate_raises():
    r = AgentToolRegistry()
    r.register("add", _add)
    with pytest.raises(ValueError, match="already registered"):
        r.register("add", _add)


# ---------------------------------------------------------------------------
# register — decorator
# ---------------------------------------------------------------------------


def test_register_as_decorator():
    r = AgentToolRegistry()

    @r.register("mul")
    def mul(a: int, b: int) -> int:
        return a * b

    assert r.has("mul") is True
    assert mul(3, 4) == 12  # decorator returns the original fn


def test_register_decorator_with_description():
    r = AgentToolRegistry()

    @r.register("greet", description="Say hello")
    def greet(name: str) -> str:
        return f"Hello, {name}"

    rec = r.get_record("greet")
    assert rec.description == "Say hello"


def test_register_with_tags():
    r = AgentToolRegistry()
    r.register("add", _add, tags=["math", "basic"])
    rec = r.get_record("add")
    assert "math" in rec.tags


def test_register_with_metadata():
    r = AgentToolRegistry()
    r.register("add", _add, metadata={"version": 2})
    assert r.get_record("add").metadata == {"version": 2}


# ---------------------------------------------------------------------------
# unregister
# ---------------------------------------------------------------------------


def test_unregister():
    r = AgentToolRegistry()
    r.register("add", _add)
    r.unregister("add")
    assert r.has("add") is False


def test_unregister_unknown_raises():
    with pytest.raises(ToolNotFoundError):
        AgentToolRegistry().unregister("nope")


def test_unregister_returns_self():
    r = AgentToolRegistry()
    r.register("add", _add)
    assert r.unregister("add") is r


# ---------------------------------------------------------------------------
# call
# ---------------------------------------------------------------------------


def test_call_returns_result():
    r = AgentToolRegistry()
    r.register("add", _add)
    assert r.call("add", a=2, b=3) == 5


def test_call_unknown_raises():
    with pytest.raises(ToolNotFoundError):
        AgentToolRegistry().call("nope")


def test_call_records_invocation():
    r = AgentToolRegistry()
    r.register("add", _add)
    r.call("add", a=1, b=2)
    assert r.call_count("add") == 1


def test_call_error_is_recorded_and_raised():
    r = AgentToolRegistry()
    r.register("fail", _fail)
    with pytest.raises(RuntimeError, match="boom"):
        r.call("fail")
    assert r.error_count("fail") == 1


def test_call_latency_recorded():
    r = AgentToolRegistry()
    r.register("add", _add)
    r.call("add", a=1, b=2)
    assert r.avg_latency_ms("add") >= 0.0


# ---------------------------------------------------------------------------
# safe_call
# ---------------------------------------------------------------------------


def test_safe_call_success():
    r = AgentToolRegistry()
    r.register("add", _add)
    assert r.safe_call("add", a=1, b=2) == 3


def test_safe_call_returns_default_on_error():
    r = AgentToolRegistry()
    r.register("fail", _fail)
    result = r.safe_call("fail", default="oops")
    assert result == "oops"


def test_safe_call_still_records_error():
    r = AgentToolRegistry()
    r.register("fail", _fail)
    r.safe_call("fail")
    assert r.error_count("fail") == 1


def test_safe_call_raises_on_unknown_tool():
    with pytest.raises(ToolNotFoundError):
        AgentToolRegistry().safe_call("nope")


def test_safe_call_default_is_none():
    r = AgentToolRegistry()
    r.register("fail", _fail)
    assert r.safe_call("fail") is None


# ---------------------------------------------------------------------------
# Queries — tools
# ---------------------------------------------------------------------------


def test_tool_names_sorted():
    r = AgentToolRegistry()
    r.register("z", _add).register("a", _add, description="").register("m", _add)
    assert r.tool_names() == ["a", "m", "z"]


def test_get_record():
    r = AgentToolRegistry()
    r.register("add", _add, description="adds two numbers")
    rec = r.get_record("add")
    assert isinstance(rec, ToolRecord)
    assert rec.name == "add"
    assert rec.description == "adds two numbers"


def test_get_record_unknown_raises():
    with pytest.raises(ToolNotFoundError):
        AgentToolRegistry().get_record("nope")


def test_by_tag():
    r = AgentToolRegistry()
    r.register("add", _add, tags=["math"])
    r.register("mul", lambda a, b: a * b, tags=["math", "basic"])
    r.register("greet", lambda n: f"hi {n}", tags=["io"])
    assert set(r.by_tag("math")) == {"add", "mul"}
    assert r.by_tag("io") == ["greet"]


def test_by_tag_sorted():
    r = AgentToolRegistry()
    r.register("z", _add, tags=["x"]).register("a", _add, tags=["x"])
    assert r.by_tag("x") == ["a", "z"]


# ---------------------------------------------------------------------------
# Queries — invocations
# ---------------------------------------------------------------------------


def test_call_count_total():
    r = AgentToolRegistry()
    r.register("add", _add).register("mul", lambda a, b: a * b)
    r.call("add", a=1, b=2)
    r.call("add", a=3, b=4)
    r.call("mul", a=2, b=3)
    assert r.call_count() == 3


def test_call_count_by_name():
    r = AgentToolRegistry()
    r.register("add", _add)
    r.call("add", a=1, b=1)
    r.call("add", a=2, b=2)
    assert r.call_count("add") == 2


def test_error_count_total():
    r = AgentToolRegistry()
    r.register("fail", _fail)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            r.call("fail")
    assert r.error_count() == 3


def test_success_count():
    r = AgentToolRegistry()
    r.register("add", _add).register("fail", _fail)
    r.call("add", a=1, b=2)
    with pytest.raises(RuntimeError):
        r.call("fail")
    assert r.success_count() == 1
    assert r.success_count("add") == 1


def test_error_rate_zero():
    r = AgentToolRegistry()
    r.register("add", _add)
    assert r.error_rate() == pytest.approx(0.0)


def test_error_rate():
    r = AgentToolRegistry()
    r.register("fail", _fail)
    for _ in range(2):
        with pytest.raises(RuntimeError):
            r.call("fail")
    r.register("ok", _add)
    r.call("ok", a=1, b=2)
    assert r.error_rate() == pytest.approx(2 / 3)


def test_call_counts_by_tool():
    r = AgentToolRegistry()
    r.register("a", _add).register("b", _add)
    r.call("a", a=1, b=2)
    r.call("a", a=3, b=4)
    r.call("b", a=5, b=6)
    counts = r.call_counts_by_tool()
    assert counts["a"] == 2
    assert counts["b"] == 1


def test_error_count_isolated_per_tool():
    r = AgentToolRegistry()
    r.register("add", _add).register("fail", _fail)
    r.call("add", a=1, b=2)
    with pytest.raises(RuntimeError):
        r.call("fail")
    assert r.error_count("add") == 0
    assert r.error_count("fail") == 1
    assert r.error_count() == 1


def test_avg_latency_ms_aggregate_zero_when_no_calls():
    assert AgentToolRegistry().avg_latency_ms() == pytest.approx(0.0)


def test_avg_latency_ms_aggregate_after_calls():
    r = AgentToolRegistry()
    r.register("add", _add)
    r.call("add", a=1, b=2)
    r.call("add", a=3, b=4)
    assert r.avg_latency_ms() >= 0.0


# ---------------------------------------------------------------------------
# reset_stats / summary
# ---------------------------------------------------------------------------


def test_reset_stats_clears_invocations():
    r = AgentToolRegistry()
    r.register("add", _add)
    r.call("add", a=1, b=2)
    r.reset_stats()
    assert r.call_count() == 0


def test_reset_stats_keeps_tools():
    r = AgentToolRegistry()
    r.register("add", _add)
    r.reset_stats()
    assert r.has("add") is True


def test_reset_stats_returns_self():
    r = AgentToolRegistry()
    assert r.reset_stats() is r


def test_summary_keys():
    s = AgentToolRegistry().summary()
    for key in (
        "tools",
        "total_calls",
        "total_errors",
        "error_rate",
        "avg_latency_ms",
        "by_tool",
    ):
        assert key in s


def test_summary_values():
    r = AgentToolRegistry()
    r.register("add", _add)
    r.call("add", a=1, b=2)
    s = r.summary()
    assert s["tools"] == 1
    assert s["total_calls"] == 1
    assert s["total_errors"] == 0


def test_summary_reflects_errors():
    r = AgentToolRegistry()
    r.register("add", _add).register("fail", _fail)
    r.call("add", a=1, b=2)
    with pytest.raises(RuntimeError):
        r.call("fail")
    s = r.summary()
    assert s["total_calls"] == 2
    assert s["total_errors"] == 1
    assert s["error_rate"] == pytest.approx(0.5)
    assert s["by_tool"] == {"add": 1, "fail": 1}
