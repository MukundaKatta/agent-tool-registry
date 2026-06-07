"""Tests for agent_tool_registry.

Uses only the Python standard library (``unittest``) so the suite runs with::

    python3 -m unittest discover -s tests
"""

from __future__ import annotations

import os
import sys
import unittest

# Make the package importable without an editable install: add ``src`` to the
# path so the suite runs with nothing but the standard library, e.g.
# ``python3 -m unittest discover -s tests``.
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from agent_tool_registry import AgentToolRegistry, ToolNotFoundError, ToolRecord


def _add(a: int, b: int) -> int:
    return a + b


def _fail() -> None:
    raise RuntimeError("boom")


# ---------------------------------------------------------------------------
# Constructor / repr
# ---------------------------------------------------------------------------


class ConstructorTests(unittest.TestCase):
    def test_repr(self) -> None:
        r = AgentToolRegistry()
        self.assertIn("tools=0", repr(r))
        self.assertIn("calls=0", repr(r))

    def test_repr_reflects_state(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        r.call("add", a=1, b=2)
        self.assertIn("tools=1", repr(r))
        self.assertIn("calls=1", repr(r))

    def test_initial_empty(self) -> None:
        r = AgentToolRegistry()
        self.assertIs(r.is_empty(), True)
        self.assertEqual(r.tool_count(), 0)
        self.assertEqual(r.tool_names(), [])


# ---------------------------------------------------------------------------
# register — plain call
# ---------------------------------------------------------------------------


class RegisterPlainTests(unittest.TestCase):
    def test_register_plain_call_returns_self(self) -> None:
        r = AgentToolRegistry()
        self.assertIs(r.register("add", _add), r)

    def test_register_plain_adds_tool(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        self.assertIs(r.has("add"), True)
        self.assertIs(r.is_empty(), False)

    def test_register_duplicate_raises(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        with self.assertRaisesRegex(ValueError, "already registered"):
            r.register("add", _add)


# ---------------------------------------------------------------------------
# register — decorator
# ---------------------------------------------------------------------------


class RegisterDecoratorTests(unittest.TestCase):
    def test_register_as_decorator(self) -> None:
        r = AgentToolRegistry()

        @r.register("mul")
        def mul(a: int, b: int) -> int:
            return a * b

        self.assertIs(r.has("mul"), True)
        # decorator returns the original function unchanged
        self.assertEqual(mul(3, 4), 12)

    def test_register_decorator_with_description(self) -> None:
        r = AgentToolRegistry()

        @r.register("greet", description="Say hello")
        def greet(name: str) -> str:
            return f"Hello, {name}"

        self.assertEqual(r.get_record("greet").description, "Say hello")

    def test_register_decorator_can_be_called_via_registry(self) -> None:
        r = AgentToolRegistry()

        @r.register("mul")
        def mul(a: int, b: int) -> int:
            return a * b

        self.assertEqual(r.call("mul", a=2, b=5), 10)

    def test_register_with_tags(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add, tags=["math", "basic"])
        self.assertIn("math", r.get_record("add").tags)

    def test_register_with_metadata(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add, metadata={"version": 2})
        self.assertEqual(r.get_record("add").metadata, {"version": 2})

    def test_register_defaults_are_independent(self) -> None:
        # Two tools registered without tags must not share a mutable list.
        r = AgentToolRegistry()
        r.register("a", _add)
        r.register("b", _add)
        r.get_record("a").tags.append("x")
        self.assertEqual(r.get_record("b").tags, [])


# ---------------------------------------------------------------------------
# unregister
# ---------------------------------------------------------------------------


class UnregisterTests(unittest.TestCase):
    def test_unregister(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        r.unregister("add")
        self.assertIs(r.has("add"), False)

    def test_unregister_unknown_raises(self) -> None:
        with self.assertRaises(ToolNotFoundError):
            AgentToolRegistry().unregister("nope")

    def test_unregister_returns_self(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        self.assertIs(r.unregister("add"), r)


# ---------------------------------------------------------------------------
# call
# ---------------------------------------------------------------------------


class CallTests(unittest.TestCase):
    def test_call_returns_result(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        self.assertEqual(r.call("add", a=2, b=3), 5)

    def test_call_unknown_raises(self) -> None:
        with self.assertRaises(ToolNotFoundError):
            AgentToolRegistry().call("nope")

    def test_call_records_invocation(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        r.call("add", a=1, b=2)
        self.assertEqual(r.call_count("add"), 1)

    def test_call_error_is_recorded_and_raised(self) -> None:
        r = AgentToolRegistry()
        r.register("fail", _fail)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            r.call("fail")
        self.assertEqual(r.error_count("fail"), 1)
        self.assertEqual(r.call_count("fail"), 1)

    def test_call_latency_recorded(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        r.call("add", a=1, b=2)
        self.assertGreaterEqual(r.avg_latency_ms("add"), 0.0)

    def test_unknown_tool_call_is_not_recorded(self) -> None:
        # A missing tool raises before any invocation is recorded.
        r = AgentToolRegistry()
        with self.assertRaises(ToolNotFoundError):
            r.call("nope")
        self.assertEqual(r.call_count(), 0)


# ---------------------------------------------------------------------------
# safe_call
# ---------------------------------------------------------------------------


class SafeCallTests(unittest.TestCase):
    def test_safe_call_success(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        self.assertEqual(r.safe_call("add", a=1, b=2), 3)

    def test_safe_call_returns_default_on_error(self) -> None:
        r = AgentToolRegistry()
        r.register("fail", _fail)
        self.assertEqual(r.safe_call("fail", default="oops"), "oops")

    def test_safe_call_default_is_none_by_default(self) -> None:
        r = AgentToolRegistry()
        r.register("fail", _fail)
        self.assertIsNone(r.safe_call("fail"))

    def test_safe_call_still_records_error(self) -> None:
        r = AgentToolRegistry()
        r.register("fail", _fail)
        r.safe_call("fail")
        self.assertEqual(r.error_count("fail"), 1)

    def test_safe_call_raises_on_unknown_tool(self) -> None:
        # An unknown tool is a programming error, not a runtime failure.
        with self.assertRaises(ToolNotFoundError):
            AgentToolRegistry().safe_call("nope")


# ---------------------------------------------------------------------------
# Queries — tools
# ---------------------------------------------------------------------------


class ToolQueryTests(unittest.TestCase):
    def test_tool_names_sorted(self) -> None:
        r = AgentToolRegistry()
        r.register("z", _add).register("a", _add).register("m", _add)
        self.assertEqual(r.tool_names(), ["a", "m", "z"])

    def test_get_record(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add, description="adds two numbers")
        rec = r.get_record("add")
        self.assertIsInstance(rec, ToolRecord)
        self.assertEqual(rec.name, "add")
        self.assertEqual(rec.description, "adds two numbers")

    def test_get_record_unknown_raises(self) -> None:
        with self.assertRaises(ToolNotFoundError):
            AgentToolRegistry().get_record("nope")

    def test_by_tag(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add, tags=["math"])
        r.register("mul", lambda a, b: a * b, tags=["math", "basic"])
        r.register("greet", lambda n: f"hi {n}", tags=["io"])
        self.assertEqual(set(r.by_tag("math")), {"add", "mul"})
        self.assertEqual(r.by_tag("io"), ["greet"])

    def test_by_tag_sorted(self) -> None:
        r = AgentToolRegistry()
        r.register("z", _add, tags=["x"]).register("a", _add, tags=["x"])
        self.assertEqual(r.by_tag("x"), ["a", "z"])

    def test_by_tag_unknown_returns_empty(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add, tags=["math"])
        self.assertEqual(r.by_tag("nope"), [])


# ---------------------------------------------------------------------------
# Queries — invocations
# ---------------------------------------------------------------------------


class InvocationQueryTests(unittest.TestCase):
    def test_call_count_total(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add).register("mul", lambda a, b: a * b)
        r.call("add", a=1, b=2)
        r.call("add", a=3, b=4)
        r.call("mul", a=2, b=3)
        self.assertEqual(r.call_count(), 3)

    def test_call_count_by_name(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        r.call("add", a=1, b=1)
        r.call("add", a=2, b=2)
        self.assertEqual(r.call_count("add"), 2)

    def test_error_count_total(self) -> None:
        r = AgentToolRegistry()
        r.register("fail", _fail)
        for _ in range(3):
            with self.assertRaises(RuntimeError):
                r.call("fail")
        self.assertEqual(r.error_count(), 3)

    def test_success_count(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add).register("fail", _fail)
        r.call("add", a=1, b=2)
        with self.assertRaises(RuntimeError):
            r.call("fail")
        self.assertEqual(r.success_count(), 1)
        self.assertEqual(r.success_count("add"), 1)
        self.assertEqual(r.success_count("fail"), 0)

    def test_error_rate_zero_with_no_calls(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        self.assertEqual(r.error_rate(), 0.0)

    def test_error_rate(self) -> None:
        r = AgentToolRegistry()
        r.register("fail", _fail)
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                r.call("fail")
        r.register("ok", _add)
        r.call("ok", a=1, b=2)
        self.assertAlmostEqual(r.error_rate(), 2 / 3)

    def test_avg_latency_zero_with_no_calls(self) -> None:
        r = AgentToolRegistry()
        self.assertEqual(r.avg_latency_ms(), 0.0)
        r.register("add", _add)
        self.assertEqual(r.avg_latency_ms("add"), 0.0)

    def test_call_counts_by_tool(self) -> None:
        r = AgentToolRegistry()
        r.register("a", _add).register("b", _add)
        r.call("a", a=1, b=2)
        r.call("a", a=3, b=4)
        r.call("b", a=5, b=6)
        counts = r.call_counts_by_tool()
        self.assertEqual(counts["a"], 2)
        self.assertEqual(counts["b"], 1)

    def test_call_counts_by_tool_includes_uncalled(self) -> None:
        r = AgentToolRegistry()
        r.register("a", _add).register("b", _add)
        r.call("a", a=1, b=2)
        self.assertEqual(r.call_counts_by_tool(), {"a": 1, "b": 0})


# ---------------------------------------------------------------------------
# reset_stats / summary
# ---------------------------------------------------------------------------


class ResetAndSummaryTests(unittest.TestCase):
    def test_reset_stats_clears_invocations(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        r.call("add", a=1, b=2)
        r.reset_stats()
        self.assertEqual(r.call_count(), 0)

    def test_reset_stats_keeps_tools(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        r.reset_stats()
        self.assertIs(r.has("add"), True)

    def test_reset_stats_returns_self(self) -> None:
        r = AgentToolRegistry()
        self.assertIs(r.reset_stats(), r)

    def test_summary_keys(self) -> None:
        s = AgentToolRegistry().summary()
        for key in (
            "tools",
            "total_calls",
            "total_errors",
            "error_rate",
            "avg_latency_ms",
            "by_tool",
        ):
            self.assertIn(key, s)

    def test_summary_values(self) -> None:
        r = AgentToolRegistry()
        r.register("add", _add)
        r.call("add", a=1, b=2)
        s = r.summary()
        self.assertEqual(s["tools"], 1)
        self.assertEqual(s["total_calls"], 1)
        self.assertEqual(s["total_errors"], 0)
        self.assertEqual(s["error_rate"], 0.0)
        self.assertEqual(s["by_tool"], {"add": 1})


if __name__ == "__main__":
    unittest.main()
