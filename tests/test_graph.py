import json
import unittest
from datetime import datetime
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, ToolMessage

from app import build_graph, get_current_time, graph


def call(name="get_current_time", **args):
    return {"name": name, "args": args, "id": "request-7"}


class GraphTests(unittest.TestCase):
    def run_turn(self, *calls):
        model = Mock()
        model.invoke.return_value = AIMessage(content="plain", tool_calls=list(calls))
        result = build_graph(model).invoke({"messages": [("user", "time?")]})
        model.invoke.assert_called_once()
        return result["messages"]

    def test_utc(self):
        stamp = get_current_time.invoke({})["utc"]
        datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")

    def test_clock(self):
        messages = self.run_turn(call())
        tool = messages[-2]
        self.assertIsInstance(tool, ToolMessage)
        self.assertEqual(tool.tool_call_id, "request-7")
        self.assertEqual(messages[-1].content, json.loads(tool.content)["utc"])

    def test_plain(self):
        self.assertEqual(len(self.run_turn()), 2)

    def test_bad_call(self):
        with patch("app.get_current_time", wraps=get_current_time) as clock:
            clock.name = "get_current_time"
            for request in (call("unknown"), call(offset=2)):
                messages = self.run_turn(request)
                self.assertEqual(messages[-2].status, "error")
            clock.invoke.assert_not_called()

    def test_multiple(self):
        with self.assertRaisesRegex(ValueError, "at most one"):
            self.run_turn(call(), call())

    def test_missing_id(self):
        with self.assertRaisesRegex(ValueError, "Missing tool call ID"):
            self.run_turn(dict(call(), id=None))

    def test_only_latest_user_reaches_model(self):
        model = Mock()
        model.invoke.return_value = AIMessage(content="ok")
        agent = build_graph(model)
        agent.invoke(
            {"messages": [("user", "old"), ("ai", "previous"), ("user", "new")]}
        )
        sent = model.invoke.call_args.args[0]
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[-1].content, "new")
        self.assertEqual(
            len(agent.invoke({"messages": [("user", "next")]})["messages"]), 2
        )

    def test_invalid_input_before_provider(self):
        with self.assertRaisesRegex(ValueError, "final user"):
            graph.invoke({"messages": [("system", "unexpected")]})
