"""A single-turn LangGraph assistant with a bounded UTC tool path."""

import json
import os
from datetime import datetime, timezone
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph

SYSTEM = (
    "Answer the latest user message concisely. For the current UTC time, "
    "call get_current_time exactly once with no arguments. Never guess the time."
)


@tool
def get_current_time() -> dict[str, str]:
    """Read the UTC clock, rounded down to a whole second."""
    return {"utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


@lru_cache(maxsize=1)
def _model():
    load_dotenv()
    backend = os.getenv("MODEL_BACKEND", "openai").strip().lower()
    if backend == "ollama":
        from langchain_ollama import ChatOllama

        client = ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            temperature=0,
        )
    elif backend == "openai":
        from langchain_openai import ChatOpenAI

        client = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0
        )
    else:
        raise ValueError("MODEL_BACKEND must be openai or ollama")
    return client.bind_tools([get_current_time])


def build_graph(model=None):
    def chat(state: MessagesState):
        messages = state["messages"]
        if not messages or not isinstance(messages[-1], HumanMessage):
            raise ValueError("Expected a final user message")
        client = _model() if model is None else model
        reply = client.invoke([("system", SYSTEM), messages[-1]])
        if reply.invalid_tool_calls or len(reply.tool_calls) > 1:
            raise ValueError("Expected at most one well-formed tool call")
        if reply.tool_calls and not (reply.tool_calls[0].get("id") or "").strip():
            raise ValueError("Missing tool call ID")
        return {"messages": [reply]}

    def tools(state: MessagesState):
        call = state["messages"][-1].tool_calls[0]
        if call["name"] != get_current_time.name or call["args"] != {}:
            result = {"error": "Unsupported tool or arguments"}
        else:
            result = get_current_time.invoke({})
        observation = ToolMessage(
            content=json.dumps(result),
            tool_call_id=call["id"],
            status="error" if "error" in result else "success",
        )
        # Preserve the observed second and avoid another model/tool round trip.
        return {
            "messages": [
                observation,
                AIMessage(
                    content=result["utc"] if "utc" in result else result["error"]
                ),
            ]
        }

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat)
    builder.add_node("tools", tools)
    builder.add_edge(START, "chat")
    builder.add_conditional_edges(
        "chat",
        lambda state: "tools" if state["messages"][-1].tool_calls else END,
        ["tools", END],
    )
    builder.add_edge("tools", END)
    return builder.compile()


graph = build_graph()
