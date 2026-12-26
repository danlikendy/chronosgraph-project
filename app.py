from __future__ import annotations

import os
import json
from datetime import datetime, timezone
from typing import List

# --- LangChain core (совместимость по версиям) -------------------------------
try:
    from langchain_core.messages import AnyMessage, ToolMessage
except Exception:
    from langchain.schema import BaseMessage as AnyMessage  # type: ignore
    from langchain.schema.messages import ToolMessage  # type: ignore

try:
    from langchain_core.tools import tool
except Exception:
    from langchain.tools import tool  # type: ignore

# --- LangGraph ----------------------------------------------------------------
from langgraph.graph import START, END, StateGraph, MessagesState

from dotenv import load_dotenv

load_dotenv()

# --- Tool: get_current_time ---------------------------------------------------
@tool
def get_current_time(_: dict | None = None) -> dict:
    """Return the current UTC time in ISO-8601 format with Z suffix.
    Example → {"utc": "2025-05-21T06:42:00Z"}"""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    return {"utc": now.isoformat().replace("+00:00", "Z")}


# --- LLM factory: OpenAI (default) или Ollama --------------------------------
def _build_llm():
    backend = os.getenv("MODEL_BACKEND", "openai").lower()

    if backend == "ollama":
        try:
            from langchain_community.chat_models import ChatOllama  # >= 0.2.x
        except Exception:
            from langchain_community.chat_models.ollama import ChatOllama  # older
        model = os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        return ChatOllama(model=model, base_url=base_url, temperature=0)

    from langchain_openai import ChatOpenAI
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model, temperature=0)


_llm = _build_llm().bind_tools([get_current_time])


# --- System prompt ------------------------------------------------------------
SYSTEM_INSTRUCTIONS = (
    "You are a concise, helpful assistant. "
    "If the user asks for the current time (e.g., 'What time is it?' / 'Сколько сейчас времени?'), "
    "you MUST call the tool get_current_time. After the tool returns, respond "
    "with the UTC time exactly as provided (field 'utc'). "
    "No memory; every turn is independent."
)


# --- Chat node ----------------------------------------------------------------
def chat_node(state: MessagesState) -> dict:
    messages: List[AnyMessage] = state["messages"]
    result = _llm.invoke([("system", SYSTEM_INSTRUCTIONS), *messages])
    return {"messages": [result]}


# --- Tools node (ручная реализация, без prebuilt) -----------------------------
def tools_node(state: MessagesState) -> dict:
    """Выполняем tool-calls из последнего AI-сообщения и возвращаем ToolMessage-ы"""
    last = state["messages"][-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    outputs: List[ToolMessage] = []

    for call in tool_calls:
        name = call.get("name")
        call_id = call.get("id")  # важно для связки ответов
        args = call.get("args") or {}  # на случай, если прилетит None

        if name == "get_current_time":
            # Вызов нашего @tool. Он терпит пустые / None аргументы.
            res = get_current_time.invoke(args if isinstance(args, dict) else {})
            outputs.append(
                ToolMessage(content=json.dumps(res), tool_call_id=call_id)
            )
        else:
            outputs.append(
                ToolMessage(
                    content=json.dumps({"error": f"Unknown tool '{name}'"}),
                    tool_call_id=call_id,
                )
            )

    return {"messages": outputs}


# --- Router: нужны ли инструменты? -------------------------------------------
def _needs_tools(state: MessagesState):
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END


# --- Graph wiring -------------------------------------------------------------
builder = StateGraph(MessagesState)
builder.add_node("chat", chat_node)
builder.add_node("tools", tools_node)

builder.add_edge(START, "chat")
builder.add_conditional_edges("chat", _needs_tools)
builder.add_edge("tools", "chat")

graph = builder.compile()