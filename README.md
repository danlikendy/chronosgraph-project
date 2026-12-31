# ChronosGraph

[Interactive trace](https://danlikendy.github.io/chronosgraph-project/) · [Graph](app.py) · [Offline tests](tests/test_graph.py)

A two-node LangGraph assistant for single-turn chat and current UTC time. The model chooses whether to request the clock. The graph returns a valid observation verbatim, avoiding a second model call and a possible tool loop.

## Request contract

| Model output | Result | Clock reads |
|---|---|---:|
| Plain reply | Return the model message | 0 |
| One clock call with empty arguments | Match the call ID and copy the UTC timestamp | 1 |
| Unknown tool or unexpected arguments | Return an error observation and message | 0 |
| Multiple calls, invalid tool calls or missing ID | Raise a validation error | 0 |

Each turn invokes the model once. Only the last user message and a fixed instruction reach the model. The compiled graph has no application checkpointer. Server threads and provider logs can still retain content. Use a fresh thread for each independent demo and keep tracing disabled for private inputs.

## Run locally

Use Python 3.11–3.13 from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use a scripted model and need no API key. They check the graph contract. Model selection accuracy requires a separate labeled prompt set with missed and unnecessary calls measured independently.

## Choose a provider

Copy .env.example to .env. For OpenAI set OPENAI_API_KEY locally. The default model is gpt-4o-mini. For a local tool-capable Ollama model set MODEL_BACKEND=ollama and OLLAMA_MODEL to its installed tag. Restart after changing providers. The model client is initialized on the first request.

```bash
langgraph dev --no-browser --host 127.0.0.1
```

Open [local API docs](http://127.0.0.1:2024/docs) and select the default graph. To invoke it directly after configuring your provider:

```python
from app import graph

state = graph.invoke({"messages": [("user", "What time is it in UTC?")]})
print(state["messages"][-1].content)
```

The provider receives the prompt during a live invocation. The [browser example](https://danlikendy.github.io/chronosgraph-project/) simulates all five paths locally without credentials.
