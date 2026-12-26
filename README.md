# LangGraph Stateless Chat

[Interactive study](https://danlikendy.github.io/chronosgraph_project/) · A stateless LangGraph assistant exposes a single UTC clock tool. Each request can be audited as a sequence of messages.

A fixed offset does not account for daylight saving rules. The clock example cannot measure tool selection accuracy.

Минимальный stateless-чат на LangGraph с одним инструментом `get_current_time`

## Функционал
- Stateless chat-graph: бот отвечает на каждое сообщение без сохранения контекста;
- Единственный tool `get_current_time` вызывается, когда пользователь спрашивает текущее время;
- Запуск в dev-режиме через `langgraph dev`;
- Минимальный репозиторий:
  - `app.py` — основной граф;
  - `requirements.txt` — зависимости;
  - `README.md` — документация;
  - `.env.example` — шаблон переменных окружения.

## Быстрый старт

```bash
# 1. Клонируем репозиторий
git clone https://github.com/danlikendy/chronosgraph_project
cd chronosgraph_project

# 2. Создаём виртуальное окружение
python -m venv .venv && source .venv/bin/activate
# Windows: .venv\Scripts\activate

# 3. Устанавливаем зависимости
pip install -r requirements.txt
```

## Переменные окружения
Создайте файл `.env` в корне проекта (по образцу `.env.example`):

```env
LANGSMITH_API_KEY=your_api_key_here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=chronosgraph
```

Файл `.env` добавлен в `.gitignore`, поэтому он не попадёт в публичный репозиторий

## Запуск

```bash
langgraph dev
```

После запуска:

- API: http://127.0.0.1:2024
- Документация API: http://127.0.0.1:2024/docs
- Studio UI: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024

## Структура проекта

```
.
├── app.py              # граф чата
├── requirements.txt    # зависимости
├── README.md           # документация
├── .env.example        # пример переменных окружения
└── .gitignore          # исключения для Git
```

## Использование

Пример запроса:

```bash
curl -X POST http://127.0.0.1:2024/invoke \
    -H "Content-Type: application/json" \
    -d '{"input": "What time is it?"}'
```

Ответ:

```json
{
  "output": "The current time is 2025-08-16T18:46:04Z."
}
```

## Чек-лист

- [x] Stateless chat-graph
- [x] Один инструмент `get_current_time`
- [x] Запуск через `langgraph dev`
- [x] Минимальный репозиторий