# 🤖 LangChain Agents & Middleware Study Guide

Welcome to the **LangChain Agents** knowledge hub! This directory demonstrates how to build tool-calling AI agents using LangChain's `create_agent` API, progressing from a stateless tool-using agent to a stateful conversational agent with automatic history summarization middleware.

---

## 🗺️ Architectural Progression Overview

```
1. Stateless Tool-Calling Agent (agent.ipynb)
   [User Query] ──► [create_agent (gpt-5.4-mini)]
                          │
              ┌───────────┴───────────┐
              ▼ (No tools)            ▼ (With tools=[get_weather])
     [Knowledge Cutoff]      [Invoke get_weather(city)] ──► [Synthesized Answer]
          │
          ▼ (Add InMemorySaver + SummarizationMiddleware)

2. Stateful Agent with History Summarization (agent_with_history_summary.ipynb)
   [WebBaseLoader] ──► [Turn 1..5 on thread_id] ──► [create_agent]
                                                          │
                              ┌───────────────────────────┴───────────────────────┐
                              ▼ (Short history)                                   ▼ (Long history)
                     [InMemorySaver]                                   [SummarizationMiddleware]
                                                                       (Compresses older turns)
```

---

## 📊 Side-by-Side Comparison Matrix

| Feature / Capability | 1. `agent.ipynb` | 2. `agent_with_history_summary.ipynb` |
| :--- | :--- | :--- |
| **Core API** | `langchain.agents.create_agent` | `langchain.agents.create_agent` |
| **Model** | `gpt-5.4-mini` | Primary `llm` + dedicated `summariser` |
| **Tools / Data Source** | Custom `get_weather(city: str)` | `WebBaseLoader` (`web_extractor(url)`) |
| **Memory / Checkpointer** | ❌ Stateless | ✅ `InMemorySaver` (`thread_id`) |
| **Context Window Management** | ❌ | ✅ `SummarizationMiddleware` |
| **Primary Lesson** | Why tools overcome LLM knowledge cutoffs | How to keep multi-turn agents within token limits |

---

## 🔬 In-Depth Notebook Breakdowns

### 1. `agent.ipynb` — Tool-Calling AI Agents
- **🎯 Problem Solved**: Standalone LLMs cannot access real-time data (like live weather). Equipping an agent with custom Python functions lets it decide when to call external tools and synthesize the results.
- **🏗️ Architecture & Flow**:
  1. **Custom Tool**: Defines `get_weather(city: str)` using `requests`.
  2. **Baseline Test**: Invokes `create_agent(model="gpt-5.4-mini")` without tools to observe the knowledge limitation.
  3. **Tool-Enabled Agent**: Passes `tools=[get_weather]` and inspects the full tool-call trajectory and final synthesized answer.

### 2. `agent_with_history_summary.ipynb` — Stateful Agents & Summarization Middleware
- **🎯 Problem Solved**: Long multi-turn conversations quickly bloat the context window and increase latency/cost. `SummarizationMiddleware` automatically condenses older turns while `InMemorySaver` preserves session state.
- **🏗️ Architecture & Flow**:
  1. **Web Context**: Uses `WebBaseLoader` + `bs4` (`web_extractor(url)`) to inject music theory web content.
  2. **Stateful Agent**: Configures `create_agent` with `InMemorySaver` and `SummarizationMiddleware(model=summariser)`.
  3. **Multi-Turn Thread**: Runs 5 consecutive follow-up turns on the same `thread_id` (notes, chords, relative minor, pedagogical rationale, dominant chord).

---

## 🧩 Key Code Patterns & Snippets

### 1. Creating a Tool-Calling Agent
```python
from langchain.agents import create_agent

def get_weather(city: str):
    """Fetch current weather for a given city."""
    ...

agent = create_agent(model="gpt-5.4-mini", tools=[get_weather])
```

### 2. Adding Memory & Summarization Middleware
```python
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model=llm,
    checkpointer=InMemorySaver(),
    middleware=[SummarizationMiddleware(model=summariser)],
)
```

---

## 💡 Recommended Study Sequence

1. **Start with [agent.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langchain_agents/agent.ipynb)** to understand tool binding, baseline limitations, and inspecting agent trajectories.
2. **Advance to [agent_with_history_summary.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langchain_agents/agent_with_history_summary.ipynb)** to learn how `InMemorySaver` and `SummarizationMiddleware` scale agents across long multi-turn conversations.
