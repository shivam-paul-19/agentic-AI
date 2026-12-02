# 🕸️ LangGraph Workflows & Agentic Design Patterns

Welcome to the **LangGraph** knowledge hub! This directory contains 9 notebooks covering the full spectrum of LangGraph capabilities—from basic state graphs and chatbots to tool-calling agents, memory persistence, human-in-the-loop (HITL), and classic agentic design patterns (Prompt Chaining, Parallelization, Orchestrator-Worker, and Evaluator-Optimizer).

---

## 🗺️ Architectural Progression Overview

```
1. Core Graph Primitives
   simple_agent.ipynb (Conditional Routing) ──► simple_chatbot.ipynb (add_messages)
          │
          ▼ (Add tools & persistence)

2. Stateful & Tool-Using Agents
   agent_with_tools.ipynb (ToolNode + tools_condition)
          │
          ├──► agent_with_memory.ipynb (MemorySaver checkpointer)
          └──► human_in_loop.ipynb (Interrupts & human approval)
          │
          ▼ (Compose multi-step agentic workflows)

3. Production Agentic Design Patterns
   ├── prompt_chaining.ipynb   (Sequential LLM steps with gate checks)
   ├── parallelization.ipynb   (Fan-out concurrent LLM calls ──► Aggregate)
   ├── orchestration.ipynb     (Orchestrator plans Sections ──► Parallel Workers ──► Synthesizer)
   └── evaluator.ipynb         (Generator ──► Evaluator Feedback Loop ──► END)
```

---

## 📊 Side-by-Side Comparison Matrix

| Notebook | Pattern / Concept | Key LangGraph Primitives | Models / Tools |
| :--- | :--- | :--- | :--- |
| `simple_agent.ipynb` | Basic `StateGraph` & conditional edges | `StateGraph`, `TypedDict`, `Literal` router | Pure Python (`random_play`) |
| `simple_chatbot.ipynb` | Conversational state | `Annotated[list, add_messages]` | `ChatGroq` (`openai/gpt-oss-20b`) |
| `agent_with_tools.ipynb` | ReAct-style tool loop | `ToolNode`, `tools_condition` | `wikipedia`, `get_weather`, `search_arxiv` |
| `agent_with_memory.ipynb` | Persistent multi-turn state | `MemorySaver`, `thread_id` | `ChatGroq` (`openai/gpt-oss-20b`) |
| `human_in_loop.ipynb` | Human-in-the-Loop (HITL) | Interrupts / breakpoints before tool execution | `ChatGroq`, arithmetic tools (`add`, `multiply`, `divide`) |
| `prompt_chaining.ipynb` | Sequential chaining | Multi-node linear/gated `StateGraph` | `ChatGroq` (`openai/gpt-oss-20b`) |
| `parallelization.ipynb` | Concurrent fan-out | Parallel branches from `START` | `ChatGroq` (`openai/gpt-oss-20b`) |
| `orchestration.ipynb` | Orchestrator-Worker | `WorkerState`, `assign_worker`, `synthesizer` | `BaseModel` (`Section`, `Sections`) |
| `evaluator.ipynb` | Evaluator-Optimizer loop | Structured `Feedback(BaseModel)`, `route_joke` | `ChatGroq` (`openai/gpt-oss-20b`) |

---

## 🔬 In-Depth Notebook Breakdowns

### 1. Foundations: `simple_agent.ipynb` & `simple_chatbot.ipynb`
- **`simple_agent.ipynb`**: Introduces `StateGraph(State)`, `START`, `END`, and conditional routing (`random_play(state) -> Literal['cricket', 'football']`).
- **`simple_chatbot.ipynb`**: Introduces `Annotated[list, add_messages]` so new messages append to conversation state rather than overwriting it.

### 2. Tools, Memory & HITL: `agent_with_tools.ipynb`, `agent_with_memory.ipynb`, `human_in_loop.ipynb`
- **`agent_with_tools.ipynb`**: Connects an LLM to external tools (`wikipedia`, `get_weather`, `search_arxiv`) using prebuilt `ToolNode` and `tools_condition`.
- **`agent_with_memory.ipynb`**: Adds `MemorySaver()` as a checkpointer so the graph remembers prior turns across invocations.
- **`human_in_loop.ipynb`**: Demonstrates pausing graph execution before sensitive/arithmetic tool calls so a human can inspect, approve, or modify state.

### 3. Agentic Design Patterns
- **`prompt_chaining.ipynb`**: Breaks a complex task into sequential LLM calls where each step's output feeds the next.
- **`parallelization.ipynb`**: Runs independent LLM calls concurrently and merges their outputs into a single state.
- **`orchestration.ipynb`**: An `orchestrator` node uses structured output (`Sections`) to dynamically spawn `WorkerState` tasks via `assign_worker`, then a `synthesizer` combines them.
- **`evaluator.ipynb`**: Implements a self-correcting loop where `llm_call_generator` produces output, `llm_call_evaluator` scores it with `Feedback(BaseModel)`, and `route_joke` loops until approved.

---

## 🧩 Key Code Patterns & Snippets

### 1. Appending Messages with `add_messages`
```python
class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

### 2. Prebuilt Tool Loop (`ToolNode` + `tools_condition`)
```python
graph_build.add_node("tools", ToolNode(tools))
graph_build.add_conditional_edges("llm_tools", tools_condition)
graph_build.add_edge("tools", "llm_tools")
```

### 3. Evaluator-Optimizer Conditional Loop
```python
workflow.add_conditional_edges(
    "llm_call_evaluator",
    route_joke,
    {"Accepted": END, "Rejected + Feedback": "llm_call_generator"},
)
```

---

## 💡 Recommended Study Sequence

1. **Basics**: [simple_agent.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langgraph/simple_agent.ipynb) → [simple_chatbot.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langgraph/simple_chatbot.ipynb)
2. **Core Agent Capabilities**: [agent_with_tools.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langgraph/agent_with_tools.ipynb) → [agent_with_memory.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langgraph/agent_with_memory.ipynb) → [human_in_loop.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langgraph/human_in_loop.ipynb)
3. **Workflow Patterns**: [prompt_chaining.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langgraph/prompt_chaining.ipynb) → [parallelization.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langgraph/parallelization.ipynb) → [orchestration.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langgraph/orchestration.ipynb) → [evaluator.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langgraph/evaluator.ipynb)
