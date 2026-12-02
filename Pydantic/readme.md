# 🧩 Pydantic Basics & Data Validation Study Guide

Welcome to the **Pydantic** knowledge hub! This directory covers the fundamentals of runtime data validation and schema definition using `pydantic.BaseModel`—the backbone of structured LLM outputs, LangGraph state schemas, and tool-calling contracts across this repository.

---

## 🗺️ Architectural Overview

```
Raw Input (Dict / JSON / LLM Output)
       │
       ▼
[Pydantic BaseModel (e.g., Person)]
       │
       ├──► Type Coercion & Validation (str, int, Optional[...])
       ├──► Field Constraints & Descriptions (Field(...))
       │
       ▼
Validated Python Object  ──►  Used in LangChain `.with_structured_output()`
```

---

## 📊 Notebook Overview

| Notebook | Primary Focus | Key Primitives | Why It Matters for Agentic AI |
| :--- | :--- | :--- | :--- |
| `pyd.ipynb` | Schema definition & runtime validation | `BaseModel`, `Field`, `Optional` | Enables reliable structured outputs (`GradeDocuments`, `Feedback`, `Sections`) in LangChain & LangGraph |

---

## 🔬 In-Depth Breakdown: `pyd.ipynb`

### 🎯 Problem Solved
LLMs naturally return unstructured text, which breaks downstream conditional routing and tool pipelines. Pydantic provides strict, self-documenting schemas that validate types at runtime and guide LLMs via JSON Schema descriptions.

### 🏗️ Architecture & Flow
1. **Import Dependencies**: Imports `BaseModel`, `Field` from `pydantic` and `Optional` from `typing`.
2. **Define Schema (`Person`)**: Declares typed fields, optional attributes, and `Field` metadata.
3. **Instantiate & Validate**: Creates `Person` instances to verify type checking and automatic validation errors on invalid input.

---

## 🧩 Key Code Pattern

```python
from pydantic import BaseModel, Field
from typing import Optional

class Person(BaseModel):
    name: str = Field(description="Full name of the person")
    age: int = Field(description="Age in years")
    email: Optional[str] = None
```

---

## 💡 Recommended Study Sequence

1. **Study [pyd.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/Pydantic/pyd.ipynb)** to master `BaseModel`, `Field`, and `Optional`.
2. **See it in action** in [evaluator.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langgraph/evaluator.ipynb) (`Feedback`), [orchestration.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langgraph/orchestration.ipynb) (`Section`, `Sections`), and [adaptive_rag.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/RAG/adaptive_rag.ipynb) (`RouteQuery`, `GradeHallucinations`).
