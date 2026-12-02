# 🌳 Vectorless RAG (PageIndex + Reasoning-Based Retrieval) Study Guide

Welcome to the **Vectorless RAG** knowledge hub! This directory demonstrates how to build a Retrieval-Augmented Generation pipeline **without** chunking, embeddings, or a vector database—using **PageIndex** to build a hierarchical document tree and **LLM reasoning (`gpt-4o-mini`)** to navigate and extract exact pages.

---

## 🗺️ Architectural Overview

```
Traditional Vector RAG:
  [PDF] ──► [Fixed Chunks] ──► [Embeddings] ──► [VectorDB] ──► [Top-K Similarity]

Vectorless RAG (basic_vl_rag.ipynb):
  [PDF Document]
        │
        ▼
  [PageIndexClient] ──► [Hierarchical Document Tree (Nodes + Page Ranges)]
        │
        ▼
  [User Query] ──► [llm_tree_search (gpt-4o-mini)] ──► [Selected Node IDs]
                                                               │
                                                               ▼
  [Grounded Answer] ◄── [generate_answer] ◄── [extract_page_with_vision (gpt-4o-mini)]
```

---

## 📊 Notebook Overview

| Notebook | Primary Focus | Models / Clients | Key Functions |
| :--- | :--- | :--- | :--- |
| `basic_vl_rag.ipynb` | Tree-based, vectorless RAG | `PageIndexClient`, `OpenAI` (`gpt-4o-mini` Vision & Text) | `print_tree`, `count_node`, `llm_tree_search`, `find_nodes_by_ids`, `extract_page_with_vision`, `generate_answer`, `vectorless_rag` |

---

## 🔬 In-Depth Breakdown: `basic_vl_rag.ipynb`

### 🎯 Problem Solved
Fixed-size text chunking often splits tables, diagrams, and multi-page sections, causing vector similarity search to miss structural context. Vectorless RAG preserves the document's natural hierarchy and lets an LLM reason over the table of contents/tree to pick the exact pages needed.

### 🏗️ Architecture & Flow
1. **Document Ingestion (`PageIndexClient`)**: Uploads the PDF and polls until processing completes.
2. **Tree Inspection**: Fetches the hierarchical node tree and visualizes it with `print_tree()` and `count_node()`.
3. **Reasoning-Based Retrieval (`llm_tree_search`)**: Compresses the tree and asks `gpt-4o-mini` to select the most relevant node IDs for the query.
4. **Vision-Based Page Extraction (`extract_page_with_vision`)**: Resolves selected nodes via `find_nodes_by_ids()`, base64-encodes the target PDF page images, and extracts content using `gpt-4o-mini` vision.
5. **Grounded Synthesis (`generate_answer` / `vectorless_rag`)**: Combines extracted page content to produce a grounded answer.

---

## 🧩 Key Code Pattern

```python
def vectorless_rag(query: str, doc_id: str, tree: list, model: str = "gpt-4o-mini"):
    selected_ids = llm_tree_search(query, tree, model=model)
    nodes = find_nodes_by_ids(tree, selected_ids)
    return generate_answer(query, doc_id, nodes, model=model)
```

---

## 💡 Recommended Study Sequence

1. **Study [basic_vl_rag.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/vector_less_RAG/basic_vl_rag.ipynb)** end-to-end to compare reasoning-based tree retrieval against the vector-based pipelines in [RAG/readme.md](file:///C:/Users/91977/Desktop/coding/agentic-AI/RAG/readme.md).
