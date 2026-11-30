# 📚 Advanced Agentic RAG Study Guide & Architecture Notes

Welcome to the **RAG (Retrieval-Augmented Generation)** knowledge hub! This directory contains three progressively sophisticated implementations of agentic and self-correcting RAG architectures built with **LangGraph**, **LangChain**, **Groq**, **OpenAI**, and **Tavily Search**.

---

## 🗺️ Architectural Progression Overview

```
Naive RAG (Linear)
  [Query] ──► [Retrieve] ──► [Generate] ──► [Answer]
      │
      ▼ (Vulnerable to noise, fixed retrieval, out-of-domain failure, hallucinations)
      
1. Basic Agentic RAG (Tool-Calling & Self-Correction)
  [Query] ──► [Agent Tool Selection] ──► [Retrieve from VectorDB] ──► [Relevance Grader]
                                                                             │
                                        ┌────────────────────────────────────┴────────┐
                                        ▼ ('no')                                      ▼ ('yes')
                                 [Rewrite Query] ──► [Loop Agent]              [Generate RAG]
      │
      ▼ (Adds external fallback when local knowledge is incomplete)
      
2. Corrective RAG / CRAG (Document Grading & Web Search Fallback)
  [Retrieve Local] ──► [Grade Each Doc] ──► [Decide: Any Irrelevant?]
                                                    │
                               ┌────────────────────┴────────────────────┐
                               ▼ (Yes: Incomplete/Noisy)                 ▼ (No: Clean)
                    [Transform Query for Web]                     [Generate RAG]
                               │
                               ▼
                       [Tavily Web Search] ──► [Combine Docs] ──► [Generate RAG]
      │
      ▼ (Adds intent routing + dual verification guardrails)
      
3. Adaptive RAG (Dynamic Routing + Multi-Level Verification)
  [Query] ──► [Adaptive Router]
                 │
        ┌────────┴────────────────┐
        ▼ (Out-of-Domain)         ▼ (In-Domain)
  [Web Search]             [Retrieve Local] ──► [Filter Relevant Docs]
        │                                                │
        │                        ┌───────────────────────┴───────────────────────┐
        │                        ▼ (No relevant docs)                            ▼ (Relevant)
        │                  [Transform Query] ──► [Loop Retrieve]                 │
        │                                                                        │
        └───────────────────────────────► [Generate RAG] ◄───────────────────────┘
                                                │
                                                ▼
                                    [Hallucination Grader] ──► (Not Grounded? Loop Generate)
                                                │
                                                ▼ (Grounded)
                                       [Answer Grader] ──► (Off-Target? Loop Transform Query)
                                                │
                                                ▼ (Useful)
                                             [END]
```

---

## 📊 Side-by-Side Comparison Matrix

| Feature / Capability | 1. `basic_agentic_rag.ipynb` | 2. `corrective_rag.ipynb` (CRAG) | 3. `adaptive_rag.ipynb` |
| :--- | :--- | :--- | :--- |
| **Primary Paper / Origin** | Tool-Calling Agentic RAG | *CRAG: Corrective Retrieval Augmented Generation* (Yan et al., 2024) | *Adaptive-RAG* (Jeong et al., 2024) |
| **Orchestration Framework** | LangGraph (`StateGraph`) | LangGraph (`StateGraph`) | LangGraph (`StateGraph`) |
| **State Schema** | `AgentState` (`messages` + `add_messages`) | `GraphState` (TypedDict with explicit fields) | `GraphState` (TypedDict with explicit fields) |
| **Knowledge Base** | Multi-store (LangGraph + LangChain) | Lilian Weng blog posts | Lilian Weng blog posts |
| **Vector Store & Indexing** | FAISS + OpenAI Embeddings | FAISS + OpenAI Embeddings | FAISS + OpenAI Embeddings |
| **Tool Calling / Routing** | LLM Tool Calling (`model.bind_tools`) | Deterministic node pipeline | Pre-retrieval LLM Classification Router |
| **External Web Fallback** | ❌ (Internal rewriting only) | ✅ Tavily Search fallback | ✅ Tavily Search for general queries |
| **Document Relevance Grader**| ✅ Binary (`yes`/`no`) | ✅ Binary per retrieved chunk | ✅ Binary per retrieved chunk |
| **Query Transformation** | ✅ Semantic Query Rewrite | ✅ Web Search Query Rewrite | ✅ Web Search Query Rewrite |
| **Hallucination Detection** | ❌ | ❌ | ✅ Structured `GradeHallucinations` |
| **Answer Quality Check** | ❌ | ❌ | ✅ Structured `GradeAnswer` |
| **Cyclic Loops** | Rewrite -> Agent | Web search fallback | 1. Query rewrite loop<br>2. Hallucination regeneration loop<br>3. Answer relevance re-search loop |

---

## 🔬 In-Depth Notebook Breakdowns

### 1. `basic_agentic_rag.ipynb` — Tool-Calling & Dynamic Multi-Store Retrieval

#### 🎯 Problem Solved
In production, enterprise knowledge is rarely monolithic. Putting disparate documentation (e.g., LangGraph API vs. LangChain tutorials) into a single vector database degrades vector similarity precision. This notebook separates knowledge into distinct domain vector stores and exposes them as tools to an agent.

#### 🏗️ Architecture & Flow
1. **Multi-Domain Indexing**:
   - Vector Store 1: LangGraph URLs (`how-to`, `workflows`, `map-reduce`) -> `retriever_tool`.
   - Vector Store 2: LangChain URLs (tutorials, chatbots, memory) -> `retriever_tool_langchain`.
2. **Agent Node (`qwen/qwen3.8-27b`)**:
   - The LLM has both tools bound. Given a question, it inspects tool descriptions and decides whether to invoke LangGraph search, LangChain search, or respond directly.
3. **Prebuilt `ToolNode`**:
   - Automatically executes the tool selected by the agent.
4. **Document Grader (`grade_documents`)**:
   - Evaluates retrieved context against the user question.
   - Returns `"generate"` if relevant, or `"rewrite"` if irrelevant.
5. **Query Rewrite & Loop**:
   - Re-formulates the query with better semantic phrasing and feeds it back to the agent.

---

### 2. `corrective_rag.ipynb` — Corrective RAG (CRAG)

#### 🎯 Problem Solved
Vector search often retrieves chunks that match lexical keywords but lack the necessary information to answer the question (false positives). Naive RAG uses these poor chunks anyway, resulting in hallucinations. CRAG actively detects flawed retrieval and dynamically pulls external knowledge via web search.

#### 🏗️ Architecture & Flow
1. **Document Ingestion**:
   - Ingests authoritative articles on LLM agents and prompt engineering.
   - Splits using `RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=500, chunk_overlap=0)`.
2. **Chunk-by-Chunk Relevance Filtering**:
   - `grade_documents` iterates through all retrieved chunks.
   - Non-relevant chunks are filtered out.
   - If *any* chunk fails relevance, `web_search` flag is raised to `"Yes"`.
3. **Decide-to-Generate Edge**:
   - If `web_search == "Yes"`, routes to `transform_query`.
   - Otherwise, routes directly to `generate`.
4. **Query Transformation & Tavily Web Search**:
   - Rewrites the question for search engine indexing.
   - Queries Tavily (`k=3`), wraps results as LangChain `Document` objects, and appends them to the context.
5. **Grounded Generation**:
   - `rlm/rag-prompt` + `ChatGroq("openai/gpt-oss-20b")` generates the answer using the fused context.

---

### 3. `adaptive_rag.ipynb` — Adaptive RAG with Dual Guardrails

#### 🎯 Problem Solved
Provides an end-to-end autonomous research engine that dynamically decides *where* to get data and rigorously *verifies* both the factual grounding and answer completeness before concluding.

#### 🏗️ Architecture & Flow
1. **Stage 1: Pre-Retrieval Dynamic Routing (`route_question`)**:
   - `structured_llm_router` (`gpt-4o-mini` + Pydantic `RouteQuery`) classifies question intent:
     - Topics on agents, prompt engineering, adversarial attacks -> `"vectorstore"`.
     - General topics (e.g. sports, news, machine learning basics) -> `"web_search"`.
2. **Stage 2: Context Filtering & Self-Correction**:
   - If routed to vectorstore: retrieves and grades chunks.
   - If all chunks are filtered out as irrelevant, triggers `transform_query` and re-retrieves.
3. **Stage 3: Generation**:
   - Synthesizes an initial response via `rlm/rag-prompt` on Groq.
4. **Stage 4: Post-Generation Multi-Level Guardrails (`grade_generation_v_documents_and_question`)**:
   - **Guardrail A: Hallucination Check (`hallucination_grader`)**:
     - *Is the generated answer grounded in the provided facts?*
     - If **No**: Loops back to `generate` to produce a strictly grounded answer.
   - **Guardrail B: Answer Resolution Check (`answer_grader`)**:
     - *Does the grounded answer actually answer the original question?*
     - If **No**: Loops back to `transform_query` to fetch better context.
     - If **Yes**: Trajectory completes successfully at `END`.

---

## 🧩 Key Code Patterns & Snippets

### 1. Pydantic Structured Outputs for Reliable Grading
```python
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(description="Documents are relevant to the question, 'yes' or 'no'")

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
structured_grader = llm.with_structured_output(GradeDocuments)
```

### 2. LangGraph Conditional Edge Branching
```python
def decide_to_generate(state):
    if not state["documents"]:
        return "transform_query"  # Retry with better query
    return "generate"             # Proceed to synthesis

workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "transform_query": "transform_query",
        "generate": "generate",
    }
)
```

### 3. Guardrail Chaining (Hallucination + Quality)
```python
# 1. Check Hallucination
score = hallucination_grader.invoke({"documents": docs, "generation": gen})
if score.binary_score == "no":
    return "not supported"  # Regenerate

# 2. Check Question Relevance
score = answer_grader.invoke({"question": question, "generation": gen})
if score.binary_score == "yes":
    return "useful"         # Finish
return "not useful"         # Rewrite query & search again
```

---

## 💡 Recommended Study Sequence

1. **Start with [basic_agentic_rag.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/RAG/basic_agentic_rag.ipynb)**:
   - Understand tool creation with `create_retriever_tool`.
   - Learn how an agent dynamically selects between multiple retrievers.
   - Inspect the basic query rewrite loop.
2. **Advance to [corrective_rag.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/RAG/corrective_rag.ipynb)**:
   - Learn the CRAG pattern and why document evaluation is crucial.
   - See how external web search (Tavily) acts as a safety net.
3. **Master [adaptive_rag.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/RAG/adaptive_rag.ipynb)**:
   - Study query classification and routing.
   - Study post-generation validation (Hallucination detection + Answer usefulness).
   - Trace full multi-loop execution paths with LangSmith.
