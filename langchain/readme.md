# 🔗 LangChain Fundamentals & RAG Building Blocks

Welcome to the **LangChain** knowledge hub! This directory covers the core building blocks of modern LLM applications—from API setup, LCEL chains, and conversational memory to document loading, embeddings, vector databases, and end-to-end URL Q&A pipelines.

---

## 🗺️ Architectural Progression Overview

```
1. Model Invocation & LCEL
   [ChatPromptTemplate] ──► [ChatOpenAI / ChatGroq] ──► [StrOutputParser] ──► [Text]
          │
          ▼ (Add stateful multi-turn memory)

2. Conversational Memory
   [User Message] ──► [RunnableWithMessageHistory] ──► [LLM] ──► [ChatMessageHistory]
          │
          ▼ (Add external knowledge ingestion)

3. Data Ingestion & Vector Indexing
   [TextLoader / PyPDFLoader / WebBaseLoader]
          │
          ▼
   [RecursiveCharacterTextSplitter] ──► [OpenAI / Ollama Embeddings] ──► [FAISS / Chroma]
          │
          ▼ (Combine ingestion + retrieval + generation)

4. End-to-End URL Q&A Projects
   [WebBaseLoader] ──► [Split & Embed] ──► [FAISS VectorDB] ──► [Similarity Search + LLM]
```

---

## 📊 Side-by-Side Comparison Matrix

| Notebook | Primary Focus | Models / Providers | Key Primitives |
| :--- | :--- | :--- | :--- |
| `gen_ai_apis.ipynb` | Chat models, prompts & LCEL | `ChatOpenAI` (`gpt-5.4-mini`) | `ChatPromptTemplate`, `StrOutputParser`, `prompt \| llm \| parser` |
| `groq.ipynb` | High-speed inference & message roles | `ChatGroq` (`openai/gpt-oss-20b`) | `SystemMessage`, `HumanMessage` |
| `chat_history.ipynb` | Stateful multi-turn conversations | `ChatGroq` (`openai/gpt-oss-20b`) | `ChatMessageHistory`, `RunnableWithMessageHistory`, `session_id` |
| `doc_loader.ipynb` | Loading TXT, PDF & Web pages | — | `TextLoader`, `PyPDFLoader`, `WebBaseLoader`, `RecursiveCharacterTextSplitter` |
| `embedding.ipynb` | Cloud & local text embeddings | `OpenAIEmbeddings` (`text-embedding-3-small`), `OllamaEmbeddings` (`nomic-embed-text`) | `embed_query()`, `embed_documents()` |
| `vector_db.ipynb` | Vector stores & similarity search | `OpenAIEmbeddings` (`text-embedding-3-small`) | `FAISS.from_documents`, `Chroma.from_documents` |
| `url_query_project.ipynb` | End-to-end web Q&A (Cloud) | `ChatOpenAI` (`gpt-5.4-mini`), `OpenAIEmbeddings` | `WebBaseLoader` + `FAISS` |
| `url_query_project_ollama.ipynb` | End-to-end web Q&A (Local) | Local Ollama LLM & Embeddings | `WebBaseLoader` + `FAISS` |

---

## 🔬 In-Depth Notebook Breakdowns

### 1. `gen_ai_apis.ipynb` — Chat Models, Prompt Templates & LCEL
- **🎯 Problem Solved**: Standardizes how you initialize LLMs, format dynamic prompts, and parse raw `AIMessage` objects into clean strings using LangChain Expression Language (LCEL).
- **🏗️ Flow**: Load `.env` & LangSmith tracing → Initialize `ChatOpenAI(model='gpt-5.4-mini')` → Build `ChatPromptTemplate` → Compose `prompt | llm | StrOutputParser()`.

### 2. `groq.ipynb` — High-Speed Inference with Groq
- **🎯 Problem Solved**: Demonstrates swapping OpenAI for ultra-fast Groq inference while keeping the exact same LangChain message interface.
- **🏗️ Flow**: Initialize `ChatGroq(model="openai/gpt-oss-20b")` → Pass `SystemMessage` + `HumanMessage` → Inspect response content.

### 3. `chat_history.ipynb` — Stateful Conversational Memory
- **🎯 Problem Solved**: LLMs are stateless by default. This notebook persists conversation turns per `session_id` so the model remembers prior context.
- **🏗️ Flow**: Define `get_session_history(session_id) -> BaseChatMessageHistory` backed by `ChatMessageHistory` → Wrap the model with `RunnableWithMessageHistory`.

### 4. `doc_loader.ipynb` — Document Loaders & Text Splitting
- **🎯 Problem Solved**: Real-world data lives in `.txt`, `.pdf`, and HTML pages. This notebook ingests all three formats into uniform LangChain `Document` objects.
- **🏗️ Flow**: Load `music_essay.txt` (`TextLoader`), `guitar.pdf` (`PyPDFLoader`), and web pages (`WebBaseLoader` + `bs4`) → Chunk with `RecursiveCharacterTextSplitter`.

### 5. `embedding.ipynb` — Cloud & Local Embeddings
- **🎯 Problem Solved**: Converts text into dense numerical vectors for semantic search, comparing cloud OpenAI embeddings with local Ollama embeddings.
- **🏗️ Flow**: Initialize `OpenAIEmbeddings(model="text-embedding-3-small")` and `OllamaEmbeddings(model='nomic-embed-text')` → Run `embed_query` and `embed_documents`.

### 6. `vector_db.ipynb` — Vector Databases (FAISS & Chroma)
- **🎯 Problem Solved**: Stores document embeddings for fast nearest-neighbor semantic retrieval.
- **🏗️ Flow**: Load & split `music_essay.txt` → Index into `FAISS.from_documents` and `Chroma.from_documents` → Run semantic similarity queries.

### 7. `url_query_project.ipynb` & `url_query_project_ollama.ipynb` — End-to-End URL Q&A
- **🎯 Problem Solved**: Combines web scraping, chunking, embedding, vector storage, and LLM synthesis into a complete mini-RAG pipeline (cloud OpenAI version vs. local Ollama version).

---

## 🧩 Key Code Patterns & Snippets

### 1. LCEL Chain Composition
```python
chain = prompt | llm | StrOutputParser()
result = chain.invoke({"topic": "Agentic AI"})
```

### 2. Session-Based Chat History
```python
def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

with_message_history = RunnableWithMessageHistory(llm, get_session_history)
```

### 3. Chunking & Vector Indexing
```python
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents(raw_docs)
db = FAISS.from_documents(docs, embedding=embeddings)
```

---

## 💡 Recommended Study Sequence

1. **Start with [gen_ai_apis.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langchain/gen_ai_apis.ipynb)** and **[groq.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langchain/groq.ipynb)** to master LCEL and model providers.
2. **Add memory in [chat_history.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langchain/chat_history.ipynb)** to build multi-turn conversations.
3. **Learn the data pipeline** in **[doc_loader.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langchain/doc_loader.ipynb)** → **[embedding.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langchain/embedding.ipynb)** → **[vector_db.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langchain/vector_db.ipynb)**.
4. **Build the full mini-RAG** in **[url_query_project.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langchain/url_query_project.ipynb)** and **[url_query_project_ollama.ipynb](file:///C:/Users/91977/Desktop/coding/agentic-AI/langchain/url_query_project_ollama.ipynb)**.
