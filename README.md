# 🎓 Campus Mentor — Agentic AI College Assistant

<p>
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-Agent%20Orchestration-3b4cca">
  <img alt="RAG" src="https://img.shields.io/badge/Architecture-Conditional%20RAG-0f9d8a">
  <img alt="Groq" src="https://img.shields.io/badge/LLM-Groq%20%2B%20OpenAI-f5a524">
  <img alt="FAISS" src="https://img.shields.io/badge/Vector%20Store-FAISS-e5566d">
  <img alt="Streamlit" src="https://img.shields.io/badge/UI-Streamlit-ff4b4b">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-17233f">
</p>

**Campus Mentor** is an agentic, retrieval-augmented college assistant. A student
picks their programme (BCA / BBA / B.Com (H)) and asks anything about attendance,
exams, grading, fees, or general study advice. An **LLM router** classifies each
question and dispatches it down the correct branch — retrieving grounded answers
from official PDFs (Academic Handbook, Fee Structure) via RAG, or answering
general queries directly from the model's own knowledge.

The repository is also a **catalogue of LangGraph agent design patterns**: the
main app (`app.py`) is the production deliverable, while the sibling scripts each
isolate a foundational agentic concept (sequential pipelines, tool loops,
human-in-the-loop, parallel reducers, and state modelling).

---

## 📑 Table of Contents

- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Repository Layout](#-repository-layout)
- [System Architecture](#-system-architecture)
- [Core Workflow — Conditional RAG](#-core-workflow--conditional-rag)
- [Agent Pattern Gallery](#-agent-pattern-gallery)
- [The RAG Pipeline in Detail](#-the-rag-pipeline-in-detail)
- [State Design](#-state-design)
- [Getting Started](#-getting-started)
- [Configuration](#-configuration)
- [Running the App](#-running-the-app)
- [How a Request Flows End-to-End](#-how-a-request-flows-end-to-end)
- [Design Decisions & Trade-offs](#-design-decisions--trade-offs)
- [Troubleshooting](#-troubleshooting)

---

## ✨ Key Features

- **Intent-based routing** — a classifier node sends each query down an
  *academic*, *fee*, or *general* path using conditional edges.
- **Grounded, per-document RAG** — two independent FAISS retrievers (Academic
  Handbook and Fee Structure) so context never bleeds across domains.
- **Programme personalization** — the generation prompt injects the student's
  programme (BCA / BBA / B.Com (H)) and nudges the model to highlight the
  figures relevant to them.
- **Graceful fallback** — greetings and general study questions skip retrieval
  entirely and are answered from model knowledge.
- **Conversation memory** — LangGraph `add_messages` reducer accumulates the
  human/AI turns across the session.
- **Polished Streamlit UX** — notebook-themed UI, suggested-question cards,
  per-category badges, live counters, typewriter streaming, and a sidebar
  source panel.
- **Pattern playground** — standalone scripts demonstrating sequential,
  iterative-with-tools, human-in-the-loop, and parallel-agentic workflows.

---

## 🧱 Tech Stack

| Layer | Technology | Role |
|-------|-----------|------|
| Orchestration | **LangGraph** | Stateful graph of nodes + edges (the "agent brain") |
| LLMs | **Groq (ChatGroq)**, **OpenAI (ChatOpenAI)** | Classification & answer generation |
| Embeddings | **HuggingFace `sentence-transformers/all-MiniLM-L6-v2`** | Turn PDF chunks into vectors |
| Vector store | **FAISS** | Fast similarity search over document chunks |
| Ingestion | **PyPDFLoader**, **RecursiveCharacterTextSplitter** | Load & chunk the source PDFs |
| Web search | **Tavily** | Live context for the iterative-tools agent |
| Persistence | **MemorySaver** checkpointer | Pauses/resumes human-in-the-loop graphs |
| UI | **Streamlit** | Chat interface, sidebar, theming |
| Config | **python-dotenv** | Loads keys & model choice from `.env` |

---

## 📂 Repository Layout

```
Campus-Mentor/
├── app.py                 # ⭐ Production Streamlit app (conditional RAG agent)
├── conditional_RAG.py     # CLI version of the conditional-RAG router pattern
├── sequential_base.py     # Pattern: sequential pipeline (editor → scriptwriter → translator)
├── iterative_tools.py     # Pattern: writer ⇄ reviewer loop with Tavily tool use
├── humanintheloop.py      # Pattern: interrupt-based human review + checkpointer resume
├── parallel_reducers.py   # Pattern: parallel fan-out branches merged by a custom reducer
├── states.py              # Reference: 4 ways to declare LangGraph state
├── academics_handbook.pdf # Source corpus → academic retriever
├── fee_structure.pdf      # Source corpus → fee retriever
├── requirements.txt       # Python dependencies
├── .env                   # (git-ignored) API keys + model config
└── .gitignore             # Excludes .env, .venv, caches, logs
```

---

## 🏗️ System Architecture

At a high level the system separates an **ingestion layer** (offline, cached), a
**graph/agent layer** (routing + retrieval + generation), and a **presentation
layer** (Streamlit).

```mermaid
flowchart TB
    subgraph ING["📚 Ingestion Layer (cached once at startup)"]
        PDF1["academics_handbook.pdf"]
        PDF2["fee_structure.pdf"]
        PDF1 --> LOAD["PyPDFLoader"]
        PDF2 --> LOAD
        LOAD --> SPLIT["RecursiveCharacterTextSplitter<br/>chunk=800, overlap=100"]
        SPLIT --> EMB["all-MiniLM-L6-v2 Embeddings"]
        EMB --> FAISS1["FAISS → Academic Retriever (k=4)"]
        EMB --> FAISS2["FAISS → Fee Retriever (k=4)"]
    end

    subgraph AGENT["🧠 Agent Layer — LangGraph StateGraph"]
        CLS["Classifier Node<br/>(LLM intent routing)"]
        A["Academic RAG Node"]
        F["Fee RAG Node"]
        G["General Node<br/>(no retrieval)"]
        R["Response Node<br/>(LLM generation + personalization)"]
    end

    subgraph UI["🎨 Presentation Layer — Streamlit"]
        IN["Chat input / suggestion cards"]
        OUT["Answer + category badge<br/>typewriter reveal"]
        SIDE["Sidebar: programme, counters, sources"]
    end

    MODEL["LLM Providers<br/>Groq / OpenAI"]

    IN --> CLS
    CLS -->|academic| A
    CLS -->|fee| F
    CLS -->|general| G
    FAISS1 -.retrieval.-> A
    FAISS2 -.retrieval.-> F
    A --> R
    F --> R
    G --> R
    R --> OUT
    MODEL -.invoke.-> CLS
    MODEL -.invoke.-> R
    SIDE -.programme context.-> R
```

---

## 🔄 Core Workflow — Conditional RAG

The heart of `app.py` is a **conditional-routing graph**: one entry, a classifier,
three mutually-exclusive branches, and a shared response node.

```mermaid
stateDiagram-v2
    [*] --> Classifier
    Classifier --> AcademicRAG: query_type = academic
    Classifier --> FeeRAG: query_type = fee
    Classifier --> General: query_type = general

    AcademicRAG --> Response: retrieved_context
    FeeRAG --> Response: retrieved_context
    General --> Response: NO_RETRIEVAL_NEEDED

    Response --> [*]: ai message
```

**Node responsibilities**

| Node | Input | Output | Uses LLM? |
|------|-------|--------|-----------|
| `classifier_node` | latest human message | `query_type` ∈ {academic, fee, general} | ✅ yes |
| `academic_rag_node` | query | `retrieved_context` from handbook | ❌ (retriever) |
| `fee_rag_node` | query | `retrieved_context` from fee PDF | ❌ (retriever) |
| `general_node` | — | sentinel `NO_RETRIEVAL_NEEDED` | ❌ |
| `response_node` | query + context + programme | final AI answer | ✅ yes |
| `route_query` | `query_type` | picks next node (conditional edge) | ❌ |

The classifier is deliberately defensive: whatever the model returns is
normalized with substring matching (`"academic" in ...`) so a chatty response
still routes correctly.

---

## 🧩 Agent Pattern Gallery

Beyond the flagship app, each script isolates a **reusable LangGraph pattern**.
Together they form a small curriculum on agentic orchestration.

### 1. Sequential Pipeline — `sequential_base.py`
A straight chain where each stage consumes the previous stage's output.

```mermaid
flowchart LR
    S([START]) --> E["Editor<br/>grammar / tone cleanup"]
    E --> W["Scriptwriter<br/>punchy video-script voice"]
    W --> T["Translator<br/>natural Hinglish"]
    T --> X([END])
```
> Demonstrates linear data transformation across a shared `pipelinestate`.

### 2. Iterative Loop + Tools — `iterative_tools.py`
A **writer ⇄ reviewer** self-critique loop, where the writer may call the
**Tavily** search tool for fresh facts. It repeats until approved or up to 3
attempts.

```mermaid
flowchart TB
    S([START]) --> WR["Writer (ChatOpenAI + Tavily tools)"]
    WR -->|tool_calls?| TW{"has tool_calls"}
    TW -->|yes| TOOLS["ToolNode (Tavily search)"]
    TW -->|no| EX["Extract Draft"]
    TOOLS --> RV["Reviewer (ChatGroq, strict)"]
    EX --> RV
    RV --> DEC{"approved or attempts ≥ 3?"}
    DEC -->|no, loop| WR
    DEC -->|yes| X([END])
```
> Demonstrates ReAct-style tool use and an autonomous quality loop.

### 3. Human-in-the-Loop — `humanintheloop.py`
The graph **pauses** via `interrupt()` and waits for a human verdict, then
**resumes** with `Command(resume=...)`. A `MemorySaver` checkpointer preserves
state across the pause, keyed by `thread_id`.

```mermaid
sequenceDiagram
    participant U as Human
    participant G as LangGraph (MemorySaver)
    participant W as Writer Node
    U->>G: topic
    G->>W: draft post
    W-->>G: draft
    G-->>U: interrupt(draft) — approve or feedback?
    U->>G: Command(resume="feedback")
    G->>W: rewrite with feedback
    Note over G,W: loops until approved or max 3 attempts
    G-->>U: final approved post
```
> Demonstrates durable, interruptible workflows with human oversight.

### 4. Parallel Fan-out + Reducers — `parallel_reducers.py`
Three analyzers run **concurrently** from `START` and each writes into the *same*
state key (`safety_scores`). A custom reducer (`merge_score_dicts`) merges their
sub-dictionaries instead of overwriting.

```mermaid
flowchart LR
    S([START]) --> T["Toxicity branch"]
    S --> C["Copyright branch"]
    S --> K["Cultural branch"]
    T --> M["merge_score_dicts reducer<br/>(safety_scores)"]
    C --> M
    K --> M
    M --> X([END])
```
> Demonstrates concurrent branching and conflict-free state merging.

### 5. State Modelling Reference — `states.py`
Shows four ways to define graph state: `TypedDict` (most common), **Pydantic**
(runtime validation), Python `dataclass`, and LangGraph's `MessagesState`
(pre-wired `add_messages` reducer).

---

## 🔍 The RAG Pipeline in Detail

```mermaid
flowchart LR
    A["Raw PDF"] --> B["Load (PyPDFLoader)"]
    B --> C["Split (Recursive, 800/100)"]
    C --> D["Embed (MiniLM-L6-v2)"]
    D --> E["Index (FAISS)"]
    Q["User query"] --> F["Embed query"]
    E --> G["Similarity search top-k=4"]
    F --> G
    G --> H["Concatenate chunks → context"]
    H --> I["LLM answer w/ context + programme"]
```

- **Chunking:** `chunk_size=800`, `chunk_overlap=100` — overlap preserves context
  across boundaries so rules split mid-sentence still retrieve well.
- **Two isolated stores:** academic and fee corpora are indexed separately, so a
  fee question can't accidentally pull handbook text and vice-versa.
- **Top-k = 4:** balances recall against prompt size.

---

## 🧠 State Design

The main graph shares a single typed state that every node reads and mutates:

```python
class State(TypedDict):
    programme: str                              # student's course (context for generation)
    messages: Annotated[list, add_messages]     # conversation history (append reducer)
    query_type: str                             # classifier's routing decision
    retrieved_context: str                      # RAG chunks fed to the response node
```

`add_messages` is a **reducer**: nodes return new messages and LangGraph appends
them rather than replacing the list — the mechanism that enables multi-turn
memory across a session.

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.10+**
- API keys: **Groq**, **OpenAI**, and **Tavily**
- Two source PDFs present in the project root:
  `academics_handbook.pdf`, `fee_structure.pdf`

### 1. Clone
```bash
git clone https://github.com/GiteshRao/Campus-Mentor.git
cd Campus-Mentor
```

### 2. Create & activate a virtual environment
```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt

# Also required for the UI and a few patterns not listed in requirements.txt:
pip install streamlit langchain-openai langchain-tavily
```

### 4. Configure environment
Create a `.env` file in the project root:
```dotenv
GROQ_API_KEY=your_groq_key
OPENAI_API_KEY=your_openai_key
TAVILY_API_KEY=your_tavily_key

# Optional — override the default Groq model if your tier lacks access:
GROQ_MODEL=openai/gpt-oss-120b
```
> `.env` is git-ignored — your secrets are never pushed.

---

## ⚙️ Configuration

| Variable | Used by | Purpose |
|----------|---------|---------|
| `GROQ_API_KEY` | `app.py`, `conditional_RAG.py`, `sequential_base.py`, `parallel_reducers.py` | Auth for ChatGroq |
| `OPENAI_API_KEY` | `humanintheloop.py`, `iterative_tools.py` | Auth for ChatOpenAI |
| `TAVILY_API_KEY` | `iterative_tools.py` | Web search tool |
| `GROQ_MODEL` | `app.py`, `conditional_RAG.py` | Optional model override (default `openai/gpt-oss-120b`) |

Models used:
- **Classifier / response (app):** Groq via `GROQ_MODEL` (temperature `0.4`)
- **Writer agent:** `gpt-4o-mini` (temperature `0.7`)
- **Reviewer agent:** `llama-3.3-70b-versatile` (temperature `0.2`)

---

## ▶️ Running the App

```bash
# Interactive Streamlit UI (flagship)
streamlit run app.py

# Command-line versions of each pattern
python conditional_RAG.py     # conditional RAG router in the terminal
python sequential_base.py     # editor → scriptwriter → translator pipeline
python iterative_tools.py     # self-reviewing writer with web search
python humanintheloop.py      # draft + human approval loop
python parallel_reducers.py   # parallel content-safety analyzer
```

`app.py` opens in your browser. Pick a programme, then either type a question or
click a suggested card.

---

## 🧭 How a Request Flows End-to-End

```mermaid
sequenceDiagram
    participant U as Student
    participant UI as Streamlit
    participant G as LangGraph
    participant L as LLM
    participant V as FAISS Retriever

    U->>UI: "What's my tuition fee?"
    UI->>G: invoke({programme, messages})
    G->>L: classify query
    L-->>G: "fee"
    G->>V: fee_rag(query)
    V-->>G: top-4 chunks
    G->>L: respond(context, programme)
    L-->>G: personalized answer
    G-->>UI: final message + query_type
    UI-->>U: 💰 FEE badge + typewriter answer
```

1. Streamlit appends the human turn and invokes the compiled graph.
2. `classifier_node` asks the LLM to label the intent.
3. `route_query` selects the matching branch (conditional edge).
4. The chosen RAG node retrieves context, or `general_node` sets the sentinel.
5. `response_node` generates a grounded, programme-aware answer.
6. The UI renders a category badge, streams the reply, and updates counters.

---

## 🎯 Design Decisions & Trade-offs

- **Separate retrievers over one combined store** — prevents cross-domain context
  contamination and keeps top-k relevant, at the cost of building two indexes.
- **LLM-based classification instead of keyword rules** — robust to phrasing and
  synonyms; slightly slower and requires a model call per message. Mitigated with
  substring normalization of the verdict.
- **`@st.cache_resource` on PDF indexing & graph build** — FAISS indexes and the
  compiled graph are heavy; caching ensures they load once, not per rerun.
- **General path bypasses retrieval** — avoids forcing irrelevant context into
  greetings/study-advice, reducing hallucination and latency.
- **Pattern scripts kept separate from the app** — the app is production, the
  siblings are teaching artifacts, so neither pollutes the other.

---

## 🛠️ Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `ModuleNotFoundError` | Run without the venv activated / deps missing | Activate `.venv`; `pip install -r requirements.txt` (+ Streamlit, langchain-openai, langchain-tavily) |
| `model ... not found` / access error on Groq | Your Groq tier lacks the default model | Set `GROQ_MODEL` in `.env` to an available model |
| Missing/incorrect API key errors | `.env` absent or wrong variable names | Confirm the exact keys in the Configuration table |
| Retriever returns empty / PDF not found | PDFs not in the project root | Ensure `academics_handbook.pdf` & `fee_structure.pdf` sit next to `app.py` |
| First run very slow | Embedding model + FAISS building indexes | Expected once — cached via `st.cache_resource` afterwards |
| `humanintheloop.py` errors on resume | Checkpointer requires a `thread_id` | Already configured (`linkedin_session_1`) — keep the same thread per session |

---

<p align="center">Built as an exploration of <b>LangGraph agentic patterns</b> — routing, retrieval, tools,<br/>memory, human-in-the-loop, and parallel reducers — wrapped in a friendly college assistant. 🎓</p>
