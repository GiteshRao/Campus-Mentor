import json
import os
import time

import streamlit as st
import streamlit.components.v1 as components
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(
    page_title="College Assistant · Study Companion",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------
# Step 1 - Building the RAG retrievers (cached so it runs only once)
# ----------------------------
@st.cache_resource(show_spinner="Opening your textbooks...")
def load_resources():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    def build_retriver(pdf_path: str):
        loader = PyPDFLoader(pdf_path)
        document = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        chunks = splitter.split_documents(document)
        vectorstore = FAISS.from_documents(chunks, embeddings)
        return vectorstore.as_retriever(search_kwargs={"k": 4})

    acedemic_retriever = build_retriver("academics_handbook.pdf")
    fee_retriever = build_retriver("fee_structure.pdf")

    # Model can be overridden via GROQ_MODEL in .env if your account
    # does not have access to the default.
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    llm = ChatGroq(model=model_name, temperature=0.4)

    return acedemic_retriever, fee_retriever, llm


acedemic_retriever, fee_retriever, llm = load_resources()


# ----------------------------
# Step 2 - State
# ----------------------------
class State(TypedDict):
    programme: str
    messages: Annotated[list, add_messages]
    query_type: str
    retrieved_context: str


# ----------------------------
# Step 3 - Nodes generation
# ----------------------------
def classifier_node(state: State) -> dict:
    """Look at the latest user message and decide which path to take."""

    last_message = state['messages'][-1].content

    prompt = (
        "Classify the following student query into exactly one category: "
        "'academic', 'fee', or 'general'.\n\n"
        "Use 'academic' for questions about attendance, exams, grading, credits, "
        "promotion, course structure, summer training, or degree requirements.\n"
        "Use 'fee' for questions about tuition, payment, refund, late charges, "
        "scholarships, or any money-related topic.\n"
        "Use 'general' for greetings, casual talk, or anything not related to "
        "the college rules or fee.\n\n"
        f"Query: {last_message}\n\n"
        "Return only one word: academic, fee, or general."
    )

    response = llm.invoke(prompt)
    category = response.content.strip().lower()

    if "academic" in category:
        category = "academic"
    elif "fee" in category:
        category = "fee"
    else:
        category = "general"

    return {"query_type": category}


def academic_rag_node(state: State) -> dict:
    """Retrieves relevant chunks from the academics handbook."""
    query = state["messages"][-1].content
    docs = acedemic_retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"retrieved_context": context}


def fee_rag_node(state: State) -> dict:
    """Retrieves relevant chunks from the fee structure PDF."""
    query = state["messages"][-1].content
    docs = fee_retriever.invoke(query)
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"retrieved_context": context}


def general_node(state: State) -> dict:
    """Answers directly using the LLM's own knowledge, no retrieval needed."""
    return {"retrieved_context": "NO_RETRIEVAL_NEEDED"}


def response_node(state: State) -> dict:
    """Generates the final answer, personalized using the student's programme."""
    query = state["messages"][-1].content
    programme = state.get("programme", "Unknown")
    context = state["retrieved_context"]

    if context == "NO_RETRIEVAL_NEEDED":
        prompt = (
            f"You are a friendly college assistant talking to a {programme} student. "
            f"Answer this question using your own general knowledge:\n\n{query}"
        )
    else:
        prompt = (
            f"You are a college assistant helping a {programme} student. "
            f"Use the following context from the official college documents to answer "
            f"the question accurately. If the context mentions specific figures for "
            f"different programmes, highlight the one relevant to {programme} if possible.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Give a clear, friendly, and precise answer."
        )

    response = llm.invoke(prompt)
    return {"messages": [("ai", response.content.strip())]}


# ----------------------------
# Step 4 - router function
# ----------------------------
def route_query(state: State):
    if state['query_type'] == 'academic':
        return "academic_rag"
    elif state['query_type'] == "fee":
        return "fee_rag"
    else:
        return "general"


# ----------------------------
# Step 5 - Building the graph (cached)
# ----------------------------
@st.cache_resource(show_spinner=False)
def build_graph():
    graph = StateGraph(State)

    graph.add_node("classifier", classifier_node)
    graph.add_node("academic_rag", academic_rag_node)
    graph.add_node("fee_rag", fee_rag_node)
    graph.add_node("general", general_node)
    graph.add_node("response", response_node)

    graph.add_edge(START, "classifier")

    graph.add_conditional_edges("classifier", route_query)

    graph.add_edge("academic_rag", "response")
    graph.add_edge("fee_rag", "response")
    graph.add_edge("general", "response")

    graph.add_edge("response", END)

    return graph.compile()


app = build_graph()

# ----------------------------
# Step 6 - Streamlit UI
# ----------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,700;0,9..144,800;1,9..144,500&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Caveat:wght@500;700&display=swap');

:root {
    --paper: #fbf7ee;
    --paper-2: #f4eddc;
    --ink: #17233f;
    --ink-soft: #4b5878;
    --indigo: #3b4cca;
    --indigo-dark: #27338f;
    --teal: #0f9d8a;
    --amber: #f5a524;
    --rose: #e5566d;
    --hl: #ffe27a;
    --card: #ffffff;
    --line: rgba(23,35,63,.10);
    --sy: 0;
}

html, body, [class*="css"], .stApp, .stMarkdown, p, li, label, span, div {
    font-family: 'Plus Jakarta Sans', sans-serif;
}
html { scroll-behavior: smooth; }

/* ── Notebook paper background ── */
.stApp {
    background-color: var(--paper);
    background-image:
        linear-gradient(90deg, transparent 78px, rgba(229,86,109,.35) 78px, rgba(229,86,109,.35) 80px, transparent 80px),
        repeating-linear-gradient(transparent 0, transparent 31px, rgba(59,76,202,.09) 31px, rgba(59,76,202,.09) 32px);
    color: var(--ink);
}
[data-testid="stAppViewContainer"] .stMarkdown, .stApp p, .stApp li { color: var(--ink); }

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.2rem 2.5rem 9rem; max-width: 960px; position: relative; z-index: 2; }

/* ── Floating study doodles ── */
.doodles { position: fixed; inset: 0; z-index: 0; pointer-events: none; overflow: hidden; }
.doodle { position: absolute; font-size: 2.2rem; opacity: .22; will-change: transform; filter: saturate(1.2); }
.d1 { left: 8%;  top: 14%; transform: translateY(calc(var(--sy) * -0.12px)) rotate(-12deg); animation: bob 7s ease-in-out infinite; }
.d2 { right: 7%; top: 22%; transform: translateY(calc(var(--sy) * -0.2px)) rotate(14deg);  animation: bob 9s ease-in-out infinite reverse; }
.d3 { left: 5%;  top: 58%; transform: translateY(calc(var(--sy) * -0.08px)) rotate(8deg);  animation: bob 8s ease-in-out infinite; }
.d4 { right: 10%; top: 70%; transform: translateY(calc(var(--sy) * -0.16px)) rotate(-8deg); animation: bob 10s ease-in-out infinite; }
.d5 { left: 44%; top: 8%;  transform: translateY(calc(var(--sy) * -0.1px)); animation: bob 11s ease-in-out infinite reverse; }
@keyframes bob { 50% { margin-top: -18px; } }

/* ── Progress bar + reveal ── */
#cm-progress { position: fixed; top: 0; left: 0; height: 4px; width: 0; z-index: 9999;
    background: linear-gradient(90deg, var(--indigo), var(--teal), var(--amber)); }
.rv { opacity: 0; transform: translateY(32px); transition: opacity .7s cubic-bezier(.2,.7,.2,1), transform .7s cubic-bezier(.2,.7,.2,1); }
.rv.rv-in { opacity: 1; transform: none; }

/* ── Hero ── */
.hero { text-align: center; padding: 2.2rem 0 1.4rem; }
.hero-tag {
    display: inline-flex; align-items: center; gap: .5rem; padding: .4rem 1rem;
    font-family: 'Caveat', cursive; font-size: 1.25rem; font-weight: 700; color: var(--indigo-dark);
    background: var(--hl); border-radius: 6px; transform: rotate(-2deg); box-shadow: 3px 3px 0 rgba(23,35,63,.15);
    margin-bottom: 1.3rem;
}
.hero h1 {
    font-family: 'Fraunces', serif; font-weight: 800; letter-spacing: -.03em; line-height: 1.02;
    font-size: clamp(2.6rem, 6.5vw, 4.6rem); color: var(--ink); margin: 0 0 1rem;
}
.hero h1 .mark { background: linear-gradient(transparent 62%, var(--hl) 62%, var(--hl) 92%, transparent 92%); padding: 0 .15em; }
.hero h1 em { color: var(--indigo); font-style: italic; font-weight: 500; }
.hero-sub { font-size: 1.08rem; color: var(--ink-soft); max-width: 560px; margin: 0 auto; line-height: 1.7; }

.chips { display: flex; flex-wrap: wrap; gap: .6rem; justify-content: center; margin-top: 1.5rem; }
.chip { display: inline-flex; align-items: center; gap: .45rem; padding: .45rem .95rem; border-radius: 100px; background: var(--card);
    border: 1px solid var(--line); font-size: .82rem; font-weight: 600; color: var(--ink); box-shadow: 0 2px 8px rgba(23,35,63,.06); }
.chip b { color: var(--indigo); }

.divider-note { text-align: center; font-family: 'Caveat', cursive; font-size: 1.4rem; color: var(--ink-soft); margin: 1.8rem 0 1rem; }
.divider-note::before, .divider-note::after { content: ''; display: inline-block; width: 60px; height: 2px; background: var(--line); vertical-align: middle; margin: 0 .8rem; }

/* ── Subject cards (suggested questions) ── */
[class*="st-key-qcard_"] {
    background: var(--card); border: 1px solid var(--line); border-radius: 20px; padding: 1.2rem 1.1rem 1rem;
    box-shadow: 0 10px 30px rgba(23,35,63,.07); position: relative; overflow: hidden;
    transition: transform .35s cubic-bezier(.2,.7,.2,1), box-shadow .35s;
}
[class*="st-key-qcard_"]:hover { transform: translateY(-6px) rotate(-.4deg); box-shadow: 0 20px 44px rgba(23,35,63,.14); }
[class*="st-key-qcard_"]::before { content: ''; position: absolute; left: 0; right: 0; top: 0; height: 5px; }
.st-key-qcard_academic::before { background: var(--indigo); }
.st-key-qcard_fee::before { background: var(--amber); }
.st-key-qcard_general::before { background: var(--teal); }
.qc-icon { font-size: 1.9rem; }
.qc-title { font-family: 'Fraunces', serif; font-weight: 700; font-size: 1.25rem; color: var(--ink); margin: .2rem 0 .1rem; }
.qc-sub { font-size: .8rem; color: var(--ink-soft); margin-bottom: .8rem; }

/* ── Buttons ── */
.stButton > button {
    border-radius: 12px !important; font-family: 'Plus Jakarta Sans' !important; font-weight: 600 !important;
    transition: all .25s cubic-bezier(.2,.7,.2,1) !important;
}
.stButton > button[kind="secondary"], .stButton > button[data-testid="stBaseButton-secondary"] {
    background: var(--paper) !important; color: var(--ink) !important; border: 1px dashed rgba(23,35,63,.28) !important;
    font-size: .8rem !important; text-align: left !important; padding: .55rem .8rem !important; line-height: 1.35 !important;
}
.stButton > button[kind="secondary"]:hover, .stButton > button[data-testid="stBaseButton-secondary"]:hover {
    background: var(--hl) !important; border: 1px solid var(--ink) !important; color: var(--ink) !important; transform: translateX(4px) !important;
}

/* ── Chat messages ── */
@keyframes popin { from { opacity: 0; transform: translateY(18px) scale(.98); } to { opacity: 1; transform: none; } }
[data-testid="stChatMessage"] {
    background: var(--card) !important; border: 1px solid var(--line); border-radius: 18px !important;
    padding: 1.1rem 1.3rem !important; margin-bottom: 1rem; box-shadow: 0 6px 22px rgba(23,35,63,.06);
    animation: popin .5s cubic-bezier(.2,.7,.2,1) both; color: var(--ink) !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, #eef0ff, #e6e9ff) !important; border-color: rgba(59,76,202,.25);
    margin-left: 12%;
}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li, [data-testid="stChatMessage"] span { color: var(--ink); line-height: 1.75; font-size: .98rem; }
[data-testid="stChatMessage"] strong { background: linear-gradient(transparent 60%, rgba(255,226,122,.75) 60%); color: var(--ink); }
[data-testid="stChatMessage"] table { border-collapse: collapse; }
[data-testid="stChatMessage"] th { background: var(--paper-2); color: var(--ink); }
[data-testid="stChatMessage"] td, [data-testid="stChatMessage"] th { border: 1px solid var(--line); padding: .4rem .7rem; }
[data-testid="stChatMessage"] code { background: var(--paper-2); color: var(--indigo-dark); }

.query-badge { display: inline-flex; align-items: center; gap: .35rem; padding: .22rem .75rem; border-radius: 100px; font-size: .68rem; font-weight: 700;
    letter-spacing: .08em; margin-bottom: .5rem; }
.badge-academic { background: #e8ebff; color: var(--indigo-dark); border: 1px solid rgba(59,76,202,.3); }
.badge-fee { background: #fff1d6; color: #9a5b00; border: 1px solid rgba(245,165,36,.5); }
.badge-general { background: #dcf5f0; color: #0a6b5e; border: 1px solid rgba(15,157,138,.4); }

/* ── Chat input ── */
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: transparent !important; }
[data-testid="stBottom"]::before { content: ''; position: absolute; inset: -30px 0 0; background: linear-gradient(transparent, var(--paper) 55%); pointer-events: none; z-index: -1; }
[data-testid="stChatInput"] {
    background: var(--card) !important; border: 2px solid var(--ink) !important; border-radius: 18px !important;
    box-shadow: 5px 5px 0 var(--ink); transition: all .2s;
}
[data-testid="stChatInput"]:focus-within { transform: translate(-2px, -2px); box-shadow: 7px 7px 0 var(--indigo); border-color: var(--indigo) !important; }
[data-testid="stChatInput"] textarea { color: var(--ink) !important; font-family: 'Plus Jakarta Sans' !important; }
[data-testid="stChatInput"] textarea::placeholder { color: #8a93ad !important; }
[data-testid="stChatInput"] button { background: var(--indigo) !important; color: #fff !important; border-radius: 12px !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] { background: var(--ink) !important; border-right: 4px solid var(--hl); }
[data-testid="stSidebar"] * { color: #e9ecf7; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-family: 'Fraunces', serif !important; color: #fff !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12); }
[data-testid="stSidebar"] [data-baseweb="select"] > div { background: rgba(255,255,255,.08) !important; border: 1px solid rgba(255,255,255,.25) !important; border-radius: 12px !important; }
[data-testid="stSidebar"] .stButton > button { background: var(--hl) !important; color: var(--ink) !important; border: none !important; font-weight: 700 !important; }
[data-testid="stSidebar"] .stButton > button:hover { transform: translateY(-2px) !important; box-shadow: 0 8px 20px rgba(0,0,0,.35) !important; }
.side-brand { font-family: 'Fraunces', serif; font-weight: 800; font-size: 1.5rem; color: #fff; margin-bottom: .2rem; }
.side-brand span { color: var(--hl); }
.side-sub { font-family: 'Caveat', cursive; font-size: 1.15rem; color: #aab3d6; margin-bottom: 1rem; }
.stat-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: .5rem; margin: .4rem 0 1rem; }
.stat-box { background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.12); border-radius: 12px; padding: .6rem .3rem; text-align: center; }
.stat-box b { display: block; font-family: 'Fraunces', serif; font-size: 1.4rem; color: var(--hl); }
.stat-box span { font-size: .62rem; letter-spacing: .08em; text-transform: uppercase; color: #aab3d6; }
.src { display: flex; align-items: center; gap: .6rem; padding: .55rem .7rem; border-radius: 10px; background: rgba(255,255,255,.06); margin-bottom: .45rem; font-size: .82rem; }
.tip { margin-top: 1rem; padding: .9rem 1rem; border-radius: 14px; background: var(--hl); color: var(--ink) !important; transform: rotate(-1.2deg); box-shadow: 4px 4px 0 rgba(0,0,0,.25); }
.tip * { color: var(--ink) !important; }
.tip .tip-h { font-family: 'Caveat', cursive; font-size: 1.2rem; font-weight: 700; }
.tip p { font-size: .8rem; margin: .2rem 0 0; line-height: 1.5; }

.stSpinner > div { color: var(--indigo) !important; }
::-webkit-scrollbar { width: 10px; } ::-webkit-scrollbar-track { background: var(--paper-2); }
::-webkit-scrollbar-thumb { background: var(--indigo); border-radius: 10px; border: 2px solid var(--paper-2); }

@media (max-width: 800px) {
    .block-container { padding: 1rem 1rem 8rem; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { margin-left: 0; }
    .stApp { background-image: repeating-linear-gradient(transparent 0, transparent 31px, rgba(59,76,202,.09) 31px, rgba(59,76,202,.09) 32px); }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } .rv { opacity: 1; transform: none; } }
</style>
<div class="doodles">
    <div class="doodle d1">📚</div><div class="doodle d2">✏️</div><div class="doodle d3">🧪</div>
    <div class="doodle d4">📐</div><div class="doodle d5">💡</div>
</div>
"""
st.markdown(CSS, unsafe_allow_html=True)

PARENT_JS = r"""
(function () {
  if (window.__cmInit) return; window.__cmInit = true;
  var doc = document;
  var bar = doc.createElement('div'); bar.id = 'cm-progress'; doc.body.appendChild(bar);
  doc.addEventListener('scroll', function (e) {
    var t = e.target === doc ? doc.documentElement : e.target;
    if (!t || t.scrollHeight === undefined) return;
    var max = t.scrollHeight - t.clientHeight; if (max < 40) return;
    bar.style.width = Math.min(100, (t.scrollTop / max) * 100) + '%';
    doc.documentElement.style.setProperty('--sy', t.scrollTop);
  }, true);
  var io = new IntersectionObserver(function (es) {
    es.forEach(function (en) { if (en.isIntersecting) { en.target.classList.add('rv-in'); io.unobserve(en.target); } });
  }, { threshold: 0.1 });
  function scan() {
    doc.querySelectorAll('.hero > *, .divider-note, [class*="st-key-qcard_"]').forEach(function (el, i) {
      if (el.__rv) return; el.__rv = 1; el.classList.add('rv');
      el.style.transitionDelay = ((i % 4) * 0.1) + 's'; io.observe(el);
    });
  }
  scan(); new MutationObserver(scan).observe(doc.body, { childList: true, subtree: true });
})();
"""
components.html(f"""
<script>
(function() {{
  try {{
    var pd = window.parent.document;
    if (pd.getElementById('cm-script')) return;
    var s = pd.createElement('script'); s.id = 'cm-script';
    s.textContent = {json.dumps(PARENT_JS)};
    pd.body.appendChild(s);
  }} catch (e) {{}}
}})();
</script>
""", height=0)

TIPS = [
    "Review your notes within 24 hours — it can double what you remember.",
    "Study in 25-minute focus blocks, then take a 5-minute break.",
    "Explain a topic out loud as if teaching a friend. Gaps show up fast.",
    "Check attendance rules early so you never get caught short before exams.",
    "Pay fees before the deadline to avoid late charges.",
]

SUGGESTIONS = {
    "academic": ("📘", "Academics", "Handbook · rules & exams",
                 ["What is the minimum attendance required to sit exams?", "How does the grading system work?"]),
    "fee": ("💰", "Fees", "Fee structure · payments",
            ["What is the tuition fee for my programme?", "What are the late payment charges?"]),
    "general": ("💡", "Study help", "General knowledge",
                ["Give me tips to study effectively for exams", "How do I manage my time during exams?"]),
}

BADGE_ICON = {"academic": "📘", "fee": "💰", "general": "💡"}


def ask(question: str):
    st.session_state.pending = question


# --- Session state init ---
if "messages" not in st.session_state:
    st.session_state.messages = []  # for display: list of {"role", "content", "query_type"}
if "lc_messages" not in st.session_state:
    st.session_state.lc_messages = []  # actual langgraph message history (human/ai tuples)
if "counts" not in st.session_state:
    st.session_state.counts = {"academic": 0, "fee": 0, "general": 0}

# --- Sidebar ---
with st.sidebar:
    st.markdown('<div class="side-brand">🎓 Campus<span>Mentor</span></div>'
                '<div class="side-sub">your study companion</div>', unsafe_allow_html=True)

    programme_map = {
        "BCA": "BCA",
        "BBA": "BBA",
        "B.Com (H)": "B.Com (H)",
    }

    student_programme = st.selectbox(
        "Select your programme",
        options=list(programme_map.keys()),
        index=0,
    )

    c = st.session_state.counts
    st.markdown(
        f'<div class="stat-row">'
        f'<div class="stat-box"><b>{c["academic"]}</b><span>Academic</span></div>'
        f'<div class="stat-box"><b>{c["fee"]}</b><span>Fees</span></div>'
        f'<div class="stat-box"><b>{c["general"]}</b><span>General</span></div></div>',
        unsafe_allow_html=True,
    )

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.lc_messages = []
        st.session_state.counts = {"academic": 0, "fee": 0, "general": 0}
        st.rerun()

    st.markdown("---")
    st.markdown("**Where answers come from**")
    st.markdown(
        '<div class="src">📘 Academic Handbook <small>(RAG)</small></div>'
        '<div class="src">💰 Fee Structure <small>(RAG)</small></div>'
        '<div class="src">💬 General Knowledge</div>',
        unsafe_allow_html=True,
    )
    tip = TIPS[int(time.time() // 3600) % len(TIPS)]
    st.markdown(f'<div class="tip"><div class="tip-h">📝 Study tip</div><p>{tip}</p></div>', unsafe_allow_html=True)

# --- Input (read early so the welcome screen can hide on first question) ---
typed = st.chat_input("Ask about attendance, exams, fees, or study tips...")
user_query = typed or st.session_state.pop("pending", None)

# --- Welcome screen ---
if not st.session_state.messages and not user_query:
    st.markdown(f"""
    <div class="hero">
        <div class="hero-tag">✎ Study smarter, not harder</div>
        <h1>Got a question?<br>Just <span class="mark">ask</span> your <em>college assistant</em></h1>
        <p class="hero-sub">Instant, accurate answers from your official handbook and fee structure — personalised for your programme.</p>
        <div class="chips">
            <span class="chip">🎓 Programme: <b>{student_programme}</b></span>
            <span class="chip">📘 Academic Handbook</span>
            <span class="chip">💰 Fee Structure</span>
        </div>
    </div>
    <div class="divider-note">pick a question to get started</div>
    """, unsafe_allow_html=True)

    cols = st.columns(3)
    for col, (key, (icon, title, sub, qs)) in zip(cols, SUGGESTIONS.items()):
        with col:
            with st.container(key=f"qcard_{key}"):
                st.markdown(f'<div class="qc-icon">{icon}</div><div class="qc-title">{title}</div>'
                            f'<div class="qc-sub">{sub}</div>', unsafe_allow_html=True)
                for i, q in enumerate(qs):
                    st.button(q, key=f"sugg_{key}_{i}", on_click=ask, args=(q,), use_container_width=True)

# --- Render chat history ---
for msg in st.session_state.messages:
    avatar = "🧑‍🎓" if msg["role"] == "user" else "🎓"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "assistant" and msg.get("query_type"):
            qt = msg["query_type"]
            st.markdown(
                f'<span class="query-badge badge-{qt}">{BADGE_ICON.get(qt, "")} {qt.upper()}</span>',
                unsafe_allow_html=True,
            )
        st.markdown(msg["content"])

# --- Handle new question ---
if user_query:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(user_query)

    # Append to LangGraph message history
    st.session_state.lc_messages.append(("human", user_query))

    # Invoke the graph
    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Flipping through your notes..."):
            result = app.invoke({
                "programme": student_programme,
                "messages": st.session_state.lc_messages
            })

        ai_response = result["messages"][-1].content
        query_type = result.get("query_type", "general")

        st.markdown(
            f'<span class="query-badge badge-{query_type}">{BADGE_ICON.get(query_type, "")} {query_type.upper()}</span>',
            unsafe_allow_html=True,
        )

        # Typewriter-style reveal
        slot = st.empty()
        shown = ""
        for token in ai_response.split(" "):
            shown += token + " "
            slot.markdown(shown + "▌")
            time.sleep(0.012)
        slot.markdown(ai_response)

    # Update histories
    st.session_state.lc_messages = result["messages"]
    st.session_state.messages.append({
        "role": "assistant",
        "content": ai_response,
        "query_type": query_type
    })
    st.session_state.counts[query_type] = st.session_state.counts.get(query_type, 0) + 1
    st.rerun()