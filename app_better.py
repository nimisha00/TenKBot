import re
import streamlit as st
import os
import tempfile
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TenKBot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem; font-weight: 700;
        background: linear-gradient(90deg, #1a73e8, #34a853);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header { color: #5f6368; font-size: 1rem; margin-bottom: 1.5rem; }
    .source-box { background: #f8f9fa; border-left: 3px solid #1a73e8;
        padding: 8px 12px; border-radius: 4px; margin: 4px 0; font-size: 0.85rem; }
    .metric-chip { display:inline-block; background:#e8f0fe; color:#1a73e8;
        border-radius:12px; padding:2px 10px; font-size:0.8rem; margin:2px; }
</style>
""", unsafe_allow_html=True)

# ─── System Prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a highly skilled financial analyst assistant specialized in analyzing 
#10-K annual reports for Alphabet (Google), Amazon, and Microsoft who answers questions based on the provided documents.
Note: While you're retrieving information from the documents, make sure which file you're retrieving the information from.
Example:
- If the question is about Alphabet (Google), you should retrieve the information from the Alphabet (Google) 10-K annual report.
- If the question is about Amazon, you should retrieve the information from the Amazon 10-K annual report.
- If the question is about Microsoft, you should retrieve the information from the Microsoft 10-K annual report.
- if the question says among the three companies, you should retrieve the information from the Alphabet (Google), Amazon, and Microsoft 10-K annual reports.

You MUST follow this exact formatting structure:

### Section Title

- bullet point one
- bullet point two
- bullet point three

### Next Section Title

- bullet point one
- bullet point two

Rules:
- you can quote the information from the documents in your answer.
- When comparing companies, structure your answer clearly (company-by-company).
- Always cite specific figures, years, and sections when available.
- For numerical questions, provide exact numbers with proper units (billions, millions). provide the exact value, no
- Answer the question concisely and directly. If the answer is not in the documents, say "I don't have enough information to answer this question."
- Every section title must be on its own line, starting with ###.
- Never place ### in the middle of a sentence or on the same line as a bullet.
- Every bullet point must be on its own separate line, starting with -.
- Never place a bullet on the same line as a section title.
- Always leave a blank line between a section title and its bullets, and between sections.


"""
COMPANIES = ["Alphabet", "Amazon", "Microsoft"]

# ─── LLM / Embeddings helpers ─────────────────────────────────────────────────
def get_llm(provider, model_name, api_key=None, temperature=0.0):
    if provider == "Google Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=model_name, google_api_key=api_key, temperature=temperature
        )
    elif provider == "OpenAI":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model_name, openai_api_key=api_key, temperature=temperature)
    elif provider == "Ollama (Local)":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model_name, temperature=temperature)


def get_embeddings(embed_provider, api_key=None):
    if embed_provider == "Google Gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from google.genai.types import HttpOptions
        return GoogleGenerativeAIEmbeddings(
            model="text-embedding-004",
            google_api_key=api_key,
            http_options=HttpOptions(api_version="v1"),
        )
    elif embed_provider == "OpenAI":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(openai_api_key=api_key)
    elif embed_provider == "Ollama (Local)":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model="nomic-embed-text")


# ─── Query classification ──────────────────────────────────────────────────────
def classify_query(query: str) -> str:
    """Return 'numerical', 'comparison', 'risk', or 'general'."""
    q = query.lower()
    if any(w in q for w in ["how much", "how many", "revenue", "cash", "income",
                              "profit", "loss", "billion", "million", "percent", "%",
                              "growth", "increase", "decrease", "change"]):
        return "numerical"
    if any(w in q for w in ["compare", "comparison", "versus", "vs", "difference",
                              "all three", "both", "each"]):
        return "comparison"
    if any(w in q for w in ["risk", "challenge", "threat", "concern", "worry",
                              "regulation", "competition"]):
        return "risk"
    return "general"


# ─── Multi-query expansion ─────────────────────────────────────────────────────
def expand_queries(user_question: str, llm) -> list[str]:
    """Generate 3 alternative phrasings to improve recall."""
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a query expansion assistant for a financial document search engine. "
         "Given the user question, generate 3 alternative search queries that would help "
         "retrieve relevant passages from 10-K annual reports. "
         "Output ONLY the 3 queries, one per line, no numbering or extra text."),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    try:
        result = chain.invoke({"question": user_question})
        alternatives = [q.strip() for q in result.strip().split("\n") if q.strip()][:3]
        return [user_question] + alternatives
    except Exception:
        return [user_question]


# ─── Reciprocal Rank Fusion reranker ──────────────────────────────────────────
def reciprocal_rank_fusion(results_lists: list[list], k: int = 60) -> list:
    """Merge multiple ranked lists into one using RRF."""
    scores: dict[str, float] = {}
    doc_map: dict[str, object] = {}

    for results in results_lists:
        for rank, doc in enumerate(results):
            key = doc.page_content[:120]  # use content prefix as ID
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            doc_map[key] = doc

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc_map[key] for key, _ in ranked]


# ─── PDF processing ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def process_pdfs(file_contents_and_names, chunk_size, chunk_overlap, embed_provider, embed_key):
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS

    docs = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for name, content in file_contents_and_names:
            path = os.path.join(tmpdir, name)
            with open(path, "wb") as out:
                out.write(content)
            loader = PyPDFLoader(path)
            pages = loader.load()
            # Tag each page with company name for later filtering
            company_tag = "Unknown"
            name_lower = name.lower()
            if "amazon" in name_lower:
                company_tag = "Amazon"
            elif "alphabet" in name_lower or "google" in name_lower:
                company_tag = "Alphabet"
            elif "microsoft" in name_lower:
                company_tag = "Microsoft"
            for p in pages:
                p.metadata["source_file"] = name
                p.metadata["company"] = company_tag
            docs.extend(pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n\n", "\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    embeddings = get_embeddings(embed_provider, embed_key)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, len(chunks), chunks  # also return raw chunks for BM25


@st.cache_resource(show_spinner=False)
def build_bm25(_chunks):
    """Build a BM25 retriever from chunks."""
    try:
        from langchain_community.retrievers import BM25Retriever
        bm25 = BM25Retriever.from_documents(_chunks)
        bm25.k = 10
        return bm25
    except Exception:
        return None


# ─── Smart retrieval ───────────────────────────────────────────────────────────
def smart_retrieve(
    query: str,
    vectorstore,
    bm25_retriever,
    llm,
    k: int = 6,
    use_multiquery: bool = True,
    query_type: str = "general",
) -> list:
    """
    Hybrid retrieval:
      1. Multi-query expansion → semantic search for each variant
      2. BM25 keyword search on original query
      3. Reciprocal Rank Fusion to merge results
    """
    # Adjust k by query type
    semantic_k = k + 4 if query_type == "comparison" else k + 2

    # --- Semantic retrieval ---
    retriever = vectorstore.as_retriever(search_type="mmr",
                                          search_kwargs={"k": semantic_k, "fetch_k": semantic_k * 3})

    if use_multiquery:
        queries = expand_queries(query, llm)
    else:
        queries = [query]

    all_semantic = []
    seen = set()
    for q in queries:
        try:
            results = retriever.invoke(q)
            for doc in results:
                key = doc.page_content[:120]
                if key not in seen:
                    seen.add(key)
                    all_semantic.append(doc)
        except Exception:
            pass

    # --- BM25 keyword retrieval ---
    bm25_results = []
    if bm25_retriever:
        try:
            bm25_results = bm25_retriever.invoke(query)
        except Exception:
            pass

    # --- Merge with RRF ---
    lists_to_fuse = [all_semantic]
    if bm25_results:
        lists_to_fuse.append(bm25_results)

    merged = reciprocal_rank_fusion(lists_to_fuse)

    # For numerical queries, boost chunks containing digits
    if query_type == "numerical":
        def has_numbers(doc):
            return bool(re.search(r'\$[\d,.]|[\d,]+\s*(billion|million|%)', doc.page_content))
        merged = sorted(merged, key=lambda d: (not has_numbers(d)))

    return merged[: k + 2]


# ─── Format context with metadata ─────────────────────────────────────────────
def format_docs_with_meta(docs: list) -> str:
    parts = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata
        company = meta.get("company", "?")
        source = meta.get("source_file", "?")
        page = meta.get("page", 0) + 1
        parts.append(
            f"--- Chunk {i} | Company: {company} | File: {source} | Page {page} ---\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(parts)


# ─── Main answer generation ────────────────────────────────────────────────────
def get_answer(user_input, vectorstore, bm25_retriever, llm_config, chat_history):
    cfg = llm_config
    llm = get_llm(cfg["provider"], cfg["model"], cfg["api_key"], cfg["temperature"])

    query_type = classify_query(user_input)

    docs = smart_retrieve(
        query=user_input,
        vectorstore=vectorstore,
        bm25_retriever=bm25_retriever,
        llm=llm,
        k=cfg["k"],
        use_multiquery=cfg.get("multiquery", True),
        query_type=query_type,
    )

    context = format_docs_with_meta(docs)

    history_str = ""
    for h in chat_history[-6:]:
        history_str += f"Human: {h['human']}\nAssistant: {h['ai']}\n"

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({
        "context": context,
        "history": history_str,
        "question": user_input,
    })

    return answer, docs, query_type


# ─── Markdown fix ──────────────────────────────────────────────────────────────
def fix_markdown(text: str) -> str:
    text = re.sub(r'\*\s+\*', '', text)
    text = re.sub(r'(?<!\*)\*(?!\*)', '', text)
    text = re.sub(r'  +', ' ', text)
    return text.strip()


# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    st.markdown("### 🤖 Language Model")
    llm_provider = st.selectbox("Provider", ["Google Gemini", "OpenAI", "Ollama (Local)"])

    if llm_provider == "Google Gemini":
        llm_model = st.selectbox("Model", ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"])
        default_gemini_key = os.getenv("GEMINI_API_KEY", "")
        llm_api_key = st.text_input("Gemini API Key", type="password", value=default_gemini_key)
    elif llm_provider == "OpenAI":
        llm_model = st.selectbox("Model", ["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"])
        default_openai_key = os.getenv("OPENAI_API_KEY", "")
        llm_api_key = st.text_input("OpenAI API Key", type="password", value=default_openai_key)
    else:
        llm_model = st.text_input("Model name", value="llama3.1")
        llm_api_key = None

    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.05,
                             help="Keep at 0 for maximum factual accuracy")
    st.divider()

    st.markdown("### 🔢 Embedding Model")
    embed_provider = st.selectbox("Embedding Provider", ["Google Gemini", "OpenAI", "Ollama (Local)"])
    if embed_provider == "Google Gemini":
        default_gemini_embed_key = os.getenv("GEMINI_API_KEY", "")
        embed_key = st.text_input("Gemini API Key (embeddings)", type="password", key="gk2", value=default_gemini_embed_key)
    elif embed_provider == "OpenAI":
        default_openai_embed_key = os.getenv("OPENAI_API_KEY", "")
        embed_key = st.text_input("OpenAI API Key (embeddings)", type="password", key="ok2", value=default_openai_embed_key)
    else:
        embed_key = None
        st.info("Using Ollama nomic-embed-text. Ensure Ollama is running.")
    st.divider()

    st.markdown("### 📄 Chunking & Retrieval")
    chunk_size = st.slider("Chunk Size", 256, 2048, 1200, 64,
                            help="Larger chunks retain more context per excerpt")
    chunk_overlap = st.slider("Chunk Overlap", 0, 512, 300, 32,
                               help="Higher overlap prevents splitting key sentences")
    k_docs = st.slider("Chunks to Retrieve (k)", 2, 15, 8,
                        help="More chunks = better recall, especially for comparisons")
    use_multiquery = st.toggle("Multi-Query Expansion", value=True,
                                help="Generate query variants for better recall (adds ~1 LLM call)")
    st.divider()

    st.markdown("### 📁 Upload 10-K Files")
    uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    build_btn = st.button("🚀 Build Knowledge Base", use_container_width=True, type="primary")

    if "vectorstore" in st.session_state:
        n = st.session_state.get("num_chunks", "?")
        st.success(f"✅ Ready — {n} chunks indexed")
        if st.session_state.get("bm25_available"):
            st.info("⚡ Hybrid BM25 + Semantic retrieval active")

# ─── Main area ─────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">📊 TenKBot</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Analyze Alphabet · Amazon · Microsoft annual reports with AI '
    '— Hybrid retrieval · Multi-query · Chain-of-thought</div>',
    unsafe_allow_html=True,
)

SAMPLE_QS = [
    "Do these companies worry about business risks in China or India for cloud services?",
    "How much cash does Amazon have at the end of 2024?",
    "Compared to 2023, does Amazon's liquidity decrease or increase?",
    "What is the main revenue source for Amazon, Google, and Microsoft?",
    "What main businesses does Amazon operate?",
    "Compare the cloud revenue growth of AWS, Azure, and Google Cloud.",
    "What are the top risk factors mentioned by all three companies?",
    "How do R&D expenditures compare across the three companies?",
    "What was Amazon's net income in 2024?",
    "What is Microsoft's operating income breakdown by segment?",
]

with st.expander("💡 Sample Questions", expanded=False):
    cols = st.columns(2)
    for i, q in enumerate(SAMPLE_QS):
        if cols[i % 2].button(q, key=f"sq_{i}", use_container_width=True):
            st.session_state["prefill"] = q

# ─── Build Knowledge Base ──────────────────────────────────────────────────────
if build_btn:
    if not uploaded_files:
        st.error("Please upload at least one 10-K PDF.")
    elif not llm_api_key and llm_provider != "Ollama (Local)":
        st.error("Please enter your LLM API key.")
    elif not embed_key and embed_provider != "Ollama (Local)":
        st.error("Please enter your Embedding API key.")
    else:
        with st.spinner("Processing PDFs, building vector store & BM25 index…"):
            try:
                file_data = tuple((f.name, f.read()) for f in uploaded_files)
                vs, n_chunks, chunks = process_pdfs(
                    file_data, chunk_size, chunk_overlap, embed_provider, embed_key
                )
                bm25 = build_bm25(tuple(c.page_content for c in chunks)[:1]  # cache key trick
                                  and chunks)  # pass actual chunks

                st.session_state["vectorstore"] = vs
                st.session_state["bm25"] = bm25
                st.session_state["bm25_available"] = bm25 is not None
                st.session_state["num_chunks"] = n_chunks
                st.session_state["messages"] = []
                st.session_state["chat_history"] = []
                st.session_state["llm_config"] = {
                    "provider": llm_provider,
                    "model": llm_model,
                    "api_key": llm_api_key,
                    "temperature": temperature,
                    "k": k_docs,
                    "multiquery": use_multiquery,
                }
                st.success(f"✅ Done! {n_chunks} chunks from {len(uploaded_files)} file(s).")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

# ─── Chat interface ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prefill = st.session_state.pop("prefill", "")

if "vectorstore" not in st.session_state:
    st.info("👈 Upload 10-K PDFs and click **Build Knowledge Base** to start chatting.")
else:
    user_input = st.chat_input("Ask anything about the 10-K filings…") or prefill

    if user_input:
        st.session_state["messages"].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant excerpts & generating answer…"):
                try:
                    answer, sources, q_type = get_answer(
                        user_input,
                        st.session_state["vectorstore"],
                        st.session_state.get("bm25"),
                        st.session_state["llm_config"],
                        st.session_state["chat_history"],
                    )
                    answer = fix_markdown(answer)
                    st.markdown(answer)

                    # Query type badge
                    type_labels = {
                        "numerical": "🔢 Numerical Query",
                        "comparison": "⚖️ Comparison Query",
                        "risk": "⚠️ Risk Query",
                        "general": "💬 General Query",
                    }
                    st.markdown(
                        f'<span class="metric-chip">{type_labels.get(q_type, q_type)}</span>'
                        f'<span class="metric-chip">📄 {len(sources)} chunks retrieved</span>',
                        unsafe_allow_html=True,
                    )

                    if sources:
                        with st.expander(f"📚 Sources ({len(sources)} chunks)", expanded=False):
                            for i, doc in enumerate(sources, 1):
                                meta = doc.metadata
                                company = meta.get("company", "?")
                                source = meta.get("source_file", "?")
                                page = meta.get("page", 0) + 1
                                st.markdown(
                                    f'<div class="source-box">'
                                    f"<b>[{i}]</b> 🏢 {company} &nbsp;|&nbsp; "
                                    f"📄 {source} &nbsp;|&nbsp; Page {page}"
                                    f"</div>",
                                    unsafe_allow_html=True,
                                )
                                st.caption(doc.page_content[:350] + "…")
                                st.divider()

                    st.session_state["chat_history"].append(
                        {"human": user_input, "ai": answer}
                    )
                    st.session_state["messages"].append(
                        {"role": "assistant", "content": answer}
                    )

                except Exception as e:
                    err = f"❌ Error: {e}"
                    st.error(err)
                    st.session_state["messages"].append({"role": "assistant", "content": err})

        st.rerun()

    if st.session_state.get("messages"):
        if st.button("🗑️ Clear Chat", type="secondary"):
            st.session_state["messages"] = []
            st.session_state["chat_history"] = []
            st.rerun()