import re
import streamlit as st
import os
import tempfile
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, AIMessage

# ─── Page Config ─────────────────────────────────────────────────────────────────
st.set_page_config(page_title="10-K RAG Chatbot", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main-header { font-size:2.2rem; font-weight:700; background:linear-gradient(90deg,#1a73e8,#34a853);
        -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin-bottom:0.2rem; }
    .sub-header { color:#5f6368; font-size:1rem; margin-bottom:1.5rem; }
</style>
""", unsafe_allow_html=True)

# ─── System Prompt ────────────────────────────────────────────────────────────────
#SYSTEM_PROMPT = """You are a highly skilled financial analyst assistant specialized in analyzing 
#10-K annual reports for Alphabet (Google), Amazon, and Microsoft.

#Your role:
#- Provide accurate, data-driven answers strictly based on the 10-K documents provided.
#- When comparing companies, structure your answer clearly (company-by-company).
#- Always cite specific figures, years, and sections when available.
#- If information is not in the documents, say: "I don't have that information in the provided 10-K files."
#- Never hallucinate financial data — accuracy is critical.
#- For numerical questions, provide exact numbers with proper units (billions, millions).

#Response format: Use bullet points for comparisons. Bold key figures and company names."""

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

# ─── Helpers ──────────────────────────────────────────────────────────────────────
def get_llm(provider, model_name, api_key=None, temperature=0.1):
    if provider == "Google Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key, temperature=temperature)
    elif provider == "OpenAI":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model_name, openai_api_key=api_key, temperature=temperature)
    elif provider == "Ollama (Local)":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model_name, temperature=temperature)

def get_embeddings(embed_provider, api_key=None):
    if embed_provider == "Google Gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        if embed_provider == "Google Gemini":
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            from google.genai.types import HttpOptions
            return GoogleGenerativeAIEmbeddings(
                model="text-embedding-004",
                google_api_key=api_key,
                http_options=HttpOptions(api_version="v1")
            )
    elif embed_provider == "OpenAI":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(openai_api_key=api_key)
    elif embed_provider == "Ollama (Local)":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model="nomic-embed-text")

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
            for p in pages:
                p.metadata["source_file"] = name
            docs.extend(pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    embeddings = get_embeddings(embed_provider, embed_key)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, len(chunks)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def fix_markdown(text: str) -> str:
    """Fix malformed markdown where bold markers wrap numbers with units."""
    # Fix patterns like **$77.7billion** or **(94.3)billion** → **$77.7 billion**
    # The issue: LLM outputs **$77.7billion * *in * *2024* *(and* *(49.8) billion**
    # caused by markdown bold markers being split across words
    
    # Remove stray * that aren't part of ** bold markers
    text = re.sub(r'\*\s+\*', '', text)          # "* *" → ""
    text = re.sub(r'\*([^*\n])', r'\1', text)    # lone * not part of ** → remove
    
    # Clean up double spaces left behind
    text = re.sub(r'  +', ' ', text)
    return text.strip()

def get_answer(user_input, vectorstore, llm_config, chat_history):
    cfg = llm_config
    llm = get_llm(cfg["provider"], cfg["model"], cfg["api_key"], cfg["temperature"])
    retriever = vectorstore.as_retriever(search_kwargs={"k": cfg["k"]})

    # Build history string
    history_str = ""
    for h in chat_history[-6:]:  # last 6 turns
        history_str += f"Human: {h['human']}\nAssistant: {h['ai']}\n"

    # Retrieve relevant docs
    docs = retriever.invoke(user_input)
    context = format_docs(docs)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT + "\n\nContext from 10-K documents:\n{context}\n\nPrevious conversation:\n{history}"),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "history": history_str, "question": user_input})
    answer = fix_markdown(answer)
    return answer, docs

# ─── Sidebar ──────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("### 🤖 Language Model")
    llm_provider = st.selectbox("Provider", ["Google Gemini", "OpenAI", "Ollama (Local)"])

    if llm_provider == "Google Gemini":
        llm_model = st.selectbox("Model", ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"])
        llm_api_key = st.text_input("Gemini API Key", type="password")
    elif llm_provider == "OpenAI":
        llm_model = st.selectbox("Model", ["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"])
        llm_api_key = st.text_input("OpenAI API Key", type="password")
    else:
        llm_model = st.text_input("Model name", value="llama3.1")
        llm_api_key = None

    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)
    st.divider()

    st.markdown("### 🔢 Embedding Model")
    embed_provider = st.selectbox("Embedding Provider", ["Google Gemini", "OpenAI", "Ollama (Local)"])
    if embed_provider == "Google Gemini":
        embed_key = st.text_input("Gemini API Key (embeddings)", type="password", key="gk2")
    elif embed_provider == "OpenAI":
        embed_key = st.text_input("OpenAI API Key (embeddings)", type="password", key="ok2")
    else:
        embed_key = None
        st.info("Using Ollama nomic-embed-text. Ensure Ollama is running.")

    st.divider()
    st.markdown("### 📄 Chunking Settings")
    chunk_size = st.slider("Chunk Size", 256, 2048, 1000, 64)
    chunk_overlap = st.slider("Chunk Overlap", 0, 512, 200, 32)
    k_docs = st.slider("Chunks to Retrieve (k)", 2, 10, 5)
    st.divider()

    st.markdown("### 📁 Upload 10-K Files")
    uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    build_btn = st.button("🚀 Build Knowledge Base", use_container_width=True, type="primary")

    if "vectorstore" in st.session_state:
        st.success(f"✅ Ready — {st.session_state.get('num_chunks','?')} chunks indexed")

# ─── Main ─────────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">📊 10-K Financial RAG Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Analyze Alphabet · Amazon · Microsoft annual reports with AI</div>', unsafe_allow_html=True)

SAMPLE_QS = [
    "Do these companies worry about business risks in China or India for cloud services?",
    "How much cash does Amazon have at the end of 2024?",
    "Compared to 2023, does Amazon's liquidity decrease or increase?",
    "What is the main revenue source for Amazon, Google, and Microsoft?",
    "What main businesses does Amazon operate?",
    "Compare the cloud revenue growth of AWS, Azure, and Google Cloud.",
    "What are the top risk factors mentioned by all three companies?",
    "How do R&D expenditures compare across the three companies?",
]

with st.expander("💡 Sample Questions", expanded=False):
    cols = st.columns(2)
    for i, q in enumerate(SAMPLE_QS):
        if cols[i % 2].button(q, key=f"sq_{i}", use_container_width=True):
            st.session_state["prefill"] = q

# ─── Build KB ─────────────────────────────────────────────────────────────────────
if build_btn:
    if not uploaded_files:
        st.error("Please upload at least one 10-K PDF.")
    elif not llm_api_key and llm_provider != "Ollama (Local)":
        st.error("Please enter your LLM API key.")
    elif not embed_key and embed_provider != "Ollama (Local)":
        st.error("Please enter your Embedding API key.")
    else:
        with st.spinner("Processing PDFs and building vector store…"):
            try:
                file_data = tuple((f.name, f.read()) for f in uploaded_files)
                vs, n_chunks = process_pdfs(file_data, chunk_size, chunk_overlap, embed_provider, embed_key)
                st.session_state["vectorstore"] = vs
                st.session_state["num_chunks"] = n_chunks
                st.session_state["messages"] = []
                st.session_state["chat_history"] = []
                st.session_state["llm_config"] = {
                    "provider": llm_provider, "model": llm_model,
                    "api_key": llm_api_key, "temperature": temperature, "k": k_docs
                }
                st.success(f"✅ Done! {n_chunks} chunks from {len(uploaded_files)} file(s).")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

# ─── Chat ─────────────────────────────────────────────────────────────────────────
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
            with st.spinner("Searching documents…"):
                try:
                    answer, sources = get_answer(
                        user_input,
                        st.session_state["vectorstore"],
                        st.session_state["llm_config"],
                        st.session_state["chat_history"]
                    )
                    st.markdown(answer)

                    if sources:
                        with st.expander(f"📚 Sources ({len(sources)} chunks)", expanded=False):
                            for i, doc in enumerate(sources, 1):
                                meta = doc.metadata
                                st.markdown(f"**[{i}]** `{meta.get('source_file','?')}` — Page {meta.get('page',0)+1}")
                                st.caption(doc.page_content[:300] + "…")
                                st.divider()

                    st.session_state["chat_history"].append({"human": user_input, "ai": answer})
                    st.session_state["messages"].append({"role": "assistant", "content": answer})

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