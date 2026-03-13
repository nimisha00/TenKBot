# 📊 10-K RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot for analyzing and comparing **Alphabet (Google)**, **Amazon**, and **Microsoft** 10-K annual reports.

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the App
```bash
streamlit run app.py
```

### 3. In the browser:
1. **Choose your LLM** (Gemini recommended to start)
2. **Enter your API key**
3. **Upload the 10-K PDF files**
4. Click **Build Knowledge Base**
5. Start chatting!

---

## 🔑 Getting API Keys

| Provider | Link | Notes |
|----------|------|-------|
| Google Gemini | [aistudio.google.com](https://aistudio.google.com/app/apikey) | Free tier available |
| OpenAI | [platform.openai.com](https://platform.openai.com/api-keys) | Pay-per-use |
| Ollama | [ollama.ai](https://ollama.ai) | Free, runs locally |

---

## ⚙️ Configuration Options

### Language Models
| Provider | Models | Notes |
|----------|--------|-------|
| Google Gemini | gemini-2.0-flash, gemini-1.5-pro | Best for accuracy |
| OpenAI | gpt-4o, gpt-4o-mini | Strong performance |
| Ollama | llama3.1, mistral, deepseek-r1 | Free, local, slower |

### Embedding Models
| Provider | Notes |
|----------|-------|
| Google Gemini | `models/embedding-001` — fast and good |
| OpenAI | `text-embedding-ada-002` — reliable |
| Ollama | `nomic-embed-text` — free, local |

### Chunking
- **Chunk Size**: 1000 chars is a good default. Increase for more context per chunk.
- **Chunk Overlap**: 200 chars helps preserve meaning across chunk boundaries.
- **k (retrieve)**: 5 chunks per query is a good balance.

---

## 💡 Sample Questions

**Risk Evaluation:**
- Do these companies worry about business risks in China or India for cloud services?

**Financial Numbers:**
- How much cash does Amazon have at the end of 2024?
- Compared to 2023, does Amazon's liquidity decrease or increase?

**Business Overview:**
- What is the main revenue source for Amazon, Google, and Microsoft?
- What main businesses does Amazon operate?

**Comparison:**
- Compare the cloud revenue growth of AWS, Azure, and Google Cloud.
- How do R&D expenditures compare across the three companies?

---

## 🏗️ Architecture

```
PDF Files → PyPDFLoader → Text Splitter → FAISS Vector Store
                                                    ↓
User Question → Embeddings → Similarity Search → Top-k Chunks
                                                    ↓
                                    LLM (Gemini/OpenAI/Ollama)
                                                    ↓
                                           Final Answer + Sources
```

---

## ⚠️ Important Notes

- **Never commit API keys** to a public GitHub repo. Use `.env` files or Streamlit secrets.
- Ollama embedding models can be slow — prefer Gemini or OpenAI embeddings with Ollama LLM for the best speed/cost balance.
- The chatbot maintains conversation history within a session.

---

## 👥 Team
*Add your team members and roles here.*

---

## 📁 File Structure
```
rag_chatbot/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md          # This file
```
