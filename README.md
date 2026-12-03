# 🧠 RAG — Retrieval-Augmented Generation with LangChain, ChromaDB & FAISS

> A comprehensive, hands-on learning repository for building **RAG (Retrieval-Augmented Generation)** systems using LangChain, ChromaDB, FAISS, `InMemoryVectorStore`, Google Gemini embeddings, Groq LLMs, and multiple data source parsers.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Modules](#modules)
  - [0 · Data Parsing](#0--data-parsing)
  - [1 · Vector Embeddings & Databases](#1--vector-embeddings--databases)
  - [2 · Vector Stores & RAG Pipelines](#2--vector-stores--rag-pipelines)
- [RAG Architecture](#rag-architecture)
- [Getting Started](#getting-started)
- [Environment Variables](#environment-variables)
- [Requirements](#requirements)

---

## Overview

This project is a structured, notebook-driven exploration of **Retrieval-Augmented Generation (RAG)** — a technique that combines the power of large language models with external knowledge retrieval to produce accurate, grounded, and citation-able answers.

Rather than relying solely on an LLM's parametric knowledge (which can hallucinate or go stale), RAG:

1. **Stores** your documents as semantic vector embeddings in a vector database (ChromaDB, FAISS, or in-memory)
2. **Retrieves** the most relevant chunks when a question is asked (including history-aware conversational retrieval)
3. **Augments** the LLM prompt with retrieved context to generate precise answers using Gemini or Groq models

---

## Project Structure

```text
RAG/
├── 0-dataParsing/                  # Data ingestion from multiple sources
│   ├── 1-DataIngestion.ipynb       # Document structure & text splitters
│   ├── 2-DataParsingPDF.ipynb      # PDF parsing (PyMuPDF, PyPDF)
│   ├── 3-DataParsingDoc.ipynb      # Word document parsing
│   ├── 4-csvExcelParsing.ipynb     # CSV & Excel parsing
│   ├── 5-JsonParsing.ipynb         # JSON / JSONL parsing
│   ├── 6-DatabaseParsing.ipynb     # SQLite database parsing
│   └── data/                       # Sample data files
│       ├── pdf/                    # Sample PDFs (Attention paper)
│       ├── word_files/             # Sample .docx files
│       ├── text_files/             # Sample .txt files
│       ├── structured_files/       # CSV & Excel files
│       ├── json_files/             # JSON & JSONL files
│       └── databases/              # SQLite databases
│
├── 1-Vector EmbeddingAndDatabases/
│   └── embedding.ipynb             # Embedding fundamentals & similarity
│
├── 2-Vector store/
│   ├── 1-chromadb.ipynb            # Full RAG pipeline, conversational memory & Groq with ChromaDB
│   ├── 2-faiss.ipynb               # Vector search, persistence & LCEL RAG with FAISS
│   ├── 3-otherVectorStores.ipynb   # Lightweight RAG with InMemoryVectorStore
│   ├── data/                       # Sample text documents
│   ├── chroma_db/                  # Persisted ChromaDB vector store
│   └── faiss_index/                # Persisted FAISS index files (index.faiss, index.pkl)
│
├── src/rag/                        # Package source
├── .env                            # API keys (not committed)
├── .python-version                 # Pinned Python 3.14 (required for faiss-cpu)
├── pyproject.toml                  # Project metadata & dependencies
├── requirements.txt                # Pip-installable dependencies
├── uv.lock                         # Locked dependency graph
├── rag-architecture-diagram.svg    # Architecture diagram
└── README.md
```

---

## Tech Stack

| Category | Technology |
|---|---|
| **Framework** | [LangChain](https://www.langchain.com/) (`langchain`, `langchain-core`, `langchain-classic`, `langchain-community`) |
| **Vector Stores** | [ChromaDB](https://www.trychroma.com/), [FAISS](https://github.com/facebookresearch/faiss) (`faiss-cpu`), `InMemoryVectorStore` |
| **Embeddings** | Google `gemini-embedding-001` (3072-dim default / 1536-dim configured in FAISS) |
| **LLMs** | Google Gemini (`gemini-3.5-flash-lite`, `gemini-2.5-flash`) via `langchain-google-genai`, Groq (`openai/gpt-oss-20b`) via `langchain-groq` |
| **Data Parsers** | PyMuPDF, PyPDF, python-docx, pandas, openpyxl, jq |
| **Text Splitting** | `RecursiveCharacterTextSplitter`, `CharacterTextSplitter`, `TokenTextSplitter` |
| **Environment** | Python 3.14, `uv` package manager |

---

## Modules

### 0 · Data Parsing

> **Path:** `0-dataParsing/`

Covers loading and structuring data from every common format into LangChain `Document` objects — the universal unit of content in the pipeline.

| Notebook | What it covers |
|---|---|
| `1-DataIngestion.ipynb` | Document structure, `RecursiveCharacterTextSplitter`, `CharacterTextSplitter`, `TokenTextSplitter` |
| `2-DataParsingPDF.ipynb` | Parsing PDFs using `PyMuPDF` and `PyPDF` loaders |
| `3-DataParsingDoc.ipynb` | Parsing Word `.docx` files using `python-docx` and `docx2txt` |
| `4-csvExcelParsing.ipynb` | Reading tabular data from CSV and Excel using `pandas` and `openpyxl` |
| `5-JsonParsing.ipynb` | Parsing JSON and JSONL files with `jq` expressions |
| `6-DatabaseParsing.ipynb` | Querying SQLite databases and converting results to Documents |

---

### 1 · Vector Embeddings & Databases

> **Path:** `1-Vector EmbeddingAndDatabases/embedding.ipynb`

A visual and conceptual deep-dive into **what embeddings are** and **how similarity works**.

- 2D embedding visualization with `matplotlib`
- Cosine similarity vs. Euclidean (L2) distance
- Understanding high-dimensional vector spaces
- Foundation for all downstream vector store work

---

### 2 · Vector Stores & RAG Pipelines

> **Path:** `2-Vector store/`

#### 2.1 ChromaDB & Conversational RAG (`1-chromadb.ipynb`)

A complete, persistent RAG pipeline with conversational memory and multi-provider LLMs:

| Step | Implementation |
|---|---|
| **Document Loading** | `DirectoryLoader` + `TextLoader` from a local `data/` folder |
| **Text Splitting** | `RecursiveCharacterTextSplitter` — 500-char chunks, 50-char overlap |
| **Embedding Generation** | `GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")` → 3072-dim vectors |
| **Vector Store Creation** | `Chroma.from_documents()` persisted to `./chroma_db` |
| **Similarity Search** | `vectorstore.similarity_search(query, k=3)` & `similarity_search_with_score()` (L2 distance) |
| **RAG Chain (Standard & LCEL)** | `create_stuff_documents_chain` + `create_retrieval_chain`, and LCEL pipe syntax |
| **Incremental Updates** | `vectorstore.add_documents()` & reconnecting from `./chroma_db` |
| **Conversational Memory** | `create_history_aware_retriever` + `MessagesPlaceholder` for multi-turn Q&A |
| **Groq Integration** | Using `ChatGroq` and `init_chat_model(..., model_provider="groq")` |

**Similarity Score Reference (ChromaDB default — L2 distance):**

| Score | Meaning |
|---|---|
| `0` | Identical vectors |
| `< 0.5` | Highly similar |
| `0.5 – 1.0` | Moderately similar |
| `> 1.0` | Likely unrelated |

#### 2.2 FAISS Vector Store (`2-faiss.ipynb`)

High-performance local similarity search and disk persistence with Facebook AI Similarity Search:

- Creating embeddings (`gemini-embedding-001`, `dimensions=1536`) and measuring cosine similarity
- Building an in-memory index with `FAISS.from_documents()`
- Similarity search, distance scoring (`similarity_search_with_score`), and metadata filtering
- Saving and reloading local indexes (`vectorstore.save_local("faiss_index")` / `FAISS.load_local(...)`)
- Building an LCEL RAG chain powered by Groq (`init_chat_model(..., model_provider="groq")`)

#### 2.3 Other Vector Stores (`3-otherVectorStores.ipynb`)

- Exploring lightweight vector storage with LangChain's `InMemoryVectorStore` (`langchain_core.vectorstores`)
- Adding `Document` objects and testing in-memory cosine similarity retrieval with Gemini embeddings

---

## RAG Architecture

```mermaid
flowchart LR
    A[📄 Raw Documents] --> B[Document Loader]
    B --> C[Text Splitter\nchunk_size=500]
    C --> D[Embedding Model\ngemini-embedding-001]
    D --> E[(Vector Store\nChromaDB / FAISS / InMemory)]

    F[❓ User Query + History] --> G[History-Aware Retriever\n& Query Embedding]
    G --> H[Similarity Search\nTop-k chunks]
    E --> H
    H --> I[Prompt Template\nContext + Question]
    I --> J[LLM\nGemini / Groq]
    J --> K[✅ Grounded Answer]
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Kamakhya-s/RAG.git
cd RAG
```

### 2. Set up the environment

> **Note:** Python **3.14** is pinned in `.python-version` because `faiss-cpu` prebuilt wheels currently support Python `3.10–3.14` (`<3.15`).

Using `uv` (recommended):

```bash
uv sync
```

Or using `pip`:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure your API keys

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_google_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

> - Get your Gemini API key from [Google AI Studio](https://aistudio.google.com/).
> - Get your Groq API key from the [Groq Console](https://console.groq.com/).

### 4. Run the notebooks

Open the notebooks in order using VS Code (with the Jupyter extension) or JupyterLab and select the `.venv` (`Python 3.14`) kernel:

```text
0-dataParsing/                    → Start here for data loading fundamentals
1-Vector EmbeddingAndDatabases/   → Understand embeddings visually
2-Vector store/                   → Build RAG pipelines with ChromaDB, FAISS & InMemoryVectorStore
```

---

## Environment Variables

| Variable | Description | Required |
|---|---|---|
| `GEMINI_API_KEY` | Google Gemini API key for embeddings and Gemini LLMs | ✅ Yes |
| `GROQ_API_KEY` | Groq API key for Groq-hosted LLMs (`openai/gpt-oss-20b`, etc.) | Optional (needed for Groq cells) |

---

## Requirements

Key dependencies (see [`pyproject.toml`](./pyproject.toml) and [`requirements.txt`](./requirements.txt) for full list):

```text
langchain >= 1.4.3
langchain-community >= 0.4.2
langchain-google-genai >= 4.4.2
langchain-groq >= 1.1.3
langchain-text-splitters >= 1.1.3
chromadb >= 1.5.9
faiss-cpu >= 1.15.1
sentence-transformers >= 6.1.0
pymupdf >= 1.28.2
pypdf >= 6.19.0
python-docx >= 1.2.0
pandas >= 3.0.6
openpyxl >= 3.1.5
python-dotenv >= 1.2.4
```

---

## Author

**Kamakhya-s** — [kamakhyaparihar14@gmail.com](mailto:kamakhyaparihar14@gmail.com)

---

<div align="center">
  <sub>Built with ❤️ using LangChain · ChromaDB · FAISS · Google Gemini · Groq</sub>
</div>
