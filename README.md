📘 DocuMind_RAG

DocuMind_RAG is a Retrieval-Augmented Generation (RAG) based document question-answering system.
It answers user queries strictly from the provided documents using vector similarity search and prevents hallucinations by responding with “Not available in the provided documents” when the information is out of scope.

This project demonstrates a Mini RAG system with a clean architecture, local embeddings, and a FAISS vector database.

🚀 Key Features

📂 Ingests PDF and TXT documents

🧠 Uses local sentence-transformer embeddings (no paid APIs required)

🔍 Performs semantic search using FAISS

🛑 Prevents hallucinations using a relevance threshold

📄 Shows retrieved document sources for transparency

🧩 Modular and interview-ready project structure

🏗️ Architecture Overview



High-level components:

Application Interface (CLI)

RAG Pipeline (orchestration logic)

Embedding Model (Sentence-Transformer)

Vector Database (FAISS)

Prompt & Relevance Validation Layer

The system separates document ingestion from query-time retrieval, following standard RAG design principles.



🔄 Workflow Overview

Load documents from data/raw_documents

Split documents into chunks

Generate embeddings (local model)

Store embeddings in FAISS (one-time ingestion)

Accept user query

Embed query and perform similarity search

Apply relevance threshold

Return grounded answer or safe fallback message


⚙️ Technologies Used

Python 3

LangChain (Core + Community)

FAISS – Vector database

Sentence-Transformers – Local embeddings

Hugging Face models

dotenv – Environment handling


🎯 Design Decisions

Local embeddings used to avoid API dependency and quota issues

FAISS chosen for fast and efficient vector search

Clear separation between ingestion and query-time logic

Deterministic, explainable behavior for interview evaluation

👤 Author

Shubham
MCA Student
Project: Mini LLM + RAG System

