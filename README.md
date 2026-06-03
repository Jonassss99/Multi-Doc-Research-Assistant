# 🤖 Multi-Document Research Assistant (Advanced RAG Pipeline)

A production-grade Retrieval-Augmented Generation (RAG) platform designed to parse, index, and query complex, multi-column academic research papers and engineering specifications cleanly.

## Core Features
* **Advanced Document Layout Parsing:** Utilizes `PyMuPDFLoader` text-bounding box heuristics to accurately track multi-column academic paper text layouts (e.g., IEEE/NIPS formatting) without cross-column textual corruption.
* **Local Semantic Space:** Embeds text chunks via `sentence-transformers/all-MiniLM-L6-v2` down to a local `ChromaDB` vector index with automated database sanitization passes.
* **State-of-the-Art Inference Engine:** Leverages `gemini-3.5-flash` via LangChain optimization wrappers to deliver deterministic context-grounded responses.
* **Dynamic Streamlit Front-End:** Interactive UI equipped with persistent conversational chat session states and a dynamic multi-file PDF upload/indexing sidebar pipeline.

## Architecture Blueprint
- **Ingestion Layer (`ingestion.py`):** Forces string cleansing (scrubbing hidden characters and formatting anomalies), structural chunk split sizing, and automatic vector index clearing.
- **Brain Engine (`llm_handler.py`):** Handles semantic database lookup metrics and manages the LLM API handshake parameters with explicitly managed streaming states.
- **Presentation UI (`app.py`):** Streamlit orchestration engine mapping user sessions, spinners, and file drops.

## Quickstart Setup

1. **Clone the project repository:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/Multi-Doc-Research-Assistant.git](https://github.com/YOUR_USERNAME/Multi-Doc-Research-Assistant.git)
   cd Multi-Doc-Research-Assistant

2. **Initialize a localized environment and install packages:**
   ```bash
   python -m venv YourVenv
   ./YourVenv/Scripts/activate
   pip install -r requirements.txt

3. **Configure Environment Variables:**
   Create a secure `.env` file in the root folder:
   ```text
   GOOGLE_API_KEY=your_gemini_api_key_here

4. **Launch the platform:**
   ```bash
   python -m streamlit run app.py --logger.level=error
