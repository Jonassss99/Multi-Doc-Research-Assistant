import os
import shutil
import re
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import config

def handle_pdfs():
    print("\n--- Step 1: Scanning and parsing PDF files ---")
    all_documents = []

    if not os.path.exists(config.DATA_DIR):
        return []
    
    # Gather all PDF files
    file_list = [f for f in os.listdir(config.DATA_DIR) if f.endswith('.pdf')]

    if not file_list:
        print("No PDF files found.")
        return []
    
    for file_name in file_list:
        file_path = os.path.join(config.DATA_DIR, file_name)
        print(f"Parsing PDF document: '{file_name}'...")

        # Use PyMuPDFLoader to handle academic research papers with multiple columns effectively
        loader = PyMuPDFLoader(file_path)
        pages = loader.load()

        # Sanitize text formatting anomalies
        for page in pages:
            cleaned_text = page.page_content.replace('\r\n', '\n').replace('\xa0', ' ')
            cleaned_text = re.sub(r' +', ' ', cleaned_text)
            page.page_content = cleaned_text
            
        all_documents.extend(pages)

    print(f"Successfully loaded and sanitized {len(all_documents)} total page segments.")
    return all_documents

def split_documents(raw_docs):
    print(f"\n--- Step 2: Chunking text into smaller blocks ---")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
        length_function=len
    )

    chunks = text_splitter.split_documents(raw_docs)
    print(f"Created {len(chunks)} distinct text chunks.")
    return chunks

def store_in_vector_db(chunks, persist_directory: str):
    print(f"\n--- Step 3 & 4: Rebuilding Local ChromaDB Index --- ")
    embedding_model = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)

    # Create the vector database and write data to disk
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory
    )

    print(f"Vector database successfully updated at: '{persist_directory}'") 
    return vector_store

def run_ingestion_pipeline():
    # --- CLEAR PREVIOUS FRAGMENTS ---
    if os.path.exists(config.DB_DIR):
        print(f"🧹 Found an existing database at '{config.DB_DIR}'. Clearing old data indices...")
        try:
            # Force-delete the old directory and all its contents cleanly
            shutil.rmtree(config.DB_DIR)
            print("Old database cleared successfully.")
        except Exception as e:
            print(f"Warning: Could not clear database directory automatically: {e}")
    # -----------------------------------------------------------

    # Execute the pipeline sequentially
    raw_docs = handle_pdfs()
    if not raw_docs:
        print("Skipping DB generation: No source PDF data found.")
        return False
    
    text_chunks = split_documents(raw_docs)
    store_in_vector_db(text_chunks, config.DB_DIR)
    print("\n🎉 Ingestion Pipeline Complete!")
    return True

if __name__ == "__main__":
    run_ingestion_pipeline()

