import os
import shutil
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import config

def load_single_document(file_path: str):
    print(f"\n--- Step 1: Loading document from {file_path} ---")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing file at: {file_path}")
    
    # TextLoader handles opening and reading text files safely
    loader = TextLoader(file_path, encoding='utf-8')
    raw_docs = loader.load()

    # --- DATA SANITIZATION LOOP ---
    print("Sanitizing text data (removing non-breaking spaces and hidden layout noise)...")
    for doc in raw_docs:
        # 1. Replace hidden non-breaking spaces (\xa0) with clean normal spaces
        cleaned_text = doc.page_content.replace('\xa0', ' ')
        
        # 2. Normalize messy multiple spaces into a single space
        import re
        cleaned_text = re.sub(r' +', ' ', cleaned_text)
        
        # Assign the fully scrubbed text back to the document object
        doc.page_content = cleaned_text
    # ---------------------------------------

    print(f"Successfully loaded {len(raw_docs)} document(s).\n")
    return raw_docs

def split_documents(raw_docs):
    print(f"--- Step 2: Chunking text into smaller blocks ---")

    # Define a safe baseline size: 500 characters (~100 words) per chunk
    # with a 50-character overlap to maintain context between boundaries
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        length_function=len
    )

    chunks = text_splitter.split_documents(raw_docs)
    print(f"Created {len(chunks)} distinct text chunks from the original text.\n")
    return chunks

def store_in_vector_db(chunks, persist_directory: str):
    print(f"--- Step 3 & 4: Generating Embeddings & Saving to ChromaDB --- ")

    # Initialize the specific local embedding function explicitly 
    print(f"Loading local embedding model: '{config.EMBEDDING_MODEL_NAME}'...\n")
    embedding_model = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL_NAME
    )

    # Create the vector database and write data to disk
    print("Computing vectors and writing to disk...\n")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory
    )

    print(f"Vector database successfully created and saved at: '{persist_directory}'\n") 
    return vector_store

def run_ingestion_pipeline():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    # Define file paths
    source_file = os.path.join(config.DATA_DIR, "sample.txt")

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
    raw_docs = load_single_document(source_file)
    text_chunks = split_documents(raw_docs)
    vector_db = store_in_vector_db(text_chunks, config.DB_DIR)
    print("🎉 Ingestion Pipeline Completed Cleanly with a Fresh Index!!")

if __name__ == "__main__":
    run_ingestion_pipeline()

