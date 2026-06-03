from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

import config

def initialize_vector_db():
    """Reconnects safely to the existing ChromaDB on disk."""
    # The exact same embedding model used for ingestion
    embedding_function = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)

    # Reload the indexed vector database
    vector_db = Chroma(
        persist_directory=config.DB_DIR,
        embedding_function=embedding_function
    )
    return vector_db

def query_assistant(user_question: str):
    print(f"\n--- Processing Query: '{user_question}' ---")

    # 1. Access the indexed vector database
    db = initialize_vector_db()

    # 2. Perform a semantic similarity search
    # Retrive the top k closest matching chunks
    print("Searching vector db for relevant chunks...")
    relevant_chunks = db.similarity_search(user_question, k=5)
    print(f"Retrieved {len(relevant_chunks)} relevant chunks for the LLM.")

    # --- TEMPORARY DEBUG LOOP TO PRINT RETRIEVED TEXT ---
    print("\n================== RETRIEVED CHUNK INSPECTION ==================")
    for idx, chunk in enumerate(relevant_chunks):
        print(f"\n[Chunk {idx + 1} Content Preview]:")
        # Print the first 150 characters of each retrieved slice to verify contents
        print(chunk.page_content[:150].replace('\n', ' ') + "...")
    print("===============================================================\n")
    # -------------------------------------------------------------

    # 3. Concatenate text contents into one string
    context_text = "\n\n---\n\n".join([chunk.page_content for chunk in relevant_chunks])

    # 4. Synthesize the system blueprint prompt
    system_prompt = (
        "You are a professional technical research assistant.\n"
        "Answer the user's question using ONLY the provided document context below.\n"
        "If the answer cannot be found or deduced from the context, state clearly: "
        "'I cannot find the answer within the provided documentation.'\n"
        "Do not make up facts or extrapolate outside the provided bounds.\n\n"
        f"--- CONTEXT BACKGROUND ---\n{context_text}\n\n"
        f"--- USER QUESTION --- \n{user_question}"        
    )

    # 5. Connect to the Google's cloud server using secure environment key
    print(f"Invoking Google API Cloud connection via {config.LLM_MODEL_NAME}...")
    llm = ChatGoogleGenerativeAI(
        model=config.LLM_MODEL_NAME,
        temperature=0.2, # Lower temperature means more deterministic, fact-driven answers
        disable_streaming=True
    )

    # 6. Execute the model call
    response = llm.invoke(system_prompt)

    # --- CLEAN UP TEXT OUTPUT ---
    # If the response returns a list of content blocks, extract the text string directly
    if isinstance(response.content, list):
        text_output = response.content[0].get('text', '')
    else:
        text_output = response.content

    return text_output


# Verification block for testing execution
if __name__ == "__main__":
    test_query = "Explain the main findings and methodologies used in the research papers I uploaded."
    answer = query_assistant(test_query)
    print(f"\n💡 Response:\n{answer}")