import os
import streamlit as st
from llm_handler import query_assistant
from ingestion import run_ingestion_pipeline
import config

# 1. Page Metadata Configuration
st.set_page_config(
    page_title="Multi-Doc Research Assistant",
    page_icon="🤖",
    layout="wide"
)

# Ensure targeted data folder exists locally
os.makedirs(config.DATA_DIR, exist_ok=True)

# 2. Sidebar Document Management Widget
with st.sidebar:
    st.header("📂 Document Management")
    st.write(
        "Upload your PDFs and click 'Process & Index Documents'. The system will  parse, chunk, and index them for semantic search."
    )

    # Accept multiple PDF files and save them to the data directory
    uploaded_files = st.file_uploader(
        "Select PDF files to upload",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process & Index Documents", use_container_width=True):
        if uploaded_files:
            with st.status("Uploading and processing documents...", expanded=True) as status:
                status.write("Clearing old documents and uploading new files...")

                # Clear previous documents from the data directory to avoid confusion with old files
                for existing_file in os.listdir(config.DATA_DIR):
                    file_path = os.path.join(config.DATA_DIR, existing_file)
                    if os.path.isfile(file_path):
                        os.remove(file_path)

                st.write("Uploading new files to data directory...")
                for uploaded_file in uploaded_files:
                    target_path = os.path.join(config.DATA_DIR, uploaded_file.name)
                    with open(target_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    status.write(f"'{uploaded_file.name}' uploaded successfully!")

                st.write("Extracting text and generating local vector spaces...")
                success = run_ingestion_pipeline()
                
                if success:
                    status.update(label="Document processing and indexing complete!", state="complete", expanded=False)
                    st.success("Database successfully initialized!")

                else:
                    status.update(label="Document processing failed. Please try again.", state="error")

        else:
            st.warning("Please upload at least one PDF file to proceed.")

# 3. Main Chat Interface
st.title("🤖 Multi-Document Research Assistant")
st.caption("Powered by Gemini 3.5 Flash & Local ChromaDB Index")

# 3. Initialize Memory Vault (Session State)
# If 'chat_history' does not exist yet, create an empty list to track messages
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# 4. Render Previous Chat History
# Loop through the vault and draw previous exchanges to the screen
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 5. Handle Live User Input
# st.chat_input creates a sticky input text box at the bottom of the viewport
if user_query := st.chat_input("Ask something about your uploaded documents..."):

    # Display user's message immediately on the screen
    with st.chat_message("user"):
        st.markdown(user_query)

    # Append user's message to persistent session vault
    st.session_state.chat_history.append({"role": "user", "content": user_query})

    # Trigger AI generation phase with a visual loading spinner
    with st.chat_message("assistant"):
        with st.spinner("Analyzing indexed text segments and invoking Gemini..."):
            try:
                # Direct safety check to verify that the vector database has been initialized before querying
                if not os.path.exists(config.DB_DIR):
                    response = "⚠️ No active database index found on disk. Please upload a PDF in the sidebar and click 'Process & Index Documents.'"
                
                else:
                    response = query_assistant(user_query)
                    
                st.markdown(response)

                # Append assistant's responses to vault
                st.session_state.chat_history.append({"role": "assistant", "content": response})

            except Exception as e:
                error_msg = f"An error occurred during processing: {str(e)}"
                st.error(error_msg)


