import streamlit as st
from llm_handler import query_assistant

# 1. Page Metadata Configuration
st.set_page_config(
    page_title="Multi-Doc Research Assistant",
    page_icon="🤖",
    layout="centered"
)

# 2. Main Visual Header
st.title("Multi-Document Research Assistant")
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
if user_query := st.chat_input("Ask something about your research documents..."):

    # Display user's message immediately on the screen
    with st.chat_message("user"):
        st.markdown(user_query)

    # Append user's message to persistent session vault
    st.session_state.chat_history.append({"role": "user", "content": user_query})

    # Trigger AI generation phase with a visual loading spinner
    with st.chat_message("assistant"):
        with st.spinner("Analyzing indexed text segments and invoking Gemini..."):
            try:
                # Call backend inference script
                response = query_assistant(user_query)
                st.markdown(response)

                # Append assistant's responses to vault
                st.session_state.chat_history.append({"role": "assistant", "content": response})

            except Exception as e:
                error_msg = f"An error occurred during processing: {str(e)}"
                st.error(error_msg)


