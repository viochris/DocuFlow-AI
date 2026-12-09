# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# Standard library utilities for filesystem operations and temporary file handling
import os
import tempfile

# Core web framework and LangChain document loaders
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, TextLoader


# ==============================================================================
# 1. SESSION STATE INITIALIZATION
# ==============================================================================
# Initialize required Streamlit session state variables for persistence across reruns
def init_state():
    """
    Initializes Streamlit session state variables to persist data across reruns.
    This ensures that chat history, uploaded files, and vector stores are not lost
    when the user interacts with the UI.
    """
    # Initialize chat message history list
    if "message" not in st.session_state:
        st.session_state.message = []
    
    # Track already processed filenames to prevent duplicate embedding
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []
    
    # Initialize FAISS vector database placeholder
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    
    # Initialize conversational chain memory list
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


# ==============================================================================
# 2. STATE RESET & CALLBACK HANDLERS
# ==============================================================================
# Perform a hard session reset when the API key is updated
def change_on_api_key():
    """
    Callback function triggered when the API Key input changes.
    It performs a hard reset of the session to ensure security and 
    clears any previous agents initialized with the old key.
    """
    # Clear visual chat history and processed file records
    st.session_state.message = []
    st.session_state.processed_files = []
    st.session_state.chat_history = []
    
    # Remove active vectorstore and QA chain instances from memory
    st.session_state.pop("vectorstore", None)
    st.session_state.pop("qa_chain", None)

    st.toast("API Key updated. Session reset.", icon="🔄")


# Manually reset conversation history and vectorstore while retaining API configuration
def reset_state():
    """
    Resets the conversation and memory manually via the Reset button.
    This clears the context but keeps the current configuration (like API Key).
    """
    # Clear visual chat history and processed file records
    st.session_state.message = []
    st.session_state.processed_files = []
    st.session_state.chat_history = []
    
    # Remove backend vectorstore and QA chain instances
    st.session_state.pop("vectorstore", None)
    st.session_state.pop("qa_chain", None)

    st.toast("Conversation & memory cleared.", icon="🧹")


# Invalidate the active QA chain to force re-initialization on parameter changes
def reset_agent():
    """
    Clears the current QA chain from the session state.
    
    This is typically called when model parameters (like temperature or language) 
    are modified, forcing the system to rebuild the agent with new settings 
    on the next run.
    """
    st.session_state.pop("qa_chain", None)


# ==============================================================================
# 3. DOCUMENT INGESTION & FILE PROCESSING
# ==============================================================================
# Extract LangChain Document objects from uploaded files using temporary disk storage
def process_file(uploaded_file):
    """
    Processes an uploaded file (PDF, CSV, TXT, MD) to extract its text content.

    This function creates a temporary file on the disk to accommodate LangChain loaders,
    selects the appropriate loader based on the file extension, and handles specific
    reading errors (like encoding or encryption).

    Args:
        uploaded_file: The file object uploaded via the Streamlit widget.

    Returns:
        List[Document] | None: A list of LangChain Document objects if successful, 
                               or None if the format is unsupported or an error occurs.
    """
    # Extract original filename and file extension
    filename = uploaded_file.name
    file_ext = os.path.splitext(filename)[-1]

    # Persist uploaded binary payload to a temporary file for LangChain loader compatibility
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    loader = None

    try:
        # Route file to the appropriate document loader based on extension
        if file_ext.lower() == ".pdf" or filename.lower().endswith(".pdf"):
            loader = PyPDFLoader(tmp_file_path)
            
        elif file_ext.lower() == ".csv" or filename.lower().endswith(".csv"):
            loader = CSVLoader(tmp_file_path, encoding="utf-8")
            
        elif file_ext.lower() in [".txt", ".md"] or filename.lower().endswith((".txt", ".md")):
            loader = TextLoader(tmp_file_path, encoding="utf-8")
            
        else:
            st.warning(f"⚠️ Unsupported File Format: '{file_ext}'. Please upload PDF, CSV, MD, or TXT files only.")
            return None

        # Parse and return extracted documents
        return loader.load()

    # Exception handling for document parsing and encoding failures
    except Exception as e:
        error_message = str(e)
        
        # Handle non-UTF-8 text encoding errors
        if "codec" in error_message or "decode" in error_message:
            st.error("🔤 **Read Error: Invalid Text Encoding**")
            st.warning(
                """
                **Explanation:** The uploaded file uses a text encoding format that is not supported (likely ANSI or ISO-8859-1).
                
                **Solution:** Open your file in a text editor (like Notepad) and save it specifically with **UTF-8** encoding, then try uploading again.
                """
            )

        # Handle corrupt, encrypted, or password-protected PDF errors
        elif "PDF" in error_message or "EOF" in error_message:
            st.error("📄 **Read Error: Cannot Process PDF**")
            st.info("The PDF file appears to be corrupted, encrypted, or password-protected. Please ensure the file is accessible and try again.")

        # Handle all other unexpected file processing errors
        else:
            st.error("⚠️ **File Processing Failed**")
            st.write(f"**Technical Details:** `{error_message}`")

        return None

    finally:
        # Remove temporary file from disk after processing completes or fails
        if os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)
