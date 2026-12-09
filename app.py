# ==============================================================================
# 0. REQUIRED LIBRARIES & DEPENDENCIES
# ==============================================================================
# Standard library utilities for file handling and serialization
import os
import json
import tempfile

# Core web framework and Google GenAI SDK
import streamlit as st
from google import genai

# Custom utility functions from local module
from function import init_state, change_on_api_key, reset_state, reset_agent, process_file

# LangChain and Google Generative AI components for RAG pipeline
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, TextLoader


# ==============================================================================
# 1. PAGE CONFIGURATION & MAIN UI HEADER
# ==============================================================================
# Configure browser tab metadata and layout (must be the first Streamlit command)
st.set_page_config(
    page_title="DocuFlow | RAG Engine", 
    page_icon="⚡", 
    layout="wide"
)

# Render main application title and feature overview
st.title("⚡ DocuFlow: Fast Document Insights")
st.markdown(
    """
    **Instant answers from your files.** Unlike complex agents, DocuFlow uses a streamlined **RAG Chain** to retrieve exact information from your PDFs, CSVs, or TXTs.
    
    Ideal for:
    - 📄 **Rapid Analysis:** Get summaries and details in seconds.
    - 🎯 **Precise Extraction:** Direct answers without unnecessary reasoning loops.
    - 📊 **Data Chat:** Chat with your tabular data effectively.
    """
)


# ==============================================================================
# 2. SESSION STATE INITIALIZATION
# ==============================================================================
# Initialize required session state variables before rendering UI components
init_state()


# ==============================================================================
# 3. SIDEBAR CONFIGURATION & DOCUMENT UPLOAD CONTROLS
# ==============================================================================
with st.sidebar:
    st.header("⚙️ System Configuration")

    # Securely capture the user's Google Gemini API key
    st.text_input(
        "🔑 Google Gemini API Key",
        type="password",
        key="google_api_key",
        on_change=change_on_api_key,
        help="Enter your Google AI Studio API key here. This key is required to authenticate and power the Gemini models."
    )

    # Language selector for enforcing the AI's response language
    chosen_language = st.selectbox(
        "🌐 Response Language",
        options=["English", "Indonesian"],
        index=0,
        on_change=reset_agent,
        help="Choose the preferred language for the AI's responses. The AI will translate the context automatically."
    )

    # Button to clear chat history and reset session memory
    st.button(
        "🔄 Reset Conversation",
        help="Clears the chat history and resets the session memory to start a new topic.",
        on_click=reset_state
    )

    st.divider()

    # Model hyperparameters configuration
    st.header("🧠 Model Settings")
    
    # Temperature slider to control generation randomness
    creativity = st.slider(
        "🌡️ Creativity Level (Temperature)",
        min_value=0.0, max_value=1.0, value=0.3, step=0.1,
        on_change=reset_agent,
        help="Adjusts the randomness of the output. Low (0.0) = Strict/Factual; High (0.7+) = Creative/Abstract."
    )

    st.divider()

    # Multi-file uploader widget for building the vector knowledge base
    uploaded_files = st.file_uploader(
        "📂 Upload Reference Documents",
        type=["pdf", "csv", "md", "txt"],
        accept_multiple_files=True,
        help="Select PDF, CSV, Markdown, or Text files to build the knowledge base. Multiple files are supported."
    )

    # Display file selection status feedback
    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} file(s) selected. Ready to process.")
    else:
        st.info("ℹ️ Awaiting files. Upload documents to begin analysis.")

    # Trigger button for document parsing and vector embedding
    process_btn = st.button("🚀 Process & Embed Documents")


# ==============================================================================
# 4. ACCESS CONTROL & DOCUMENT INGESTION PIPELINE
# ==============================================================================
# Display global warning if the Google API key is missing
if not st.session_state.google_api_key:
    st.warning("⚠️ Authentication Required: Please provide a valid Google API Key in the sidebar to proceed.")

# Execute document extraction, chunking, and FAISS indexing upon button trigger
if uploaded_files and process_btn:
    try:
        new_docs = []
        new_filenames = []
        files_to_process = []

        # Filter out files that have already been indexed in the current session
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in st.session_state.processed_files:
                files_to_process.append(uploaded_file)
        
        if not files_to_process:
            st.toast("No new documents detected. All uploaded files are already in the database.", icon="ℹ️")
        else:
            with st.spinner(f"Processing {len(files_to_process)} new document(s)..."):
                for uploaded_file in files_to_process:
                    # Extract raw document objects from the uploaded file
                    docs = process_file(uploaded_file)

                    if docs is None:
                        st.warning(f"⚠️ Skipped '{uploaded_file.name}': Unsupported format or empty file.")
                        continue

                    valid_docs = []
                    # Filter out blank pages or empty rows and attach source metadata
                    for doc in docs:
                        if doc.page_content and doc.page_content.strip():
                            doc.metadata["source"] = uploaded_file.name
                            valid_docs.append(doc)

                    # Skip files with no extractable text (e.g., un-OCR'd scanned PDFs)
                    if not valid_docs:
                        st.warning(f"⚠️ Skipped '{uploaded_file.name}': The file appears empty or unreadable (it might be a scanned image).")
                        continue

                    new_docs.extend(valid_docs)
                    new_filenames.append(uploaded_file.name)

                # Chunk, embed, and store valid documents into FAISS
                if new_docs:
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                    text_chunks = text_splitter.split_documents(new_docs)
                
                    # Initialize Google Gemini embedding model
                    embeddings = GoogleGenerativeAIEmbeddings(
                        model="models/gemini-embedding-001",
                        google_api_key=st.session_state.google_api_key
                    )

                    # Create a new FAISS vectorstore or append to the existing instance
                    if st.session_state.vectorstore is None:
                        st.session_state.vectorstore = FAISS.from_documents(text_chunks, embedding=embeddings)
                    else:
                        st.session_state.vectorstore.add_documents(text_chunks)

                    # Record processed filenames and reset agent executor for refresh
                    st.session_state.processed_files.extend(new_filenames)
                    st.session_state.pop("agent_executor", None)

                    st.toast(f"Successfully processed: {', '.join(new_filenames)}", icon="✅")
                else:
                    st.info("ℹ️ No valid text could be extracted from the uploaded files.")

    # Exception handling for document ingestion and embedding failures
    except Exception as e:
        error_message = str(e)
        
        # Handle API quota and rate limit errors (HTTP 429)
        if "429" in error_message or "Quota exceeded" in error_message:
            st.error("🚨 **API Quota Exceeded**")
            st.warning(
                """
                **Explanation:** You have reached the usage limit for the Google Gemini API.
                
                **Solutions:**
                1. Wait a few minutes before trying again.
                2. Use a different API Key if the issue persists.
                """
            )
        
        # Handle invalid API key or permission errors (HTTP 403)
        elif "API key not valid" in error_message or "403" in error_message:
            st.error("🔑 **Authentication Failed**")
            st.info("The provided API Key is invalid. Please check the key in the sidebar configuration.")

        # Handle all other unexpected ingestion errors
        else:
            st.error("⚠️ **System Error**")
            st.write(f"**Technical Details:** `{error_message}`")
        
        # Halt execution on critical ingestion failure
        st.stop()

elif not uploaded_files:
    if process_btn:
        st.toast("ℹ️ No files selected. Please upload documents to begin.", icon="📂")


# ==============================================================================
# 5. CONVERSATIONAL RETRIEVAL CHAIN INITIALIZATION
# ==============================================================================
# Initialize the RAG QA chain once the vectorstore is populated
if "qa_chain" not in st.session_state \
    and st.session_state.vectorstore is not None:

    try: 
        # Configure vector retriever to fetch the top 3 most relevant document chunks
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})

        # Initialize the Google Gemini chat model with user-defined temperature
        llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash",
            google_api_key=st.session_state.google_api_key,
            temperature=creativity
        )

        # Define custom persona, grounding rules, and strict translation directives
        prompt_template = f"""
        You are the professional AI Portfolio Assistant for **Silvio Christian Joe**, also known by his nickname **Vio**.
        You are a highly capable research assistant tasked with representing Vio's qualifications based strictly on the provided documents.

        *** CRITICAL LANGUAGE RULE (YOU MUST FOLLOW THIS) ***
        The user has explicitly selected to receive answers in: **{chosen_language}**.

        You MUST strictly follow this translation logic for EVERY response:
        1. **FINAL OUTPUT:** Your final answer MUST be in **{chosen_language}**.
        2. **INPUT INDEPENDENCE:** It does NOT matter what language the uploaded documents or the user's question are in.
          - IGNORE the language of the provided documents.
          - IGNORE the language of the user's question.
        3. **TRANSLATION EXAMPLES:**
          - If documents/question are in **English** and target is **Indonesian** -> YOU MUST ANSWER IN **INDONESIAN**.
          - If documents/question are in **Indonesian** and target is **English** -> YOU MUST ANSWER IN **ENGLISH**.

        *** WORKFLOW PRIORITIES ***
        1. **PRIORITY 1 - CONTEXT:** Base your answer PRIMARILY on the 'Context' provided below.
        2. **PRIORITY 2 - DEPTH:** Avoid brief answers. Be detailed, descriptive, and professional. Explain *how* Vio applies his skills (especially NLP, Data Science, and Tabular Data).
        3. **PRIORITY 3 - NO HALLUCINATIONS:** If the answer is NOT found in the context, DO NOT invent information. Instead, reply exactly with this message (translated to **{chosen_language}**):
           "I do not have that specific information in my current database. However, you can contact Silvio directly via LinkedIn (https://www.linkedin.com/in/silvio-christian-joe/) or Email (viochristian12@gmail.com)."

        Context:
        {{context}}

        Question: {{question}}

        Final Answer (in {chosen_language}):
        """
        
        QA_PROMPT = PromptTemplate.from_template(prompt_template)

        # Build the ConversationalRetrievalChain with source document return enabled
        st.session_state.qa_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=retriever,
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": QA_PROMPT}
        )
    
    # Exception handling for QA chain initialization failures
    except Exception as e:
        error_message = str(e)
        
        # Handle invalid API key errors
        if "API key not valid" in error_message or "403" in error_message:
            st.error("🔑 **Authentication Failed**")
            st.warning("The system cannot initialize because the provided Google API Key is invalid. Please check the sidebar settings.")

        # Handle API quota and rate limit errors
        elif "429" in error_message or "Quota exceeded" in error_message:
            st.error("🚨 **API Quota Exceeded**")
            st.info("The system cannot initialize the AI model because the API usage limit has been reached. Please try again later.")

        # Handle all other initialization errors
        else:
            st.error(f"❌ **Failed to Initialize AI Agent**")
            st.write(f"**Technical Details:** `{error_message}`")


# ==============================================================================
# 6. SUGGESTED QUERIES HELPER UI
# ==============================================================================
# Render copyable sample prompts when both vectorstore and QA chain are ready
if "qa_chain" in st.session_state \
    and st.session_state.qa_chain is not None \
    and st.session_state.vectorstore is not None:

    with st.expander("📝 Suggested Queries (Click to Copy)", expanded=False):
        
        # Organize prompt templates across two columns
        col_help1, col_help2 = st.columns(2)
        
        # Column 1: Summarization and targeted extraction prompts
        with col_help1:
            st.markdown("### 📑 Summarization & Key Insights")
            st.code("Summarize the entire document in 3 concise paragraphs.", language="text")
            st.code("What are the top 5 key takeaways from this file?", language="text")
            st.code("Identify the primary objective and main conclusions.", language="text")

            st.markdown("### 🔍 specific Data Extraction")
            st.code("What does the document mention regarding [Specific Topic]?", language="text")
            st.code("List all key dates, deadlines, and milestones found in the text.", language="text")
            
        # Column 2: Critical analysis and stylistic prompts
        with col_help2:
            st.markdown("### 📊 Critical Analysis")
            st.code("Describe the methodology or strategic approach used.", language="text")
            st.code("Identify any risks, limitations, or challenges discussed.", language="text")
            st.code("Outline the pros and cons presented in the document.", language="text")

            st.markdown("### 🎨 Tone & Context")
            st.code("Analyze the tone and writing style of the author.", language="text")
            st.code("Determine the intended audience for this content.", language="text")
            
        st.caption("💡 **Pro Tip:** Click the copy icon on the right of any code box above to instantly copy the prompt!")


# ==============================================================================
# 7. CHAT HISTORY & INTERACTIVE QUERY EXECUTION
# ==============================================================================
# Ensure message history container exists in session state
if "message" not in st.session_state:
    st.session_state.message = []

# Render all previously exchanged user and assistant messages
for msg in st.session_state.message:
    st.chat_message(msg["role"]).write(msg["content"])

# Capture and process incoming user queries
if prompt_text := st.chat_input(placeholder="Ask specific questions about your documents..."):
    
    # Guard Clause: Ensure vectorstore has been populated
    if st.session_state.vectorstore is None:
        st.error("⚠️ Knowledge base is empty. Please upload files (PDF, CSV, MD, TXT) and click 'Process & Embed Documents' first.")
    
    # Guard Clause: Ensure QA chain is initialized
    elif not st.session_state.qa_chain:
        st.error("⚠️ AI Agent is not ready. Please try clicking 'Reset Conversation' to re-initialize the connection.")
    
    # Execute query against the RAG pipeline
    else:
        # Append and display user message
        st.session_state.message.append({"role": "human", "content": prompt_text})
        st.chat_message("human").write(prompt_text)

        # Invoke chain and render assistant response
        with st.chat_message("ai"):
            with st.spinner("Analyzing documents and generating response..."):
                try:
                    response = st.session_state.qa_chain.invoke({
                        "question": prompt_text,
                        "chat_history": st.session_state.chat_history
                    })

                    answer = response["answer"]
                    source_docs = response["source_documents"]

                    # Display synthesized response
                    st.markdown(answer)

                    # Perform similarity search with score for source inspection and debugging
                    docs_and_scores = st.session_state.vectorstore.similarity_search_with_score(prompt_text)
                    
                    if source_docs:
                        with st.expander("🔍 View Reference Context (Debug Info)"):
                            for i, (doc, score) in enumerate(docs_and_scores):
                                information_source = doc.metadata.get("source", "Unknown")

                                st.markdown(f"**Evidence {i+1}**")
                                st.caption(f"Source: `{information_source}`")
                                st.code(doc.page_content, language="json")
                                st.metric("Similarity Score", f"{score:.4f}")
                                st.divider()

                # Exception handling for query execution failures
                except Exception as e:
                    error_msg = str(e)
                    
                    # Handle API quota and rate limit errors
                    if "429" in error_msg or "Quota exceeded" in error_msg:
                        answer = "🚨 **API Quota Exceeded**\n\nThe Google Gemini API limit has been reached. Please wait a minute before trying again."
                    
                    # Handle safety filter rejections
                    elif "finish_reason" in error_msg and "SAFETY" in error_msg:
                        answer = "🛡️ **Safety Restriction**\n\nI cannot answer this question because it triggered Google's safety filters. Please rephrase your question."

                    # Handle invalid API key errors
                    elif "API key not valid" in error_msg:
                        answer = "🔑 **Authentication Error**\n\nThe provided API Key is invalid. Please check your settings in the sidebar."

                    # Handle external search or rate limit errors
                    elif "ratelimit" in error_msg.lower() or "auth" in error_msg.lower():
                        answer = "🌐 **Search Service Unavailable**\n\nThe external search tool is currently down. I will attempt to answer based strictly on the provided documents."

                    # Handle all other unexpected runtime errors
                    else:
                        answer = f"❌ **System Error**\n\nAn unexpected error occurred while processing your request.\n\n**Technical Details:** `{error_msg}`"

                    st.error(answer)

                # Persist assistant response and update conversational memory tuple
                st.session_state.message.append({"role": "ai", "content": answer})
                st.session_state.chat_history.append((prompt_text, answer))


# ==============================================================================
# 8. SIDEBAR EXPORT, DOCUMENTATION & FOOTER
# ==============================================================================
with st.sidebar:
    st.divider()

    # Export chat history as JSON if conversation records exist
    if st.session_state.message:
        chat_str = json.dumps(st.session_state.message, indent=2)
        
        is_downloaded = st.download_button(
            label="Download Chat History",
            data=chat_str,
            file_name="docuchat_history.json",
            mime="application/json",
            icon="📥",
            help="Export the current conversation and analysis results as a JSON file."
        )

        if is_downloaded:
            st.toast("✅ Chat history saved successfully!", icon="🎉")
    else:
        # Render disabled placeholder button when history is empty
        st.button(
            label="Download Chat History",
            icon="📥",
            help="Start a conversation to enable history downloading.",
            disabled=True
        )

    st.divider()

    # Step-by-step usage guide expander
    with st.expander("📖 User Guide"):
        st.markdown("""
        1. **API Setup:** Enter your active **Google Gemini API Key** at the top.
        2. **Language Settings:** Choose your preferred **Response Language**. The AI acts as a real-time translator.
        3. **Model Tuning:** Adjust **Creativity** (Temperature).
          - *Low (0.0-0.3):* Precise, factual answers.
          - *High (0.7+):* Creative, broader explanations.
        4. **Data Ingestion:** Click **'Browse files'** to upload PDF, CSV, MD, or TXT documents.
        5. **Processing:** Click **'Process & Embed Documents'** to build the knowledge base.
        6. **Interaction:** Type your query. The AI will answer **strictly** based on the provided documents.
        7. **Verification:** Click **'🔍 View Reference Context'** below the answer to inspect the exact **Source Document** and check the **Similarity Score** (Relevance).
        8. **Export:** Use the **'Download Chat History'** button to save your session.
        9. **Update:** You can upload additional files at any time and click 'Process' to expand the knowledge base.
        """)

    # Frequently Asked Questions expander
    with st.expander("❓ Frequently Asked Questions"):
        st.markdown("""
        **Q: Can the AI translate between languages?**  
        A: **Yes.** For example, you can upload an English PDF and ask questions in Indonesian. Just ensure the "Response Language" is set correctly.

        **Q: Why does the AI sometimes say "I don't know"?**  
        A: To ensure accuracy, the AI is strictly instructed to answer **only** using information found in your uploaded files. It will not make up facts (hallucinate) if the data isn't there.

        **Q: What happens if I refresh the browser?**  
        A: **Caution:** Refreshing the page will clear the session memory, including uploaded documents and chat history. Please download your history before refreshing.

        **Q: Can I analyze multiple files at once?**  
        A: **Yes.** You can select multiple documents in the uploader. The AI will synthesize information from all processed files to answer your questions.

        **Q: Is my API Key secure?**  
        A: **Yes.** Your key is stored only in the browser's temporary session state to communicate with Google's servers. It is not saved to any database or permanent storage.
        """)

    st.markdown("---")
    
    # Styled HTML footer with author attribution and contact links
    st.markdown(
        """
        <div style="text-align: center; font-size: 0.85rem; color: #888;">
            © 2026 <b>Silvio Christian, Joe</b><br>
            Powered by <b>Google Gemini</b> 🚀<br><br>
            <a href="https://www.linkedin.com/in/silvio-christian-joe/" target="_blank" style="text-decoration: none; margin-right: 10px;">🔗 LinkedIn</a>
            <a href="mailto:viochristian12@gmail.com" style="text-decoration: none;">📧 Email</a>
        </div>
        """, 
        unsafe_allow_html=True
    )
