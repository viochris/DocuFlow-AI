import os
import json
import tempfile
import streamlit as st
from google import genai

# Import custom utility functions from local module
from function import init_state, change_on_api_key, reset_state, reset_agent, process_file

# Import LangChain and Google Generative AI components
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, TextLoader
from langchain.tools.retriever import create_retriever_tool
from langchain import hub
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler

# --- 1. PAGE CONFIGURATION ---
# Sets the browser tab title, favicon, and layout. 
# This must always be the first Streamlit command in the script.
st.set_page_config(
    page_title="DocuFlow | RAG Engine", 
    page_icon="⚡", 
    layout="wide"
)

# --- 2. MAIN UI HEADER ---
st.title("⚡ DocuFlow: Fast Document Insights")
st.markdown(
    """
    **Instant answers from your files.** Unlike complex agents, DocuFlow uses a streamlined **RAG Chain** to retrieve exact information from your PDFs, CSVs, or TXTs.
    
    Ideal for:
    * 📄 **Rapid Analysis:** Get summaries and details in seconds.
    * 🎯 **Precise Extraction:** Direct answers without unnecessary reasoning loops.
    * 📊 **Data Chat:** Chat with your tabular data effectively.
    """
)

# --- 3. SESSION INITIALIZATION ---
# Initialize session state variables (memory) before loading the rest of the app
init_state()

# --- SIDEBAR CONFIGURATION ---
with st.sidebar:
    st.header("⚙️ System Configuration")

    # 1. API Key Input
    # Captures the user's Google API Key securely (masked input).
    st.text_input(
        "🔑 Google Gemini API Key",
        type="password",
        key="google_api_key",
        on_change=change_on_api_key,
        help="Enter your Google AI Studio API key here. This key is required to authenticate and power the Gemini models."
    )

    # 2. Language Selection
    # Allows the user to choose the output language for the AI.
    chosen_language = st.selectbox(
        "🌐 Response Language",
        options=["English", "Indonesian"],
        index=0,
        on_change=reset_agent,
        help="Choose the preferred language for the AI's responses. The AI will translate the context automatically."
    )

    # 3. Reset Button
    # clear the chat history and memory to start fresh.
    st.button(
        "🔄 Reset Conversation",
        help="Clears the chat history and resets the session memory to start a new topic.",
        on_click=reset_state
    )

    st.divider()

    # 4. Model Parameters
    st.header("🧠 Model Settings")
    
    # Temperature Slider
    # Controls the randomness/creativity of the model's output.
    creativity = st.slider(
        "🌡️ Creativity Level (Temperature)",
        min_value=0.0, max_value=1.0, value=0.3, step=0.1,
        on_change=reset_agent,
        help="Adjusts the randomness of the output. Low (0.0) = Strict/Factual; High (0.7+) = Creative/Abstract."
    )

    st.divider()

    # 5. File Upload Section
    uploaded_files = st.file_uploader(
        "📂 Upload Reference Documents",
        type=["pdf", "csv", "md", "txt"],
        accept_multiple_files=True,
        help="Select PDF, CSV, Markdown, or Text files to build the knowledge base. Multiple files are supported."
    )

    # File Status Indicators
    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} file(s) selected. Ready to process.")
    else:
        st.info("ℹ️ Awaiting files. Upload documents to begin analysis.")

    # Process Button
    process_btn = st.button("🚀 Process & Embed Documents")

# --- MAIN PAGE ACCESS CONTROL ---
# Blocks the main UI if the API Key is missing.
if not st.session_state.google_api_key:
    st.warning("⚠️ Authentication Required: Please provide a valid Google API Key in the sidebar to proceed.")

if uploaded_files and process_btn:
    try:
        new_docs = []
        new_filenames = []
        files_to_process = []

        # Filter out files that have already been processed to save resources
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in st.session_state.processed_files:
                files_to_process.append(uploaded_file)
        
        # Check if there are any new files to process
        if not files_to_process:
            st.toast("No new documents detected. All uploaded files are already in the database.", icon="ℹ️")
        else:
            with st.spinner(f"Processing {len(files_to_process)} new document(s)..."):
                for uploaded_file in files_to_process:
                    # Extract raw documents from the file
                    docs = process_file(uploaded_file)

                    if docs is None:
                        st.warning(f"⚠️ Skipped '{uploaded_file.name}': Unsupported format or empty file.")
                        continue

                    valid_docs = []
                    # Filter out empty pages/rows
                    for doc in docs:
                        if doc.page_content and doc.page_content.strip():
                            # Attach the source filename to the metadata for reference
                            doc.metadata["source"] = uploaded_file.name
                            valid_docs.append(doc)

                    # Handle case where the file contains no extractable text (e.g., Scanned Images)
                    if not valid_docs:
                        st.warning(f"⚠️ Skipped '{uploaded_file.name}': The file appears empty or unreadable (it might be a scanned image).")
                        continue

                    new_docs.extend(valid_docs)
                    new_filenames.append(uploaded_file.name)

                # Embed and Store the documents if valid text was found
                if new_docs:
                    # Split text into smaller chunks for better retrieval
                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                    text_chunks = text_splitter.split_documents(new_docs)
                
                    # Initialize Google Gemini Embeddings
                    embeddings = GoogleGenerativeAIEmbeddings(
                        model="models/gemini-embedding-001",
                        google_api_key=st.session_state.google_api_key
                    )

                    # Add to vector store (Create new or Append to existing)
                    if st.session_state.vectorstore is None:
                        st.session_state.vectorstore = FAISS.from_documents(text_chunks, embedding=embeddings)
                    else:
                        st.session_state.vectorstore.add_documents(text_chunks)

                    # Update session state
                    st.session_state.processed_files.extend(new_filenames)
                    
                    # Clear previous agent executor to force a refresh with new data
                    st.session_state.pop("agent_executor", None)

                    st.toast(f"Successfully processed: {', '.join(new_filenames)}", icon="✅")
                else:
                    # If new_docs is empty (all uploaded files were empty/unreadable)
                    st.info("ℹ️ No valid text could be extracted from the uploaded files.")

    # --- ADVANCED ERROR HANDLING ---
    except Exception as e:
        error_message = str(e)
        
        # 1. Check for Quota/Rate Limit issues (Google Gemini API Specific)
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
        
        # 2. Check for Invalid API Key
        elif "API key not valid" in error_message or "403" in error_message:
            st.error("🔑 **Authentication Failed**")
            st.info("The provided API Key is invalid. Please check the key in the sidebar configuration.")

        # 3. Handle other errors (Network, parsing, etc.)
        else:
            st.error("⚠️ **System Error**")
            st.write(f"**Technical Details:** `{error_message}`")
        
        # Stop execution so the app doesn't look broken below
        st.stop()
elif not uploaded_files:
    if process_btn:
        st.toast("ℹ️ No files selected. Please upload documents to begin.", icon="📂")
                
# Check if the QA Chain is missing BUT the vector database is ready
if "qa_chain" not in st.session_state \
    and st.session_state.vectorstore is not None:

    try: 
        # 1. Create a Retriever
        # 'k=3' means the AI will retrieve the top 3 most relevant chunks from the docs
        retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})

        # 2. Initialize the LLM (Google Gemini)
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=st.session_state.google_api_key,
            temperature=creativity
        )

        # 3. Define the Custom Persona & Instructions
        # This prompt forces the AI to act as a specific portfolio assistant with strict language rules.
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

        # 4. Build the Conversational Chain
        st.session_state.qa_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=retriever,
            return_source_documents=True, # Required to display source evidence in the UI
            combine_docs_chain_kwargs={"prompt": QA_PROMPT}
        )
    
    # --- ADVANCED ERROR HANDLING ---
    except Exception as e:
        error_message = str(e)
        
        # 1. Handle Invalid API Key (Authentication Error)
        if "API key not valid" in error_message or "403" in error_message:
            st.error("🔑 **Authentication Failed**")
            st.warning("The system cannot initialize because the provided Google API Key is invalid. Please check the sidebar settings.")

        # 2. Handle Quota Limits (Rate Limiting)
        elif "429" in error_message or "Quota exceeded" in error_message:
            st.error("🚨 **API Quota Exceeded**")
            st.info("The system cannot initialize the AI model because the API usage limit has been reached. Please try again later.")

        # 3. Handle Other System Errors
        else:
            st.error(f"❌ **Failed to Initialize AI Agent**")
            st.write(f"**Technical Details:** `{error_message}`")

# --- HELPER UI: SUGGESTED QUESTIONS ---
# Only display suggestions if the AI Agent is fully initialized and ready
if "qa_chain" in st.session_state \
    and st.session_state.qa_chain is not None \
    and st.session_state.vectorstore is not None:

    with st.expander("📝 Suggested Queries (Click to Copy)", expanded=False):
        
        # Create a two-column layout to organize prompts neatly
        col_help1, col_help2 = st.columns(2)
        
        # Column 1: High-level summaries and specific data extraction
        with col_help1:
            st.markdown("### 📑 Summarization & Key Insights")
            st.code("Summarize the entire document in 3 concise paragraphs.", language="text")
            st.code("What are the top 5 key takeaways from this file?", language="text")
            st.code("Identify the primary objective and main conclusions.", language="text")

            st.markdown("### 🔍 specific Data Extraction")
            st.code("What does the document mention regarding [Specific Topic]?", language="text")
            st.code("List all key dates, deadlines, and milestones found in the text.", language="text")
            
        # Column 2: Analytical and structural questions
        with col_help2:
            st.markdown("### 📊 Critical Analysis")
            st.code("Describe the methodology or strategic approach used.", language="text")
            st.code("Identify any risks, limitations, or challenges discussed.", language="text")
            st.code("Outline the pros and cons presented in the document.", language="text")

            st.markdown("### 🎨 Tone & Context")
            st.code("Analyze the tone and writing style of the author.", language="text")
            st.code("Determine the intended audience for this content.", language="text")
            
        # User Tip
        st.caption("💡 **Pro Tip:** Click the copy icon on the right of any code box above to instantly copy the prompt!")
        
# --- CHAT HISTORY INITIALIZATION ---
# Ensure the message history list exists in the session state
if "message" not in st.session_state:
    st.session_state.message = []

# --- CHAT HISTORY RENDERING ---
# Loop through the session history and display previous messages (User & AI)
for msg in st.session_state.message:
    st.chat_message(msg["role"]).write(msg["content"])

# --- CHAT INPUT HANDLING ---
# Capture user input from the chat bar
if prompt_text := st.chat_input(placeholder="Ask specific questions about your documents..."):
    
    # 1. Validation: Check if the knowledge base exists
    if st.session_state.vectorstore is None:
        st.error("⚠️ Knowledge base is empty. Please upload files (PDF, CSV, MD, TXT) and click 'Process & Embed Documents' first.")
    
    # 2. Validation: Check if the AI Agent is initialized
    elif not st.session_state.qa_chain:
        st.error("⚠️ AI Agent is not ready. Please try clicking 'Reset Conversation' to re-initialize the connection.")
    
    # 3. Process the User Query
    else:
        # Display user message immediately
        st.session_state.message.append({"role": "human", "content": prompt_text})
        st.chat_message("human").write(prompt_text)

        # Generate AI Response
        with st.chat_message("ai"):
            with st.spinner("Analyzing documents and generating response..."):
                try:
                    # Invoke the Chain
                    response = st.session_state.qa_chain.invoke({
                        "question": prompt_text,
                        "chat_history": st.session_state.chat_history
                    })

                    answer = response["answer"]
                    source_docs = response["source_documents"]

                    # Display the final answer
                    st.markdown(answer)

                    # --- SOURCE CITATION & DEBUGGING ---
                    # Perform a separate similarity search to get scoring details (Optional debug step)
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

                # --- ERROR HANDLING ---
                except Exception as e:
                    error_msg = str(e)
                    
                    # 1. Handle API Quota Limits (Common with Free Tier)
                    if "429" in error_msg or "Quota exceeded" in error_msg:
                        answer = "🚨 **API Quota Exceeded**\n\nThe Google Gemini API limit has been reached. Please wait a minute before trying again."
                    
                    # 2. Handle Safety/Content Filters
                    elif "finish_reason" in error_msg and "SAFETY" in error_msg:
                        answer = "🛡️ **Safety Restriction**\n\nI cannot answer this question because it triggered Google's safety filters. Please rephrase your question."

                    # 3. Handle Invalid API Key
                    elif "API key not valid" in error_msg:
                        answer = "🔑 **Authentication Error**\n\nThe provided API Key is invalid. Please check your settings in the sidebar."

                    # 4. Handle Tool/Search Errors
                    elif "ratelimit" in error_msg.lower() or "auth" in error_msg.lower():
                        answer = "🌐 **Search Service Unavailable**\n\nThe external search tool is currently down. I will attempt to answer based strictly on the provided documents."

                    # 5. Handle Generic/Unknown Errors
                    else:
                        answer = f"❌ **System Error**\n\nAn unexpected error occurred while processing your request.\n\n**Technical Details:** `{error_msg}`"

                    # Display error visibly
                    st.error(answer)

                # Append AI response (or error message) to chat history
                st.session_state.message.append({"role":"ai", "content": answer})
                st.session_state.chat_history.append((prompt_text, answer))

with st.sidebar:
    st.divider()

    # --- CHAT HISTORY DOWNLOAD ---
    # Check if there is any chat history to download
    if st.session_state.message:
        # Convert the chat history list to a JSON string
        chat_str = json.dumps(st.session_state.message, indent=2)
        
        # Display the download button
        is_downloaded = st.download_button(
            label="Download Chat History",
            data=chat_str,
            file_name="docuchat_history.json",
            mime="application/json",
            icon="📥",
            help="Export the current conversation and analysis results as a JSON file."
        )

        # Show confirmation toast upon successful download
        if is_downloaded:
            st.toast("✅ Chat history saved successfully!", icon="🎉")
    else:
        # Show a disabled button if there is no history yet (visual placeholder)
        st.button(
            label="Download Chat History",
            icon="📥",
            help="Start a conversation to enable history downloading.",
            disabled=True
        )

    st.divider()

    # --- USER GUIDE (EXPANDER) ---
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

    # --- FAQ SECTION (EXPANDER) ---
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
    
    # --- FOOTER & BRANDING ---
    # Using HTML/CSS injection for a centered, styled footer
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