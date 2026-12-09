# ⚡ DocuFlow-AI (Fast Document Insights)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Gemini%203.5%20Flash-8E75B2?logo=google&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-0467DF)
![Status](https://img.shields.io/badge/Status-Stable-brightgreen)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://docuflow-ai-rag.streamlit.app/)

## 📌 Overview
**DocuFlow-AI** is a Retrieval-Augmented Generation (RAG) application built for **speed and precision**. You upload your own documents (PDF, CSV, TXT, or MD), ask questions in a chat box, and the AI answers using only the parts of those documents that are relevant to each question.

RAG works in two stages. First, the documents are cut into small pieces called chunks, and each chunk is converted into a list of numbers called an embedding, which captures its meaning. These embeddings are stored in a vector database. Second, when you ask a question, the app finds the chunks whose meaning is closest to the question and gives only those chunks to the language model, which then writes the answer. Because the model reads a few relevant chunks instead of the whole file, the amount of text sent with each question stays small and does not grow with the size of the documents.

Unlike complex agentic workflows that prioritize reasoning and web search, DocuFlow is built on LangChain's streamlined **ConversationalRetrievalChain**. This is a fixed pipeline with a clear sequence of steps and no reasoning loop. It focuses strictly on your uploaded **Knowledge Base (PDF, CSV, TXT, MD)** to deliver quick answers that stay grounded in your files. It features transparent source verification, incremental indexing, and strict language control.

> 🔗 **Try it live:** [DocuFlow-AI on Streamlit Cloud](https://docuflow-ai-rag.streamlit.app/). You will need your own Google Gemini API key.

### ✨ At a Glance
* ⚡ **Fixed RAG pipeline.** Chunk, embed, retrieve, and answer, without agent reasoning loops or web search.
* 🔍 **Verifiable answers.** A reference panel under each answer shows the file name, the text, and a score for the chunks that the AI used to write the answer.
* 🧠 **Incremental indexing.** Files that are already indexed are skipped, and only new files are embedded and appended.
* 🌐 **Answer in your language.** Choose English or Indonesian, and the AI answers in that language whatever the language of the documents.
* 📥 **Export and reset.** Download the conversation as a JSON file, or reset the session with one click.

---

## ✨ Key Features

### ⚡ Streamlined RAG Architecture
Powered by `ConversationalRetrievalChain`, DocuFlow removes the overhead of "Agent reasoning loops." An agent decides at each step what to do next, which can take several model calls for a single question. DocuFlow always follows the same path instead.
* **Direct Retrieval:** Your question is matched against the stored chunks, and the **top 3 most relevant chunks** (`k=3`) are handed to the model as context.
* **Follow-up Awareness:** When the conversation already has earlier messages, the chain first rewrites your follow-up question into a standalone question that includes the missing context, for example turning "What about the second one?" into a full question. This costs one extra model call, but it lets short follow-ups find the right chunks.
* **Predictable Behavior:** The pipeline has no reasoning loop, so there is no loop that can get stuck, and every question follows the same sequence of steps.
* **Quick Q&A:** The design is suited to rapid questions, document analysis, and data extraction.

### 📂 Multi-Format Document Ingestion
Four file types can be uploaded together in any combination:
* **PDF:** Read page by page with `PyPDFLoader`.
* **CSV:** Read with `CSVLoader`, which turns each row into its own small text document made of column and value pairs.
* **TXT and MD:** Read with `TextLoader` as UTF-8 text.
* **Cleaning:** Pages or rows that contain no text are dropped, and every remaining piece is tagged with the uploaded file name as its source.
* **Chunking:** The text is split with `RecursiveCharacterTextSplitter` into chunks of up to **1000 characters** with an overlap of **100 characters**. The overlap repeats a little text at the edges of neighboring chunks so that a sentence cut at a boundary does not lose its context.

### 🔍 Explainable AI (Verification)
Trust but verify. DocuFlow provides a way to inspect the evidence behind every answer:
* **Source Citations:** Click the **"🔍 View Reference Context (Debug Info)"** expander under an answer to see the chunks that were given to the model as context (up to 3). Each one is shown as an "Evidence" block with the **file name** it came from and the **exact text** of the chunk.
* **Similarity Scores:** Each evidence block also shows a score from the FAISS vector store. This score is a **distance**, so a **lower number means the chunk is closer in meaning to your question**. A score such as 0.4979 is a distance value and not a percentage.
* **How the panel is built:** After the answer is written, the app repeats the retrieval search with the same question that the chain used (the rewritten standalone question for follow-ups) and the same number of results (3), and shows those results together with their scores. Because the search is identical, the evidence in the panel is the same set of chunks that the model received. The panel is meant for inspection and debugging, which is why it is labeled "Debug Info."
* **Page numbers:** The panel shows the source file name. It does not show page numbers.

### 🧠 Cost-Efficient Incremental Indexing
* **Smart Processing:** The app tracks filenames (`processed_files` state). If you add a new file to an existing batch, it **only processes the new file** without re-embedding the old ones.
* **Optimization:** Saves time and API quota by appending to the existing FAISS vector store instead of rebuilding it from scratch. Embedding is the step that calls the Google API, so skipping known files directly reduces usage.
* **Name-based tracking:** A file is recognized by its name. A different file that has the same name as an already processed file is treated as already indexed.

### 🌐 Strict Language Enforcement
The prompt contains a dedicated language rule that is filled in with your selected language.
* **User Control:** Select **English** or **Indonesian** in the sidebar.
* **Behavior:** The AI ignores the language of the source documents and of your question, and forces the final output into your selected language (for example, querying an English document and getting the answer in Indonesian).
* **Live Switching:** Changing the language rebuilds the chain with the new setting. The indexed documents and the chat stay in place.

### 🎯 Grounded Answers and Persona
The prompt that guides the model sets clear working rules:
* **Context first:** Base the answer primarily on the retrieved context.
* **Depth:** Avoid brief answers. Be detailed, descriptive, and professional.
* **No hallucinations:** If the answer is not in the context, the AI must not invent information. It replies with a fixed message, translated into the selected language, which says it does not have that information and points to Silvio's LinkedIn and email for direct contact.
* **Portfolio assistant persona:** The current prompt presents the AI as a professional portfolio assistant for Silvio Christian Joe (Vio) that represents his qualifications from the provided documents. This matches the demo use case, where a CV is uploaded and questioned.

### 🌡️ Adjustable Creativity
A slider in the sidebar sets the model temperature from 0.0 to 1.0 in steps of 0.1, with a default of 0.3. Temperature controls how much randomness the model uses when it writes. Low values give stricter, more factual answers, and higher values give broader, more creative explanations. Moving the slider rebuilds the chain with the new value while keeping your documents and chat.

### 📝 Suggested Queries
Once documents are indexed, a **"📝 Suggested Queries (Click to Copy)"** panel appears above the chat. It offers ten ready-made prompts in four groups: Summarization & Key Insights, specific Data Extraction, Critical Analysis, and Tone & Context. Each prompt sits in a code box with a copy icon, so a user who is unsure what to ask can copy one and paste it into the chat.

### 🛠️ Advanced Session Management
* **Chat History Export:** Download your entire conversation as a JSON file named `docuflow_history.json`. The file holds the questions and answers. The button stays disabled until the first message exists.
* **Reset Conversation:** One click clears the visible chat, the conversation memory used for follow-up questions, the list of processed files, the FAISS index, and the retrieval chain. Because the index is cleared, click **Process & Embed Documents** again to rebuild it from the files that are still in the uploader.
* **API Key Protection:** Entering a different API key automatically clears the chat, the conversation memory, the processed files list, and the index, so nothing that was indexed with the old key is kept.
* **Robust Error Handling:** Specifically handles API quotas (429), invalid keys, safety restrictions, and file reading problems (such as a corrupt PDF or an unreadable text file) with error messages in the interface. Successes and short notices are shown as toast notifications, which are small pop-up messages.

---

## 🎯 Context & Problem Statement

DocuFlow-AI is built around a common situation: you have a set of documents and you need specific answers from them quickly, without reading every page. Several things make that harder than it needs to be. Each one below describes a real friction point that the app is designed around, and the sections after it explain how the app answers each of them.

### 📚 The Problems
1. **Looking up information in documents by hand is slow.** Searching a long PDF, a table of data, or several files for one specific detail means a lot of scrolling, reading, and cross-checking.
2. **Agent-style assistants can be heavier than a simple question needs.** An agent that plans, searches the web, and loops through reasoning steps can be slower and less predictable. For a plain question about your own files, those extra steps add latency and room for failure.
3. **Answers from AI are hard to trust without evidence.** A fluent answer does not show where it came from, so the reader has no easy way to check it against the document.
4. **Re-indexing everything whenever a file is added wastes time and API quota.** If a user builds a knowledge base and later adds one more document, rebuilding the entire index would repeat work that was already done.
5. **Documents are not always in the language you prefer.** A reader who is more comfortable in Indonesian may still be working with English documents.

### 💡 The Solution
Each of them maps onto a part of the application:
1. 📂 **Addressing slow manual lookup.** Users upload PDF, CSV, TXT, or MD files, the app indexes them, and a chat box returns answers in seconds. The Suggested Queries panel helps users get started.
2. ⚡ **Addressing heavy agents.** `ConversationalRetrievalChain` gives a fixed pipeline of retrieval and answering. It has no web search and no reasoning loop.
3. 🔍 **Addressing trust.** The reference panel shows the source file, the matching text, and a similarity score for each piece of evidence, and the prompt tells the model to refuse to invent information.
4. 🧠 **Addressing repeated indexing.** The app remembers which files it has processed and appends only new files to the existing FAISS index.
5. 🌐 **Addressing the language gap.** A language selector and a strict language rule in the prompt make the AI answer in English or Indonesian whatever the language of the documents.

### 🧩 Problem, Solution, and Where It Lives in the Code

| Problem | How DocuFlow-AI addresses it | Where to find it |
| :--- | :--- | :--- |
| Slow manual lookup | Upload, index, and ask questions in a chat, with ready-made suggested queries | Uploader and ingestion pipeline in `app.py` (sections 3 and 4), suggested queries (section 6) |
| Agents are heavy for simple questions | A fixed `ConversationalRetrievalChain` with top-3 retrieval | Chain initialization in `app.py` (section 5) |
| Answers are hard to trust | Reference panel with file name, chunk text, and score, plus a no-hallucination rule in the prompt | Query execution in `app.py` (section 7) and the prompt in section 5 |
| Re-indexing wastes quota | `processed_files` tracking and appending to the existing FAISS index | `init_state` in `function.py`, ingestion pipeline in `app.py` (section 4) |
| Language gap | Language selector and strict language rule in the prompt | `chosen_language` in `app.py` and the prompt in section 5 |

### 🧭 Why This App Was Built
The goal of DocuFlow-AI is to give a fast, focused, and checkable way to ask questions about your own documents. The app uses retrieval so that each question only sends a few relevant chunks to the model, which keeps the cost of a question small even when the uploaded files are large. It chooses a fixed chain instead of an agent so that the behavior is predictable, and it puts the evidence on screen so that the user can verify every answer instead of simply trusting it.

The demo version is set up as a portfolio assistant. The prompt introduces the AI as a professional assistant for Silvio Christian Joe, so the live demo can answer questions about a CV that is uploaded to it. The retrieval pipeline itself is general and works with any supported documents.

Retrieval is also a trade-off. Because the model only sees the chunks that retrieval selects, a question can only be answered well when retrieval finds the right chunks. The limitations below explain what that means in practice.

---

## 🛠️ Tech Stack
* **LLM:** Google Gemini 3.5 Flash (model name `gemini-3.5-flash`).
* **Framework:** Streamlit.
* **Orchestration:** LangChain (`ConversationalRetrievalChain`).
* **Vector Database:** FAISS (In-memory).
* **Embeddings:** GoogleGenerativeAIEmbeddings (`models/gemini-embedding-001`).
* **File Handling:** `PyPDFLoader`, `CSVLoader`, `TextLoader`.
* **Text Splitting:** `RecursiveCharacterTextSplitter` (1000 characters per chunk, 100 characters of overlap).

### 🧩 Component Roles
The table below lists each part of the app, the tool used for it, and what that tool is responsible for.

| Layer | Tool | Role |
| :--- | :--- | :--- |
| **Frontend & state** | Streamlit (`st.session_state`, sidebar, chat UI, expanders, toasts) | Page layout, settings, uploads, chat display, and the in-session memory for messages, processed files, and the index |
| **File loading** | `PyPDFLoader`, `CSVLoader`, `TextLoader` in `function.py` | Turn uploaded files into LangChain documents, using a temporary file that is deleted after loading |
| **Text splitting** | `RecursiveCharacterTextSplitter` | Cuts documents into chunks of up to 1000 characters with 100 characters of overlap |
| **Embeddings** | `GoogleGenerativeAIEmbeddings` with `models/gemini-embedding-001` | Converts chunks and questions into vectors that can be compared |
| **Vector store** | FAISS (in memory) | Stores the chunk vectors and finds the closest chunks to a question |
| **Retrieval and answering** | `ConversationalRetrievalChain` | Rewrites follow-up questions, retrieves the top 3 chunks, and asks the model to answer with them |
| **LLM** | `ChatGoogleGenerativeAI` with `gemini-3.5-flash` | Writes the final answer using the grounded prompt and the chosen temperature |
| **Prompt** | `PromptTemplate` | Holds the persona, the language rule, the workflow priorities, and the fallback message |
| **Helpers** | `function.py` | Session state setup, reset callbacks, and file processing with friendly error messages |

---

## 🚀 How It Works
1.  **Setup:** User enters a Google Gemini API Key, then picks the response language and the creativity level.
2.  **Upload:** User uploads PDF, CSV, MD, or TXT files.
3.  **Index:** User clicks **Process & Embed Documents**. The app loads, cleans, chunks, embeds, and stores the new files in FAISS.
4.  **Ask:** User types a question in the chat box.
5.  **Retrieve and Answer:** The chain retrieves the top 3 chunks and Gemini 3.5 Flash writes the answer.
6.  **Verify and Export:** User opens the reference panel to check the evidence and can download the chat as JSON.

### 🔎 The Workflow in Detail
**Building the knowledge base (when you click Process & Embed Documents)**
1.  **Filtering.** Files whose names are already in the processed list are skipped. If every file was already processed, the app shows a notice and does nothing else.
2.  **Loading.** Each new file is saved to a temporary file on disk, read with the loader that matches its extension, and then the temporary file is deleted. Text and CSV files are read as UTF-8.
3.  **Cleaning.** Pages or rows without text are removed, and every remaining document gets the uploaded file name as its source. A file with no readable text, such as a scanned PDF that has no selectable text, is skipped with a warning.
4.  **Chunking.** All new documents are split into chunks of up to 1000 characters with an overlap of 100 characters.
5.  **Embedding and storage.** The chunks are converted to embeddings with `models/gemini-embedding-001`. If no index exists yet, a new FAISS index is created. Otherwise the new chunks are added to the existing index.
6.  **Bookkeeping.** The new file names are added to the processed list, and a toast confirms which files were processed.

**Answering a question**
1.  **Safety checks.** If no index exists yet, the app asks the user to upload files and process them first.
2.  **Question rewriting.** If the chat already has earlier messages, the chain rewrites the new question into a standalone question that includes the needed context.
3.  **Retrieval.** The question is embedded and the 3 closest chunks are fetched from FAISS.
4.  **Generation.** Gemini 3.5 Flash receives the grounded prompt with those chunks as context and writes the answer in the selected language. The whole answer appears at once when it is ready.
5.  **Evidence panel.** The same search is repeated with the question that the chain used and the same 3 results, and the chunks are shown in the reference panel with file names, chunk text, and scores.
6.  **Memory.** The question and answer are added to the visible chat and to the conversation memory used for later follow-up questions.

### 🔄 Application Flowchart

```mermaid
flowchart TD
    A["User enters Google Gemini API Key, language, and creativity level (sidebar)"] --> B["Upload PDF, CSV, MD, or TXT files"]
    B --> C["Click Process and Embed Documents"]
    C --> D{"File name already processed?"}
    D -- "Yes" --> E["Skip file and show notice"]
    D -- "No" --> F["Load with PyPDFLoader, CSVLoader, or TextLoader"]
    F --> G["Drop empty pages and rows, set source to file name"]
    G --> H["Split into chunks of 1000 characters with 100 overlap"]
    H --> I["Embed chunks with gemini-embedding-001"]
    I --> J["Create or append to in-memory FAISS index"]
    J --> K["User asks a question in the chat"]
    K --> L{"Earlier messages in the chat?"}
    L -- "Yes" --> M["Rewrite follow-up as a standalone question"]
    L -- "No" --> N["Retrieve top 3 chunks from FAISS"]
    M --> N
    N --> O["Gemini 3.5 Flash answers from the chunks in the selected language"]
    O --> P["Answer shown in the chat"]
    P --> Q["Same search repeated with scores fills the Reference Context panel"]
    Q --> K
```

### 🧭 Interface Walkthrough
The page uses a wide layout. The browser tab is titled "DocuFlow | RAG Engine" and the page heading reads "⚡ DocuFlow: Fast Document Insights".

**Sidebar (⚙️ System Configuration)**
* **🔑 Google Gemini API Key:** A password field with a help tooltip. Changing the key clears the chat, the conversation memory, the processed files list, and the index.
* **🌐 Response Language:** A drop-down with English (the default) and Indonesian.
* **🔄 Reset Conversation:** Clears the chat, the conversation memory, the processed files list, the index, and the chain.
* **🧠 Model Settings:** The **Creativity Level (Temperature)** slider, from 0.0 to 1.0, default 0.3.
* **📂 Upload Reference Documents:** A drag-and-drop uploader for PDF, CSV, MD, and TXT files, with multiple files allowed. Below it, a green message shows how many files are selected, or a blue message says the app is awaiting files.
* **🚀 Process & Embed Documents:** Builds or extends the knowledge base from the uploaded files.
* **📥 Download Chat History:** Exports the conversation as JSON. It is disabled until a conversation exists.
* **📖 User Guide and ❓ Frequently Asked Questions:** Two collapsible panels. The guide lists nine steps from API setup to updating the knowledge base. The FAQ answers five questions about translation, why the AI sometimes says it does not know, what happens on refresh, whether several files can be used, and whether the API key is secure.
* **Footer:** The author name, a "Powered by Google Gemini" line, and LinkedIn and email links.

**Main area**
* **Title and introduction:** A short description of the app and a list of what it is ideal for: rapid analysis, precise extraction, and data chat.
* **Warning banner:** While no API key is entered, a warning says that authentication is required.
* **Suggested Queries panel:** Appears after documents are indexed.
* **Chat area:** Earlier questions and answers, the chat box "Ask specific questions about your documents...", and, under each new answer, the **View Reference Context (Debug Info)** panel.

### 🔁 Session Behavior Worth Knowing
* The index, the chat, the conversation memory, and the processed files list live in Streamlit session state, which is the temporary memory that Streamlit keeps for one open browser tab. Refreshing the page wipes all of it.
* Changing the **API key** clears the chat, the conversation memory, the processed files list, and the index, because the embeddings were created with the old key.
* Changing the **language** or the **temperature** only rebuilds the chain. The index and the chat stay.
* **Reset Conversation** clears the chat, its memory, and the index, so click **Process & Embed Documents** again to rebuild it from the files that are still shown in the uploader.
* New files can be added at any time. After clicking **Process & Embed Documents**, only the new files are indexed.

---

## 📦 Installation & Usage

### 📋 Prerequisites
* **Python** 3.11 or newer. At the time of writing, the latest release of Streamlit requires it.
* **Package Manager** pip
* A **Google Gemini API Key** (subject to the quota limits of your Google account or plan)
* An internet connection, since the app calls the Gemini API for both embeddings and answers

### 🛠️ Setup

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/viochris/DocuFlow-AI.git
    cd DocuFlow-AI
    ```

2.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Application**
    ```bash
    streamlit run app.py
    ```

> ℹ️ **Note:** `requirements.txt` pins `langchain` (0.3.27), `langchain-community` (0.3.30), and `google-genai` (1.41.0), and leaves `streamlit`, `faiss-cpu`, and `pypdf` unpinned. The app imports classes such as `ConversationalRetrievalChain` from `langchain.chains`, and newer major versions of LangChain may move or remove them, so keep the pinned versions.

> 💡 **Tip:** A virtual environment is recommended to avoid dependency conflicts (`python -m venv venv`, then activate it before running `pip install`).

### 🗂️ Project Structure

```text
DocuFlow-AI/
├── app.py                # Main Streamlit app: UI, ingestion pipeline, RAG chain, chat, export
├── function.py           # Helpers: session state, reset callbacks, file processing
├── requirements.txt      # Python dependencies
├── assets/               # Screenshots used in this README
│   ├── home_ui.png
│   ├── sidebar.png
│   ├── used_ui.png
│   └── reference_ui.png
└── README.md
```

### 🚀 Usage Guide

1.  **Setup:**
    * Get your API Key from [Google AI Studio](https://aistudio.google.com/).
    * Enter the key in the sidebar.
2.  **Configuration:**
    * Choose **Response Language** (English/Indonesian).
    * Adjust **Creativity Level** (Lower for facts, Higher for creative summaries).
3.  **Build Knowledge Base:**
    * Upload your documents (**PDF, CSV, MD, or TXT**).
    * Click **"🚀 Process & Embed Documents"**.
    * *Wait for the "Successfully processed" toast notification.*
4.  **Chat & Verify:**
    * Ask questions like *"What are the main risks mentioned?"* or *"What does the row for [name] say in the CSV?"*. You can also copy a prompt from the **Suggested Queries** panel.
    * Expand **"🔍 View Reference Context (Debug Info)"** below the answer to audit the source evidence.
5.  **Expand Anytime:**
    * Upload more files and click **"🚀 Process & Embed Documents"** again. Only the new files are processed.
6.  **Export or Restart:**
    * Click **"📥 Download Chat History"** to save the conversation as a JSON file.
    * Click **"🔄 Reset Conversation"** to start a new topic. Then click **"🚀 Process & Embed Documents"** again to rebuild the index.

---

## 💡 Best Practices & FAQ

* **How do I read the Similarity Score?**
    The score in the reference panel is the distance between your question and a chunk in FAISS. A **lower** number means a closer match. Use it to compare the pieces of evidence with each other. A very high distance for every chunk suggests that your documents may not contain a good answer to the question.

* **Why does the AI say it does not have the information?**
    The prompt tells the AI to answer from the retrieved context only. If the chunks that were retrieved do not contain the answer, the AI replies with the fixed "I do not have that specific information" message instead of guessing. Try rephrasing the question with words that appear in the document, then check the reference panel to see which chunks were found.

* **How should I ask about tables and CSV files?**
    Each CSV row is stored as its own small document, and only the 3 closest chunks are used for an answer. Questions about specific rows or values work best. Questions that need the whole table at once, such as totals or averages over every row, go beyond what 3 retrieved rows can support.

* **Do scanned PDFs work?**
    The app reads the text that is stored inside a PDF. A scanned PDF that contains only images has no text to read, so the file is skipped with a warning. Use a PDF with selectable text, or run OCR on it first.

* **Why did the index disappear after I clicked Reset Conversation?**
    The reset clears the index on purpose so that a new topic starts clean. The files stay in the uploader, so click **Process & Embed Documents** again to rebuild the index.

* **Can I switch languages in the middle of a chat?**
    Yes. The next answer uses the new language. Earlier answers stay in the language they were written in.

---

## 📷 Gallery

This gallery shows the app in four screenshots, from the landing page to the source verification panel. Each image has a short explanation of what it shows, what it is for, and what is happening in it.

### 1. Landing Interface
![Home UI](assets/home_ui.png)
This is the screen right after the app opens, before an API key is entered. The sidebar shows the **System Configuration** section, with an empty **Google Gemini API Key** field, **Response Language** set to English, the **Reset Conversation** button, and the **Model Settings** section with the **Creativity Level (Temperature)** slider at 0.30. The main area shows the title "DocuFlow: Fast Document Insights" and a short description that says the app uses a streamlined RAG chain. It lists what the app is ideal for: rapid analysis, precise extraction, and data chat. A yellow warning reads "Authentication Required: Please provide a valid Google API Key in the sidebar to proceed." The chat box is already visible at the bottom.

### 2. Configuration & Uploads
![Sidebar Settings](assets/sidebar.png)
This screenshot shows the lower part of the sidebar. It starts with the **Upload Reference Documents** box, which accepts PDF, CSV, MD, and TXT files up to 200MB per file. The sidebar is narrow, so the list of formats is shortened with an ellipsis. Under it, a blue message says "Awaiting files. Upload documents to begin analysis," and the **Process & Embed Documents** button is ready to build the knowledge base. Further down, the **Download Chat History** button is greyed out because there is no conversation yet. At the bottom are the collapsed **User Guide** and **Frequently Asked Questions** panels and the footer with the author name, "Powered by Google Gemini," and the LinkedIn and Email links.

### 3. Analysis with Verification
![Active Session](assets/used_ui.png)
This screenshot shows a working session. The API key is filled in, the language is English, and the temperature is 0.30. A PDF file of 149.8KB, a CV in this demo, is uploaded in the sidebar. At the top of the main area, the collapsed **Suggested Queries (Click to Copy)** panel is visible. The user asked "Summarize the entire document in 3 concise paragraphs," which is one of the suggested prompts. The AI answered with a three-paragraph summary of the CV in English, covering the profile, the personal projects, and the education and certifications. Under the answer, the **View Reference Context (Debug Info)** expander is collapsed and ready to be opened. This is the core experience of the app, where an answer comes together with a way to check its evidence.

### 4. Source Verification Details
![Source Reference UI](assets/reference_ui.png)
This is the **View Reference Context (Debug Info)** expander opened. The first block, **Evidence 1**, shows the source file name (the CV PDF), the exact text of the chunk that matched the question, and a **Similarity Score** of 0.4979. The chunk text lists personal projects and certifications taken from the CV. The score is a FAISS distance, so a lower value means a closer match, and it is not a percentage. The panel can continue below this view with up to two more evidence blocks, since at most 3 chunks are used for an answer. With this panel, the user can compare the answer with the original text and see which file it came from.

---

## ⚠️ System Limitations

### 🏗️ Architectural Limitations
* **Session volatility.** The FAISS index lives in memory (Streamlit session state). Refreshing the browser clears the index, the chat, the conversation memory, and the processed files list, so documents have to be uploaded and processed again. Downloading the chat history before refreshing keeps the conversation.
* **Retrieval limit.** Each document is split into chunks, and an answer is built from the 3 chunks that retrieval ranks as closest to the question. If the needed information is not in those chunks, or is spread across many parts of a long document, the answer can be incomplete. Very broad questions, such as asking for a summary of the entire document, are answered from the retrieved chunks and may leave out parts.
* **Extra embedding request for the evidence panel.** The reference panel repeats the retrieval search, so each question costs one additional embedding request to the API besides the request that the chain itself makes.
* **Extra model call on follow-ups.** When the chat already has messages, the chain makes one additional model call to rewrite the question before retrieval. This adds a little latency and API usage to follow-up questions.
* **No streaming.** The answer appears all at once after the model finishes, with a spinner while it works.
* **Bring your own API key.** The app depends on the user's own Gemini key and its quota. Indexing documents and answering questions both use the API, so the quota can run out. Chunks of your documents and your questions are sent to Google's API for embedding and answering.
* **File recognition by name.** A new file with the same name as an already processed file is skipped as a duplicate, even if its content is different.
* **No OCR.** Scanned PDFs without selectable text are skipped.
* **UTF-8 text only.** TXT, MD, and CSV files are read as UTF-8, so a file saved with another encoding can fail to load. The app then shows an error message, and re-saving the file as UTF-8 solves it.
* **Prompt tailored to one use case.** The prompt presents the AI as a portfolio assistant for Silvio Christian Joe, and the fallback message points to his contact details. With unrelated documents, the retrieval and answering still work, but the persona wording and the fallback message stay the same until the prompt is edited.

### 🔬 Model & Domain Limitations
* **Answers are not guaranteed to be correct.** The prompt tells the model to stay inside the context and to avoid inventing information, but a language model can still make mistakes. Use the reference panel to check important facts, numbers, and quotes.
* **Retrieval can miss.** If a question uses different words from the document, retrieval may rank the wrong chunks first. Rephrasing the question often helps.
* **Tabular data has limits.** Each CSV row is a separate small document, so questions that require calculating over the whole table are not reliable with 3 retrieved rows.
* **Language enforcement is instruction-based.** The language rule is part of the prompt. It guides the model, and it is not a technical filter.
* **Answers are detailed by design.** The prompt asks for descriptive answers instead of brief ones, so replies can be longer than needed for simple questions.

---

## 🚀 Future Work
* **Show page numbers.** Display the PDF page of each evidence block, since the page information is already available when the file is loaded.
* **Friendlier relevance scores.** Convert the FAISS distance into an easier-to-read relevance value.
* **Configurable persona and fallback message.** Move the assistant persona and the contact details out of the code, so the same app can serve any set of documents.
* **Adjustable retrieval settings.** Let users choose the number of retrieved chunks, the chunk size, and the overlap from the sidebar.
* **Persistent index.** Save the FAISS index, or use a hosted vector database, so that documents survive a page refresh.
* **Content-based duplicate detection.** Recognize files by a hash of their content instead of only by name.
* **OCR support.** Read scanned PDFs by adding an OCR step before indexing.
* **Streaming answers.** Show the answer as it is written, which makes long answers feel faster.
* **Model selection in the UI.** Allow switching between Gemini models from the sidebar.

---
**Author:** [Silvio Christian, Joe](https://www.linkedin.com/in/silvio-christian-joe)
*"Instant answers from your files. No overhead."*
