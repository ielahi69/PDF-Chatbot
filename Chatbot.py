import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

import os

# ====== CONFIG ======
st.set_page_config(page_title="My PDF Chatbot", page_icon="💬")

# In real use, set this in Streamlit Secrets
# Settings -> Secrets -> add: OPENAI_API_KEY = "sk-..."
OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]

# --- Rough pricing constants (USD per 1M tokens) ---
MODEL_INPUT_PRICE = 0.15   # gpt-4o-mini input
MODEL_OUTPUT_PRICE = 0.60  # gpt-4o-mini output
EMBED_PRICE = 0.02         # text-embedding-3-small

# Assumption: average total tokens (input+output) per Q&A
ASSUMED_TOKENS_PER_QA = 800  # you can tweak this if you like
COST_PER_QA = (ASSUMED_TOKENS_PER_QA / 1_000_000) * (
    MODEL_INPUT_PRICE + MODEL_OUTPUT_PRICE
)

# ====== SESSION STATE INIT ======
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi! Ask me anything about your uploaded PDF."}
    ]

if "num_questions" not in st.session_state:
    st.session_state["num_questions"] = 0

if "qa_cost" not in st.session_state:
    st.session_state["qa_cost"] = 0.0  # running estimate for Q&A cost

if "embedding_cost" not in st.session_state:
    st.session_state["embedding_cost"] = 0.0  # per-PDF estimate

if "last_file_name" not in st.session_state:
    st.session_state["last_file_name"] = None

# ====== MAIN HEADER ======
st.header("My First Chatbot 💬")

# ====== SIDEBAR: PDF UPLOAD + CONTROLS ======
with st.sidebar:
    st.title("PDF Files")
    file = st.file_uploader(
        "Upload a PDF file and start asking questions",
        type="pdf"
    )

    # Usage / cost estimate block
    st.subheader("Usage estimate")

    total_cost = st.session_state["embedding_cost"] + st.session_state["qa_cost"]
    st.metric("Questions asked", st.session_state["num_questions"])
    st.metric("Approx. API cost (USD)", f"${total_cost:.4f}")
    st.caption(
        "Rough estimates only, based on average tokens per question "
        f"({ASSUMED_TOKENS_PER_QA} tokens/Q&A)."
    )

    # Button to clear chat & counters
    if st.button("Clear chat history & counters"):
        st.session_state["messages"] = [
            {"role": "assistant", "content": "Chat history cleared. Ask me about your PDF again!"}
        ]
        st.session_state["num_questions"] = 0
        st.session_state["qa_cost"] = 0.0

# If no file uploaded yet, stop the app after a message
if file is None:
    st.info("Please upload a PDF to get started.")
    st.stop()

# ====== EXTRACT TEXT FROM PDF ======
pdf_reader = PdfReader(file)
text = ""
for page in pdf_reader.pages:
    page_text = page.extract_text()
    if page_text:
        text += page_text

# ====== UPDATE EMBEDDING COST ESTIMATE PER PDF ======
# (Only recalc when a new file is uploaded)
if st.session_state["last_file_name"] != file.name:
    # Very rough token estimate: ~4 chars per token
    approx_tokens = len(text) / 4
    st.session_state["embedding_cost"] = (approx_tokens / 1_000_000) * EMBED_PRICE
    st.session_state["last_file_name"] = file.name

    # Optionally reset Q&A counters when a new PDF is uploaded
    st.session_state["num_questions"] = 0
    st.session_state["qa_cost"] = 0.0
    st.session_state["messages"] = [
        {"role": "assistant", "content": "New PDF uploaded. Ask me anything about this document."}
    ]

# ====== SPLIT INTO CHUNKS ======
text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],
    chunk_size=1000,
    chunk_overlap=150,
    length_function=len,
)
chunks = text_splitter.split_text(text)

# ====== EMBEDDINGS & VECTOR STORE ======
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=OPENAI_API_KEY,
)
vector_store = FAISS.from_texts(chunks, embeddings)

# ====== LLM & PROMPT ======
llm = ChatOpenAI(
    model="gpt-4o-mini",  # cheaper model
    temperature=0,
    max_tokens=1000,
    openai_api_key=OPENAI_API_KEY,
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant that answers questions strictly based on the "
        "provided context from the PDF document. "
        "Only answer questions using information from the context below. "
        "If the question cannot be answered using the context, respond with: "
        "'I can only answer questions related to the uploaded PDF document.'\n\n"
        "Context:\n{context}"
    ),
    ("human", "{question}"),
])


def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])


retriever = vector_store.as_retriever()

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ====== DISPLAY CHAT HISTORY ======
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ====== USER INPUT (CHAT STYLE) ======
user_input = st.chat_input("Type your question about the PDF here...")

if user_input:
    # 1. Add user message to history
    st.session_state["messages"].append(
        {"role": "user", "content": user_input}
    )
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2. Get answer from the chain (based on current question only)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = chain.invoke(user_input)
            st.markdown(response)

    # 3. Store assistant reply in history
    st.session_state["messages"].append(
        {"role": "assistant", "content": response}
    )

    # 4. Update rough cost estimate for this Q&A
    st.session_state["num_questions"] += 1
    st.session_state["qa_cost"] += COST_PER_QA



