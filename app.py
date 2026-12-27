import os
import time
import psutil
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

# Configuration
PDF_PATH = "document.pdf"
INDEX_DIR = "faiss_index"
LLM_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "nomic-embed-text"

st.set_page_config(page_title="On-Device AI Assistant", layout="wide")
st.title("🔒 Local On-Device Document Assistant")
st.caption(f"Running 100% locally via Ollama ({LLM_MODEL}) • Zero Cloud APIs • Full Data Privacy")

def get_memory_mb():
    process = psutil.Process(os.getpid())
    return round(process.memory_info().rss / (1024 * 1024), 2)

@st.cache_resource
def load_or_create_vectorstore(chunk_size=800, chunk_overlap=150):
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    if os.path.exists(INDEX_DIR):
        return FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
    
    if not os.path.exists(PDF_PATH):
        st.error(f"Missing `{PDF_PATH}`. Please place a 40+ page PDF in the project folder.")
        st.stop()

    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(INDEX_DIR)
    return vectorstore

# Sidebar settings & system metrics
with st.sidebar:
    st.header("System Telemetry")
    st.metric("App RAM Usage", f"{get_memory_mb()} MB")
    top_k = st.slider("Retrieved Passages (k)", min_value=2, max_value=6, value=3)
    if st.button("Rebuild Vector Index"):
        if os.path.exists(INDEX_DIR):
            import shutil
            shutil.rmtree(INDEX_DIR)
        st.cache_resource.clear()
        st.rerun()

vectorstore = load_or_create_vectorstore()
llm = ChatOllama(model=LLM_MODEL, temperature=0.1)

prompt_template = ChatPromptTemplate.from_template("""
You are a strict, accurate document assistant running locally on-device.
Answer the user's question using ONLY the context provided below.
If the answer is not explicitly stated in the context, reply exactly with:
"I cannot find the answer to this question in the provided document."
Do not guess, assume, or use outside knowledge.

Context:
{context}

Question: {question}
Answer:
""")

query = st.text_input("Ask a question about the document:")

if query:
    start_time = time.time()
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    retrieved_docs = retriever.invoke(query)
    
    context_text = "\n\n".join(
        [f"[Page {doc.metadata.get('page', 0) + 1}]: {doc.page_content}" for doc in retrieved_docs]
    )
    
    chain = prompt_template | llm
    response = chain.invoke({"context": context_text, "question": query})
    elapsed_time = round(time.time() - start_time, 2)
    ram_used = get_memory_mb()

    st.subheader("Answer")
    st.write(response.content)
    
    col1, col2 = st.columns(2)
    col1.metric("Response Time", f"{elapsed_time} sec")
    col2.metric("Memory Footprint", f"{ram_used} MB")

    st.subheader("Sources & Citations")
    for i, doc in enumerate(retrieved_docs, 1):
        page_num = doc.metadata.get("page", 0) + 1
        with st.expander(f"Source {i} — Page {page_num}"):
            st.write(doc.page_content)
