import time
import os
import psutil
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

PDF_PATH = "document.pdf"
LLM_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "nomic-embed-text"

def get_memory_mb():
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)

def run_benchmark(config_name, chunk_size, chunk_overlap, k=3):
    print(f"\n--- Running {config_name} (chunk_size={chunk_size}, k={k}) ---")
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    llm = ChatOllama(model=LLM_MODEL, temperature=0.1)

    prompt = ChatPromptTemplate.from_template("""
    Answer using ONLY the context below. If the answer is not in the context, reply exactly:
    "I cannot find the answer to this question in the provided document."
    Context: {context}
    Question: {question}
    Answer:
    """)

    df_q = pd.read_csv("test_questions.csv")
    results = []

    for idx, row in df_q.iterrows():
        start = time.time()
        retrieved = retriever.invoke(row["question"])
        context = "\n\n".join([f"[Page {d.metadata.get('page', 0)+1}]: {d.page_content}" for d in retrieved])
        ans = (prompt | llm).invoke({"context": context, "question": row["question"]}).content.strip()
        latency = round(time.time() - start, 2)
        ram = get_memory_mb()
        pages = [d.metadata.get("page", 0) + 1 for d in retrieved]

        print(f"Q{idx+1} ({row['type']}): {latency}s | Pages: {pages}")
        results.append({
            "id": idx + 1,
            "type": row["type"],
            "question": row["question"],
            "expected_answer": row["expected_answer"],
            f"{config_name}_answer": ans,
            f"{config_name}_pages": str(pages),
            f"{config_name}_time_sec": latency,
            f"{config_name}_ram_mb": ram
        })
    return pd.DataFrame(results)

if __name__ == "__main__":
    df_base = run_benchmark("Baseline_Chunk800", chunk_size=800, chunk_overlap=150, k=3)
    df_exp = run_benchmark("Exp_Chunk400", chunk_size=400, chunk_overlap=100, k=4)
    
    merged = pd.merge(df_base, df_exp.drop(columns=["type", "question", "expected_answer"]), on="id")
    merged.to_csv("evaluation_results.csv", index=False)
    print("\nSaved full comparison to evaluation_results.csv!")
