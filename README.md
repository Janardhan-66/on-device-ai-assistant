
# Local On-Device AI Document Assistant

A 100% offline, privacy-first Retrieval-Augmented Generation (RAG) assistant built for Reducate.ai / Planto.ai (AI & Data Science Intern Selection Assignment). It answers questions over the **AICTE Model Curriculum for UG Degree Course in CSE (Artificial Intelligence & Data Science), 2021** (157 pages) using a sub-4B local language model (`qwen2.5:1.5b`) with exact page citations, zero cloud APIs, and zero data leakage.

## Quickstart: Run in Under 10 Minutes

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally

### 1. Pull the Local Models (<4B Parameters)
```bash
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text

```

### 2. Clone & Install Dependencies

```bash
git clone https://github.com/Janardhan-66/on-device-ai-assistant.git
cd on-device-ai-assistant
pip install -r requirements.txt

```

### 3. Launch the Streamlit Assistant

```bash
streamlit run app.py

```

* The app opens at `http://localhost:8501`.
* On first launch, it indexes `document.pdf` into a local `faiss_index/` folder (~15 seconds).
* Every answer displays **Response Time (sec)**, **Memory Footprint (MB)**, and expandable source passages with exact PDF page numbers.

### 4. Reproduce the 25-Question Benchmark

```bash
python evaluate.py

```

This runs all 25 test questions (`test_questions.csv`) across two chunking configurations and outputs `evaluation_results.csv`.

## Architecture & Tech Stack

* **LLM:** `qwen2.5:1.5b` (1.5B parameters via Ollama, `temperature=0.1`)
* **Embeddings:** `nomic-embed-text` (local Ollama embeddings)
* **Vector Store:** FAISS (local CPU index)
* **Orchestration & UI:** LangChain + Streamlit + `psutil` (live telemetry)

## Benchmark Summary (25 Questions: 10 Easy, 10 Hard, 5 Unanswerable)

| Metric | Baseline (Chunk=800, k=3) | Experiment (Chunk=400, k=4) | Delta |
| --- | --- | --- | --- |
| **Overall Accuracy** | 80.0% (20/25) | 72.0% (18/25) | -8.0% |
| **Easy Questions (10)** | 90.0% (9/10) | 80.0% (8/10) | -10.0% |
| **Hard Questions (10)** | 60.0% (6/10) | 50.0% (5/10) | -10.0% |
| **Unanswerable Questions (5)** | 100.0% (5/5) | 100.0% (5/5) | 0.0% |
| **Hallucination Rate** | 12.0% (3/25) | 16.0% (4/25) | +4.0% |
| **Avg Response Time** | 3.83 sec | 3.66 sec | -0.17 sec |
| **Python Process RAM** | 165.36 MB | 181.49 MB | +16.13 MB |

> **Note:** Total system memory including Ollama model weights (`qwen2.5:1.5b` + `nomic-embed-text`) stays under **1.5 GB**.
