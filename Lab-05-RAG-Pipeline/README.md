# Lab 05: Corrective & Evidence-Verified University RAG Pipeline (Group 3)

## 1. Laboratory Session

- **Laboratory:** Lab 05 – Retrieval-Augmented Generation (RAG) Pipeline
- **Project Title:** From Naive RAG to Intelligent University Knowledge Retrieval
- **Group Focus:** Group 3 – Corrective and Evidence-Verified RAG
- **Core Modules:** [ingest.py](./notebooks/ingest.py) | [rag_pipeline.py](./notebooks/rag_pipeline.py) | [app.py](./notebooks/app.py) | [evaluate.py](./notebooks/evaluate.py)
- **Notebook:** [Lab05_Corrective_RAG.ipynb](./notebooks/Lab05_Corrective_RAG.ipynb)
- **Knowledge Base Document:** [COMPUTING AWARD HANDBOOK_MOHE (2).pdf](./data/COMPUTING%20AWARD%20HANDBOOK_MOHE%20%282%29.pdf)
- **Evaluation Dataset & Results:** [eval_dataset.json](./evaluation/eval_dataset.json) | [rag_comparison.csv](./results/rag_comparison.csv) | [rag_metrics.json](./results/rag_metrics.json)

## 2. Objective

Design, implement, and evaluate a local document-grounded University AI Assistant using Python, LangChain, ChromaDB, Ollama, and Streamlit, and enhance Baseline Naive RAG with a **Group 3 Corrective and Evidence-Verified RAG** architecture—incorporating cross-encoder reranking, retrieval-quality checking, query rewriting/retry, claim-level evidence verification, and safe abstention—to reduce unsupported answers and improve abstention accuracy.

## 3. Tasks and Implementation

### 3.1 Environment & Local Model Stack

- **LLM:** `llama3.2:3b` via local Ollama (`http://localhost:11434`, `temperature=0`)
- **Embedding Model:** `qwen3-embedding:0.6b` via Ollama
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (`sentence-transformers`)
- **Vector Store:** Persistent local `Chroma` (`chroma_db/`, collection `university_knowledge`)
- **PDF Loader & UI:** `PyMuPDFLoader` + `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)` and `Streamlit`

### 3.2 Setup & Run Instructions

```powershell
# 1. Pull required Ollama models
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b

# 2. Install Python dependencies
pip install -r Lab-05-RAG-Pipeline/notebooks/requirements.txt

# 3. Run the Streamlit University AI Assistant (supports multi-PDF upload & mode toggle)
cd Lab-05-RAG-Pipeline/notebooks
streamlit run app.py

# 4. Run the automated 12-question evaluation benchmark
python evaluate.py
```

### 3.3 Proposed Architecture: Corrective & Evidence-Verified RAG

![Corrective and Evidence-Verified RAG Architecture](./screenshots/01-corrective-rag-architecture.png)

1. **Multi-PDF Ingestion (`ingest.py`):** Validates PDF headers, deduplicates files via SHA-256 `file_hash`, splits pages into `1000`-char chunks (`150`-char overlap), attaches `filename` and `page` metadata, and rolls back partial writes on error.
2. **Baseline Naive RAG (`ask_university_baseline`):** Performs dense vector similarity search (`k=4`) and feeds chunks directly to `llama3.2:3b`.
3. **Corrective & Evidence-Verified RAG (`ask_university_corrective`):**
   - **Retrieve & Rerank:** Fetches `k=10` dense candidates and reranks to top `4` using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
   - **Retrieval-Quality Checker:** Grades evidence as `SUFFICIENT`, `AMBIGUOUS`, or `INSUFFICIENT` (downgrading low cross-encoder scores `< -2.5`).
   - **Corrective Query Rewrite & Retry:** Rewrites ambiguous/insufficient queries (`max_retries=2`), re-retrieves, merges unique top chunks, and re-grades.
   - **Safe Abstention & Claim Verification Gate:** If evidence remains insufficient after retries, abstains cleanly; otherwise generates a `[Source N]`-cited answer and audits every factual claim against retrieved passages (`SUPPORTED` vs. `UNSUPPORTED`), abstaining if unsupported claims persist.

### 3.4 Evaluation Dataset

Created [eval_dataset.json](./evaluation/eval_dataset.json) containing **12 ground-truth questions** derived from the 20-page NSBM Computing Awards Handbook (`39` indexed chunks):

- **8 Answerable Questions (`Q01`–`Q08`):** Direct facts, contact URLs, degree list, internship GPA rules, Year 4 core/elective module lookups, and cross-program module comparison (`CS403.3`).
- **4 Unanswerable / Out-of-Scope Questions (`Q09`–`Q12`):** Software Engineering tuition fee in LKR, hostel accommodation/fees, 2027 Semester 1 exam dates, and the named Dean/office room number.

## 4. Results and Evidence

### 4.1 Baseline Naive RAG vs. Group 3 Corrective RAG

| Metric | Baseline Naive RAG | Group 3 Corrective & Evidence-Verified RAG |
|---|---:|---:|
| **Fact Recall (8 Answerable Qs)** | `80.21%` | **`86.46%`** |
| **Supporting Page Hit Rate (Answerable)** | `87.50%` | **`100.00%`** |
| **Citation Rate (`[Source N]`, Answerable)** | `50.00%` | **`75.00%`** |
| **Abstention Accuracy (4 Unanswerable Qs)** | `25.00%` | **`100.00%`** |
| **Unsupported Answer Rate (Unanswerable)** | `75.00%` | **`0.00%`** |
| **Average Query Latency (12 Qs)** | **`10.51s`** | `28.08s` |
| **Total Corrective Retries Triggered** | `0` | `6` (across unanswerable queries) |

![Baseline vs. Corrective RAG Evaluation](./screenshots/02-rag-evaluation-comparison.png)

### 4.2 Notable Per-Question Findings

- **`Q02` (Five UGC-Approved Degree Programmes):** Baseline Naive RAG retrieved only the Table of Contents and falsely abstained (`0.0%` recall), whereas Corrective RAG reranked Page 5 into the top context and accurately listed all 5 degrees (`100%` recall, `[Source 2]`).
- **`Q09` (SE Annual Tuition Fee — Unanswerable):** Baseline produced an unverified response; Corrective RAG initially passed retrieval grading but was caught by the **Evidence Verification Gate** (`FAILED_VERIFICATION`) and safely abstained.
- **`Q10`–`Q12` (Hostel, 2027 Exam Dates, Named Dean — Unanswerable):** Corrective RAG triggered `2` query rewrites each (`AMBIGUOUS`) and abstained on all three (`100%` abstention accuracy), whereas Baseline hallucinated `"Summer Assessment Board period"` and `"University Academic Regulations"` on `Q11`.

Full per-question outputs are stored in [rag_comparison.csv](./results/rag_comparison.csv) and [rag_metrics.json](./results/rag_metrics.json).

## 5. Observations

- **Reliability vs. Latency Trade-Off:** Adding cross-encoder reranking, retrieval grading, corrective retries, and claim verification eliminated unsupported answers on unanswerable queries (`75%` → `0%`) and boosted abstention accuracy (`25%` → `100%`), while increasing average CPU/Ollama latency from `10.51s` to `28.08s`.
- **Table-Splitting Limitation (`Q06`, `Q07`):** Fixed-size `1000`-character chunking splits tabular Year 4 module schedules across Pages 11 and 14 without repeating table headers (`Module Code | Module Name | Credit | Type`), causing both models to misread some `Core`/`Elective` labels (e.g., `CS403.3` comparison in `Q07`). Structure-aware or Markdown table parsing would further improve multi-row academic table queries.
- **Local Proxy Handling:** Setting `NO_PROXY=localhost,127.0.0.1` ensures `OllamaEmbeddings` and `ChatOllama` connect directly to the local Ollama service without proxy interference.

## 6. Learning Outcomes

- Built an end-to-end local RAG application using LangChain, ChromaDB, Ollama, PyMuPDF, and Streamlit with multi-PDF ingestion and SHA-256 deduplication.
- Designed and implemented a **Corrective and Evidence-Verified RAG** pipeline combining cross-encoder reranking, LLM retrieval grading, corrective query rewriting, claim-level verification, and safe abstention.
- Constructed a balanced answerable + unanswerable evaluation benchmark and analyzed the empirical trade-offs between retrieval accuracy, hallucination reduction, chunking structure, and inference latency.
