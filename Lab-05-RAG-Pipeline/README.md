# Lab 05: Corrective & Evidence-Verified University RAG Pipeline (Group 3)

## 1. Laboratory Session

- **Laboratory:** Lab 05 – Retrieval-Augmented Generation (RAG) Pipeline
- **Project Title:** From Naive RAG to Intelligent University Knowledge Retrieval
- **Group Focus:** Group 3 – Corrective and Evidence-Verified RAG
- **Core Modules:** [ingest.py](./notebooks/ingest.py) | [rag_pipeline.py](./notebooks/rag_pipeline.py) | [app.py](./notebooks/app.py) | [evaluate.py](./notebooks/evaluate.py)
- **Notebook:** [Lab05_Corrective_RAG.ipynb](./notebooks/Lab05_Corrective_RAG.ipynb)
- **Knowledge Base Document:** [handbook.pdf](./data/handbook.pdf)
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

1. **Multi-PDF Ingestion (`ingest.py`):** Validates PDF headers, deduplicates files via SHA-256 `file_hash`, splits pages into `1000`-char chunks (`150`-char overlap), attaches `filename` and `page` metadata, rolls back partial writes on error, removes index entries for PDFs deleted from `data/` so stale chunks cannot leak into answers, and updates the stored file name when a PDF in `data/` is renamed (no re-embedding needed).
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
| **Fact Recall (8 Answerable Qs)** | **`68.76%`** | `67.71%` |
| **Supporting Page Hit Rate (Answerable)** | `87.50%` | **`100.00%`** |
| **Citation Rate (`[Source N]`, Answerable)** | `62.50%` | **`75.00%`** |
| **Abstention Accuracy (4 Unanswerable Qs)** | `100.00%` | `100.00%` |
| **Unsupported Answer Rate (Unanswerable)** | `0.00%` | `0.00%` |
| **Average Query Latency (12 Qs)** | **`10.23s`** | `25.97s` |
| **Total Corrective Retries Triggered** | `0` | `8` (2 per unanswerable query) |

These results are from the final evaluation run, after the knowledge-base PDF was renamed to `handbook.pdf`. An earlier run with the original file name gave different fact recall and citation rates (see **Sensitivity to the Document File Name** in the Observations).

![Baseline vs. Corrective RAG Evaluation](./screenshots/02-rag-evaluation-comparison.png)

### 4.2 Notable Per-Question Findings

- **`Q02` (Five UGC-Approved Degree Programmes):** Baseline Naive RAG retrieved only the Table of Contents and falsely abstained (`0%` recall), whereas Corrective RAG reranked the page listing the degrees into the top context and listed all 5 degrees (`100%` recall, `[Source 2]`).
- **`Q03`–`Q04` (Internship Questions, Keyword-Scoring Artefacts):** Corrective RAG answered both correctly ("The mandatory 3rd-year internship is 90 days long"; the internship "does not contribute to the GPA calculation") but scored only `50%` and `67%`, because the keyword check expects the exact strings `90-day` and `Level 3`.
- **`Q06`–`Q07` (Year 4 Core/Elective Table Lookups):** Both pipelines misread the split module tables. On `Q06`, Baseline listed two of the four Core modules (`50%` recall), while Corrective listed three modules of which only `CS404.3` is Core (`25%` recall). On `Q07`, Baseline said the context lacked the comparison but noted `CS403.3` as an elective (`67%` recall), while Corrective wrongly concluded that the module's status "does not differ" between the two programmes (`33%` recall). The Evidence Verification Gate still passed both corrective answers, because the module names do appear in the retrieved rows.
- **`Q09`–`Q12` (Tuition Fee, Hostel, 2027 Exam Dates, Named Dean — Unanswerable):** Both pipelines abstained on all four questions. Baseline refused directly ("the retrieved context does not provide information…"), while Corrective RAG graded each retrieval `AMBIGUOUS`, spent `2` query rewrites per question, and then abstained.

Full per-question outputs are stored in [rag_comparison.csv](./results/rag_comparison.csv) and [rag_metrics.json](./results/rag_metrics.json).

## 5. Observations

- **Accuracy vs. Latency Trade-Off:** Cross-encoder reranking and grounded generation improved evidence quality: citation rate rose from `62.5%` to `75%` and supporting-page hit rate from `87.5%` to `100%`. Fact recall, however, was about the same (`68.76%` baseline vs. `67.71%` corrective), while average latency rose from `10.23s` to `25.97s`.
- **Sensitivity to the Document File Name:** The first evaluation run, with the PDF named `COMPUTING AWARD HANDBOOK_MOHE (2).pdf`, gave fact recall of `76.88%` (baseline) vs. `86.46%` (corrective) and citation rates of `50%` vs. `87.5%`, and this reproduced exactly on a second run. After the file was renamed to `handbook.pdf`, the only change to the prompts was the `Document:` label on each retrieved passage, yet three corrective answers changed (`Q03`, `Q04`, `Q07`) and corrective fact recall fell to `67.71%`. With only 8 answerable questions, one changed answer moves fact recall by `12.5` points, so single-run results from a 3B model should be treated with caution, even at temperature 0.
- **Keyword-Based Scoring Under-Rates Paraphrases:** Fact recall checks for exact keywords, so correct answers worded differently (for example "90 days" instead of "90-day") lose marks. Semantic matching or an LLM judge would score answer quality more fairly.
- **Abstention Parity on a Single Clean Document:** With only the handbook indexed, `llama3.2:3b` already refuses out-of-scope questions when the retrieved context plainly lacks the answer, so both pipelines reached `100%` abstention accuracy. On this benchmark, the corrective retry loop added latency for unanswerable questions without changing the outcome. Its safety benefit would need a larger, noisier multi-document corpus to show.
- **Index Hygiene Matters:** An earlier run was contaminated by 8 stale chunks from two PDFs that had been deleted from `data/` but were still stored in ChromaDB. Those chunks produced off-topic "facts" and inflated the apparent baseline hallucination rate. Ingestion now removes index entries for deleted files, and the evaluation treats phrasing such as "does not provide information" as an abstention.
- **Table-Splitting Limitation (`Q06`, `Q07`):** Fixed-size `1000`-character chunking splits tabular Year 4 module schedules across Pages 11 and 14 without repeating table headers (`Module Code | Module Name | Credit | Type`), causing both models to misread `Core`/`Elective` labels. Sentence-level claim verification cannot catch a misattributed table row. Structure-aware or Markdown table parsing would further improve multi-row academic table queries.
- **Local Proxy Handling:** Setting `NO_PROXY=localhost,127.0.0.1` ensures `OllamaEmbeddings` and `ChatOllama` connect directly to the local Ollama service without proxy interference.

## 6. Learning Outcomes

- Built an end-to-end local RAG application using LangChain, ChromaDB, Ollama, PyMuPDF, and Streamlit with multi-PDF ingestion and SHA-256 deduplication.
- Designed and implemented a **Corrective and Evidence-Verified RAG** pipeline combining cross-encoder reranking, LLM retrieval grading, corrective query rewriting, claim-level verification, and safe abstention.
- Constructed a balanced answerable + unanswerable evaluation benchmark and analyzed the empirical trade-offs between retrieval accuracy, hallucination reduction, chunking structure, and inference latency.
