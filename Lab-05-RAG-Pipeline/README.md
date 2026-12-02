# Lab 05: Corrective & Evidence-Verified University RAG Pipeline (Group 3)

## 1. Laboratory Session

- **Laboratory:** Lab 05 – Retrieval-Augmented Generation (RAG) Pipeline
- **Project Title:** From Naive RAG to Intelligent University Knowledge Retrieval
- **Group Focus:** Group 3 – Corrective and Evidence-Verified RAG
- **Core Modules:** [ingest.py](./notebooks/ingest.py) | [rag_pipeline.py](./notebooks/rag_pipeline.py) | [app.py](./notebooks/app.py) | [evaluate.py](./notebooks/evaluate.py) | [requirements.txt](./notebooks/requirements.txt)
- **Notebook:** [Lab05_Corrective_RAG.ipynb](./notebooks/Lab05_Corrective_RAG.ipynb)
- **Knowledge Base:** [handbook.pdf](./data/handbook.pdf) (committed) plus three AI & ML lecture PDFs kept local (see [3.4](#34-multi-pdf-knowledge-base-and-user-uploads))
- **Evaluation Datasets:** [eval_dataset.json](./evaluation/eval_dataset.json) (handbook, 12 questions) | [eval_dataset_lectures.json](./evaluation/eval_dataset_lectures.json) (lectures, 12 questions)
- **Results:** Experiment 1 – [rag_comparison.csv](./results/rag_comparison.csv), [rag_metrics.json](./results/rag_metrics.json) | Experiment 2 – [rag_comparison_multi_pdf.csv](./results/rag_comparison_multi_pdf.csv), [rag_metrics_multi_pdf.json](./results/rag_metrics_multi_pdf.json)

## 2. Objective

Design, implement, and evaluate a local document-grounded University AI Assistant using Python, LangChain, ChromaDB, Ollama, and Streamlit, and enhance Baseline Naive RAG with a **Group 3 Corrective and Evidence-Verified RAG** architecture—incorporating cross-encoder reranking, retrieval-quality checking, query rewriting/retry, claim-level evidence verification, and safe abstention—to reduce unsupported answers and improve abstention accuracy. The assistant reads multiple PDFs and lets users upload their own.

## 3. Tasks and Implementation

### 3.1 Lab Sheet Tasks and Where They Are Implemented

| Lab sheet step | Implementation | Evidence |
|---|---|---|
| Python environment: `rag_env`, install libraries, check ChromaDB, `pip freeze` | `rag_env` (Python 3.12) and [requirements.txt](./notebooks/requirements.txt) | Figures 2–4 |
| LLM installation: `ollama pull llama3.2:3b`, `ollama pull qwen3-embedding:0.6b`, `ollama list`, `http://localhost:11434` | Local Ollama service | Figures 5–6 |
| Build ingestion and run `ingest.py` | [ingest.py](./notebooks/ingest.py) | Figure 7 |
| Build RAG pipeline and run `rag_pipeline.py` | [rag_pipeline.py](./notebooks/rag_pipeline.py) (interactive terminal loop) | Figure 8 |
| Build a small chat window and test the model | [app.py](./notebooks/app.py) (Streamlit) | Figure 9 |
| Task: read more PDFs; users can upload their own PDFs and get answers | Multi-PDF `data/` folder + sidebar uploader in [app.py](./notebooks/app.py) | Figures 10–11 |
| Group 3: Corrective and Evidence-Verified RAG | `ask_university_corrective` in [rag_pipeline.py](./notebooks/rag_pipeline.py), [evaluate.py](./notebooks/evaluate.py) | Figures 1, 12–15 |

### 3.2 Environment & Local Model Stack

- **Python Environment:** `rag_env` virtual environment on Python 3.12, created with `py -3.12 -m venv rag_env`
- **LLM:** `llama3.2:3b` via local Ollama (`http://localhost:11434`, `temperature=0`)
- **Embedding Model:** `qwen3-embedding:0.6b` via Ollama
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (`sentence-transformers`)
- **Vector Store:** Persistent local `Chroma` (`chroma_db/`, collection `university_knowledge`)
- **PDF Loader & UI:** `PyMuPDFLoader` + `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)` and `Streamlit`

### 3.3 Setup & Run Instructions

```powershell
# 1. Create and activate the virtual environment (from the Lab-05-RAG-Pipeline folder)
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 2. Install the libraries and check ChromaDB
python -m pip install --upgrade pip
pip install -r notebooks\requirements.txt
python -c "import chromadb; print('ChromaDB installed successfully')"

# 3. Pull the local models and confirm the Ollama service is running
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
ollama list                           # or open http://localhost:11434

# 4. Run the lab
cd notebooks
python ingest.py                      # index every PDF in ../data into ChromaDB
python rag_pipeline.py                # terminal Q&A (Corrective RAG); add --baseline for Naive RAG
streamlit run app.py                  # chat window with multi-PDF upload
python evaluate.py                    # Experiment 2: multi-PDF benchmark (24 questions)
python evaluate.py --experiment 1     # Experiment 1: needs data/ to contain only handbook.pdf
```

`requirements.txt` was produced with `pip freeze` inside `rag_env` (Python 3.12.10), so it pins the exact versions used. Windows PowerShell 5.1 writes `>` output as UTF-16, so the file was re-saved as UTF-8 for `pip install -r` and git. `langchain-community` (required by the lab sheet for `PyMuPDFLoader`) prints a notice that it is being sunset upstream; `ingest.py` silences that single notice.

### 3.4 Multi-PDF Knowledge Base and User Uploads

The knowledge base is the `data/` folder. `python ingest.py` and the app's **Re-sync data/ Folder** button index every PDF in it, and the app syncs automatically when it opens.

| Document | Pages | Chunks | In Git |
|---|---:|---:|---|
| `handbook.pdf` – NSBM Computing Awards Handbook | 20 | 39 | Yes |
| `Lecture-1.pdf` – Introduction to Artificial Intelligence | 70 | 70 | No (copyrighted lecture slides) |
| `PUSL-L5-CNN.pdf` – Convolutional Neural Networks | 74 | 80 | No |
| `PUSL-L7-RNN.pdf` – RNNs, LSTMs and GRUs | 77 | 78 | No |
| **Total** | **241** | **267** | |

The lecture PDFs are University of Plymouth course material, so `.gitignore` keeps everything in `data/` except `handbook.pdf` out of the repository. To reproduce Experiment 2, copy the three lecture PDFs into `data/` and run `python ingest.py`.

Users can upload their own PDFs from the sidebar of the chat window:

- **Upload & index:** each upload is checked for a `%PDF-` header, saved to `data/` with a 12-character SHA-256 prefix, split into chunks, embedded and added to ChromaDB. Re-uploading the same file is detected by its hash and skipped.
- **Indexed Documents table:** shows each document's page and chunk count, so it is clear which PDFs the assistant can answer from.
- **Remove a document:** deletes the PDF from `data/` and all of its chunks from ChromaDB, so removed content can no longer appear in answers.
- **Per-answer evidence:** every answer lists the document and page of each retrieved passage with a text snippet, so answers drawn from different PDFs can be told apart.

### 3.5 Proposed Architecture: Corrective & Evidence-Verified RAG

![Corrective and Evidence-Verified RAG Architecture](./screenshots/01-corrective-rag-architecture.png)

*Figure 1: Baseline Naive RAG (top) and the proposed Group 3 Corrective & Evidence-Verified RAG (bottom).*

1. **Multi-PDF Ingestion (`ingest.py`):** Validates PDF headers, deduplicates files via SHA-256 `file_hash`, splits pages into `1000`-char chunks (`150`-char overlap), attaches `filename` and `page` metadata, rolls back partial writes on error, removes index entries for PDFs deleted from `data/` so stale chunks cannot leak into answers, and updates the stored file name when a PDF in `data/` is renamed (no re-embedding needed).
2. **Baseline Naive RAG (`ask_university_baseline`):** Performs dense vector similarity search (`k=4`) and feeds chunks directly to `llama3.2:3b`.
3. **Corrective & Evidence-Verified RAG (`ask_university_corrective`):**
   - **Retrieve & Rerank:** Fetches `k=10` dense candidates and reranks to top `4` using `cross-encoder/ms-marco-MiniLM-L-6-v2`.
   - **Retrieval-Quality Checker:** Grades evidence as `SUFFICIENT`, `AMBIGUOUS`, or `INSUFFICIENT` (downgrading low cross-encoder scores `< -2.5`).
   - **Corrective Query Rewrite & Retry:** Rewrites ambiguous/insufficient queries (`max_retries=2`), re-retrieves, merges unique top chunks, and re-grades.
   - **Safe Abstention & Claim Verification Gate:** If evidence remains insufficient after retries, abstains cleanly; otherwise generates a `[Source N]`-cited answer and audits every factual claim against retrieved passages (`SUPPORTED` vs. `UNSUPPORTED`), abstaining if unsupported claims persist.

### 3.6 Evaluation Datasets and Metrics

**Experiment 1 – single document.** [eval_dataset.json](./evaluation/eval_dataset.json) contains **12 ground-truth questions** derived from the 20-page NSBM Computing Awards Handbook (`39` indexed chunks):

- **8 Answerable Questions (`Q01`–`Q08`):** Direct facts, contact URLs, degree list, internship GPA rules, Year 4 core/elective module lookups, and cross-program module comparison (`CS403.3`).
- **4 Unanswerable / Out-of-Scope Questions (`Q09`–`Q12`):** Software Engineering tuition fee in LKR, hostel accommodation/fees, 2027 Semester 1 exam dates, and the named Dean/office room number.

**Experiment 2 – multi-PDF.** The same 12 handbook questions plus [eval_dataset_lectures.json](./evaluation/eval_dataset_lectures.json), run against all four PDFs (`267` chunks):

- **7 Lecture Questions (`L01`–`L07`):** Assessment weighting, the three categories of ML, AlexNet's top-5 error, the main CNN concepts, who proposed the LSTM, LSTM vs. GRU, and gradient clipping.
- **1 Cross-Document Question (`X01`):** Needs the handbook (module code `CS403.3`) *and* Lecture 1 (categories of ML) in the same answer.
- **4 Near-Miss Unanswerable Questions (`U01`–`U04`):** On topics the lectures discuss but never answer: AlexNet's dropout rate, the Report deadline, a scaled dot-product attention formula, and a recommended GPU. Each has **unsupported markers** (for example `0.5` for the dropout rate). An answer that hedges ("the lecture does not mention it, but…") and then states a marker value counts as an unsupported answer, not an abstention.

**Metrics** (computed by [evaluate.py](./notebooks/evaluate.py)):

| Metric | Definition |
|---|---|
| Fact recall | Share of a question's expected keywords found in the answer (answerable questions) |
| Supporting page hit | At least one retrieved passage comes from a supporting page *of the supporting document* |
| All sources hit | Every supporting document contributed a passage (relevant to `X01`) |
| Citation rate | Answer contains an inline `[Source N]` citation |
| False abstention | Answerable question where the system refused and gave none of the expected facts |
| Abstention accuracy | Unanswerable question where the system refused *and* stated no unsupported marker |
| Unsupported answer rate | `1 − abstention accuracy` on unanswerable questions |
| Latency | Wall-clock seconds per question, including all grader, rewrite and verifier calls |

## 4. Results and Evidence

### 4.1 Environment and Model Setup

![Creating and activating rag_env](./screenshots/03-environment-setup.png)

*Figure 2: Creating the `rag_env` virtual environment with Python 3.12, activating it and upgrading pip.*

![Installing the RAG libraries](./screenshots/04-dependencies-installed.png)

*Figure 3: Installing LangChain, ChromaDB, Streamlit, PyMuPDF, sentence-transformers and the other required libraries into `rag_env`.*

![ChromaDB check and pip freeze](./screenshots/05-chromadb-check.png)

*Figure 4: Confirming ChromaDB imports correctly and saving the pinned dependencies with `pip freeze`.*

![Ollama models](./screenshots/06-ollama-models.png)

*Figure 5: `llama3.2:3b` and `qwen3-embedding:0.6b` pulled and listed by `ollama list`.*

![Ollama service running](./screenshots/07-ollama-service.png)

*Figure 6: The local Ollama service answering at `http://localhost:11434`.*

### 4.2 Ingestion and Terminal RAG Pipeline

![Running ingest.py](./screenshots/08-ingest-run.png)

*Figure 7: `python ingest.py` checking the four PDFs in `data/` against ChromaDB. All four were already indexed with the same SHA-256 hash, so nothing was re-embedded; the collection holds 241 pages and 267 chunks.*

![Running rag_pipeline.py](./screenshots/09-rag-pipeline-cli.png)

*Figure 8: `python rag_pipeline.py` in the terminal. "what is computer science?" is answered from handbook page 12, and "Who proposed the LSTM and in which year?" gets Hochreiter and Schmidhuber, 1997, from `PUSL-L7-RNN.pdf` page 56. Each answer is followed by the retrieval verdict, retries, verification result, latency, and the document and page of every source.*

### 4.3 Chat Window and Multi-PDF Upload

![Streamlit chat window](./screenshots/10-chat-window.png)

*Figure 9: The University AI Assistant chat window. The sidebar holds the RAG-mode toggle, the PDF uploader and the start-up sync of the four PDFs in `data/`. For "What are the main subjects in the computer science degree program?" the answer quotes the programme aims and says the module list is not in the retrieved passages, yet the retrieval checker graded the evidence `SUFFICIENT`, mistaking the degree titles for subjects (see **The Self-Verifier Is the Weak Link** in Section 5).*

![Uploading a PDF](./screenshots/11-upload-own-pdf.png)

*Figure 10: Uploading a new PDF (`PUSL-L7-unsupervised.pdf`, 4.4 MB) through the sidebar. It is indexed as 72 chunks and appears as a fifth row (71 pages) in the Indexed Documents table.*

![Answer from the uploaded PDF](./screenshots/12-answer-from-uploaded-pdf.png)

*Figure 11: "What are the common problems when training a GAN?" answered from the uploaded PDF: oscillating generator and discriminator loss, mode collapse, and a discriminator so strong that the generator's gradient vanishes. The top two passages are pages 52 and 53 of `PUSL-L7-unsupervised.pdf` (rerank scores 7.88 and 6.10), and the sidebar now reports 5 documents, 312 pages and 339 chunks. The closing remark about a "conflict" between the sources is a quirk of the 3B model applying the prompt's conflict rule where there is none.*

### 4.4 Corrective vs. Baseline Behaviour

![Corrective RAG abstaining on a near-miss question](./screenshots/13-corrective-abstention.png)

*Figure 12: Corrective RAG on the near-miss question "What dropout rate did AlexNet use in its fully connected layers, according to the CNN lecture?". The retrieval checker graded the evidence `AMBIGUOUS`, two rewritten queries were tried (shown in the expander), and the assistant abstained instead of guessing. The top passage is the AlexNet slide (`PUSL-L5-CNN.pdf` page 36), which is on topic but gives no dropout rate.*

![Baseline vs. Corrective on the same handbook question](./screenshots/14-baseline-vs-corrective.png)

*Figure 13: "What are the five UGC-approved degree programmes listed in the Computing Awards Handbook?" in both modes. Baseline Naive RAG's top-4 dense passages miss the list (handbook pages 1, 2, 4 and 20 in the Experiment 2 run), so it reports that the context only holds a table of contents. Corrective RAG's cross-encoder brings page 5 into the top 4 (as Source 2 in the Experiment 2 run) and lists all five programmes, at 32.1 s against 9.7 s.*

### 4.5 Experiment 1: Single Document (handbook.pdf)

| Metric | Baseline Naive RAG | Group 3 Corrective & Evidence-Verified RAG |
|---|---:|---:|
| **Fact Recall (8 Answerable Qs)** | **`68.76%`** | `67.71%` |
| **Supporting Page Hit Rate (Answerable)** | `87.50%` | **`100.00%`** |
| **Citation Rate (`[Source N]`, Answerable)** | `62.50%` | **`75.00%`** |
| **Abstention Accuracy (4 Unanswerable Qs)** | `100.00%` | `100.00%` |
| **Unsupported Answer Rate (Unanswerable)** | `0.00%` | `0.00%` |
| **Average Query Latency (12 Qs)** | **`10.23s`** | `25.97s` |
| **Total Corrective Retries Triggered** | `0` | `8` (2 per unanswerable query) |

These results are from the final Experiment 1 run, made when `data/` held only `handbook.pdf` (after the PDF was renamed to `handbook.pdf`). An earlier run with the original file name gave different fact recall and citation rates (see **Sensitivity to the Document File Name** in the Observations).

![Baseline vs. Corrective RAG Evaluation, Experiment 1](./screenshots/02-rag-evaluation-comparison.png)

*Figure 14: Experiment 1 metrics. Both pipelines abstained on all four unanswerable questions; Corrective RAG improved citations and evidence hits at about 2.5× the latency.*

**Notable per-question findings:**

- **`Q02` (Five UGC-Approved Degree Programmes):** Baseline Naive RAG retrieved only the Table of Contents and falsely abstained (`0%` recall), whereas Corrective RAG reranked the page listing the degrees into the top context and listed all 5 degrees (`100%` recall, `[Source 2]`).
- **`Q03`–`Q04` (Internship Questions, Keyword-Scoring Artefacts):** Corrective RAG answered both correctly ("The mandatory 3rd-year internship is 90 days long"; the internship "does not contribute to the GPA calculation") but scored only `50%` and `67%`, because the keyword check expects the exact strings `90-day` and `Level 3`.
- **`Q06`–`Q07` (Year 4 Core/Elective Table Lookups):** Both pipelines misread the split module tables. On `Q06`, Baseline listed two of the four Core modules (`50%` recall), while Corrective listed three modules of which only `CS404.3` is Core (`25%` recall). On `Q07`, Baseline said the context lacked the comparison but noted `CS403.3` as an elective (`67%` recall), while Corrective wrongly concluded that the module's status "does not differ" between the two programmes (`33%` recall). The Evidence Verification Gate still passed both corrective answers, because the module names do appear in the retrieved rows.
- **`Q09`–`Q12` (Tuition Fee, Hostel, 2027 Exam Dates, Named Dean — Unanswerable):** Both pipelines abstained on all four questions. Baseline refused directly ("the retrieved context does not provide information…"), while Corrective RAG graded each retrieval `AMBIGUOUS`, spent `2` query rewrites per question, and then abstained.

Full per-question outputs are stored in [rag_comparison.csv](./results/rag_comparison.csv) and [rag_metrics.json](./results/rag_metrics.json).

### 4.6 Experiment 2: Multi-PDF Knowledge Base (handbook + 3 lectures)

| Metric | Baseline Naive RAG | Group 3 Corrective & Evidence-Verified RAG |
|---|---:|---:|
| **Fact Recall (16 Answerable Qs)** | **`72.92%`** | `72.40%` |
| &nbsp;&nbsp;– Handbook questions (8) | `62.51%` | **`71.89%`** |
| &nbsp;&nbsp;– Lecture questions (7) | **`80.96%`** | `78.57%` |
| &nbsp;&nbsp;– Cross-document question (1) | **`100.00%`** | `33.33%` |
| **Supporting Page Hit Rate (Answerable)** | `87.50%` | **`100.00%`** |
| **Citation Rate (`[Source N]`, Answerable)** | **`87.50%`** | `75.00%` |
| **False Abstention Rate (Answerable)** | `6.25%` (`Q02`) | `6.25%` (`L07`) |
| **Abstention Accuracy (8 Unanswerable Qs)** | `100.00%` | `100.00%` |
| **Unsupported Answer Rate (Unanswerable)** | `0.00%` | `0.00%` |
| **Average Query Latency (24 Qs)** | **`10.04s`** | `24.15s` |
| **Total Corrective Retries Triggered** | `0` | `18` (16 on the 8 unanswerable, 2 on `L07`) |

![Baseline vs. Corrective RAG Evaluation, Experiment 2](./screenshots/15-multi-pdf-evaluation-comparison.png)

*Figure 15: Experiment 2 metrics on the four-PDF knowledge base, with fact recall split by where the evidence lives.*

**Notable per-question findings:**

- **Reranking rescues weak dense retrieval (`Q02`, `L04`):** For `Q02` the baseline again retrieved handbook pages without the degree list (pages 1, 2, 4 and 20) and falsely abstained, while Corrective RAG ranked page 5 first and listed all five programmes. For `L04` the baseline's top-4 included an RNN-lecture slide and missed the "Main Concepts" slide, so it listed generic layer types (`67%`); Corrective ranked CNN page 15 first and gave exactly sparse connectivity, parameter sharing and many layers (`100%`).
- **Over-abstention (`L07`, gradient clipping):** Corrective RAG retrieved the right slide (RNN page 49) as its top passage, but the retrieval checker graded it `AMBIGUOUS` twice and the pipeline abstained. The baseline answered correctly ("scaling down the gradient if its norm exceeds a certain threshold") and scored only `50%` because the keyword `scale` does not match "scaling".
- **Cross-document question (`X01`):** The baseline's top-4 held both Lecture 1 page 27 and handbook page 14, so it answered both parts (`CS403.3`; supervised, unsupervised, reinforcement). The cross-encoder filled three of Corrective RAG's four slots with handbook pages (14, 11, 10) and the fourth with Lecture 1 page 19 ("Different Types of AI"), so the model listed "Narrow AI, Machine Learning, AGI" as the categories of ML, and the Evidence Verification Gate passed that answer.
- **Reading failure on dense slides (`L03`):** Both pipelines retrieved CNN page 36, which states "2nd best was not even close: 26.2%", yet both answered that the second-best result "is not explicitly stated". Claim verification checks what an answer says, not what it leaves out.
- **Near-miss questions (`U01`–`U04`):** Both pipelines abstained on all four and neither stated an unsupported marker value (no invented dropout rate, deadline, formula or GPU). The baseline refused in `7.4s` on average; Corrective RAG spent two rewrites per question and `15.5s`.
- **Distractors from the extra PDFs:** Only `10` of `92` baseline passages and `8` of `92` corrective passages came from a document other than the question's target. The clearest case was `Q11` (2027 exam dates), where both pipelines retrieved lecture slides whose footers carry dates such as "03/11/2026"; both still abstained. The handbook answers otherwise matched Experiment 1: the baseline's handbook recall moved from `68.8%` to `62.5%` only because its `Q03` answer said "90 days" instead of "90-day", and the corrective rise from `67.7%` to `71.9%` came from a better `Q07` answer (run-to-run variation).

Full per-question outputs, including the retrieved document and page for every passage and the corrective rewrites, are stored in [rag_comparison_multi_pdf.csv](./results/rag_comparison_multi_pdf.csv) and [rag_metrics_multi_pdf.json](./results/rag_metrics_multi_pdf.json). Experiment 2 ran on the Anaconda Python 3.14 interpreter with the same Ollama models; the LLM and embedding calls run in Ollama, so the interpreter does not change them, but the cross-encoder reranker runs in Python, so its scores could differ very slightly under the `rag_env` versions of `torch` and `sentence-transformers`.

## 5. Observations

- **Accuracy vs. Latency Trade-Off (Experiment 1):** Cross-encoder reranking and grounded generation improved evidence quality: citation rate rose from `62.5%` to `75%` and supporting-page hit rate from `87.5%` to `100%`. Fact recall, however, was about the same (`68.76%` baseline vs. `67.71%` corrective), while average latency rose from `10.23s` to `25.97s`.
- **Group 3 Research Question – Unsupported Answers and Abstention:** Across both experiments (8 distinct unanswerable questions over 12 runs, including 4 near-misses designed to tempt a guess), Corrective RAG did **not** reduce unsupported answers or improve abstention accuracy, because the baseline never produced an unsupported answer. The strict grounded prompt ("Answer using ONLY the retrieved context… clearly state that it is unavailable") was already enough for `llama3.2:3b` to refuse. The corrective pipeline's measurable benefits were retrieval precision (`100%` supporting-page hit in both experiments vs. `87.5%`) and rescuing questions where dense retrieval missed (`Q02`, `L04`). Its costs were `2.4–2.5×` latency, one false abstention (`L07`), and one cross-document failure (`X01`).
- **Reranking Narrows Multi-Source Questions:** A cross-encoder scores each passage against the whole question, so for a two-part question it favours whichever part matches best and can push the other document out of the top-4 (`X01`). Splitting the question into sub-queries, or reserving top-k slots per document, would keep both sources in context.
- **The Self-Verifier Is the Weak Link:** The same 3B model judges retrieval and verifies claims. It was lenient on fluent but wrong answers (`X01`, the misread tables in `Q06`/`Q07`) and on evidence that did not answer the question (Figure 9, where it graded programme-aims passages `SUFFICIENT` for a question about subjects), and too strict on terse but correct evidence (`L07`). A separate verifier, such as an NLI model or a larger LLM, is the most promising next step.
- **Sensitivity to the Document File Name:** The first evaluation run, with the PDF named `COMPUTING AWARD HANDBOOK_MOHE (2).pdf`, gave fact recall of `76.88%` (baseline) vs. `86.46%` (corrective) and citation rates of `50%` vs. `87.5%`, and this reproduced exactly on a second run. After the file was renamed to `handbook.pdf`, the only change to the prompts was the `Document:` label on each retrieved passage, yet three corrective answers changed (`Q03`, `Q04`, `Q07`) and corrective fact recall fell to `67.71%`. With only 8 answerable questions, one changed answer moves fact recall by `12.5` points, so single-run results from a 3B model should be treated with caution, even at temperature 0.
- **Keyword-Based Scoring Under-Rates Paraphrases:** Fact recall checks for exact keywords, so correct answers worded differently (for example "90 days" instead of "90-day") lose marks. Semantic matching or an LLM judge would score answer quality more fairly.
- **Index Hygiene Matters:** An earlier run was contaminated by 8 stale chunks from two PDFs that had been deleted from `data/` but were still stored in ChromaDB. Those chunks produced off-topic "facts" and inflated the apparent baseline hallucination rate. Ingestion now removes index entries for deleted files, the app can remove a document and its chunks in one step, and the evaluation treats phrasing such as "does not provide information" as an abstention.
- **Table-Splitting Limitation (`Q06`, `Q07`):** Fixed-size `1000`-character chunking splits tabular Year 4 module schedules across Pages 11 and 14 without repeating table headers (`Module Code | Module Name | Credit | Type`), causing both models to misread `Core`/`Elective` labels. Sentence-level claim verification cannot catch a misattributed table row. Structure-aware or Markdown table parsing would further improve multi-row academic table queries.
- **Local Proxy Handling:** Setting `NO_PROXY=localhost,127.0.0.1` ensures `OllamaEmbeddings` and `ChatOllama` connect directly to the local Ollama service without proxy interference.

## 6. Limitations

- **Small benchmark, single run:** Experiment 2 has 24 questions (16 answerable), each run once. A single changed answer moves a group's fact recall by 12–14 points, so differences of that size are within run-to-run noise (see the file-name sensitivity above).
- **Keyword scoring:** Fact recall and unsupported markers are string matches. They miss correct paraphrases and cannot judge whether a fluent answer is actually right.
- **Self-grading:** The retrieval checker, query rewriter and claim verifier are the same 3B model that writes the answer, so they share its blind spots (for example the misread table rows in `Q06`/`Q07`).
- **Text-only PDF extraction:** Lecture slides lose diagrams, equations and charts (for example the GRU equations and the ImageNet accuracy chart), so questions about visual content cannot be answered even though the slide exists.
- **Cost:** Corrective RAG makes 3–9 LLM calls per question instead of 1 (grade; up to two rewrite-and-regrade rounds; generate and verify, repeated once if verification fails), which dominates its latency on a CPU-only laptop.

## 7. Learning Outcomes

- Built an end-to-end local RAG application using LangChain, ChromaDB, Ollama, PyMuPDF, and Streamlit with multi-PDF ingestion, user uploads, document removal and SHA-256 deduplication.
- Designed and implemented a **Corrective and Evidence-Verified RAG** pipeline combining cross-encoder reranking, LLM retrieval grading, corrective query rewriting, claim-level verification, and safe abstention.
- Constructed single-document and multi-document benchmarks with answerable, cross-document and near-miss unanswerable questions, and analysed the trade-offs between retrieval quality, answer reliability, abstention behaviour and inference latency.
