"""
Evaluation suite comparing Baseline Naive RAG vs. Group 3 Corrective & Evidence-Verified RAG
on the NSBM Computing Awards Handbook (answerable + unanswerable/abstention questions).
"""
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from ingest import ingest_local_pdfs, list_documents
from rag_pipeline import ask_university_baseline, ask_university_corrective

PROJECT_DIR = Path(__file__).resolve().parent.parent
EVAL_PATH = PROJECT_DIR / "evaluation" / "eval_dataset.json"
RESULTS_DIR = PROJECT_DIR / "results"
SCREENSHOTS_DIR = PROJECT_DIR / "screenshots"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

ABSTENTION_PHRASES = [
    "cannot answer",
    "unavailable",
    "not available",
    "does not contain",
    "do not contain",
    "not mentioned",
    "not provided",
    "not included",
    "not specified",
    "does not provide",
    "do not provide",
    "cannot provide",
    "no information",
    "abstaining",
    "insufficient",
    "cannot verify",
]


def _is_abstention_text(text: str) -> bool:
    low = (text or "").lower()
    return any(phrase in low for phrase in ABSTENTION_PHRASES)


def _keyword_recall(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    low = (answer or "").lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in low)
    return hits / len(expected_keywords)


def _has_citation(answer: str) -> bool:
    return "[Source" in (answer or "")


def _supporting_page_hit(sources: list[dict], supporting_pages: list[int]) -> bool:
    if not supporting_pages:
        return True
    retrieved_pages = {s.get("page") for s in (sources or [])}
    return bool(retrieved_pages & set(supporting_pages))


def draw_architecture_diagram():
    """Render a clean side-by-side architecture diagram comparing Naive vs. Corrective RAG."""
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    ax.text(
        6.5, 6.45,
        "From Naive RAG to Group 3 Corrective & Evidence-Verified RAG",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#1A237E",
    )

    def box(x, y, w, h, text, fc, ec="#263238", tc="#111111", fs=9.5):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="medium")

    def arrow(x1, y1, x2, y2, label=""):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", lw=1.6, color="#37474F"),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.14, label, ha="center", va="center", fontsize=8, color="#455A64")

    # Left column: Baseline Naive RAG
    ax.text(2.3, 5.95, "Baseline: Naive RAG", ha="center", fontsize=11.5, fontweight="bold", color="#546E7A")
    box(0.8, 5.1, 3.0, 0.55, "User Query", "#ECEFF1")
    arrow(2.3, 5.1, 2.3, 4.55)
    box(0.8, 3.9, 3.0, 0.6, "Dense Vector Search\n(ChromaDB, top-k=4)", "#E3F2FD")
    arrow(2.3, 3.9, 2.3, 3.35)
    box(0.8, 2.7, 3.0, 0.6, "Construct Prompt Context", "#E3F2FD")
    arrow(2.3, 2.7, 2.3, 2.15)
    box(0.8, 1.5, 3.0, 0.6, "Ollama LLM (llama3.2:3b)\nDirect Generation", "#FFF3E0")
    arrow(2.3, 1.5, 2.3, 0.95)
    box(0.8, 0.3, 3.0, 0.6, "Unverified Response\n(Risk of Unsupported Claims)", "#FFEBEE", ec="#C62828")

    # Divider
    ax.plot([4.5, 4.5], [0.2, 6.0], linestyle="--", color="#B0BEC5", linewidth=1.2)

    # Right column: Group 3 Corrective & Evidence-Verified RAG
    ax.text(8.7, 5.95, "Proposed (Group 3): Corrective & Evidence-Verified RAG", ha="center", fontsize=11.5, fontweight="bold", color="#1B5E20")
    box(5.2, 5.1, 2.5, 0.55, "User Query", "#ECEFF1")
    arrow(7.7, 5.38, 8.3, 5.38)
    box(8.3, 5.05, 3.9, 0.65, "Dense Search (k=10) + Cross-Encoder\nReranker (ms-marco-MiniLM-L-6-v2)", "#E8F5E9", ec="#2E7D32")
    arrow(10.25, 5.05, 10.25, 4.5)
    box(8.3, 3.8, 3.9, 0.65, "Retrieval-Quality Checker\n(SUFFICIENT / AMBIGUOUS / INSUFFICIENT)", "#FFF8E1", ec="#F57F17")

    # Corrective Retry loop
    arrow(8.3, 4.12, 7.65, 4.12)
    box(5.05, 3.65, 2.6, 0.95, "Corrective Query Rewrite\n& Retry (max 2x)\nMerge Top Ranked Chunks", "#E1F5FE", ec="#0277BD")
    arrow(6.35, 4.6, 8.3, 5.25, label="Re-retrieve")

    # Insufficient -> Abstain
    arrow(10.25, 3.8, 11.4, 2.95)
    box(10.2, 2.2, 2.5, 0.72, "Insufficient Evidence\nSafe Abstention\n(No Hallucination)", "#FCE4EC", ec="#AD1457")

    # Sufficient -> Generate + Verify
    arrow(9.5, 3.8, 8.2, 3.05)
    box(6.7, 2.25, 3.0, 0.72, "Grounded Generation\n(llama3.2:3b + [Source N])", "#E8F5E9", ec="#2E7D32")
    arrow(8.2, 2.25, 8.2, 1.65)
    box(6.7, 0.95, 3.0, 0.65, "Evidence Verification Gate\n(Claim Entailment Check)", "#EDE7F6", ec="#4527A0")
    arrow(8.2, 0.95, 8.2, 0.65)
    box(6.5, 0.1, 3.4, 0.52, "Verified Grounded Answer + Citations", "#C8E6C9", ec="#1B5E20")

    plt.tight_layout()
    out_path = SCREENSHOTS_DIR / "01-architecture-diagram.png"
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    print("Saved architecture diagram:", out_path)


def plot_evaluation_comparison(summary: dict):
    """Plot Baseline vs. Corrective RAG evaluation metrics."""
    metrics_names = [
        "Fact Recall\n(Answerable)",
        "Abstention Acc.\n(Unanswerable)",
        "Unsupported Rate\n(Lower = Better)",
        "Citation Rate\n(Answerable)",
    ]
    base_vals = [
        summary["baseline_fact_recall"] * 100,
        summary["baseline_abstention_accuracy"] * 100,
        summary["baseline_unsupported_rate"] * 100,
        summary["baseline_citation_rate"] * 100,
    ]
    corr_vals = [
        summary["corrective_fact_recall"] * 100,
        summary["corrective_abstention_accuracy"] * 100,
        summary["corrective_unsupported_rate"] * 100,
        summary["corrective_citation_rate"] * 100,
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})

    x = range(len(metrics_names))
    w = 0.35
    b1 = axes[0].bar([i - w / 2 for i in x], base_vals, w, label="Baseline Naive RAG", color="#90A4AE")
    b2 = axes[0].bar([i + w / 2 for i in x], corr_vals, w, label="Group 3 Corrective RAG", color="#2E7D32")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(metrics_names)
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("Baseline Naive RAG vs. Corrective & Evidence-Verified RAG")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    lat_labels = ["Baseline\nNaive RAG", "Group 3\nCorrective RAG"]
    lat_vals = [summary["baseline_avg_latency_sec"], summary["corrective_avg_latency_sec"]]
    lb = axes[1].bar(lat_labels, lat_vals, color=["#90A4AE", "#1976D2"], width=0.5)
    axes[1].set_ylabel("Average Latency (seconds)")
    axes[1].set_title("Query Latency Trade-Off")
    axes[1].set_ylim(0, max(lat_vals) * 1.25)
    axes[1].grid(axis="y", alpha=0.3)
    for bar in lb:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}s", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    out_path = SCREENSHOTS_DIR / "02-rag-evaluation-comparison.png"
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    print("Saved evaluation chart:", out_path)


def run_evaluation():
    docs = list_documents()
    if not docs:
        raise FileNotFoundError("No PDFs found in Lab-05-RAG-Pipeline/data/. Add university PDF(s) first.")
    if not EVAL_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at {EVAL_PATH}.")

    print("Indexing local PDFs:")
    for msg in ingest_local_pdfs():
        print(" -", msg)

    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        eval_items = json.load(f)

    rows = []
    for item in eval_items:
        q = item["question"]
        answerable = bool(item["answerable"])
        expected_kws = item.get("expected_keywords", [])
        supporting_pages = item.get("supporting_pages", [])

        base_res = ask_university_baseline(q)
        corr_res = ask_university_corrective(q)

        base_abstained = _is_abstention_text(base_res["answer"])
        corr_abstained = bool(corr_res["abstained"]) or _is_abstention_text(corr_res["answer"])

        rows.append({
            "id": item["id"],
            "category": item.get("category", ""),
            "answerable": answerable,
            "question": q,
            "reference_answer": item["reference_answer"],
            "baseline_answer": base_res["answer"],
            "baseline_abstained": base_abstained,
            "baseline_fact_recall": round(_keyword_recall(base_res["answer"], expected_kws), 3) if answerable else None,
            "baseline_citation": _has_citation(base_res["answer"]),
            "baseline_page_hit": _supporting_page_hit(base_res["sources"], supporting_pages),
            "baseline_latency": base_res["latency_sec"],
            "corrective_answer": corr_res["answer"],
            "corrective_abstained": corr_abstained,
            "corrective_fact_recall": round(_keyword_recall(corr_res["answer"], expected_kws), 3) if answerable else None,
            "corrective_citation": _has_citation(corr_res["answer"]),
            "corrective_page_hit": _supporting_page_hit(corr_res["sources"], supporting_pages),
            "corrective_retries": corr_res["retries_used"],
            "corrective_verdict": corr_res["quality_verdict"],
            "corrective_verified": corr_res["evidence_verified"],
            "corrective_top_score": corr_res["top_rerank_score"],
            "corrective_latency": corr_res["latency_sec"],
        })
        print(
            f"[{item['id']}] answerable={answerable} | "
            f"base_abstain={base_abstained} ({base_res['latency_sec']}s) | "
            f"corr_abstain={corr_abstained}, retries={corr_res['retries_used']}, verdict={corr_res['quality_verdict']} ({corr_res['latency_sec']}s)"
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "rag_comparison.csv", index=False)

    ans_df = df[df["answerable"]]
    unans_df = df[~df["answerable"]]

    summary = {
        "total_questions": int(len(df)),
        "answerable_count": int(len(ans_df)),
        "unanswerable_count": int(len(unans_df)),
        "baseline_fact_recall": round(float(ans_df["baseline_fact_recall"].mean()), 4),
        "corrective_fact_recall": round(float(ans_df["corrective_fact_recall"].mean()), 4),
        "baseline_citation_rate": round(float(ans_df["baseline_citation"].mean()), 4),
        "corrective_citation_rate": round(float(ans_df["corrective_citation"].mean()), 4),
        "baseline_page_hit_rate": round(float(ans_df["baseline_page_hit"].mean()), 4),
        "corrective_page_hit_rate": round(float(ans_df["corrective_page_hit"].mean()), 4),
        "baseline_abstention_accuracy": round(float(unans_df["baseline_abstained"].mean()), 4),
        "corrective_abstention_accuracy": round(float(unans_df["corrective_abstained"].mean()), 4),
        "baseline_unsupported_rate": round(float((~unans_df["baseline_abstained"]).mean()), 4),
        "corrective_unsupported_rate": round(float((~unans_df["corrective_abstained"]).mean()), 4),
        "baseline_avg_latency_sec": round(float(df["baseline_latency"].mean()), 3),
        "corrective_avg_latency_sec": round(float(df["corrective_latency"].mean()), 3),
        "total_corrective_retries": int(df["corrective_retries"].sum()),
    }

    with open(RESULTS_DIR / "rag_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    draw_architecture_diagram()
    plot_evaluation_comparison(summary)

    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=2))
    return df, summary


if __name__ == "__main__":
    run_evaluation()
