"""
Evaluation suite comparing Baseline Naive RAG vs. Group 3 Corrective & Evidence-Verified RAG.

Experiment 1: single-document benchmark (handbook.pdf only, 12 questions).
Experiment 2: multi-PDF benchmark (handbook + lecture PDFs, 24 questions including a
              cross-document question and near-miss unanswerable questions).

Usage:
    python evaluate.py                       # Experiment 2 on every PDF in data/
    python evaluate.py --experiment 1        # Experiment 1 (data/ must hold only handbook.pdf)
    python evaluate.py --experiment 1 --replot   # redraw a chart from saved metrics only
"""
import argparse
import json
import platform
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJECT_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_DIR / "evaluation"
RESULTS_DIR = PROJECT_DIR / "results"
SCREENSHOTS_DIR = PROJECT_DIR / "screenshots"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

EXPERIMENTS = {
    1: {
        "title": "Experiment 1: single document (handbook.pdf)",
        "datasets": ["eval_dataset.json"],
        "csv": "rag_comparison.csv",
        "metrics": "rag_metrics.json",
        "chart": "02-rag-evaluation-comparison.png",
    },
    2: {
        "title": "Experiment 2: multi-PDF knowledge base (handbook + 3 lectures)",
        "datasets": ["eval_dataset.json", "eval_dataset_lectures.json"],
        "csv": "rag_comparison_multi_pdf.csv",
        "metrics": "rag_metrics_multi_pdf.json",
        "chart": "15-multi-pdf-evaluation-comparison.png",
    },
}

# Categorical slots 1 and 2 of the validated chart palette (blue, orange); fixed per pipeline.
BASELINE_COLOR = "#257de0"
CORRECTIVE_COLOR = "#f47230"
TEXT_COLOR = "#333333"
GRID_COLOR = "#d9d9d9"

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
    "does not mention",
    "doesn't mention",
    "no mention",
    "not stated",
    "does not state",
    "does not specify",
    "could not find",
    "cannot find",
    "no relevant information",
]


def _is_abstention_text(text: str) -> bool:
    low = (text or "").lower()
    return any(phrase in low for phrase in ABSTENTION_PHRASES)


def _marker_hit(answer: str, markers: list[str]) -> bool:
    """True if the answer contains a value that the documents never state (a hallucination marker)."""
    low = (answer or "").lower()
    return any(m.lower() in low for m in markers or [])


def _keyword_recall(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    low = (answer or "").lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in low)
    return hits / len(expected_keywords)


def _has_citation(answer: str) -> bool:
    return "[Source" in (answer or "")


def _supporting_groups(item: dict) -> list[tuple[str | None, set[int]]]:
    """Return the (document, pages) groups that hold the evidence for a question."""
    if item.get("supporting_sources"):
        return [(s["document"], set(s["pages"])) for s in item["supporting_sources"]]
    pages = item.get("supporting_pages") or []
    return [(item.get("supporting_document"), set(pages))] if pages else []


def _evidence_hits(sources: list[dict], item: dict) -> tuple[bool, bool]:
    """Return (any supporting page retrieved, every supporting document retrieved).

    A hit must match the document as well as the page, so page 14 of a lecture does
    not count as evidence for page 14 of the handbook.
    """
    groups = _supporting_groups(item)
    if not groups:
        return True, True
    retrieved = {(s.get("document"), s.get("page")) for s in (sources or [])}
    hits = [
        any((doc is None or d == doc) and p in pages for d, p in retrieved)
        for doc, pages in groups
    ]
    return any(hits), all(hits)


def _source_list(sources: list[dict]) -> str:
    return "; ".join(f"{s.get('document')} p{s.get('page')}" for s in (sources or []))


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



def _style_axis(ax):
    """Recessive axes: no top/right spines, light y-grid behind the bars, text-ink ticks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def _paired_bars(ax, labels, base_vals, corr_vals, fmt, label_pad):
    """Draw Baseline/Corrective bar pairs with a surface gap and a value label on each bar."""
    x = list(range(len(labels)))
    w = 0.36
    kwargs = {"width": w, "edgecolor": "white", "linewidth": 1.5}
    bars = list(ax.bar([i - w / 2 for i in x], base_vals, color=BASELINE_COLOR, label="Baseline Naive RAG", **kwargs))
    bars += list(ax.bar([i + w / 2 for i in x], corr_vals, color=CORRECTIVE_COLOR, label="Corrective & Evidence-Verified RAG", **kwargs))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + label_pad, fmt.format(h),
                ha="center", va="bottom", fontsize=8.5, color=TEXT_COLOR)


def plot_evaluation_comparison(summary: dict, out_name: str, title: str):
    """Plot Baseline vs. Corrective RAG: quality rates, fact recall by source (if present), latency."""
    by_group = summary.get("by_group") or {}
    answer_groups = [g for g, v in by_group.items() if v.get("answerable")]
    show_groups = len(answer_groups) > 1

    ratios = [2.3, 1.5, 0.8] if show_groups else [2.3, 0.8]
    fig, axes = plt.subplots(1, len(ratios), figsize=(16 if show_groups else 12.5, 4.8),
                             gridspec_kw={"width_ratios": ratios})

    rate_labels = ["Fact recall\n(answerable)", "Abstention accuracy\n(unanswerable)",
                   "Unsupported answers\n(unanswerable, lower = better)", "Citation rate\n(answerable)"]
    keys = ["fact_recall", "abstention_accuracy", "unsupported_rate", "citation_rate"]
    _paired_bars(axes[0], rate_labels,
                 [summary[f"baseline_{k}"] * 100 for k in keys],
                 [summary[f"corrective_{k}"] * 100 for k in keys], "{:.1f}%", 1.5)
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("Answer quality and safety")

    if show_groups:
        group_labels = [f"{g}\n(n={by_group[g]['n']})" for g in answer_groups]
        _paired_bars(axes[1], group_labels,
                     [by_group[g]["baseline_fact_recall"] * 100 for g in answer_groups],
                     [by_group[g]["corrective_fact_recall"] * 100 for g in answer_groups], "{:.0f}%", 1.5)
        axes[1].set_ylim(0, 115)
        axes[1].set_ylabel("Fact recall (%)")
        axes[1].set_title("Fact recall by evidence source")

    lat = axes[-1]
    _paired_bars(lat, ["Average latency\nper question"], [summary["baseline_avg_latency_sec"]],
                 [summary["corrective_avg_latency_sec"]], "{:.1f}s",
                 max(summary["baseline_avg_latency_sec"], summary["corrective_avg_latency_sec"]) * 0.015)
    lat.set_ylim(0, max(summary["baseline_avg_latency_sec"], summary["corrective_avg_latency_sec"]) * 1.25)
    lat.set_xlim(-0.9, 0.9)
    lat.set_ylabel("Seconds")
    lat.set_title("Latency cost")

    for ax in axes:
        _style_axis(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.93), ncol=2, frameon=False,
               fontsize=9.5, labelcolor=TEXT_COLOR)
    fig.suptitle(f"Baseline vs. Corrective RAG — {title} ({summary['total_questions']} questions)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT_COLOR)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    out_path = SCREENSHOTS_DIR / out_name
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print("Saved evaluation chart:", out_path)


def _rate(series) -> float:
    return round(float(series.mean()), 4) if len(series) else None


def _summarise(df: pd.DataFrame) -> dict:
    ans_df = df[df["answerable"]]
    unans_df = df[~df["answerable"]]
    summary = {
        "total_questions": int(len(df)),
        "answerable_count": int(len(ans_df)),
        "unanswerable_count": int(len(unans_df)),
    }
    for p in ("baseline", "corrective"):
        summary[f"{p}_fact_recall"] = _rate(ans_df[f"{p}_fact_recall"])
        summary[f"{p}_citation_rate"] = _rate(ans_df[f"{p}_citation"])
        summary[f"{p}_page_hit_rate"] = _rate(ans_df[f"{p}_page_hit"])
        summary[f"{p}_false_abstention_rate"] = _rate(ans_df[f"{p}_false_abstention"].astype(bool))
        summary[f"{p}_abstention_accuracy"] = _rate(~unans_df[f"{p}_unsupported"].astype(bool))
        summary[f"{p}_unsupported_rate"] = _rate(unans_df[f"{p}_unsupported"].astype(bool))
        summary[f"{p}_avg_latency_sec"] = round(float(df[f"{p}_latency"].mean()), 3)
    summary["total_corrective_retries"] = int(df["corrective_retries"].sum())

    by_group = {}
    for group, gdf in df.groupby("group", sort=False):
        answerable = bool(gdf["answerable"].all())
        row = {"n": int(len(gdf)), "answerable": answerable}
        for p in ("baseline", "corrective"):
            if answerable:
                row[f"{p}_fact_recall"] = _rate(gdf[f"{p}_fact_recall"])
                row[f"{p}_page_hit_rate"] = _rate(gdf[f"{p}_page_hit"])
                row[f"{p}_all_sources_hit_rate"] = _rate(gdf[f"{p}_all_sources_hit"])
            else:
                row[f"{p}_abstention_accuracy"] = _rate(~gdf[f"{p}_unsupported"].astype(bool))
            row[f"{p}_avg_latency_sec"] = round(float(gdf[f"{p}_latency"].mean()), 3)
        row["corrective_retries"] = int(gdf["corrective_retries"].sum())
        by_group[group] = row
    summary["by_group"] = by_group
    return summary


def run_evaluation(experiment: int = 2):
    from ingest import ingest_local_pdfs, knowledge_base_stats, list_documents
    from rag_pipeline import ask_university_baseline, ask_university_corrective

    cfg = EXPERIMENTS[experiment]
    docs = list_documents()
    if not docs:
        raise FileNotFoundError("No PDFs found in Lab-05-RAG-Pipeline/data/. Add university PDF(s) first.")
    if experiment == 1 and [d.name for d in docs] != ["handbook.pdf"]:
        raise SystemExit("Experiment 1 is the single-document benchmark: data/ must contain only handbook.pdf.")

    print(f"{cfg['title']}\nIndexing local PDFs:")
    for msg in ingest_local_pdfs():
        print(" -", msg)

    eval_items = []
    for name in cfg["datasets"]:
        with open(EVAL_DIR / name, "r", encoding="utf-8") as f:
            eval_items.extend(json.load(f))

    rows = []
    for item in eval_items:
        q = item["question"]
        answerable = bool(item["answerable"])
        expected_kws = item.get("expected_keywords", [])
        markers = item.get("unsupported_markers", [])

        base_res = ask_university_baseline(q)
        corr_res = ask_university_corrective(q)

        row = {
            "id": item["id"],
            "group": item.get("group", "handbook" if answerable else "handbook-unanswerable"),
            "category": item.get("category", ""),
            "answerable": answerable,
            "question": q,
            "reference_answer": item["reference_answer"],
        }
        for p, res in (("baseline", base_res), ("corrective", corr_res)):
            abstained = bool(res["abstained"]) or _is_abstention_text(res["answer"])
            recall = _keyword_recall(res["answer"], expected_kws) if answerable else None
            any_hit, all_hit = _evidence_hits(res["sources"], item)
            row.update({
                f"{p}_answer": res["answer"],
                f"{p}_abstained": abstained,
                f"{p}_fact_recall": round(recall, 3) if answerable else None,
                f"{p}_false_abstention": (abstained and recall == 0) if answerable else None,
                f"{p}_unsupported": None if answerable else ((not abstained) or _marker_hit(res["answer"], markers)),
                f"{p}_citation": _has_citation(res["answer"]),
                f"{p}_page_hit": any_hit,
                f"{p}_all_sources_hit": all_hit,
                f"{p}_sources": _source_list(res["sources"]),
                f"{p}_latency": res["latency_sec"],
            })
        row.update({
            "corrective_retries": corr_res["retries_used"],
            "corrective_rewrites": " | ".join(corr_res.get("rewritten_queries") or []),
            "corrective_verdict": corr_res["quality_verdict"],
            "corrective_verified": corr_res["evidence_verified"],
            "corrective_top_score": corr_res["top_rerank_score"],
        })
        rows.append(row)
        print(
            f"[{item['id']}] answerable={answerable} | "
            f"base_abstain={row['baseline_abstained']} ({base_res['latency_sec']}s) | "
            f"corr_abstain={row['corrective_abstained']}, retries={corr_res['retries_used']}, "
            f"verdict={corr_res['quality_verdict']} ({corr_res['latency_sec']}s)"
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / cfg["csv"], index=False)

    summary = _summarise(df)
    summary["experiment"] = cfg["title"]
    summary["environment"] = {
        "python": platform.python_version(),
        "llm": "llama3.2:3b (Ollama, temperature 0)",
        "embedding": "qwen3-embedding:0.6b (Ollama)",
        "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    }
    summary["documents"] = knowledge_base_stats()

    with open(RESULTS_DIR / cfg["metrics"], "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if experiment == 1:
        draw_architecture_diagram()
    plot_evaluation_comparison(summary, cfg["chart"], cfg["title"])

    print("\n=== Evaluation Summary ===")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("by_group", "documents")}, indent=2))
    return df, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Baseline vs. Corrective RAG.")
    parser.add_argument("--experiment", type=int, choices=sorted(EXPERIMENTS), default=2)
    parser.add_argument("--replot", action="store_true", help="redraw the chart from saved metrics only")
    args = parser.parse_args()

    if args.replot:
        cfg = EXPERIMENTS[args.experiment]
        with open(RESULTS_DIR / cfg["metrics"], "r", encoding="utf-8") as f:
            plot_evaluation_comparison(json.load(f), cfg["chart"], cfg["title"])
    else:
        run_evaluation(args.experiment)
