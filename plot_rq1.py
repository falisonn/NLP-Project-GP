"""Generate publication-ready figures for RQ1 (Group 30 NLP Final Report).

Reads CSV tables in results/ and saves 300-DPI PNG figures into results/figures/:
  1. fig1_rq1_reference_judges.png       : Reference-note scores across 3 LLM judges vs lexical baseline
                                           + equal-weight vs key-fact-weighted sensitivity panel
  2. fig2_rq1_perturbation_sensitivity.png : (a) FineSurE vs ROUGE-L vs BERTScore on 4 perturbations (n=10)
                                             (b) Dimensional selectivity (Faith / Comp / Conc) across perturbations

Usage:
    python plot_rq1.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SECTIONS = ["subjective", "objective", "assessment", "plan"]
SEC_LABELS = ["Subjective", "Objective", "Assessment", "Plan"]


def plot_fig1_reference(results_dir: Path, out_dir: Path):
    lex = pd.read_csv(results_dir / "reference_notes_lexical_check.csv")
    g38 = pd.read_csv(results_dir / "rq1_reference_gemini_scores.csv")
    g35 = pd.read_csv(results_dir / "rq1_reference_gemini35_scores.csv")
    tul = pd.read_csv(results_dir / "rq1_reference_tulip_gemma4_31b_scores.csv")
    wt = pd.read_csv(results_dir / "rq1_reference_weighting_sensitivity.csv")

    def section_means(df):
        vals = []
        for s in SECTIONS:
            sub = df[df["section"] == s][["faithfulness", "completeness", "conciseness"]].dropna(axis=1, how="all")
            vals.append(sub.mean(axis=1).mean() * 100.0)
        vals.append(df[df["section"] == "OVERALL"]["benchmark"].mean() * 100.0)
        return vals

    labels = SEC_LABELS + ["Overall"]
    x = np.arange(len(labels))
    w = 0.19

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.55, 1.0]})

    series = [
        ("Lexical Baseline", section_means(lex), "#94a3b8"),
        ("Gemini 3.8 Flash", section_means(g38), "#2563eb"),
        ("Gemini 3.5 Flash", section_means(g35), "#0ea5e9"),
        ("Gemma 4 31B (TULIP)", section_means(tul), "#10b981"),
    ]
    for idx, (name, vals, color) in enumerate(series):
        bars = ax1.bar(x + (idx - 1.5) * w, vals, width=w, label=name, color=color, edgecolor="white", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Mean Score (0–100)", fontsize=10)
    ax1.set_title("(a) Reference Notes: Lexical Baseline vs. Three LLM Judges (n=10)", fontsize=10.5, fontweight="bold", pad=26)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, fontsize=8.3, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Equal-weight vs KeyFact-weighted vs Global Micro (all 3 judges)
    wt_labels = ["Equal\n(25% × 4)", "KeyFact-\nWeighted", "Global\nMicro", "S/O/P Only\n(excl. A)"]
    x2 = np.arange(len(wt_labels))
    j_specs = [
        ("gemini-3.8-flash", "Gemini 3.8 Flash", "#2563eb"),
        ("gemini-3.5-flash", "Gemini 3.5 Flash", "#0ea5e9"),
        ("gemma-4-31b-tulip", "Gemma 4 31B (TULIP)", "#10b981"),
    ]
    present = [(k, lbl, col) for k, lbl, col in j_specs if (wt["judge"] == k).any()]
    w2 = 0.25 if len(present) == 3 else 0.32
    offset = (len(present) - 1) / 2.0
    for idx, (k, lbl, col) in enumerate(present):
        row = wt[wt["judge"] == k].iloc[0]
        vals = [row["equal_weight_25pct"], row["keyfact_weighted"], row["global_micro_overall"], row["sop_only_excl_A"]]
        bars = ax2.bar(x2 + (idx - offset) * w2, vals, width=w2, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.45, f"{h:.1f}", ha="center", va="bottom", fontsize=7.3)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(wt_labels, fontsize=9)
    ax2.set_ylim(78, 100)
    ax2.set_ylabel("Overall Score (0–100)", fontsize=10)
    ax2.set_title("(b) Weighting Sensitivity (Assessment Impact)", fontsize=10.5, fontweight="bold", pad=26)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, fontsize=8.0, ncol=len(present), loc="lower center", bbox_to_anchor=(0.5, 1.01))
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = out_dir / "fig1_rq1_reference_judges.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_fig2_perturbations(results_dir: Path, out_dir: Path):
    df = pd.read_csv(results_dir / "rq1_perturbations_master_table.csv")
    order = [
        ("reference__tulip", "Reference\n(Unperturbed)"),
        ("perturbed_drop_facts__tulip", "Drop\nFacts"),
        ("perturbed_corrupt_facts__tulip", "Corrupt\nFacts (41 err)"),
        ("perturbed_add_fluff__tulip", "Add\nFluff"),
        ("perturbed_swap_sections__tulip", "Swap\nSections"),
    ]
    df = df.set_index("run").loc[[k for k, _ in order]].reset_index()
    labels = [lbl for _, lbl in order]
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))

    # Panel (a): FineSurE vs ROUGE-L vs BERTScore (full & section)
    w = 0.19
    metrics = [
        ("FineSurE (Gemma 4 31B)", df["overall"].tolist(), "#10b981"),
        ("ROUGE-L (full)", df["rougeL_full"].tolist(), "#f59e0b"),
        ("BERTScore (full)", df["bertscore_full"].tolist(), "#ef4444"),
        ("BERTScore (section)", df["bertscore_sec"].tolist(), "#a855f7"),
    ]
    for idx, (name, vals, color) in enumerate(metrics):
        bars = ax1.bar(x + (idx - 1.5) * w, vals, width=w, label=name, color=color, edgecolor="white", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Score (0–100)", fontsize=10)
    ax1.set_title("(a) Benchmark Sensitivity vs. ROUGE-L & BERTScore (n=10)", fontsize=10.5, fontweight="bold", pad=42)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, fontsize=8.2, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Dimensional selectivity (Faithfulness, Completeness, Conciseness)
    w2 = 0.25
    dims = [
        ("Faithfulness", df["faithfulness"].tolist(), "#2563eb"),
        ("Completeness", df["completeness"].tolist(), "#059669"),
        ("Conciseness", df["conciseness"].tolist(), "#d97706"),
    ]
    for idx, (name, vals, color) in enumerate(dims):
        bars = ax2.bar(x + (idx - 1.0) * w2, vals, width=w2, label=name, color=color, edgecolor="white", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Dimension Mean (0–100)", fontsize=10)
    ax2.set_title("(b) FineSurE Dimensional Selectivity Across Perturbations (n=10)", fontsize=10.5, fontweight="bold", pad=42)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = out_dir / "fig2_rq1_perturbation_sensitivity.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def main():
    base = Path(__file__).resolve().parent
    results_dir = base / "results"
    out_dir = results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_reference(results_dir, out_dir)
    plot_fig2_perturbations(results_dir, out_dir)


if __name__ == "__main__":
    main()
