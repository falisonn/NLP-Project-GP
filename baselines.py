"""ROUGE-L and BERTScore baselines for comparison against the FineSurE benchmark (RQ1).

Computes both full-note (flat text) and section-averaged metrics against reference SOAP notes:
  - ROUGE-L F1 (exact token-level LCS F1, no extra dependencies required)
  - BERTScore F1 (optional, uses `bert-score` with a multilingual backbone such as
    `xlm-roberta-base` or `bert-base-multilingual-cased` when installed)

Usage:
    python baselines.py --notes outputs/notes/gemini_0shot
    python baselines.py --notes outputs/notes/perturbed_corrupt_facts --no-bertscore
    python baselines.py --notes outputs/notes/perturbed_swap_sections --bert-model bert-base-multilingual-cased
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from data import SECTIONS, load_cases


def tokenize(text):
    return re.findall(r"[\wà-ÿ]+", text.lower())


def lcs_length(a, b):
    """Exact Longest Common Subsequence length in O(len(a) * len(b)) time, O(len(b)) space."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev = curr
    return prev[-1]


def rouge_l_f1(candidate_text, reference_text):
    """Standard token-level ROUGE-L F1 (Lin, 2004)."""
    cand = tokenize(candidate_text)
    ref = tokenize(reference_text)
    if not cand and not ref:
        return 1.0
    if not cand or not ref:
        return 0.0
    lcs = lcs_length(cand, ref)
    if lcs == 0:
        return 0.0
    prec = lcs / len(cand)
    rec = lcs / len(ref)
    return 2.0 * prec * rec / (prec + rec)


def note_to_full_text(note):
    parts = []
    for sec in SECTIONS:
        text = " ".join(note.get(sec, [])).strip()
        if text:
            parts.append(text)
    return "\n".join(parts)


def note_to_section_text(note, section):
    return " ".join(note.get(section, [])).strip()


def compute_bertscore(candidates, references, model_type="xlm-roberta-base"):
    """Compute BERTScore F1 using the `bert_score` package if available."""
    from bert_score import score as bert_score_fn

    _, _, f1 = bert_score_fn(
        candidates,
        references,
        model_type=model_type,
        rescale_with_baseline=False,
        verbose=False,
    )
    return [float(x) for x in f1.tolist()]


def evaluate_baselines(notes_dir, data_dir="data", use_bertscore=True, bert_model="xlm-roberta-base"):
    cases = {c["name"]: c for c in load_cases(data_dir)}
    notes_dir = Path(notes_dir)

    records = []
    full_cands, full_refs = [], []
    for note_file in sorted(notes_dir.glob("*.json")):
        rec = json.loads(note_file.read_text(encoding="utf-8"))
        case_name = rec["case"]
        cand_note = rec["note"]
        ref_note = cases[case_name]["reference"]

        full_cand = note_to_full_text(cand_note)
        full_ref = note_to_full_text(ref_note)
        full_cands.append(full_cand)
        full_refs.append(full_ref)

        sec_rouges = {sec: rouge_l_f1(note_to_section_text(cand_note, sec), note_to_section_text(ref_note, sec)) for sec in SECTIONS}
        records.append({
            "case": case_name,
            "rougeL_full": rouge_l_f1(full_cand, full_ref),
            "rougeL_sec_mean": sum(sec_rouges.values()) / len(SECTIONS),
            "rougeL_S": sec_rouges["subjective"],
            "rougeL_O": sec_rouges["objective"],
            "rougeL_A": sec_rouges["assessment"],
            "rougeL_P": sec_rouges["plan"],
        })

    if use_bertscore and records:
        try:
            f1s = compute_bertscore(full_cands, full_refs, model_type=bert_model)
            for row, val in zip(records, f1s):
                row["bertscore_full"] = val
        except ImportError:
            print("Note: `bert-score` is not installed in this environment; reporting ROUGE-L only.")
            print("Install with: pip install bert-score torch transformers")

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description="Compute ROUGE-L and BERTScore baselines for a SOAP notes folder.")
    parser.add_argument("--notes", required=True, help="Folder of generated/perturbed SOAP note JSONs")
    parser.add_argument("--data", default="data")
    parser.add_argument("--no-bertscore", action="store_true", help="Skip BERTScore and compute ROUGE-L only")
    parser.add_argument("--bert-model", default="xlm-roberta-base", help="Multilingual backbone for BERTScore")
    args = parser.parse_args()

    df = evaluate_baselines(args.notes, args.data, use_bertscore=not args.no_bertscore, bert_model=args.bert_model)
    out_dir = Path("outputs/baselines")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{Path(args.notes).name}__baselines.csv"
    df.to_csv(out_csv, index=False)

    print(f"\nBaseline scores (0-100) for {Path(args.notes).name} (n={len(df)}):")
    metric_cols = [c for c in df.columns if c != "case"]
    summary = (df[metric_cols].mean() * 100).round(1)
    for col, val in summary.items():
        print(f"  {col:<18}: {val:5.1f}")
    print(f"Saved -> {out_csv}")


if __name__ == "__main__":
    main()
