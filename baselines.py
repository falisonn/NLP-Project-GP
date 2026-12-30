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


def compute_bertscore(candidates, references, model_type="xlm-roberta-base", scorer=None):
    """Compute BERTScore F1 using the `bert_score` package, handling empty strings cleanly."""
    out = [0.0] * len(candidates)
    non_empty_idx = []
    ne_cands, ne_refs = [], []
    for idx, (c, r) in enumerate(zip(candidates, references)):
        c_s, r_s = c.strip(), r.strip()
        if not c_s and not r_s:
            out[idx] = 1.0
        elif not c_s or not r_s:
            out[idx] = 0.0
        else:
            non_empty_idx.append(idx)
            ne_cands.append(c_s)
            ne_refs.append(r_s)

    if ne_cands:
        if scorer is not None:
            _, _, f1 = scorer.score(ne_cands, ne_refs, verbose=False)
        else:
            from bert_score import score as bert_score_fn

            _, _, f1 = bert_score_fn(
                ne_cands,
                ne_refs,
                model_type=model_type,
                rescale_with_baseline=False,
                verbose=False,
            )
        for idx, val in zip(non_empty_idx, f1.tolist()):
            out[idx] = float(val)
    return out


def evaluate_baselines(notes_dir, data_dir="data", use_bertscore=True, bert_model="xlm-roberta-base", scorer=None):
    cases = {c["name"]: c for c in load_cases(data_dir)}
    notes_dir = Path(notes_dir)

    records = []
    full_cands, full_refs = [], []
    sec_cands = {s: [] for s in SECTIONS}
    sec_refs = {s: [] for s in SECTIONS}

    for note_file in sorted(notes_dir.glob("*.json")):
        rec = json.loads(note_file.read_text(encoding="utf-8"))
        case_name = rec["case"]
        cand_note = rec["note"]
        ref_note = cases[case_name]["reference"]

        full_cand = note_to_full_text(cand_note)
        full_ref = note_to_full_text(ref_note)
        full_cands.append(full_cand)
        full_refs.append(full_ref)

        sec_rouges = {}
        for sec in SECTIONS:
            c_txt = note_to_section_text(cand_note, sec)
            r_txt = note_to_section_text(ref_note, sec)
            sec_cands[sec].append(c_txt)
            sec_refs[sec].append(r_txt)
            sec_rouges[sec] = rouge_l_f1(c_txt, r_txt)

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
            # Batch full-note and all 4 sections into a single scoring call for speed
            all_cands = list(full_cands)
            all_refs = list(full_refs)
            for sec in SECTIONS:
                all_cands.extend(sec_cands[sec])
                all_refs.extend(sec_refs[sec])
            all_f1 = compute_bertscore(all_cands, all_refs, model_type=bert_model, scorer=scorer)
            n = len(records)
            full_f1 = all_f1[:n]
            sec_f1 = {}
            for k, sec in enumerate(SECTIONS):
                sec_f1[sec] = all_f1[(k + 1) * n : (k + 2) * n]
            for i, row in enumerate(records):
                row["bertscore_full"] = full_f1[i]
                row["bertscore_sec_mean"] = sum(sec_f1[s][i] for s in SECTIONS) / len(SECTIONS)
                row["bertscore_S"] = sec_f1["subjective"][i]
                row["bertscore_O"] = sec_f1["objective"][i]
                row["bertscore_A"] = sec_f1["assessment"][i]
                row["bertscore_P"] = sec_f1["plan"][i]
        except ImportError:
            print("Note: `bert-score` is not installed in this environment; reporting ROUGE-L only.")
            print("Install with: pip install bert-score torch transformers")

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description="Compute ROUGE-L and BERTScore baselines for SOAP note folders.")
    parser.add_argument("--notes", nargs="+", required=True, help="One or more folders of SOAP note JSONs")
    parser.add_argument("--data", default="data")
    parser.add_argument("--no-bertscore", action="store_true", help="Skip BERTScore and compute ROUGE-L only")
    parser.add_argument("--bert-model", default="xlm-roberta-base", help="Multilingual backbone for BERTScore")
    parser.add_argument("--summary-out", help="Optional CSV path to write a combined summary table across folders")
    args = parser.parse_args()

    scorer = None
    if not args.no_bertscore:
        try:
            from bert_score import BERTScorer

            scorer = BERTScorer(model_type=args.bert_model, rescale_with_baseline=False)
        except ImportError:
            print("Note: `bert-score` is not installed in this environment; reporting ROUGE-L only.")

    out_dir = Path("outputs/baselines")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for notes_arg in args.notes:
        notes_path = Path(notes_arg)
        df = evaluate_baselines(
            notes_path,
            args.data,
            use_bertscore=not args.no_bertscore,
            bert_model=args.bert_model,
            scorer=scorer,
        )
        out_csv = out_dir / f"{notes_path.name}__baselines.csv"
        df.to_csv(out_csv, index=False)

        metric_cols = [c for c in df.columns if c != "case"]
        means = (df[metric_cols].mean() * 100).round(1)
        print(f"\nBaseline scores (0-100) for {notes_path.name} (n={len(df)}):")
        for col, val in means.items():
            print(f"  {col:<18}: {val:5.1f}")
        print(f"Saved -> {out_csv}")
        summary_rows.append({"notes": notes_path.name, "n_cases": len(df), **means.to_dict()})

    if args.summary_out and summary_rows:
        out_p = Path(args.summary_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sdf = pd.DataFrame(summary_rows)
        sdf.to_csv(out_p, index=False)
        print(f"\nCombined baseline summary -> {out_p}")
        print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
