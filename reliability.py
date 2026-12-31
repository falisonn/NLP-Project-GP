"""RQ1 benchmark reliability & error-analysis utilities.

Supports four analysis modes aligned with Section 4.2 of the Group 30 report:

  1. repeat        : Test-retest consistency (score the same notes N=3 times with the same judge;
                     report score mean/SD/range and sentence-level + key-fact exact agreement).
  2. compare       : Compare two score directories (e.g., two judges to probe self-preference bias,
                     or Dutch vs. English runs for cross-lingual consistency). Reports Pearson r,
                     Spearman rho, Kendall tau, MAD, signed bias, and label-level agreement / Cohen's kappa.
  3. errors        : Aggregate clinical error types (hallucination, entity, number/dose, negation,
                     time, attribution, other) from a judge's judgements/*.json folder.
  4. summary       : Build a unified comparison table across multiple score/baseline folders and
                     optionally export it to results/.

Examples:
    python reliability.py repeat --notes outputs/notes/reference --judge gemini --repeats 3 --cases Earache
    python reliability.py compare --dir-a outputs/scores/reference__gemini --dir-b outputs/scores/reference__gemini-gemma-4-31b-it
    python reliability.py errors --scores-dir outputs/scores/perturbed_corrupt_facts__gemini
    python reliability.py summary --scores-dirs outputs/scores/reference__gemini outputs/scores/perturbed_*__gemini --out results/rq1_perturbations.csv
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd

from benchmark import llm_alignment, llm_fact_check, overall_score, section_scores
from data import SECTIONS, load_cases
from llm import get_llm
from prompts import ERROR_TYPES


# ---------------------------------------------------------------- statistical helpers (no scipy required)

def _ranks(xs):
    """Average ranks for tie handling (1-based)."""
    indexed = sorted(enumerate(xs), key=lambda pair: pair[1])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def pearson_r(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return float("nan")
    return num / (dx * dy)


def spearman_rho(xs, ys):
    return pearson_r(_ranks(xs), _ranks(ys))


def kendall_tau_b(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    conc = disc = ties_x = ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0 and dy == 0:
                continue
            elif dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx * dy > 0:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + ties_x) * (conc + disc + ties_y))
    return (conc - disc) / denom if denom > 0 else float("nan")


def cohens_kappa(labels_a, labels_b):
    """Binary Cohen's kappa between two equal-length sequences of bools."""
    n = len(labels_a)
    if n == 0:
        return float("nan")
    agree = sum(a == b for a, b in zip(labels_a, labels_b))
    po = agree / n
    pa_true = sum(bool(a) for a in labels_a) / n
    pb_true = sum(bool(b) for b in labels_b) / n
    pe = pa_true * pb_true + (1 - pa_true) * (1 - pb_true)
    if abs(1 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


# ---------------------------------------------------------------- mode 1: repeat (Test 3)

def cmd_repeat(args):
    cases = {c["name"]: c for c in load_cases(args.data)}
    notes_dir = Path(args.notes)
    judge_slug = args.judge.replace(":", "-").replace("/", "-")
    base_dir = Path("outputs/reliability/repeat") / f"{notes_dir.name}__{judge_slug}"
    base_dir.mkdir(parents=True, exist_ok=True)

    note_files = sorted(notes_dir.glob("*.json"))
    if args.cases:
        allowed = set(args.cases)
        note_files = [f for f in note_files if f.stem in allowed]
    if not note_files:
        raise FileNotFoundError(f"No matching note JSON files in {notes_dir}")

    judge = None  # lazy init so cached runs cost 0 API calls

    run_records = []
    # case -> list of (fact_check_dict, alignment_dict) per repeat
    judgements_by_case = {f.stem: [] for f in note_files}

    for r in range(1, args.repeats + 1):
        run_dir = base_dir / f"run_{r}"
        run_dir.mkdir(parents=True, exist_ok=True)
        for nf in note_files:
            rec = json.loads(nf.read_text(encoding="utf-8"))
            case = cases[rec["case"]]
            note = rec["note"]
            cache = run_dir / nf.name
            if cache.exists():
                judged = json.loads(cache.read_text(encoding="utf-8"))
                fc = {int(k): v for k, v in judged["fact_check"].items()}
                al = judged["alignment"]
            else:
                if judge is None:
                    judge = get_llm(args.judge)
                print(f"[run {r}/{args.repeats}] judging {case['name']} ...")
                fc = llm_fact_check(judge, case["transcript"], note)
                al = llm_alignment(judge, note, case["key_facts"])
                cache.write_text(json.dumps({"fact_check": fc, "alignment": al}, ensure_ascii=False, indent=2), encoding="utf-8")

            judgements_by_case[case["name"]].append((fc, al))
            sc = section_scores(note, case["key_facts"], al, fc)
            run_records.append({
                "case": case["name"],
                "repeat": r,
                "faithfulness": sum(sc[s]["faithfulness"] for s in SECTIONS) / 4,
                "completeness": sum(sc[s]["completeness"] for s in SECTIONS) / 4,
                "conciseness": sum(sc[s]["conciseness"] for s in SECTIONS) / 4,
                "benchmark": overall_score(sc),
            })

    df = pd.DataFrame(run_records)
    df.to_csv(base_dir / "repeat_runs.csv", index=False)

    # Compute per-case SD and label-level exact unanimity across all repeats
    sent_total = sent_unanimous = 0
    fact_total = fact_unanimous = 0
    for case_name, runs in judgements_by_case.items():
        all_sids = sorted({sid for fc, _ in runs for sid in fc.keys()})
        for sid in all_sids:
            labels = [bool(fc.get(sid, {}).get("correct")) for fc, _ in runs]
            sent_total += 1
            if len(set(labels)) == 1:
                sent_unanimous += 1
        all_fids = sorted({fid for _, al in runs for fid in al.keys()})
        for fid in all_fids:
            labels = [bool(al.get(fid, {}).get("matched")) for _, al in runs]
            fact_total += 1
            if len(set(labels)) == 1:
                fact_unanimous += 1

    per_case = df.groupby("case")[["faithfulness", "completeness", "conciseness", "benchmark"]].agg(["mean", "std", lambda s: s.max() - s.min()])
    per_case.columns = [f"{m}_{stat if stat != '<lambda_0>' else 'range'}" for m, stat in per_case.columns]
    per_case.to_csv(base_dir / "repeat_summary.csv")

    print(f"\nTest-retest summary ({args.repeats}x runs, n={len(note_files)} cases, judge={args.judge}):")
    for metric in ["faithfulness", "completeness", "conciseness", "benchmark"]:
        mean_val = per_case[f"{metric}_mean"].mean() * 100
        mean_sd = per_case[f"{metric}_std"].mean() * 100
        max_rng = per_case[f"{metric}_range"].max() * 100
        print(f"  {metric:<14}: mean={mean_val:5.1f} | avg SD={mean_sd:4.2f} | max case range={max_rng:4.2f}")
    if sent_total:
        print(f"  Sentence fact-check unanimity : {sent_unanimous}/{sent_total} ({100 * sent_unanimous / sent_total:.1f}%)")
    if fact_total:
        print(f"  Key-fact alignment unanimity  : {fact_unanimous}/{fact_total} ({100 * fact_unanimous / fact_total:.1f}%)")
    print(f"Saved -> {base_dir}")


# ---------------------------------------------------------------- mode 2: compare (Test 4 & Second Judge)

def cmd_compare(args):
    dir_a, dir_b = Path(args.dir_a), Path(args.dir_b)
    df_a = pd.read_csv(dir_a / "scores.csv")
    df_b = pd.read_csv(dir_b / "scores.csv")

    ov_a = df_a[df_a.section == "OVERALL"].set_index("case")["benchmark"]
    ov_b = df_b[df_b.section == "OVERALL"].set_index("case")["benchmark"]
    common = sorted(set(ov_a.index) & set(ov_b.index))
    if not common:
        raise ValueError("No overlapping cases between the two score directories.")

    xs = [float(ov_a.loc[c]) for c in common]
    ys = [float(ov_b.loc[c]) for c in common]
    mad = sum(abs(x - y) for x, y in zip(xs, ys)) / len(common)
    bias = sum(x - y for x, y in zip(xs, ys)) / len(common)

    print(f"\nComparison (n={len(common)} cases):")
    print(f"  A = {dir_a.name} (mean overall = {sum(xs)/len(xs)*100:.1f})")
    print(f"  B = {dir_b.name} (mean overall = {sum(ys)/len(ys)*100:.1f})")
    print(f"  Overall MAD = {mad*100:.2f} pts | Signed bias (A - B) = {bias*100:+.2f} pts")
    print(f"  Pearson r = {pearson_r(xs, ys):.3f} | Spearman rho = {spearman_rho(xs, ys):.3f} | Kendall tau = {kendall_tau_b(xs, ys):.3f}")

    # Per-dimension comparisons across case-level means
    sec_a = df_a[df_a.section != "OVERALL"].groupby("case")[["faithfulness", "completeness", "conciseness"]].mean()
    sec_b = df_b[df_b.section != "OVERALL"].groupby("case")[["faithfulness", "completeness", "conciseness"]].mean()
    for dim in ["faithfulness", "completeness", "conciseness"]:
        if sec_a[dim].notna().all() and sec_b[dim].notna().all():
            va = [float(sec_a.loc[c, dim]) for c in common]
            vb = [float(sec_b.loc[c, dim]) for c in common]
            d_mad = sum(abs(a - b) for a, b in zip(va, vb)) / len(common)
            d_bias = sum(a - b for a, b in zip(va, vb)) / len(common)
            print(f"  {dim:<13}: A={sum(va)/len(va)*100:5.1f} vs B={sum(vb)/len(vb)*100:5.1f} | MAD={d_mad*100:4.2f} | bias={d_bias*100:+5.2f} | rho={spearman_rho(va, vb):.3f}")

    # Label-level agreement if both judgement folders exist
    ja_dir, jb_dir = dir_a / "judgements", dir_b / "judgements"
    if ja_dir.exists() and jb_dir.exists():
        fc_a, fc_b, al_a, al_b = [], [], [], []
        for c in common:
            fa, fb = ja_dir / f"{c}.json", jb_dir / f"{c}.json"
            if not (fa.exists() and fb.exists()):
                continue
            da = json.loads(fa.read_text(encoding="utf-8"))
            db = json.loads(fb.read_text(encoding="utf-8"))
            if da.get("fact_check") and db.get("fact_check"):
                for sid in sorted(set(da["fact_check"]) & set(db["fact_check"]), key=int):
                    fc_a.append(bool(da["fact_check"][sid].get("correct")))
                    fc_b.append(bool(db["fact_check"][sid].get("correct")))
            if da.get("alignment") and db.get("alignment"):
                for fid in sorted(set(da["alignment"]) & set(db["alignment"])):
                    al_a.append(bool(da["alignment"][fid].get("matched")))
                    al_b.append(bool(db["alignment"][fid].get("matched")))
        if fc_a:
            agree = sum(x == y for x, y in zip(fc_a, fc_b))
            print(f"  Sentence fact-check agreement : {agree}/{len(fc_a)} ({100*agree/len(fc_a):.1f}%) | Cohen's kappa = {cohens_kappa(fc_a, fc_b):.3f}")
        if al_a:
            agree = sum(x == y for x, y in zip(al_a, al_b))
            print(f"  Key-fact alignment agreement  : {agree}/{len(al_a)} ({100*agree/len(al_a):.1f}%) | Cohen's kappa = {cohens_kappa(al_a, al_b):.3f}")


# ---------------------------------------------------------------- mode 3: errors

def cmd_errors(args):
    scores_dir = Path(args.scores_dir)
    jdir = scores_dir / "judgements"
    if not jdir.exists():
        raise FileNotFoundError(f"No judgements folder in {scores_dir}")

    total_sents = 0
    incorrect_sents = 0
    counts = Counter()
    examples = []

    for jf in sorted(jdir.glob("*.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        fc = data.get("fact_check") or {}
        for sid, item in sorted(fc.items(), key=lambda kv: int(kv[0])):
            total_sents += 1
            if not item.get("correct"):
                incorrect_sents += 1
                et = (item.get("error_type") or "other").replace("_", " ").strip().lower()
                counts[et] += 1
                examples.append({"case": jf.stem, "sentence_id": int(sid), "error_type": et, "reason": item.get("reason", "")})

    print(f"\nClinical error breakdown for {scores_dir.name}:")
    print(f"  Total sentences checked : {total_sents}")
    print(f"  Incorrect sentences     : {incorrect_sents} ({(100 * incorrect_sents / total_sents) if total_sents else 0:.1f}%)")
    for et in ERROR_TYPES:
        c = counts.get(et, 0)
        pct = (100 * c / incorrect_sents) if incorrect_sents else 0.0
        print(f"    {et:<20}: {c:>3} ({pct:5.1f}%)")
    extra_types = [k for k in counts if k not in ERROR_TYPES]
    for et in extra_types:
        print(f"    {et:<20}: {counts[et]:>3}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(examples).to_csv(out_path, index=False)
        print(f"Saved error list -> {out_path}")


# ---------------------------------------------------------------- mode 4: summary

def cmd_summary(args):
    rows = []
    for sd in args.scores_dirs:
        p = Path(sd)
        csv_path = p / "scores.csv"
        if not csv_path.exists():
            print(f"skip {p} (no scores.csv)")
            continue
        df = pd.read_csv(csv_path)
        sec_df = df[df.section != "OVERALL"]
        ov_df = df[df.section == "OVERALL"]
        row = {
            "run": p.name,
            "n_cases": int(ov_df["case"].nunique()),
            "faithfulness": round(sec_df["faithfulness"].mean() * 100, 1) if sec_df["faithfulness"].notna().any() else None,
            "completeness": round(sec_df["completeness"].mean() * 100, 1),
            "conciseness": round(sec_df["conciseness"].mean() * 100, 1),
            "overall": round(ov_df["benchmark"].mean() * 100, 1),
        }
        # Merge matching baseline CSV if present
        notes_slug = p.name.split("__")[0]
        base_csv = Path("outputs/baselines") / f"{notes_slug}__baselines.csv"
        if base_csv.exists():
            bdf = pd.read_csv(base_csv)
            row["rougeL_full"] = round(bdf["rougeL_full"].mean() * 100, 1)
            row["rougeL_sec"] = round(bdf["rougeL_sec_mean"].mean() * 100, 1)
            if "bertscore_full" in bdf.columns:
                row["bertscore_full"] = round(bdf["bertscore_full"].mean() * 100, 1)
            if "bertscore_sec_mean" in bdf.columns:
                row["bertscore_sec"] = round(bdf["bertscore_sec_mean"].mean() * 100, 1)
        rows.append(row)

    out_df = pd.DataFrame(rows)
    print("\nRQ1 Summary Table (0-100):")
    print(out_df.to_string(index=False))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        print(f"\nSaved summary -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="RQ1 reliability and error-analysis toolkit.")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_rep = sub.add_parser("repeat", help="Score notes N times to measure test-retest stability.")
    p_rep.add_argument("--notes", required=True)
    p_rep.add_argument("--judge", default="gemini")
    p_rep.add_argument("--repeats", type=int, default=3)
    p_rep.add_argument("--data", default="data")
    p_rep.add_argument("--cases", nargs="*")

    p_cmp = sub.add_parser("compare", help="Compare two judge or language score directories.")
    p_cmp.add_argument("--dir-a", required=True)
    p_cmp.add_argument("--dir-b", required=True)

    p_err = sub.add_parser("errors", help="Summarize clinical error types from judge outputs.")
    p_err.add_argument("--scores-dir", required=True)
    p_err.add_argument("--out", help="Optional CSV path for itemized error list")

    p_sum = sub.add_parser("summary", help="Aggregate multiple score folders (and baselines) into one table.")
    p_sum.add_argument("--scores-dirs", nargs="+", required=True)
    p_sum.add_argument("--out", help="Optional CSV path (e.g. results/rq1_summary.csv)")

    args = parser.parse_args()
    if args.mode == "repeat":
        cmd_repeat(args)
    elif args.mode == "compare":
        cmd_compare(args)
    elif args.mode == "errors":
        cmd_errors(args)
    elif args.mode == "summary":
        cmd_summary(args)


if __name__ == "__main__":
    main()
