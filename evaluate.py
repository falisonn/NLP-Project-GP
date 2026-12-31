"""Score generated SOAP notes with the benchmark (RQ1).

Examples:
    python evaluate.py --notes outputs/notes/reference --judge lexical   # no API key needed
    python evaluate.py --notes outputs/notes/gemini_0shot --judge gemini  # LLM judge (FineSurE-style)

Writes outputs/scores/<notes folder>__<judge>/ with:
    judgements/<case>.json   the raw judge labels (kept, so a re-run does not call the API again)
    scores.csv               one row per case and section
and prints the mean scores per section plus the overall benchmark score.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from benchmark import lexical_alignment, llm_alignment, llm_fact_check, overall_score, section_scores
from data import SECTIONS, load_cases
from llm import get_llm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notes", required=True, help="folder made by generate.py")
    parser.add_argument("--judge", default="lexical", help="'lexical' (no LLM), 'gemini' or 'hf:<id>'")
    parser.add_argument("--data", default="data")
    parser.add_argument("--cases", nargs="*", help="only score these cases, e.g. --cases Earache Migraine")
    args = parser.parse_args()

    cases = {c["name"]: c for c in load_cases(args.data)}
    notes_dir = Path(args.notes)
    judge_name = args.judge.replace(":", "-").replace("/", "-")
    out_dir = Path("outputs/scores") / f"{notes_dir.name}__{judge_name}"
    (out_dir / "judgements").mkdir(parents=True, exist_ok=True)
    judge = None if args.judge == "lexical" else get_llm(args.judge)

    rows = []
    for note_file in sorted(notes_dir.glob("*.json")):
        if args.cases and note_file.stem not in args.cases:
            continue
        record = json.loads(note_file.read_text(encoding="utf-8"))
        case = cases[record["case"]]
        note = record["note"]

        cache = out_dir / "judgements" / note_file.name
        if cache.exists():
            judged = json.loads(cache.read_text(encoding="utf-8"))
            fact_check = {int(k): v for k, v in judged["fact_check"].items()} if judged["fact_check"] else None
            alignment = judged["alignment"]
        else:
            if judge is None:
                fact_check, alignment = None, lexical_alignment(note, case["key_facts"])
            else:
                print(f"judging {case['name']} ...")
                fact_check = llm_fact_check(judge, case["transcript"], note)
                alignment = llm_alignment(judge, note, case["key_facts"])
            cache.write_text(json.dumps({"fact_check": fact_check, "alignment": alignment},
                                        ensure_ascii=False, indent=2), encoding="utf-8")

        scores = section_scores(note, case["key_facts"], alignment, fact_check)
        for section in SECTIONS:
            rows.append({"case": case["name"], "section": section, **scores[section]})
        rows.append({"case": case["name"], "section": "OVERALL", "benchmark": overall_score(scores)})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "scores.csv", index=False)

    per_section = df[df.section != "OVERALL"].groupby("section")[["faithfulness", "completeness", "conciseness"]]
    print("\nMean score per section (0-100):")
    print((per_section.mean() * 100).round(1).reindex(SECTIONS).dropna(axis=1, how="all").to_string())
    print(f"\nOverall benchmark score: {df[df.section == 'OVERALL'].benchmark.mean() * 100:.1f}")
    print(f"Details in {out_dir}")


if __name__ == "__main__":
    main()
