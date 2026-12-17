"""Generate SOAP notes for all consultations (RQ3).

Examples:
    python generate.py --model gemini --shots 0          # Gemini, zero-shot
    python generate.py --model gemini --shots 1          # Gemini, one-shot
    python generate.py --model hf:Qwen/Qwen3-4B-Instruct-2507 --shots 0   # open model (Colab GPU)
    python generate.py --model reference                 # copy the reference notes (for the sanity check)

Each note is saved as outputs/notes/<run name>/<case>.json. Notes that already exist are skipped,
so you can simply re-run the command if it stops halfway (e.g. because of a rate limit).
"""

import argparse
import json
from pathlib import Path

from data import SECTIONS, load_cases
from llm import get_llm, parse_json
from prompts import soap_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="'gemini', 'gemini:<name>', 'hf:<id>' or 'reference'")
    parser.add_argument("--shots", type=int, default=0, choices=[0, 1])
    parser.add_argument("--language", default="Dutch")
    parser.add_argument("--data", default="data")
    parser.add_argument("--cases", nargs="*", help="only these cases, e.g. --cases Earache Migraine")
    parser.add_argument("--run-name", help="name of the output folder (default: built from model and shots)")
    args = parser.parse_args()

    cases = load_cases(args.data)
    if args.model == "reference":
        run_name = args.run_name or "reference"
    else:
        short_model = args.model.split("/")[-1].replace(":", "-")
        run_name = args.run_name or f"{short_model}_{args.shots}shot"
    out_dir = Path("outputs/notes") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    llm = None if args.model == "reference" else get_llm(args.model)

    for index, case in enumerate(cases):
        if args.cases and case["name"] not in args.cases:
            continue
        out_file = out_dir / f"{case['name']}.json"
        if out_file.exists():
            print(f"skip {case['name']} (already done)")
            continue

        if llm is None:
            note, raw = case["reference"], None
        else:
            # One-shot: use the NEXT case as the example (cyclic leave-one-out),
            # so the example is never the consultation we are summarising.
            example = cases[(index + 1) % len(cases)] if args.shots == 1 else None
            raw = llm.generate(soap_prompt(case["transcript"], args.language, example))
            try:
                parsed = parse_json(raw)
                note = {s: list(parsed.get(s, [])) for s in SECTIONS}
            except Exception as error:
                print(f"  could not parse the output for {case['name']}: {error}")
                note = {s: [] for s in SECTIONS}

        record = {"case": case["name"], "model": args.model, "shots": args.shots, "note": note, "raw_output": raw}
        out_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"done {case['name']}")

    print(f"\nNotes saved in {out_dir}")


if __name__ == "__main__":
    main()
