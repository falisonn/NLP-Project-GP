"""Offline human-audit & weighting-sensitivity tool for RQ1 Reference Note Analysis.

Directly addresses instructor feedback:
  "If the reference notes do not score close to 100%, a bit of human analysis could help to find out why."

Produces:
  1. Verbatim sentence-level audit list of every reference sentence flagged incorrect by either
     Gemini 3.8 Flash (`reference__gemini`) or Gemini 3.5 Flash (`reference__gemini-gemini-3.5-flash`),
     paired with exact relevant excerpts from the consultation transcript.
  2. Verbatim list of every unmatched key fact across both judges, paired with the reference
     section text, to separate dataset granularity mismatches from judge strictness.
  3. Weighting sensitivity analysis comparing:
       - Equal-weighted sections (25% S / 25% O / 25% A / 25% P — report default)
       - Key-fact-weighted sections (proportional to #key facts per section: S=143, O=79, A=23, P=82)
       - Micro-averaged across all sentences / all key facts globally
       - Excluding Assessment (S/O/P mean)

Usage:
    python audit_reference.py
"""

import json
import re
from pathlib import Path

from data import SECTIONS, load_cases

LETTER = {"subjective": "S", "objective": "O", "assessment": "A", "plan": "P"}


def numbered_sentences(note):
    items = []
    for sec in SECTIONS:
        for sent in note.get(sec, []):
            items.append((len(items) + 1, sec, sent))
    return items


def find_transcript_snippets(transcript, query_terms, window=140, max_hits=3):
    """Find verbatim transcript excerpts matching any of the query keywords."""
    hits = []
    low = transcript.lower()
    seen_spans = []
    for term in query_terms:
        t = term.lower()
        for m in re.finditer(re.escape(t), low):
            start = max(0, m.start() - window)
            end = min(len(transcript), m.end() + window)
            if any(abs(start - s) < 100 for s in seen_spans):
                continue
            seen_spans.append(start)
            snippet = transcript[start:end].replace("\n", " ").strip()
            hits.append(f"...{snippet}...")
            if len(hits) >= max_hits:
                return hits
    return hits


def compute_weighting_variants(cases, jdir):
    """Compare equal-weighted, fact-weighted, micro, and SOP-only overall scores."""
    per_case_rows = []
    # Micro counters across all 10 cases
    tot_sents = tot_correct = tot_concise = 0
    tot_facts = tot_matched = 0

    for c in cases:
        jf = jdir / f"{c['name']}.json"
        if not jf.exists():
            continue
        judged = json.loads(jf.read_text(encoding="utf-8"))
        fc = {int(k): v for k, v in judged["fact_check"].items()}
        al = judged["alignment"]
        items = numbered_sentences(c["reference"])

        sec_scores = {}
        sec_nfacts = {}
        for sec in SECTIONS:
            sids = [i for i, sc, _ in items if sc == sec]
            facts = [r for fid, r in al.items() if fid.startswith(LETTER[sec])]
            nf = len(c["key_facts"].get(sec, []))
            sec_nfacts[sec] = nf

            n_corr = sum(bool(fc.get(i, {}).get("correct")) for i in sids)
            n_match = sum(bool(r.get("matched")) for r in facts)
            used = {int(i) for r in facts if r.get("matched") for i in r.get("sentence_ids", [])}
            n_conc = sum(i in used for i in sids)

            tot_sents += len(sids)
            tot_correct += n_corr
            tot_concise += n_conc
            tot_facts += nf
            tot_matched += n_match

            faith = n_corr / len(sids) if sids else 1.0
            comp = n_match / nf if nf else 1.0
            conc = n_conc / len(sids) if sids else 1.0
            sec_scores[sec] = (faith + comp + conc) / 3.0

        equal_w = sum(0.25 * sec_scores[s] for s in SECTIONS)
        total_nf = sum(sec_nfacts.values())
        fact_w = sum((sec_nfacts[s] / total_nf) * sec_scores[s] for s in SECTIONS)
        sop_w = sum(sec_scores[s] for s in ("subjective", "objective", "plan")) / 3.0
        per_case_rows.append({
            "case": c["name"],
            "equal_weight": equal_w * 100,
            "fact_weighted": fact_w * 100,
            "sop_only": sop_w * 100,
            "assessment_sec": sec_scores["assessment"] * 100,
        })

    n = len(per_case_rows)
    micro_faith = (tot_correct / tot_sents) * 100 if tot_sents else 0.0
    micro_comp = (tot_matched / tot_facts) * 100 if tot_facts else 0.0
    micro_conc = (tot_concise / tot_sents) * 100 if tot_sents else 0.0
    micro_mean = (micro_faith + micro_comp + micro_conc) / 3.0

    return {
        "n_cases": n,
        "equal_weight_mean": sum(r["equal_weight"] for r in per_case_rows) / n,
        "fact_weighted_mean": sum(r["fact_weighted"] for r in per_case_rows) / n,
        "sop_only_mean": sum(r["sop_only"] for r in per_case_rows) / n,
        "micro_faith": micro_faith,
        "micro_comp": micro_comp,
        "micro_conc": micro_conc,
        "micro_overall": micro_mean,
        "tot_correct": tot_correct,
        "tot_sents": tot_sents,
        "tot_matched": tot_matched,
        "tot_facts": tot_facts,
        "tot_concise": tot_concise,
        "per_case": per_case_rows,
    }


def main():
    base = Path(__file__).resolve().parent
    cases = load_cases(base / "data")
    jdir_38 = base / "outputs/scores/reference__gemini/judgements"
    jdir_35 = base / "outputs/scores/reference__gemini-gemini-3.5-flash/judgements"

    print("=== 1. WEIGHTING SENSITIVITY ANALYSIS (n=10 reference notes) ===")
    for label, jdir in [("gemini-3.8-flash", jdir_38), ("gemini-3.5-flash", jdir_35)]:
        if not jdir.exists():
            continue
        res = compute_weighting_variants(cases, jdir)
        print(f"\n[{label}]")
        print(f"  Equal-weighted (25% S/O/A/P) : {res['equal_weight_mean']:.1f}")
        print(f"  KeyFact-weighted (prop. n_k) : {res['fact_weighted_mean']:.1f}  (delta = {res['fact_weighted_mean'] - res['equal_weight_mean']:+.1f})")
        print(f"  S/O/P only (excl. Assessment): {res['sop_only_mean']:.1f}  (delta = {res['sop_only_mean'] - res['equal_weight_mean']:+.1f})")
        print(
            f"  Global Micro-averaged        : {res['micro_overall']:.1f}  "
            f"(Faith {res['tot_correct']}/{res['tot_sents']}={res['micro_faith']:.1f}%, "
            f"Comp {res['tot_matched']}/{res['tot_facts']}={res['micro_comp']:.1f}%, "
            f"Conc {res['tot_concise']}/{res['tot_sents']}={res['micro_conc']:.1f}%)"
        )

    print("\n=== 2. EVERY FLAGGED REFERENCE SENTENCE (either judge) + VERBATIM TRANSCRIPT EXCERPTS ===")
    # Targeted Dutch keywords to locate the exact transcript segment for each flagged item
    kw_hints = {
        ("Constipation", 4): ["eet", "eetlust", "weinig", "normaal"],
        ("Dizziness", 4): ["verkouden", "ziek", "griep"],
        ("Dizziness", 14): ["terug", "retour", "aanhoud", "contact", "bellen"],
        ("Eye Infection", 10): ["linker", "rechter", "oog"],
        ("Eye Infection", 16): ["spoelen", "water", "lauw", "kraan"],
        ("Fatique", 7): ["ochtendstijf", "stijf", "ochtend"],
        ("Fatique", 8): ["allerg", "hooikoorts", "pillen", "druppel"],
        ("Migraine", 6): ["ibuprofen", "paracetamol"],
        ("Migraine", 8): ["donker", "kamer", "licht"],
        ("Skin Lesion", 6): ["melanoom", "kwaadaardig", "familie", "zon"],
        ("Skin Lesion", 13): ["vrijdag", "bellen", "belt", "voicemail"],
    }
    for c in cases:
        d38 = json.loads((jdir_38 / f"{c['name']}.json").read_text(encoding="utf-8"))
        d35 = json.loads((jdir_35 / f"{c['name']}.json").read_text(encoding="utf-8"))
        items = {sid: (sec, sent) for sid, sec, sent in numbered_sentences(c["reference"])}
        for sid in sorted(items):
            r38 = d38["fact_check"].get(str(sid), {})
            r35 = d35["fact_check"].get(str(sid), {})
            if not r38.get("correct", True) or not r35.get("correct", True):
                sec, sent = items[sid]
                print(f"\n--- {c['name']} | #{sid} [{sec}] ---")
                print(f"  REF SENT : {sent}")
                print(f"  3.8-Flash: correct={r38.get('correct')} ({r38.get('error_type')}) | {r38.get('reason')}")
                print(f"  3.5-Flash: correct={r35.get('correct')} ({r35.get('error_type')}) | {r35.get('reason')}")
                kws = kw_hints.get((c["name"], sid), [w for w in re.findall(r"[a-zA-Zà-ÿ]{5,}", sent)][:4])
                snips = find_transcript_snippets(c["transcript"], kws, window=160, max_hits=2)
                for idx, sn in enumerate(snips, 1):
                    print(f"  TRANSCRIPT[{idx}]: {sn}")

    print("\n=== 3. UNMATCHED KEY FACTS IN REFERENCE NOTES (either judge) ===")
    unmatched_counts = {"both": 0, "only_38": 0, "only_35": 0}
    for c in cases:
        d38 = json.loads((jdir_38 / f"{c['name']}.json").read_text(encoding="utf-8"))
        d35 = json.loads((jdir_35 / f"{c['name']}.json").read_text(encoding="utf-8"))
        for sec in SECTIONS:
            for j, fact_txt in enumerate(c["key_facts"].get(sec, []), start=1):
                fid = f"{LETTER[sec]}{j}"
                m38 = bool(d38["alignment"].get(fid, {}).get("matched"))
                m35 = bool(d35["alignment"].get(fid, {}).get("matched"))
                if not m38 or not m35:
                    if not m38 and not m35:
                        tag = "BOTH_UNMATCHED"
                        unmatched_counts["both"] += 1
                    elif not m38:
                        tag = "ONLY_38_UNMATCHED"
                        unmatched_counts["only_38"] += 1
                    else:
                        tag = "ONLY_35_UNMATCHED"
                        unmatched_counts["only_35"] += 1
                    ref_sec_txt = " ".join(c["reference"].get(sec, []))
                    print(f"  [{tag:<17}] {c['name']:<13} {fid:<3} | Fact: {fact_txt}")
                    if sec == "assessment" or tag != "BOTH_UNMATCHED":
                        print(f"      Ref[{sec}]: {ref_sec_txt}")
                        print(f"      3.8: {m38} ({d38['alignment'].get(fid, {}).get('reason', '')})")
                        print(f"      3.5: {m35} ({d35['alignment'].get(fid, {}).get('reason', '')})")
    print(f"\nUnmatched key-fact summary (out of 327 total): {unmatched_counts}")


if __name__ == "__main__":
    main()
