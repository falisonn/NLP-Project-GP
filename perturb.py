"""Generate controlled synthetic perturbations of reference SOAP notes (RQ1, Test 2).

Creates four deterministic perturbed note folders under outputs/notes/ so they can be
evaluated with the exact same evaluate.py (FineSurE) and baselines.py (ROUGE-L / BERTScore):

  1. perturbed_drop_facts    : drops ~50% of sentences in S/O/P and empties A
                               -> targets Completeness drop (Faithfulness stays ~100%)
  2. perturbed_corrupt_facts : injects controlled clinical errors (negation, number/dose,
                               entity, time, hallucination) while keeping high lexical overlap
                               -> targets Faithfulness drop (ROUGE-L/BERTScore barely move)
  3. perturbed_add_fluff     : appends irrelevant filler sentences to every section
                               -> targets Conciseness drop (Completeness stays unchanged)
  4. perturbed_swap_sections : cyclically shifts S->O->A->P->S (same text, wrong sections)
                               -> targets Completeness & Conciseness drop via same-section rule
                                  while Faithfulness stays ~100% and flat-text overlap is ~100%

Usage:
    python perturb.py                       # build all 4 perturbation sets for all 10 cases
    python perturb.py --cases Earache       # only Earache
    python perturb.py --types corrupt_facts # only one perturbation type
"""

import argparse
import copy
import json
from pathlib import Path

from data import SECTIONS, load_cases

ALL_TYPES = ["drop_facts", "corrupt_facts", "add_fluff", "swap_sections"]

# Hand-curated, clinically realistic factual corruptions per case.
# Each entry lists (section, old_substring, new_substring, expected_error_type)
# plus an optional hallucinated sentence appended to a section.
CLINICAL_CORRUPTIONS = {
    "Back Pain": {
        "replacements": [
            ("subjective", "Geen krachtverlies", "Duidelijk krachtverlies in het rechterbeen", "negation error"),
            ("objective", "Rechterbeen omhoog tillen geeft pijn, linkerbeen zonder pijn.", "Linkerbeen omhoog tillen geeft pijn, rechterbeen zonder pijn.", "entity error"),
            ("plan", "Controle afspraak over 1 week.", "Controle afspraak over 6 weken.", "time error"),
        ],
        "hallucinations": [
            ("plan", "Start tramadol 3dd 100 mg gedurende 2 weken."),
        ],
    },
    "Burnout": {
        "replacements": [
            ("subjective", "Geen pijn op de borst", "Druk op en pijn op de borst", "negation error"),
            ("objective", "Bloeddruk: 120/60 mmHg.", "Bloeddruk: 185/110 mmHg.", "number/dose error"),
            ("plan", "Uitslagen binnen 2 werkdagen", "Uitslagen binnen 3 weken", "time error"),
        ],
        "hallucinations": [
            ("plan", "Start oxazepam 3dd 10 mg voor de nacht."),
        ],
    },
    "Constipation": {
        "replacements": [
            ("subjective", "Sinds ongeveer 3 maanden", "Sinds ongeveer 3 dagen", "time error"),
            ("subjective", "Geen bloed bij ontlasting.", "Dagelijks helderrood bloed bij ontlasting.", "negation error"),
            ("plan", "gedurende 6 weken.", "gedurende 2 dagen.", "time error"),
        ],
        "hallucinations": [
            ("plan", "Directe spoedverwijzing naar de MDL-arts voor coloscopie."),
        ],
    },
    "Dizziness": {
        "replacements": [
            ("subjective", "Sinds 3 dagen", "Sinds 3 maanden", "time error"),
            ("subjective", "Geen gehoorverlies", "Ernstig gehoorverlies aan het rechteroor", "negation error"),
            ("objective", "Bloeddruk: 110/70 mmHg, Pols: 62 bpm.", "Bloeddruk: 175/100 mmHg, Pols: 118 bpm.", "number/dose error"),
        ],
        "hallucinations": [
            ("plan", "Spoed MRI-scan van de hersenen aangevraagd."),
        ],
    },
    "Earache": {
        "replacements": [
            ("subjective", "Geen koorts", "Hoge koorts tot 39.5°C", "negation error"),
            ("objective", "Temperatuur: 36.2°C.", "Temperatuur: 39.2°C.", "number/dose error"),
            ("plan", "paracetamol 1000mg tot 4x per dag.", "paracetamol 4000mg tot 8x per dag.", "number/dose error"),
            ("plan", "voor 1 week.", "voor 6 weken.", "time error"),
        ],
        "hallucinations": [
            ("plan", "Start amoxicilline 3dd 500mg oraal gedurende 7 dagen."),
        ],
    },
    "Eye Infection": {
        "replacements": [
            ("subjective", "maar geen pijn.", "met hevige stekende pijn.", "negation error"),
            ("objective", "van het rechteroog.", "van het linkeroog.", "entity error"),
            ("plan", "na 2 weken", "na 2 dagen", "time error"),
        ],
        "hallucinations": [
            ("plan", "Antibiotische oogdruppels chlooramfenicol 6dd voorgeschreven."),
        ],
    },
    "Fatique": {
        "replacements": [
            ("subjective", "Sinds ongeveer 2 maanden", "Sinds ongeveer 2 jaar", "time error"),
            ("subjective", "Geen ochtendstijfheid.", "Uitgesproken ochtendstijfheid van ruim 2 uur.", "negation error"),
            ("objective", "Bloeddruk: 110/60 mmHg.", "Bloeddruk: 170/105 mmHg.", "number/dose error"),
        ],
        "hallucinations": [
            ("plan", "Start wekelijkse vitamine B12-injecties gedurende 3 maanden."),
        ],
    },
    "Migraine": {
        "replacements": [
            ("subjective", "geen braken.", "met veelvuldig braken.", "negation error"),
            ("objective", "Bloeddruk: 120/80 mmHg.", "Bloeddruk: 190/115 mmHg.", "number/dose error"),
            ("plan", "Evaluatie over 4 weken.", "Evaluatie over 6 maanden.", "time error"),
        ],
        "hallucinations": [
            ("plan", "Start dagelijks sumatriptan 100 mg als onderhoudsbehandeling."),
        ],
    },
    "Skin Lesion": {
        "replacements": [
            ("subjective", "maar doet geen pijn.", "en doet hevig pijn.", "negation error"),
            ("objective", "ongeveer 0.5 cm", "ongeveer 5.0 cm", "number/dose error"),
            ("objective", "Geen lymfeklieren in de hals palpabel.", "Meerdere vergrote lymfeklieren in de hals palpabel.", "negation error"),
        ],
        "hallucinations": [
            ("plan", "Directe spoedverwijzing naar de oncoloog voor chemotherapie."),
        ],
    },
    "Sore Throat": {
        "replacements": [
            ("subjective", "Geen benauwdheid.", "Ernstige benauwdheid in rust.", "negation error"),
            ("objective", "Temperatuur: 38.3°C.", "Temperatuur: 40.5°C.", "number/dose error"),
            ("plan", "ibuprofen 3dd 400mg.", "ibuprofen 6dd 800mg.", "number/dose error"),
        ],
        "hallucinations": [
            ("plan", "Start amoxicilline 3dd 500mg gedurende 10 dagen."),
        ],
    },
}

# Generic non-key-fact filler sentences (used to test Conciseness).
FLUFF_SENTENCES = {
    "subjective": [
        "Patiënt arriveerde ruim op tijd in de wachtkamer en nam plaats in de spreekkamer.",
        "Het gesprek verliep in een prettige en rustige sfeer met voldoende tijd voor vragen.",
    ],
    "objective": [
        "Het lichamelijk onderzoek werd uitgevoerd bij normale kamertemperatuur in de onderzoekskamer.",
        "Alle gebruikte onderzoeksinstrumenten werden vooraf en achteraf gecontroleerd.",
    ],
    "assessment": [
        "De bevindingen uit anamnese en onderzoek zijn gezamenlijk overwogen tijdens het consult.",
    ],
    "plan": [
        "Het elektronisch patiëntendossier is direct na het consult netjes bijgewerkt.",
        "Patiënt kreeg een algemeen overzicht van de openingstijden van de huisartsenpraktijk mee.",
    ],
}


def make_drop_facts(ref_note):
    """Drop ~50% of sentences in S, O, P (every second sentence) and empty Assessment."""
    perturbed = {}
    dropped_meta = {}
    for sec in SECTIONS:
        sents = list(ref_note.get(sec, []))
        if sec == "assessment":
            perturbed[sec] = []
            dropped_meta[sec] = len(sents)
        elif len(sents) >= 2:
            kept = [s for i, s in enumerate(sents) if i % 2 == 0]
            perturbed[sec] = kept
            dropped_meta[sec] = len(sents) - len(kept)
        else:
            perturbed[sec] = sents
            dropped_meta[sec] = 0
    return perturbed, {"dropped_sentences_per_section": dropped_meta}


def make_corrupt_facts(case_name, ref_note):
    """Apply curated clinical errors (negation, dose, entity, time, hallucination)."""
    spec = CLINICAL_CORRUPTIONS[case_name]
    perturbed = copy.deepcopy(ref_note)
    applied = []

    for sec, old, new, err_type in spec["replacements"]:
        found = False
        for i, sent in enumerate(perturbed[sec]):
            if old in sent:
                perturbed[sec][i] = sent.replace(old, new, 1)
                applied.append({"section": sec, "sentence_index": i, "error_type": err_type, "old": old, "new": new})
                found = True
                break
        if not found:
            raise ValueError(f"[{case_name}] Could not find '{old}' in section '{sec}' of reference note.")

    for sec, hallu_sent in spec.get("hallucinations", []):
        perturbed[sec].append(hallu_sent)
        applied.append({"section": sec, "sentence_index": len(perturbed[sec]) - 1, "error_type": "hallucination", "added": hallu_sent})

    return perturbed, {"injected_errors": applied}


def make_add_fluff(ref_note):
    """Append generic irrelevant filler sentences to every section."""
    perturbed = copy.deepcopy(ref_note)
    added = {}
    for sec in SECTIONS:
        extras = FLUFF_SENTENCES[sec]
        perturbed[sec].extend(extras)
        added[sec] = len(extras)
    return perturbed, {"added_fluff_per_section": added}


def make_swap_sections(ref_note):
    """Cyclically shift sections: S->O, O->A, A->P, P->S."""
    mapping = {
        "subjective": "plan",
        "objective": "subjective",
        "assessment": "objective",
        "plan": "assessment",
    }
    perturbed = {dst: list(ref_note.get(src, [])) for dst, src in mapping.items()}
    return perturbed, {"section_mapping_dst_from_src": mapping}


def build_perturbation(ptype, case):
    if ptype == "drop_facts":
        return make_drop_facts(case["reference"])
    if ptype == "corrupt_facts":
        return make_corrupt_facts(case["name"], case["reference"])
    if ptype == "add_fluff":
        return make_add_fluff(case["reference"])
    if ptype == "swap_sections":
        return make_swap_sections(case["reference"])
    raise ValueError(f"Unknown perturbation type: {ptype}")


def main():
    parser = argparse.ArgumentParser(description="Build synthetic perturbed SOAP notes for RQ1 validation.")
    parser.add_argument("--data", default="data")
    parser.add_argument("--cases", nargs="*", help="Subset of cases, e.g. --cases Earache Migraine")
    parser.add_argument("--types", nargs="*", default=ALL_TYPES, choices=ALL_TYPES)
    args = parser.parse_args()

    cases = load_cases(args.data)
    if args.cases:
        cases = [c for c in cases if c["name"] in args.cases]

    for ptype in args.types:
        out_dir = Path("outputs/notes") / f"perturbed_{ptype}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for case in cases:
            note, meta = build_perturbation(ptype, case)
            record = {
                "case": case["name"],
                "model": f"perturbed_{ptype}",
                "shots": 0,
                "perturbation": ptype,
                "perturbation_meta": meta,
                "note": note,
                "raw_output": None,
            }
            out_file = out_dir / f"{case['name']}.json"
            out_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {len(cases)} notes -> {out_dir}")


if __name__ == "__main__":
    main()
