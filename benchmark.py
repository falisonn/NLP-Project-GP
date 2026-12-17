"""FineSurE-style benchmark for SOAP notes (RQ1).

Two subtasks, as in FineSurE (Song et al., 2024):
  1. fact checking      -> faithfulness  = correct sentences / all sentences
  2. key-fact alignment -> completeness  = matched key facts / all key facts
                           conciseness   = sentences that match >= 1 key fact / all sentences
Every score is computed per SOAP section, then combined into one overall score.

There are two ways to do the alignment:
  - `llm_alignment`: an LLM judge decides (the real benchmark)
  - `lexical_alignment`: simple word overlap, no LLM or API key needed (a quick baseline / sanity check)
"""

import re

from data import SECTIONS
from llm import parse_json
from prompts import ALIGNMENT_PROMPT, ERROR_TYPES, FACT_CHECK_PROMPT

SECTION_LETTER = {"subjective": "S", "objective": "O", "assessment": "A", "plan": "P"}


def numbered_sentences(note):
    """Give every sentence of the note a global id: [(1, "subjective", "..."), (2, ...), ...]."""
    items = []
    for section in SECTIONS:
        for sentence in note.get(section, []):
            items.append((len(items) + 1, section, sentence))
    return items


def format_sentences(items):
    return "\n".join(f"{i}. [{section}] {sentence}" for i, section, sentence in items)


# ---------------------------------------------------------------- LLM judge

def llm_fact_check(judge, transcript, note):
    """Returns {sentence_id: {"correct": bool, "error_type": ..., "reason": ...}}."""
    items = numbered_sentences(note)
    if not items:
        return {}
    prompt = FACT_CHECK_PROMPT.format(
        error_types=", ".join(ERROR_TYPES), transcript=transcript, sentences=format_sentences(items))
    results = parse_json(judge.generate(prompt))["results"]
    return {int(r["id"]): r for r in results}


def llm_alignment(judge, note, key_facts):
    """Returns {fact_id: {"matched": bool, "sentence_ids": [...]}} with fact ids like "S1", "P3"."""
    items = numbered_sentences(note)
    facts_text = "\n".join(
        f"{SECTION_LETTER[s]}{j}. [{s}] {fact}"
        for s in SECTIONS for j, fact in enumerate(key_facts.get(s, []), start=1))
    prompt = ALIGNMENT_PROMPT.format(key_facts=facts_text, sentences=format_sentences(items))
    results = parse_json(judge.generate(prompt))["results"]
    return {str(r["fact_id"]): r for r in results}


# ---------------------------------------------------------------- lexical baseline (no LLM)

DUTCH_STOPWORDS = set("""
de het een en van in op te is zijn er dat die met voor aan bij als of om dan ook niet geen wel
heeft hebben wordt worden zijn was waren door naar uit tot over per na nog meer dit deze
patient patiënt patiente patiënte the a an of and to in on is are with for
""".split())


def content_words(text):
    text = re.sub(r"(\d)([a-z])", r"\1 \2", text.lower())  # "1000mg" -> "1000 mg"
    words = re.findall(r"[\wà-ÿ]+", text)
    # Crude stemming: compare only the first 5 letters, so "ontstoken"/"ontsteking" and
    # "pijn"/"pijnlijk" match. Synonyms ("gezwollen"/"zwelling") still do not: that is what the LLM judge is for.
    return {w[:5] for w in words if (len(w) >= 3 or w.isdigit()) and w not in DUTCH_STOPWORDS}


def lexical_alignment(note, key_facts, threshold=0.6):
    """A key fact counts as found if >= 60% of its content words occur in one sentence
    of the same section. Crude, but needs no LLM: use it as a baseline and sanity check."""
    items = numbered_sentences(note)
    results = {}
    for section in SECTIONS:
        section_items = [(i, content_words(s)) for i, sec, s in items if sec == section]
        for j, fact in enumerate(key_facts.get(section, []), start=1):
            fact_words = content_words(fact)
            best_id, best_overlap = None, 0.0
            for i, words in section_items:
                overlap = len(fact_words & words) / max(len(fact_words), 1)
                if overlap > best_overlap:
                    best_id, best_overlap = i, overlap
            matched = best_overlap >= threshold
            results[f"{SECTION_LETTER[section]}{j}"] = {
                "matched": matched, "sentence_ids": [best_id] if matched else [], "overlap": round(best_overlap, 2)}
    return results


# ---------------------------------------------------------------- scores

def section_scores(note, key_facts, alignment, fact_check=None):
    """Faithfulness, completeness and conciseness per section (fractions between 0 and 1).
    Faithfulness is None when no fact check was run (lexical mode)."""
    items = numbered_sentences(note)
    rows = {}
    for section in SECTIONS:
        sentence_ids = [i for i, sec, _ in items if sec == section]
        letter = SECTION_LETTER[section]
        facts = [r for fid, r in alignment.items() if fid.startswith(letter)]
        n_facts = len(key_facts.get(section, []))

        if not sentence_ids:  # empty section: not rewarded (see report, Sec. 4.2)
            rows[section] = {"faithfulness": 1.0 if fact_check is not None else None,
                             "completeness": 0.0 if n_facts else 1.0, "conciseness": 1.0}
            continue

        completeness = sum(bool(r.get("matched")) for r in facts) / n_facts if n_facts else 1.0
        used = {int(i) for r in facts if r.get("matched") for i in r.get("sentence_ids", [])}
        conciseness = sum(i in used for i in sentence_ids) / len(sentence_ids)
        faithfulness = None
        if fact_check is not None:
            # a sentence the judge forgot to label counts as incorrect
            faithfulness = sum(bool(fact_check.get(i, {}).get("correct")) for i in sentence_ids) / len(sentence_ids)
        rows[section] = {"faithfulness": faithfulness, "completeness": completeness, "conciseness": conciseness}
    return rows


def overall_score(rows, weights=None):
    """Weighted mean over sections of the mean of the available dimensions."""
    weights = weights or {s: 0.25 for s in SECTIONS}
    total = 0.0
    for section, scores in rows.items():
        values = [v for v in scores.values() if v is not None]
        total += weights[section] * sum(values) / len(values)
    return total
