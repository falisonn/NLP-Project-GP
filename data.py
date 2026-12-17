"""Load the 10 GP consultations: transcript, reference SOAP note and key facts.

Expected folder layout (this is what the course zip contains):

    data/
      Transcripts/Earache.txt
      SOAP-examples/Earache.txt
      KeyFacts/Earache.json
      ...
"""

import json
import re
from pathlib import Path

SECTIONS = ["subjective", "objective", "assessment", "plan"]

# Headings used in the Dutch reference notes -> our English section names
DUTCH_HEADINGS = {
    "subjectief": "subjective",
    "objectief": "objective",
    "evaluatie": "assessment",
    "plan": "plan",
}


def read_text(path):
    # "utf-8-sig" removes the invisible BOM character some files start with
    text = Path(path).read_text(encoding="utf-8-sig")
    return text.replace("\r\n", "\n").strip()


def split_sentences(text):
    """Very simple sentence splitter: split after . ! ? or at a new line."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def parse_soap_note(text):
    """Turn a reference note ('Subjectief: ... Plan: ...') into
    {"subjective": [sentences], "objective": [...], ...}."""
    note = {s: [] for s in SECTIONS}
    current = None
    for line in text.split("\n"):
        heading = line.strip().rstrip(":").lower()
        if heading in DUTCH_HEADINGS:
            current = DUTCH_HEADINGS[heading]
        elif current and line.strip():
            note[current].extend(split_sentences(line))
    return note


def load_key_facts(path):
    raw = json.loads(read_text(path))
    # The json files use "Subjective", "Objective", ... -> make them lower case
    return {section.lower(): facts for section, facts in raw.items()}


def load_cases(data_dir="data"):
    """Return a list of dicts, one per consultation, sorted by name."""
    data_dir = Path(data_dir)
    cases = []
    for transcript_file in sorted((data_dir / "Transcripts").glob("*.txt")):
        name = transcript_file.stem  # e.g. "Earache"
        cases.append({
            "name": name,
            "transcript": read_text(transcript_file),
            "reference": parse_soap_note(read_text(data_dir / "SOAP-examples" / f"{name}.txt")),
            "key_facts": load_key_facts(data_dir / "KeyFacts" / f"{name}.json"),
        })
    if not cases:
        raise FileNotFoundError(f"No transcripts found in {data_dir / 'Transcripts'}. See README.")
    return cases


if __name__ == "__main__":
    # Quick look at the data: python data.py
    for case in load_cases():
        n_words = len(case["transcript"].split())
        n_facts = {s: len(case["key_facts"][s]) for s in SECTIONS}
        print(f"{case['name']:<14} transcript: {n_words:>5} words   key facts: {n_facts}")
