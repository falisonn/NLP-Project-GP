"""All prompts in one place, so they are easy to read and change."""

import json

# ---------------------------------------------------------------- generation (RQ3)

SOAP_INSTRUCTIONS = """You are an assistant for a Dutch general practitioner (GP).
Write a SOAP note of the consultation transcript below.

The four sections:
- subjective: what the patient reports (complaints, duration, history, relevant negatives such as "geen koorts", and the patient's question/request for help).
- objective: findings of the physical examination and measurements (temperature, blood pressure, ...).
- assessment: the GP's conclusion or (working) diagnosis.
- plan: treatment, medication with dose, advice, tests, referrals and follow-up.

Rules:
- Use ONLY information that is said in the transcript. Do not invent anything.
- Keep numbers, doses and durations exactly as said.
- Write in {language}, in the short telegraphic style of a GP record.
- The transcript has no speaker labels: work out from the context who is the doctor and who is the patient.
- Answer with JSON only, in this format:
{{"subjective": ["sentence", ...], "objective": [...], "assessment": [...], "plan": [...]}}
"""


def soap_prompt(transcript, language="Dutch", example=None):
    """Zero-shot prompt, or one-shot when `example` (another case) is given."""
    prompt = SOAP_INSTRUCTIONS.format(language=language)
    if example is not None:
        prompt += (
            "\nHere is an example of a transcript and a good SOAP note.\n"
            f"\nEXAMPLE TRANSCRIPT:\n{example['transcript']}\n"
            f"\nEXAMPLE SOAP NOTE:\n{json.dumps(example['reference'], ensure_ascii=False, indent=1)}\n"
        )
    prompt += f"\nTRANSCRIPT:\n{transcript}\n\nSOAP NOTE (JSON):"
    return prompt


# ---------------------------------------------------------------- benchmark (RQ1)

ERROR_TYPES = ["hallucination", "entity error", "number/dose error", "negation error",
               "time error", "attribution error", "other"]

FACT_CHECK_PROMPT = """You are checking a medical SOAP note against the consultation transcript it was written from.

For EACH numbered sentence of the note, decide whether it is supported by the transcript.
If it is not, choose one error type from: {error_types}.
- hallucination: the information is not in the transcript at all.
- entity error: wrong body part, medicine, symptom, etc.
- number/dose error: wrong number, dose, frequency or measurement.
- negation error: a finding is turned around (e.g. "fever" vs "no fever").
- time error: wrong onset or duration.
- attribution error: something the doctor said is attributed to the patient, or the reverse.

TRANSCRIPT:
{transcript}

NOTE SENTENCES:
{sentences}

Answer with JSON only:
{{"results": [{{"id": 1, "reason": "short explanation", "correct": true, "error_type": null}}, ...]}}
Give exactly one result per sentence, in the same order.
"""

ALIGNMENT_PROMPT = """You are checking whether a SOAP note contains a list of key facts.

Below are the key facts and the note sentences, both grouped by SOAP section.
For EACH key fact, decide whether its information is stated in the note sentences of the SAME section
(other wording is fine, the meaning must be the same). If yes, give the ids of the matching sentences.

KEY FACTS:
{key_facts}

NOTE SENTENCES:
{sentences}

Answer with JSON only:
{{"results": [{{"fact_id": "S1", "reason": "short explanation", "matched": true, "sentence_ids": [2]}}, ...]}}
Give exactly one result per key fact.
"""
