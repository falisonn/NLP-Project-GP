# SOAP notes from Dutch GP consultations (Group 30)

Starter code for our NLP project: generate SOAP notes from Dutch GP consultation transcripts with an LLM (RQ3),
and score them with a FineSurE-style benchmark (RQ1).

```
transcript ──► generate.py (LLM + prompt) ──► SOAP note (JSON, sentences per section)
                                                   │
key facts ─────────────────────────────────────────┴──► evaluate.py ──► faithfulness / completeness / conciseness
                                                                         per section + overall score
```

| File | What it does |
|---|---|
| `data.py` | Loads the 10 consultations: transcript, reference note, key facts per section. `python data.py` prints an overview. |
| `prompts.py` | All prompts: the SOAP generation prompt (zero-shot / one-shot) and the two judge prompts. |
| `llm.py` | One interface for both models: Gemini (API) and any Hugging Face model (Colab GPU). |
| `generate.py` | Writes one SOAP note per consultation to `outputs/notes/<run>/`. |
| `benchmark.py` | The scores: LLM fact checking + key-fact alignment, and a simple word-overlap check that needs no LLM. |
| `evaluate.py` | Scores a folder of notes and prints a table per SOAP section. |
| `colab_open_model.ipynb` | Runs the open-source model (Qwen3-4B) on a free Colab GPU. |
| `results/` | Small result tables we share (the `outputs/` folder is not pushed). |

## 1. Setup

You need Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Data.** Unzip `Examples GP consultations.zip` into a folder `data/`, so you get `data/Transcripts`,
`data/SOAP-examples` and `data/KeyFacts`. The `data/` folder is in `.gitignore`, so the course data is not
published on GitHub. Check with the course team before you push the data anywhere public.

## 2. Get a free Gemini API key

1. Go to <https://aistudio.google.com> and sign in with a Google account.
2. Click **Get API key** (left menu), then **Create API key**, and copy the key.
3. In this folder, copy `.env.example` to a new file called `.env` and paste the key after `GEMINI_API_KEY=`.

The `.env` file is listed in `.gitignore`, so your key is never pushed. Never paste the key into a `.py` file
or a notebook you share. If a key ever ends up on GitHub, delete it in AI Studio and make a new one.

Notes on the free tier: it allows only a limited number of requests per minute and per day
(see the "Rate limit" page in AI Studio), so `CALL_DELAY` in `.env` waits a few seconds between calls and the
scripts skip work that is already done, so you can just run them again. Google may use free-tier prompts to
improve its products, so only send data you are allowed to share.

`python list_gemini_models.py` shows which Gemini models your key can use. Change `GEMINI_MODEL` in `.env`
to pick one; the default `gemini-flash-latest` points to the newest Flash model.

## 3. Run

```bash
# Look at the data
python data.py

# Sanity check without any API key: score the reference notes with the word-overlap check
python generate.py --model reference
python evaluate.py --notes outputs/notes/reference --judge lexical

# Closed-source model: Gemini, zero-shot and one-shot
python generate.py --model gemini --shots 0
python generate.py --model gemini --shots 1

# Benchmark with Gemini as the judge
python evaluate.py --notes outputs/notes/gemini_0shot --judge gemini
```

Try it on one case first with `--cases Earache`.

**Open-source model.** It needs a GPU, so use Google Colab: open `colab_open_model.ipynb` in Colab
(File → Upload notebook, or open it from GitHub) and follow the cells. Any Hugging Face model works:
`python generate.py --model hf:<model-id>`.

## 4. How the benchmark works

For each SOAP section *s* (subjective, objective, assessment, plan), following FineSurE (Song et al., 2024):

- **Fact checking.** The judge reads the transcript and labels every note sentence as correct or not, with an
  error type (hallucination, entity, number/dose, negation, time, attribution, other).
  *Faithfulness* = correct sentences / sentences.
- **Key-fact alignment.** The judge decides for every key fact of section *s* whether it is in the sentences of
  the same section. *Completeness* = matched key facts / key facts.
  *Conciseness* = sentences that match at least one key fact / sentences.
- Section score = mean of the three; overall score = mean over the four sections (weights in `overall_score`).
- An empty section gets faithfulness 1, conciseness 1 and completeness 0.

`--judge lexical` replaces the LLM alignment with word overlap (a key fact counts as found when 60% of its
content words appear in one sentence of the same section). It cannot measure faithfulness. Use it only as a
quick check and as a baseline that shows why an LLM judge is needed.

## 5. First result (no LLM yet)

Reference notes scored with the word-overlap check (`results/reference_notes_lexical_check.csv`):

| Section | Completeness | Conciseness |
|---|---|---|
| Subjective | 57.4 | 70.2 |
| Objective | 57.7 | 70.8 |
| Assessment | 30.0 | 30.0 |
| Plan | 33.3 | 33.0 |
| **Overall** | **47.8** (mean of both dimensions over sections) | |

The reference notes should be close to 100, so this shows two things: word overlap misses paraphrases
("Hernia" vs "lumboradiculair syndroom, verdacht voor hernia"), and the key-fact lists contain information that
the short reference notes leave out (for example "no signs of cauda equina syndrome"). The LLM judge should
handle the first problem; the second means the reference notes cannot be expected to score 100% completeness.

## 6. Next steps

- Run Gemini and Qwen, zero-shot and one-shot, and judge all notes.
- Translate the data to English and repeat (`--language English`).
- Reliability checks from the report: perturbed reference notes, three judge runs, a second judge.
