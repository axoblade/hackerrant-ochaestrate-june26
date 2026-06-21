# Running the Multi-Modal Evidence Review System

This guide covers setup, running both strategies, evaluating results, troubleshooting, and submission preparation.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Environment setup](#2-environment-setup)
3. [Running the pipeline](#3-running-the-pipeline)
4. [Evaluating against sample data](#4-evaluating-against-sample-data)
5. [Running unit tests](#5-running-unit-tests)
6. [Submission checklist](#6-submission-checklist)
7. [Common issues and troubleshooting](#7-common-issues-and-troubleshooting)
8. [Architecture reference](#8-architecture-reference)

---

## 1. Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.11 or 3.12 | Uses `asyncio`, `pathlib`, `csv`. Python 3.9 works for unit tests but **not** for the pipeline. |
| pip | any | Used to install dependencies |
| Anthropic API key | — | Required for Strategy A **and** Strategy B (Claude). Must have access to `claude-sonnet-4-6`. |
| Google API key | — | Required for Strategy B (Gemini 2.0 Flash). Get one from Google AI Studio. |
| DeepSeek API key | — | Required for Strategy B (DeepSeek Chat). Get one from platform.deepseek.com. |

Check your Python version:

```bash
python3 --version
# Expected: Python 3.11.x or 3.12.x
```

If `python3` resolves to an older version (e.g. the Xcode Python 3.9 on macOS), use the full path:

```bash
/usr/local/bin/python3 --version
```

---

## 2. Environment setup

### 2.1 Install dependencies

```bash
# Recommended: use a virtual environment
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r code/requirements.txt
```

`code/requirements.txt` contains:

```
anthropic>=0.111.0
google-genai>=1.0.0
openai>=1.0.0
python-dotenv>=1.0.0
pytest>=7.0.0
```

### 2.2 Set your API keys

Copy the example env file and fill it in:

```bash
cp code/.env.example .env
# Edit .env and set all three keys
```

`.env` contents:

```
# Strategy A — Claude (required for all runs)
ANTHROPIC_API_KEY=sk-ant-your-key-here

# Strategy B — Gemini + DeepSeek (required for --strategy b)
GOOGLE_API_KEY=your-google-api-key-here
DEEPSEEK_API_KEY=your-deepseek-api-key-here
```

The `main.py` entry point calls `load_dotenv()` automatically on startup, so you do not need to export the keys manually in your shell once `.env` is populated.

Alternatively, export keys in your shell:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_API_KEY="AIza..."
export DEEPSEEK_API_KEY="sk-..."
```

### 2.3 Verify setup

```bash
python3 -c "import anthropic; print('anthropic', anthropic.__version__)"
python3 -c "from google import genai; print('google-genai ok')"
python3 -c "import openai; print('openai', openai.__version__)"
echo "ANTHROPIC_API_KEY set: $([ -n "$ANTHROPIC_API_KEY" ] && echo YES || echo NO)"
echo "GOOGLE_API_KEY    set: $([ -n "$GOOGLE_API_KEY" ] && echo YES || echo NO)"
echo "DEEPSEEK_API_KEY  set: $([ -n "$DEEPSEEK_API_KEY" ] && echo YES || echo NO)"
```

---

## 3. Running the pipeline

All commands are run from the **repository root** (the folder containing `AGENTS.md`).

The pipeline is **unified** — a single command runs both strategies, the evaluation judge, and produces `output.csv` using the winning strategy. There is no separate `--strategy` flag; the pipeline decides automatically.

### 3.1 Full unified run (recommended)

```bash
python3 code/main.py
```

**What it does — 5 phases:**

| Phase | Action |
|---|---|
| 1 | Liveness-check all 3 API keys (Anthropic, Google, DeepSeek) |
| 2 | Load shared data (user history, evidence requirements) |
| 3 | Run **Strategy A** (Claude) on `sample_claims.csv` → `sample_output_a.csv` |
|   | Run **Strategy B** (Claude + Gemini → DeepSeek) on `sample_claims.csv` → `sample_output_b.csv` |
| 4 | **Judge**: compare both against `sample_claims.csv` ground truth → pick winner |
| 5 | Run winner on `claims.csv` → `output.csv` |

**Required keys:** All three (`ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `DEEPSEEK_API_KEY`).
If Strategy B keys are missing or fail liveness, the pipeline falls back to Strategy A automatically.

**Expected runtime:** ~8–12 minutes total (sample eval + full test run).

```
================================================================
  Multi-Modal Evidence Review — Unified Pipeline
================================================================

── Phase 1 / 5 — API Key Liveness
  Checking ANTHROPIC_API_KEY (claude-sonnet-4-6)...  ✅
  Checking GOOGLE_API_KEY (gemini-2.5-flash)...       ✅
  Checking DEEPSEEK_API_KEY (deepseek-chat)...         ✅

── Phase 2 / 5 — Loading shared data
  User history  : 45 users
  Requirements  : 12 rules

── Phase 3 / 5 — Running strategies on sample_claims.csv (for judge)
  [Strategy A — Claude]
  [1/20] Done: user_001 → supported
  ...
  [Strategy B — Claude + Gemini → DeepSeek]
  [1/20] Done (B): user_001 → supported
  ...

── Phase 4 / 5 — Judge: evaluate + compare strategies
  ...
  ★ Winner: Strategy B

── Phase 5 / 5 — Running Strategy B on full claims.csv → output.csv
  [1/44] Done (B): user_002 → not_enough_information
  ...

================================================================
  Pipeline complete
================================================================
  Sample A  : .../sample_output_a.csv
  Sample B  : .../sample_output_b.csv
  Winner    : Strategy B
  Output    : .../output.csv  (44 rows)
```

### 3.2 Sample-only mode (evaluation without full run)

```bash
python3 code/main.py --sample
```

Runs both strategies on `sample_claims.csv`, compares them, and prints the winner. Skips the full `claims.csv` run. Useful for iterating on prompts before a final submission run.

### 3.3 Skip liveness checks (faster re-runs)

```bash
python3 code/main.py --skip-liveness
```

Skips the API key liveness phase (saves ~5–10 seconds per run). Use this when keys are already verified from a previous run.

### 3.4 Custom output path

```bash
python3 code/main.py --output path/to/my_output.csv
```

---

## 4. Evaluating against sample data

The unified pipeline (§3.1) runs evaluation automatically as Phase 4. To run evaluation standalone on existing prediction files:

```bash
# Run both strategies on sample (Phase 3+4 only, no full run)
python3 code/main.py --sample

# Or evaluate existing files directly
python3 code/evaluation/main.py
```

**Sample output:**

```
============================================================
EVALUATION REPORT — Strategy A (Claude)
============================================================
Total ground truth rows : 20
Matched predictions     : 20

Per-field accuracy:
  claim_status                        85.0%  #########################
  evidence_standard_met               90.0%  ###########################
  ...
Overall accuracy: 82.5%
============================================================

======================================================================
STRATEGY COMPARISON
======================================================================
Field                               Strategy A   Strategy B   Winner
-----------------------------------
  claim_status                           85.0%        88.0%        B
  ...
======================================================================
  OVERALL                                82.5%        86.0%
======================================================================

WINNER: Strategy B (overall 86.0% vs 82.5%; Δ=3.5%)
```

**Evaluate a single file:**

```bash
python3 code/evaluation/main.py --predictions sample_output.csv
```

**Custom ground-truth path:**

```bash
python3 code/evaluation/main.py \
  --ground-truth dataset/sample_claims.csv \
  --strategy-a sample_output.csv \
  --strategy-b sample_output_b.csv
```

---

## 5. Running unit tests

```bash
# With a virtual environment (recommended)
source .venv/bin/activate
pytest code/tests/ -v

# Without venv, specifying the interpreter
/usr/local/bin/python3 -m pytest code/tests/ -v
```

**Expected:** 174 tests, all passing (165 excluding test_pipeline.py which requires `anthropic` installed).

```
tests/test_pipeline.py          10 tests  (Strategy A pipeline, mocked)
tests/test_prompts.py           16 tests  (Strategy A prompts)
tests/test_prompts_b.py         28 tests  (Strategy B prompts)
tests/test_schema.py            25 tests  (schema validation)
tests/test_strategy_b.py        31 tests  (Strategy B pipeline, mocked)
tests/test_utils.py             15 tests  (image loading, CSV helpers)
tests/test_liveness.py          39 tests  (API liveness + cache)
tests/test_claim_cache.py       14 tests  (claim result cache)
```

---

## 6. Submission checklist

Before submitting, verify:

- [ ] `output.csv` exists at the repo root (predictions for `dataset/claims.csv`).
- [ ] `output.csv` has exactly 44 rows and the 14 required columns in the exact required order.
- [ ] `sample_output.csv` exists — the **winning strategy's** predictions on `sample_claims.csv` (written automatically after Phase 4 picks the winner). This is the primary evaluated file.
- [ ] `sample_output_a.csv` exists (Strategy A reference).
- [ ] `sample_output_b.csv` exists (Strategy B reference, if B keys were live).
- [ ] `code/evaluation/evaluation_report.md` exists with operational analysis.
- [ ] All 174 unit tests pass: `pytest code/tests/ -v`
- [ ] `log.txt` in the repo root contains your full conversation transcript.

**Verify output.csv:**

```bash
python3 -c "
import csv
with open('output.csv') as f:
    reader = csv.reader(f)
    headers = next(reader)
    rows = list(reader)
print('Columns:', headers)
print('Row count:', len(rows))
"
```

Expected columns (in order):

```
user_id, image_paths, user_claim, claim_object,
evidence_standard_met, evidence_standard_met_reason,
risk_flags, issue_type, object_part, claim_status,
claim_status_justification, supporting_image_ids,
valid_image, severity
```

**Build the submission zip:**

```bash
zip -r code.zip code/ \
  --exclude "code/__pycache__/*" \
  --exclude "code/**/__pycache__/*" \
  --exclude "code/.venv/*" \
  --exclude "code/.env" \
  --exclude "code/tests/__pycache__/*"
```

**Submit three items to HackerRank:**

1. `code.zip` — the zipped `code/` folder
2. `output.csv` — predictions for `dataset/claims.csv`
3. `log.txt` — this repo's log file (repo root), used as the chat transcript

---

## 7. Common issues and troubleshooting

### 7.1 `ModuleNotFoundError: No module named 'anthropic'` (or `google` / `openai`)

**Cause:** The package is installed for a different Python interpreter.

**Fix:** Use a virtual environment:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
python code/main.py
```

---

### 7.2 `EnvironmentError: ANTHROPIC_API_KEY / GOOGLE_API_KEY / DEEPSEEK_API_KEY is not set`

**Cause:** The required API key is missing from the environment and `.env` file.

**Fix:**

```bash
# Check which keys are set
echo "ANTHROPIC: ${ANTHROPIC_API_KEY:0:10}..."
echo "GOOGLE:    ${GOOGLE_API_KEY:0:10}..."
echo "DEEPSEEK:  ${DEEPSEEK_API_KEY:0:10}..."

# Add missing keys to .env (never commit this file)
echo 'GOOGLE_API_KEY=AIza...' >> .env
```

Strategy A only requires `ANTHROPIC_API_KEY`. Strategy B requires all three keys.

---

### 7.3 `[WARN] Image not found: .../dataset/images/.../img_1.jpg`

**Cause:** The image file does not exist at the expected path.

**Behavior:** The pipeline continues and produces a row with `evidence_standard_met=false`, `valid_image=false`, `claim_status=not_enough_information`.

**Fix:**

```bash
ls dataset/images/test/case_001/
ls dataset/images/sample/case_001/
```

---

### 7.4 Rate limit errors (`429` / `529`)

**Cause:** Too many concurrent requests or temporary API overload.

**Behavior:** All three pipelines (`pipeline.py`, `strategy_b.py`) automatically retry with exponential backoff + jitter (5 retries, base delay 3 seconds). Jitter spreads concurrent retries so workers don't all wake simultaneously:

```
[RETRY] Rate limit hit, waiting 4.3s (attempt 1/5)
[RETRY-B] Transient error, waiting 7.1s (attempt 1/5)
```

**Fix if retries are exhausted:** Reduce concurrency further:

```python
# In pipeline.py or strategy_b.py:
CONCURRENCY = 2  # reduce from default 3
```

---

### 7.5 Strategy B: Gemini returns non-JSON

**Cause:** Gemini occasionally wraps its JSON response in markdown code fences or returns explanatory prose.

**Behavior:** `strategy_b.py` strips markdown fences automatically. If the response is still unparseable, `gemini_analyze` returns `None` and `analyze_claim_sync_b` substitutes a safe fallback dict, so DeepSeek still runs (with one safe-fallback input instead of a real Gemini verdict). A `[WARN-B]` line is printed.

---

### 7.6 Strategy B: DeepSeek returns no function_call

**Cause:** DeepSeek occasionally returns a text response instead of calling `record_verdict`, despite `tool_choice` being set.

**Behavior:** `deepseek_judge` returns `None`. `analyze_claim_sync_b` falls back to Claude's Stage 1 verdict directly. A `[WARN-B]` line is printed.

---

### 7.7 Output CSV has wrong column order or missing columns

**Fix:** Always go through `utils.write_output_csv()`. It enforces the exact required column order.

---

### 7.8 `[WARN] No tool_use block for user_XXX`

**Cause:** Claude returned a response without calling `record_verdict` (rare when `tool_choice` is forced, but can happen at token limits).

**Behavior:** Falls back to `claim_status=not_enough_information` with `manual_review_required`.

**Fix:** Increase `MAX_TOKENS` in `pipeline.py` or `strategy_b.py`:

```python
MAX_TOKENS = 4096
```

---

### 7.9 Tests fail with `pytest: command not found`

```bash
source .venv/bin/activate && pip install pytest
```

---

### 7.10 `output.csv` has fewer than 44 rows

**Cause:** A claim errored out and was not written. Check the terminal output for `[ERROR]` lines.

**Fix:** Rerun the pipeline. If a specific claim keeps failing, check its image paths in `dataset/claims.csv`.

---

## 8. Architecture reference

```
code/
├── main.py              Unified entry point: liveness → both strategies → judge → sample_output.csv + output.csv
├── liveness.py          API key liveness checks (with 1-hour disk cache).
├── claim_cache.py       Per-claim result cache (keyed by SHA-256 of claim fields, per strategy).
├── pipeline.py          Strategy A: Claude end-to-end async pipeline.
├── strategy_b.py        Strategy B: Claude+Gemini ∥ vision → DeepSeek judge async pipeline.
├── prompts.py           Strategy A: system prompt + per-claim message builder.
├── prompts_b.py         Strategy B: Gemini verdict prompt + DeepSeek judge prompt.
├── schema.py            Shared: Anthropic tool def + OpenAI tool def + verdict validator.
├── utils.py             Shared: image loading (base64), CSV helpers, retry logic (with jitter).
├── requirements.txt     Python dependencies (anthropic, google-genai, openai, dotenv, pytest).
├── .env.example         Template for all three API keys.
├── evaluation/
│   ├── main.py          Per-field accuracy metrics + strategy comparison.
│   └── evaluation_report.md  Operational analysis (model calls, tokens, cost, latency, caching).
└── tests/
    ├── test_schema.py        25 tests — schema validation
    ├── test_prompts.py       16 tests — Strategy A prompts
    ├── test_prompts_b.py     28 tests — Strategy B prompts
    ├── test_utils.py         15 tests — image loading, CSV helpers
    ├── test_pipeline.py      10 tests — Strategy A pipeline (mocked)
    ├── test_strategy_b.py    31 tests — Strategy B pipeline (mocked)
    ├── test_liveness.py      39 tests — API liveness checks + cache
    └── test_claim_cache.py   14 tests — claim result cache
```

**Strategy A data flow:**

```
dataset/claims.csv
      │
      ▼
pipeline.run_pipeline()           (async, semaphore=3)
      │
      ├── utils.load_images_as_b64()          → base64 image list
      ├── utils.get_requirements_for_object() → applicable rules
      ├── prompts.build_user_message()        → Claude content blocks
      └── Claude API (tool_use: record_verdict)
                │
                ▼
      schema.validate_verdict()               → clean output dict
                │
                ▼
      utils.write_output_csv()                → output.csv
```

**Strategy B data flow:**

```
dataset/claims.csv
      │
      ▼
strategy_b.run_pipeline_b()       (async, semaphore=3)
      │
      ├── utils.load_images_as_b64()           → base64 image list
      │
      ├── Stage 1 (parallel):
      │   ├── claude_analyze()   → verdict_a dict  (Anthropic tool_use)
      │   └── gemini_analyze()   → verdict_b dict  (Gemini JSON schema)
      │
      └── Stage 2:
          └── deepseek_judge(verdict_a, verdict_b) → final verdict dict
                    │                                (DeepSeek function_call)
                    ▼
          schema.validate_verdict()                 → clean output dict
                    │
                    ▼
          utils.write_output_csv()                  → output_b.csv
```
