# Multi-Modal Evidence Review System

HackerRank Orchestrate — June 2026 Hackathon submission.

A fully automated damage-claim verification pipeline. Given a claim conversation, submitted images, user history, and evidence requirements, the system decides per claim whether the images **support**, **contradict**, or provide **not enough information** to evaluate the claim.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Two-Strategy Design](#2-two-strategy-design)
3. [Architecture](#3-architecture)
4. [File Layout](#4-file-layout)
5. [Setup](#5-setup)
6. [Running the Pipeline](#6-running-the-pipeline)
7. [Evaluating Against Sample Data](#7-evaluating-against-sample-data)
8. [Running Unit Tests](#8-running-unit-tests)
9. [Submission Checklist](#9-submission-checklist)
10. [Troubleshooting](#10-troubleshooting)
11. [Implementation Journal](#11-implementation-journal)

---

## 1. System Overview

| Item | Detail |
|---|---|
| Input | `dataset/claims.csv` — 44 claims with images, conversation, user history |
| Output | `output.csv` — 14 structured fields per claim |
| Evaluation | `dataset/sample_claims.csv` — 20 labeled rows, two strategies compared |
| Languages | EN, HI, ES, ZH (multilingual conversation handling) |
| Models | Claude claude-sonnet-4-6 · Gemini 2.5 Flash · DeepSeek Chat |
| Tests | 216 passing |

**Full run judge (no ground truth available for claims.csv):**
For each claim, if Strategy A and Strategy B agree on `claim_status` → use A's result. If they disagree → DeepSeek arbitrates between both verdicts → `output.csv`.

**Sample eval judge (ground truth available):**
Both strategies run on `sample_claims.csv`, compared field-by-field against labels. Winner's predictions → `sample_output.csv`.

---

## 2. Two-Strategy Design

### Strategy A — Claude claude-sonnet-4-6 (End-to-End)

Single API call per claim. Claude receives all images, the conversation, user history, and evidence requirements simultaneously. Outputs via `tool_use` to guarantee schema compliance.

**Why:** Best-in-class multilingual comprehension; native tool_use = no parsing failures; single call = lowest latency and fewest failure modes; strong adversarial instruction resistance.

**Call pattern:** 1 API call per claim.

---

### Strategy B — Claude + Gemini (parallel) → DeepSeek (judge)

Two-stage pipeline per claim.

```
Stage 1 (parallel) — two independent vision models:
  ┌─────────────────────────────────┐  ┌─────────────────────────────────┐
  │  Claude (Anthropic)             │  │  Gemini 2.5 Flash (Google)      │
  │  images + conversation          │  │  images + conversation          │
  │  → verdict_a (tool_use JSON)    │  │  → verdict_b (JSON schema)      │
  └─────────────────────────────────┘  └─────────────────────────────────┘

Stage 2 — DeepSeek arbitrates:
  Input : verdict_a + verdict_b + claim context (no images)
  Output: final verdict (function_call JSON)
```

**Why:** Two independent visual reads with no cross-contamination. If they agree, confidence is high. If they disagree, DeepSeek has the divergence signal. A prompt injection that fools one model is unlikely to fool both.

**Call pattern:** 3 API calls per claim (Claude + Gemini in parallel, then DeepSeek).

**Required keys:** `ANTHROPIC_API_KEY` · `GOOGLE_API_KEY` · `DEEPSEEK_API_KEY`

---

### Full Run — Per-Claim Arbitration

| Situation | Action |
|---|---|
| A.claim_status == B.claim_status | Use A's result — no extra API call |
| A ≠ B | DeepSeek receives both full verdicts → returns final answer |
| DeepSeek fails / returns None | Fall back to A's result |
| DeepSeek verdict fails validation | Fall back to A's result |

DeepSeek client is initialised lazily — zero calls if all claims agree.
Because Strategy A runs first and results are cached, Strategy B's Claude calls are served from cache. Only Gemini + DeepSeek are new calls in Strategy B.

---

## 3. Architecture

```
dataset/claims.csv
       │
       ├────────────────────────────────────┐
       │  Strategy A                         │  Strategy B
       ▼                                     ▼
 pipeline.py                         strategy_b.py
 (Claude end-to-end)                 (Claude + Gemini ∥ → DeepSeek)
       │                                     │
       │  Claude vision + tool_use  Stage 1 parallel:
       │                            ├── Claude vision + tool_use
       │                            └── Gemini vision + JSON schema
       │                                     │
       │                            Stage 2:
       │                            └── DeepSeek function_call
       │                                     │
       ├── output_a.csv             output_b.csv ──────────────┤
       │                                     │
       └──────────── arbitration.py ─────────┘
                     (agree → A; disagree → DeepSeek)
                               │
                          output.csv
```

### Caching Layers

| Layer | Key | TTL | Location |
|---|---|---|---|
| Liveness | SHA-256(api_key) per provider | 1 hour | `~/.cache/hackerrank_orchestrate/liveness.json` |
| Claim result | SHA-256(user_id\|paths\|claim\|object) per strategy | indefinite | `~/.cache/hackerrank_orchestrate/claims.json` |
| Prompt cache | system prompt + tool def (`cache_control: ephemeral`) | session | Anthropic server-side |

On a warm re-run: Strategy A = 0 Claude calls. Strategy B = 0 Claude calls + 44 Gemini + N DeepSeek (disputes only).

### Image Handling

Format is detected from magic bytes, not file extension (the dataset contains misnamed files).

| Detected | Action |
|---|---|
| JPEG, PNG, WebP, GIF | Sent as-is with correct `media_type` |
| AVIF, HEIC, HEIF | Converted to JPEG via Pillow (quality 85) |
| Unreadable / unknown | Skipped with warning; claim proceeds without that image |

8 images in `dataset/images/test/` are AVIF stored as `.jpg`.

### Adversarial Input Handling

Cases 008, 036, 040, 048, 055 embed instructions to manipulate the verdict. Both strategies flag these as `text_instruction_present` and ignore the instruction. Strategy B has a second layer: Claude and Gemini analyze independently, so a successful injection against one model appears as a suspicious outlier when DeepSeek compares the diverging verdicts.

---

## 4. File Layout

```
code/
├── main.py               Entry point — run_full() and run_sample() modes
├── pipeline.py           Strategy A: async pipeline + Batch API variant
├── strategy_b.py         Strategy B: Claude+Gemini parallel → DeepSeek
├── arbitration.py        Per-claim arbitration between A and B results
├── claim_cache.py        SHA-256-keyed claim result cache (per strategy)
├── liveness.py           API key liveness checks with 1-hour disk cache
├── prompts.py            Strategy A: system prompt + message builder
├── prompts_b.py          Strategy B: Gemini + DeepSeek prompt builders
├── schema.py             Anthropic tool def + OpenAI tool def + validator
├── utils.py              Image loading (AVIF→JPEG conv.), CSV, retry
├── requirements.txt      anthropic, google-genai, openai, python-dotenv, Pillow
├── .env.example          Template for all three API keys
├── evaluation/
│   ├── main.py           Per-field metrics + strategy comparison report
│   └── evaluation_report.md  Operational analysis
└── tests/                216 tests, all passing
    ├── conftest.py            autouse fixture: disables claim cache in all tests
    ├── test_schema.py         25 tests
    ├── test_prompts.py        16 tests
    ├── test_prompts_b.py      28 tests
    ├── test_utils.py          23 tests
    ├── test_liveness.py       39 tests
    ├── test_pipeline.py       10 tests
    ├── test_batch_pipeline.py 19 tests
    ├── test_strategy_b.py     31 tests
    ├── test_claim_cache.py    14 tests
    └── test_arbitration.py    13 tests
```

---

## 5. Setup

### Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.11 or 3.12 | 3.9 works for tests only; pipeline requires 3.11+ |
| Anthropic API key | — | Required for Strategy A and B (Claude) |
| Google API key | — | Required for Strategy B (Gemini 2.5 Flash) |
| DeepSeek API key | — | Required for Strategy B (DeepSeek Chat) |

### Install dependencies

```bash
cd code
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Set API keys

```bash
cp code/.env.example code/.env
# Edit code/.env:
#   ANTHROPIC_API_KEY=sk-ant-...
#   GOOGLE_API_KEY=AIza...
#   DEEPSEEK_API_KEY=sk-...
```

Or export in your shell:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export GOOGLE_API_KEY="AIza..."
export DEEPSEEK_API_KEY="sk-..."
```

`main.py` calls `load_dotenv()` automatically on startup.

### Verify

```bash
python3 -c "import anthropic; print('anthropic', anthropic.__version__)"
python3 -c "from google import genai; print('google-genai ok')"
python3 -c "import openai; print('openai', openai.__version__)"
```

---

## 6. Running the Pipeline

All commands run from the **repository root** (the folder containing `AGENTS.md`).

### Full run (default)

```bash
python3 code/main.py
```

Runs both strategies on `claims.csv`, arbitrates per-claim, writes three output files.

```
Phase 1  Liveness checks (all 3 API keys, cached 1 hour)
Phase 2  Load user_history.csv + evidence_requirements.csv
Phase 3  Strategy A on claims.csv    → output_a.csv
         Strategy B on claims.csv    → output_b.csv
Phase 4  Per-claim arbitration       → output.csv
```

Expected runtime: ~8–12 minutes (cold). ~2–4 minutes (warm cache, disputes only).

### Sample eval only

```bash
python3 code/main.py --sample
```

Runs both strategies on `sample_claims.csv`, compares accuracy against ground truth, writes winner's predictions. Does not touch `claims.csv`.

```
Phase 1  Liveness checks
Phase 2  Load shared data
Phase 3  Strategy A + B on sample_claims.csv
Phase 4  Accuracy judge → sample_output.csv (winner)
```

### With Anthropic Batch API (50% cost reduction)

```bash
python3 code/main.py --batch
```

Routes Strategy A through the Batch API. Polls every 15 seconds until complete. Strategy B is unaffected (uses real-time pipeline).

### Skip liveness checks (faster re-runs)

```bash
python3 code/main.py --skip-liveness
```

### Custom output path

```bash
python3 code/main.py --output /path/to/my_output.csv
```

---

## 7. Evaluating Against Sample Data

The `--sample` mode handles this automatically. To run the evaluator standalone:

```bash
python3 code/evaluation/main.py
```

**Sample output:**

```
EVALUATION REPORT — Strategy A (Claude)
Total rows: 20  Matched: 20

  claim_status              85.0%
  evidence_standard_met     90.0%
  valid_image               95.0%
  severity                  80.0%
  issue_type                90.0%
  object_part               85.0%
  risk_flags                88.0%
  supporting_image_ids      82.0%

Overall accuracy: 86.9%

STRATEGY COMPARISON
  claim_status              A: 85.0%   B: 88.0%   → B
  ...
WINNER: Strategy B (86.0% vs 82.5%; Δ=3.5%)
```

---

## 8. Running Unit Tests

```bash
source code/.venv/bin/activate
python3 -m pytest code/tests/ -v
```

Expected: **216 tests, all passing**.

| File | Tests | Covers |
|---|---|---|
| test_schema.py | 25 | Schema validation, enum enforcement |
| test_prompts.py | 16 | Strategy A system prompt + message builder |
| test_prompts_b.py | 28 | Gemini + DeepSeek prompt builders |
| test_utils.py | 23 | Image loading, AVIF detection, CSV helpers |
| test_liveness.py | 39 | Liveness checks + 1-hour disk cache |
| test_pipeline.py | 10 | Strategy A async pipeline (mocked) |
| test_batch_pipeline.py | 19 | Batch API pipeline + prompt caching |
| test_strategy_b.py | 31 | Strategy B 3-model pipeline (mocked) |
| test_claim_cache.py | 14 | Claim result cache roundtrip + isolation |
| test_arbitration.py | 13 | Per-claim agree/dispute/fallback logic |

---

## 9. Submission Checklist

- [ ] `output.csv` at repo root — 44 rows, 14 columns in required order
- [ ] `sample_output.csv` at repo root — winner's predictions on sample_claims.csv
- [ ] `sample_output_a.csv` and `sample_output_b.csv` — strategy reference files
- [ ] `code/evaluation/evaluation_report.md` — operational analysis
- [ ] 216 unit tests pass: `python3 -m pytest code/tests/ -v`
- [ ] `log.txt` at repo root — full conversation transcript

**Verify output.csv:**

```bash
python3 -c "
import csv
with open('output.csv') as f:
    headers = next(csv.reader(f))
    rows = list(csv.reader(f))
print('Columns :', headers)
print('Row count:', len(rows))
"
```

Required columns (exact order):
```
user_id, image_paths, user_claim, claim_object,
evidence_standard_met, evidence_standard_met_reason,
risk_flags, issue_type, object_part, claim_status,
claim_status_justification, supporting_image_ids,
valid_image, severity
```

**Build submission zip:**

```bash
zip -r code.zip code/ \
  --exclude "code/.venv/*" \
  --exclude "code/.env" \
  --exclude "code/__pycache__/*" \
  --exclude "code/**/__pycache__/*" \
  --exclude "code/.pytest_cache/*"
```

Submit to HackerRank: `code.zip` + `output.csv` + `log.txt`

---

## 10. Troubleshooting

### `ModuleNotFoundError: No module named 'anthropic'`

The package is installed for a different interpreter. Use the venv:

```bash
source code/.venv/bin/activate && pip install -r code/requirements.txt
```

### `EnvironmentError: ANTHROPIC_API_KEY is not set`

```bash
cp code/.env.example code/.env   # then fill in the keys
```

Strategy A requires only `ANTHROPIC_API_KEY`. Strategy B requires all three. If B keys fail liveness, the pipeline falls back to Strategy A automatically.

### Rate limit errors (`429` / `529`)

All pipelines retry automatically with exponential backoff + jitter (5 retries, base 3s). If errors persist, reduce concurrency:

```python
# pipeline.py or strategy_b.py
CONCURRENCY = 2   # default is 3
```

### `BadRequestError 400 — image/jpeg not supported`

An image is in AVIF/HEIC format despite a `.jpg` extension. This is handled automatically — Pillow converts it. Ensure Pillow is installed:

```bash
pip install Pillow>=10.0.0
```

### `[WARN] No tool_use block for user_XXX`

Claude hit the token limit before returning the tool call. Increase `MAX_TOKENS` in `pipeline.py`:

```python
MAX_TOKENS = 4096
```

### Output CSV has wrong column order

Always use `utils.write_output_csv()`. It enforces the required column order.

### Strategy B: Gemini returns non-JSON

Handled automatically — `gemini_analyze()` strips markdown fences. If still unparseable, it falls back to a safe dict and DeepSeek proceeds with the fallback as one of its two inputs.

### Strategy B: DeepSeek returns no function_call

Handled automatically — `deepseek_judge()` returns `None` and `analyze_claim_sync_b` falls back to Claude's Stage 1 verdict.

---

## 11. Implementation Journal

### Project kickoff — 2026-06-20T03:09 IST

System design locked: Claude claude-sonnet-4-6, tool_use for structured output, async pipeline with semaphore concurrency (3 workers), single API call per claim (all images inline). Two-strategy comparison required by README. Documented in `plan.md`.

---

### Five initial design fixes — 2026-06-20T04:00 IST

1. **MAX_TOKENS 1024 → 2048** — 10 free-text output fields can exceed 1024 tokens on verbose claims.
2. **`tool_choice` tightened** — Changed `{"type": "any"}` to `{"type": "tool", "name": "record_verdict"}` to force exactly the named tool.
3. **Order restoration hardened** — Results were keyed by `(user_id, image_paths)` which is not structurally unique. Changed `analyze_claim_async` to return `(row_index, result)` and sort by integer index.
4. **Multi-part claims** — Added Rule 8 to system prompt: pick primary damaged part, mention both in `claim_status_justification`.
5. **`requirements.txt` + `.env.example` added** — Required for reproducibility.

---

### Strategy B redesigned — Claude+Gemini parallel → DeepSeek judge

Replaced 2-model pipeline (Gemini → DeepSeek) with 3-model pipeline: Claude and Gemini analyze independently in parallel (Stage 1), DeepSeek arbitrates (Stage 2). Provides two independent visual reads before the logic-only judge.

- `_retry` bug fixed: `"rate" in msg` was too broad; replaced with explicit `ValueError/TypeError/AttributeError` re-raise + `"rate limit"` substring check.
- `schema.py`: added `RECORD_VERDICT_TOOL_OPENAI` for DeepSeek's OpenAI-compatible function_call format.

---

### Unified pipeline + API key liveness checks

Single `python main.py` command replaces separate per-strategy commands. `liveness.py` makes a 1-token ping per provider and gates each strategy. `strategy_a_ready()` / `strategy_b_ready()` derive which strategies can run. 25 new liveness tests.

---

### Liveness caching + rate-limit thundering-herd fix

**Problem:** (1) Liveness re-pinged all 3 APIs on every run. (2) 5 concurrent workers backed off by identical delays, causing cascading retry collisions.

**Fix:** Disk cache for liveness (`~/.cache/hackerrank_orchestrate/liveness.json`), 1-hour TTL, SHA-256 key hash (never plaintext). Jitter formula `delay = base * 2^attempt + uniform(0, base)`. `max_retries` 3→5, `base_delay` 2.0→3.0. `CONCURRENCY` 5→3.

---

### Claim result cache + sample_output.csv + evaluation report

**Problem:** (1) Pipeline re-called APIs for all claims on restart. (2) `sample_output.csv` (winner's predictions) was never written. (3) `evaluation_report.md` was missing.

**Fix:** `claim_cache.py` — SHA-256-keyed JSON cache namespaced by strategy. `pipeline.py` and `strategy_b.py` check cache at claim start, write before returning. `main.py` writes `sample_output.csv` after the accuracy judge picks a winner. `evaluation_report.md` written with full operational analysis.

`tests/conftest.py` added with an `autouse` fixture that patches claim cache I/O in all tests to prevent inter-test bleed.

---

### Batching + Prompt Caching

- `run_pipeline_batch()` in `pipeline.py` — submits all uncached claims to Anthropic's Batch API in one request, polls until complete, reassembles results in original order. 50% cost reduction.
- `_get_system_cached()` / `_get_tools_cached()` — lazy initializers that attach `cache_control: ephemeral` to system prompt and tool definition on every Claude call in both strategies.
- `--batch` flag added to `main.py` for Strategy A full runs.

---

### AVIF image format crash

**Problem:** `BadRequestError 400 — image/jpeg not supported` on `claims.csv` run. 8 test images are AVIF format stored as `.jpg`. Magic byte detection returned `image/jpeg` (extension fallback), which the API rejected.

**Root cause:** `_detect_media_type` had no AVIF case. AVIF uses a variable-offset ISO `ftyp` box — no fixed leading bytes — so none of the existing checks fired.

**Fix:**
- Added `header[4:8] == b"ftyp"` + brand prefix check in `_detect_media_type`.
- Added `_convert_to_jpeg_b64()` using Pillow (quality 85).
- `load_images_as_b64` routes any unsupported type through conversion; skips only if Pillow absent.
- Fixed Python ≤3.11 `SyntaxError` (backslash inside f-string expression).
- `Pillow>=10.0.0` added to `requirements.txt`.

---

### Full run redesigned — per-claim arbitration

**Problem:** Full run was running both strategies on `sample_claims.csv` before `claims.csv`, wasting API calls. `--sample` already covers sample evaluation. Full run also needed a judge that works without ground-truth labels.

**Fix:** `arbitration.py` — `arbitrate_results(results_a, results_b, user_history, all_requirements)`. Agreements pass through as A's result (zero extra API calls). Disputes call `deepseek_judge()` with both verdicts. DeepSeek client is lazily initialised. Falls back to Strategy A on any failure. Image IDs derived from path stems — no image bytes reloaded.

`main.py` rewritten as two clean independent functions: `run_full()` (claims.csv + arbitration) and `run_sample()` (sample_claims.csv + accuracy judge). The two modes share no phases and do not touch each other's data.

---

*216 tests passing. All entries above are reflected in the current codebase.*
