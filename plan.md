# Plan: Multi-Modal Evidence Review System

## What We Are Building

A fully automated damage-claim verification pipeline. Given a damage claim conversation, one or more submitted images, the user's claim history, and a set of evidence requirements, the system decides — per claim — whether the images support, contradict, or do not provide enough information to evaluate the claim.

Inputs: `dataset/claims.csv`. Outputs: `output.csv` (14 structured fields).
Evaluated on `dataset/sample_claims.csv` (labeled ground truth) using two independent strategies compared head-to-head.

---

## Two-Strategy Design

### Strategy A — Claude claude-sonnet-4-6 (End-to-End)

**Model:** `claude-sonnet-4-6`

**Architecture:** Single API call per claim. Claude receives all images, conversation, user history, and evidence requirements simultaneously. Outputs via `tool_use` to guarantee schema compliance.

**Why:**
- Best-in-class multilingual comprehension (EN, HI, ES, ZH)
- Native tool_use enforcement — no output parsing failures
- Single call = lowest latency and fewest failure modes
- Strong adversarial instruction resistance

**Call pattern:** 1 API call per claim

---

### Strategy B — Claude + Gemini (parallel) → DeepSeek (judge)

**Models:** `claude-sonnet-4-6` + `gemini-2.5-flash` + `deepseek-chat`

**Architecture:** Two-stage pipeline per claim.

```
Stage 1 (parallel) — two independent vision models:
  ┌──────────────────────────────────┐  ┌──────────────────────────────────┐
  │  Claude (Anthropic)              │  │  Gemini 2.5 Flash (Google)       │
  │  images + conversation           │  │  images + conversation           │
  │  → verdict_a (tool_use JSON)     │  │  → verdict_b (JSON schema)       │
  └──────────────────────────────────┘  └──────────────────────────────────┘

Stage 2 — DeepSeek arbitrates:
  Input : verdict_a + verdict_b + claim context (no images)
  Output: final verdict (function_call JSON)
```

**Why:**
- Two independent visual reads with no cross-contamination
- If both agree, confidence is high; if they disagree, DeepSeek has the divergence signal
- Parallel Stage 1 keeps wall-clock close to a single-model call
- A prompt injection that fools one model is unlikely to fool both; DeepSeek can detect suspicious divergence

**Call pattern:** 3 API calls per claim (Claude + Gemini in parallel, then DeepSeek)

**Structured output:**
- Claude: Anthropic `tool_use` → `record_verdict`
- Gemini: JSON schema mode → parsed verdict
- DeepSeek: OpenAI `function_call` → `record_verdict`

---

## Modes of Operation

### `python main.py` — Full run

```
Phase 1  Liveness checks (all 3 API keys, 1-hour cache)
Phase 2  Load user_history.csv + evidence_requirements.csv
Phase 3  Strategy A on claims.csv  → output_a.csv
         Strategy B on claims.csv  → output_b.csv
         (Claude calls in B hit the claim cache from A — only Gemini + DeepSeek are new calls)
Phase 4  Per-claim arbitration:
           A.claim_status == B.claim_status → use A's result
           A ≠ B → DeepSeek receives both verdicts → final answer
         → output.csv  (arbitrated, one row per claim)
```

### `python main.py --sample` — Sample eval

```
Phase 1  Liveness checks
Phase 2  Load shared data
Phase 3  Strategy A on sample_claims.csv  → sample_output_a.csv
         Strategy B on sample_claims.csv  → sample_output_b.csv
Phase 4  Accuracy judge vs ground-truth labels
         → winner's predictions → sample_output.csv
```

### `python main.py --batch` — Full run with Batch API

Same as full run but Strategy A uses Anthropic's Batch API (50% cost reduction, asynchronous polling).

---

## Full Run — Arbitration Logic

The full run has no ground-truth labels for `claims.csv`, so the judge cannot use accuracy scoring. Instead:

| Situation | Action |
|---|---|
| A.claim_status == B.claim_status | Use A's result (zero extra API calls) |
| A ≠ B | DeepSeek receives both full verdicts + claim context → returns final verdict |
| DeepSeek fails or returns None | Fall back to A's result |
| DeepSeek verdict fails schema validation | Fall back to A's result |

DeepSeek client is initialised lazily — if all claims agree, no third API call is made.
Image IDs for DeepSeek are derived from path stems (no image bytes reloaded).

---

## Architecture

```
dataset/claims.csv
       │
       ├─────────────────────────────────────┐
       │  Strategy A                          │  Strategy B
       ▼                                      ▼
 pipeline.py                          strategy_b.py
 (Claude end-to-end)                  (Claude + Gemini ∥ → DeepSeek)
       │                                      │
       │  Claude vision + tool_use   Stage 1 parallel:
       │                             ├── Claude vision + tool_use
       │                             └── Gemini vision + JSON schema
       │                                      │
       │                             Stage 2:
       │                             └── DeepSeek function_call
       │                                      │
       ├──────────── output_a.csv    output_b.csv ──────────────┤
       │                                      │
       └───────────────── arbitration.py ─────┘
                          (agree → A; disagree → DeepSeek)
                                    │
                               output.csv
```

---

## File Layout

```
code/
├── main.py               Entry point. run_full() + run_sample() modes.
├── pipeline.py           Strategy A: async pipeline + Batch API variant.
├── strategy_b.py         Strategy B: Claude+Gemini parallel → DeepSeek.
├── arbitration.py        Per-claim arbitration between A and B results.
├── claim_cache.py        SHA-256-keyed claim result cache (per strategy).
├── liveness.py           API key liveness checks with 1-hour disk cache.
├── prompts.py            Strategy A: system prompt + message builder.
├── prompts_b.py          Strategy B: Gemini + DeepSeek prompt builders.
├── schema.py             Anthropic tool def + OpenAI tool def + validator.
├── utils.py              Image loading (AVIF→JPEG), CSV helpers, retry.
├── requirements.txt      anthropic, google-genai, openai, python-dotenv, Pillow.
├── .env.example          Template for all three API keys.
├── evaluation/
│   ├── main.py           Per-field metrics, single + comparison reports.
│   └── evaluation_report.md  Operational analysis (model calls, cost, latency).
└── tests/                216 tests, all passing (python3.11 -m pytest code/tests/ -v)
    ├── conftest.py            autouse fixture: disables claim cache I/O in all tests
    ├── test_schema.py
    ├── test_prompts.py
    ├── test_prompts_b.py
    ├── test_utils.py
    ├── test_liveness.py
    ├── test_pipeline.py
    ├── test_batch_pipeline.py
    ├── test_strategy_b.py
    ├── test_claim_cache.py
    └── test_arbitration.py
```

---

## Caching Layers

| Layer | Key | TTL | Location |
|---|---|---|---|
| Liveness | SHA-256(api_key) per provider | 1 hour | `~/.cache/hackerrank_orchestrate/liveness.json` |
| Claim result | SHA-256(user_id\|image_paths\|user_claim\|claim_object) per strategy | indefinite | `~/.cache/hackerrank_orchestrate/claims.json` |
| Prompt cache | system prompt + tool def (Anthropic `cache_control: ephemeral`) | per session | Anthropic server-side |

On a full re-run after a prior run: Strategy A makes 0 Claude calls (all cached). Strategy B makes 0 Claude calls + 44 Gemini + up to 44 DeepSeek (disputes only).

---

## Prompt Design

### Strategy A — Claude

**System prompt:** reviewer role, all allowed enum values, evidence requirements table for the object type, prompt injection block (Rule 2), multi-part claim handling (Rule 8: pick primary part), severity calibration guide.

**Per-claim user message:** conversation transcript (verbatim, multilingual), user history row, applicable evidence rules, all images inline as base64 each labelled with its ID.

### Strategy B — Claude (Stage 1)

Identical structure to Strategy A. Produces a complete structured verdict independently.

### Strategy B — Gemini (Stage 1)

JSON schema mode. Receives images + conversation. Returns verdict dict without seeing Claude's result.

### Strategy B — DeepSeek (Stage 2)

**System:** arbitration role — reason about two independent vision model verdicts, output one final `record_verdict` call.

**User message:** Claude's full verdict JSON, Gemini's full verdict JSON, conversation, user history, evidence requirements. No images (DeepSeek is text-only).

---

## Image Handling

All images are loaded from disk and base64-encoded before API submission. Format is detected from magic bytes, not file extension (dataset contains misnamed files):

| Detected format | Action |
|---|---|
| JPEG, PNG, WebP, GIF | Sent as-is with correct `media_type` |
| AVIF, HEIC, HEIF | Converted to JPEG via Pillow (quality 85) |
| Unreadable / other | Skipped with a warning; claim proceeds without that image |

8 test images in `dataset/images/test/` are AVIF stored as `.jpg`.

---

## Adversarial Input Handling

Several claims embed instructions designed to manipulate the verdict (cases 008, 036, 040, 048, 055). Both strategies flag these as `text_instruction_present` and ignore the instruction. Strategy B has a second protection layer: Claude and Gemini analyze independently, so a successful injection against one model appears as a suspicious outlier when DeepSeek compares the two diverging verdicts.

---

## Risk Flag Logic

| Flag | Trigger |
|---|---|
| `text_instruction_present` | Text in image or claim attempts to direct the verdict |
| `user_history_risk` | `history_flags` in user_history.csv contains `user_history_risk` |
| `manual_review_required` | `history_flags` contains `manual_review_required` |
| `blurry_image` | VLM judges image too unclear to assess |
| `wrong_object` | Image shows a different object than claimed |
| `claim_mismatch` | Visible damage does not match the claimed part/type |
| `damage_not_visible` | Claimed part not visible or damage cannot be seen |
| `wrong_angle` | Image angle does not allow assessment of the claimed part |
| `cropped_or_obstructed` | Image is cropped or partially obstructed |
| `low_light_or_glare` | Poor lighting conditions |
| `possible_manipulation` | Image shows signs of digital manipulation |
| `non_original_image` | Image appears to be a screenshot or copy |

---

## Cost & Latency (Revised)

Pricing: Claude claude-sonnet-4-6 $3.00/M in, $15.00/M out; Gemini 2.5 Flash $0.075/M in, $0.30/M out; DeepSeek Chat $0.14/M in, $0.28/M out.

### Strategy A — 44 claims (full test, no cache)

| | Tokens | Cost |
|---|---|---|
| Input (text + ~1.7 imgs/claim avg) | ~166k | $0.50 |
| Output | ~20k | $0.30 |
| **Total** | | **~$0.80** |

With `--batch`: ~$0.40 (50% reduction).
With prompt caching active: system prompt + tool def (~2,200 tokens) cached after first call → ~90% cost reduction on those tokens for all subsequent calls.

### Strategy B — 44 claims (full test, no cache)

| Component | Cost |
|---|---|
| Claude (same as Strategy A) | ~$0.80 |
| Gemini (~114k in + 15k out) | ~$0.01 |
| DeepSeek (~79k in + 20k out) | ~$0.02 |
| **Total** | **~$0.83** |

### Full run — with warm claim cache (typical re-run)

- Strategy A: 0 Claude calls → $0
- Strategy B: 0 Claude calls, 44 Gemini + N DeepSeek (N = number of disputes) → ~$0.01–0.03
- Arbitration DeepSeek calls: only on disputed claims

### Concurrency and rate limits

`CONCURRENCY = 3` (semaphore) in both pipelines. At ~4s per call average, this yields ~45 RPM — just under the Anthropic Tier 1 cap of 50 RPM.

---

## Build Status

| # | Task | Status |
|---|---|---|
| 1 | schema.py + tool definitions | ✅ done |
| 2 | prompts.py + Strategy A message builder | ✅ done |
| 3 | utils.py + image loading + CSV helpers + AVIF conversion | ✅ done |
| 4 | pipeline.py + Strategy A async pipeline + Batch API | ✅ done |
| 5 | liveness.py + disk cache | ✅ done |
| 6 | claim_cache.py | ✅ done |
| 7 | prompts_b.py | ✅ done |
| 8 | strategy_b.py + 3-model pipeline | ✅ done |
| 9 | arbitration.py + per-claim judge | ✅ done |
| 10 | main.py — run_full() + run_sample() | ✅ done |
| 11 | evaluation/main.py + evaluation_report.md | ✅ done |
| 12 | 216 unit tests passing | ✅ done |
| 13 | .gitignore | ✅ done |
| 14 | Run --sample, review accuracy, submit | ⬜ pending |
| 15 | Final README + submission zip | ⬜ pending |
