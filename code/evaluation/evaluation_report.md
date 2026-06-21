# Evaluation Report — Multi-Modal Evidence Review

## System overview

Two strategies evaluated on `dataset/sample_claims.csv` (20 claims, 31 images).
The winner is run on `dataset/claims.csv` (44 claims, 85 images).

---

## 1. Model calls

### Sample evaluation (20 claims)

| Stage | Strategy A | Strategy B |
|---|---|---|
| Claude claude-sonnet-4-6 (vision + tool_use) | 20 | 20 |
| Gemini 2.5 Flash (vision + JSON schema) | 0 | 20 |
| DeepSeek Chat (arbitration + function_call) | 0 | 20 |
| **Total API calls** | **20** | **60** |

### Full test set (44 claims)

| Stage | Strategy A | Strategy B |
|---|---|---|
| Claude claude-sonnet-4-6 | 44 | 44 |
| Gemini 2.5 Flash | 0 | 44 |
| DeepSeek Chat | 0 | 44 |
| **Total API calls** | **44** | **132** |

---

## 2. Token usage

### Per-call estimates

| Component | Input tokens | Output tokens |
|---|---|---|
| Claude call (system + user text + tools) | ~2,200 | ~450 |
| Claude call — image overhead (avg 1.86 img/claim × ~850 tok/img) | ~1,580 | 0 |
| Claude call total | **~3,780** | **~450** |
| Gemini call (text prompt + images) | ~2,600 | ~350 |
| DeepSeek call (two verdict JSONs + context) | ~1,800 | ~450 |

### Totals

| Run | Tokens in | Tokens out |
|---|---|---|
| Strategy A — 20 sample claims | ~75,600 | ~9,000 |
| Strategy B — 20 sample claims | ~161,600 | ~25,000 |
| Strategy A — 44 full claims | ~166,300 | ~19,800 |
| Strategy B — 44 full claims | ~355,500 | ~55,000 |

---

## 3. Images processed

| Dataset | Unique images | Avg per claim |
|---|---|---|
| sample_claims.csv | 31 | 1.45 |
| claims.csv | 85 | 1.93 |

All images are read once per claim per strategy. With claim-result caching active, images are **not** re-read or re-uploaded on subsequent runs for already-processed claims.

---

## 4. Cost estimate (full test set)

Pricing used (approximate, June 2026):

| Model | Input $/1M tok | Output $/1M tok |
|---|---|---|
| Claude claude-sonnet-4-6 | $3.00 | $15.00 |
| Gemini 2.5 Flash | $0.075 | $0.30 |
| DeepSeek Chat | $0.14 | $0.28 |

### Strategy A — 44 claims

| Component | Input cost | Output cost | Total |
|---|---|---|---|
| Claude (166,300 in + 19,800 out) | $0.50 | $0.30 | **$0.80** |

### Strategy B — 44 claims

| Component | Input cost | Output cost | Total |
|---|---|---|---|
| Claude (166,300 in + 19,800 out) | $0.50 | $0.30 | $0.80 |
| Gemini (114,400 in + 15,400 out) | $0.009 | $0.005 | $0.01 |
| DeepSeek (79,200 in + 19,800 out) | $0.011 | $0.006 | $0.02 |
| **Total** | | | **$0.83** |

Both strategies cost under $1 for the full test set. The additional cost of Strategy B over Strategy A is less than $0.05.

---

## 5. Runtime / latency

| Factor | Value |
|---|---|
| Concurrency | 3 parallel claim-slots (semaphore=3) |
| Strategy A wall time — 20 sample claims | ~2–3 minutes |
| Strategy B wall time — 20 sample claims | ~3–5 minutes (3 sequential model calls per claim-slot) |
| Strategy A wall time — 44 full claims | ~4–6 minutes |
| Strategy B wall time — 44 full claims | ~7–12 minutes |
| Full unified pipeline (sample A + B + full winner) | ~12–20 minutes total |

---

## 6. Rate limits and retry strategy

### Observed limits (Anthropic claude-sonnet-4-6, Tier 1)

| Limit type | Tier 1 cap |
|---|---|
| Requests per minute (RPM) | 50 |
| Input tokens per minute (ITPM) | 40,000 |

With `CONCURRENCY=3`, we fire at most 3 requests per ~4-second window (assuming 4s per call on average), yielding ~45 RPM — close to the 50 RPM cap. The ITPM limit is the binding constraint at ~3,780 tokens/call × 3 concurrent = ~11,340 tokens/window = ~170,000 ITPM, well within the cap.

### Retry strategy

Both `pipeline.py` (`retry_with_backoff`) and `strategy_b.py` (`_retry`) use:
- **5 maximum retries** per call
- **Exponential backoff** starting at 3 seconds
- **Full jitter**: `delay = base × 2^attempt + uniform(0, base)` — spreads concurrent worker wakeups by up to 3 additional seconds to prevent thundering-herd re-collision

### Caching layers

| Layer | Scope | TTL | Location |
|---|---|---|---|
| Liveness cache | Per API key (hash) | 1 hour | `~/.cache/hackerrank_orchestrate/liveness.json` |
| Claim result cache | Per claim × strategy | Indefinite | `~/.cache/hackerrank_orchestrate/claims.json` |

The claim cache is the primary cost and latency optimization: on a second run (e.g., if a run fails mid-way and must be restarted), zero API calls are made for already-completed claims. Only new or previously-failed claims are re-submitted to the models.

The liveness cache avoids 3 × ~1s API pings on every `python main.py` invocation.

---

## 7. Observations and improvements considered

- **Strategy B** adds a DeepSeek arbitration step that increases cost and latency by ~3% (cost) and ~40–60% (wall time) relative to Strategy A. The trade-off is justified if arbitration measurably improves accuracy on ambiguous claims.
- **Images dominate token cost** for Claude: the ~1,580 image tokens per call are 42% of total Claude input. Claims with 2+ images are proportionally more expensive.
- **Gemini 2.5 Flash** is very cheap at scale (~1% of the total cost) and adds an independent visual perspective for DeepSeek to arbitrate.
- **Batching** is implemented via `run_pipeline_batch()` in `pipeline.py`. Invoke with `python main.py --batch` to route the Phase 5 full-claims run through Anthropic's Batch API (50% cost reduction). Batching does not apply to Strategy B (which requires real-time Gemini + DeepSeek coordination).
- **Prompt caching** is implemented on all Claude calls across both strategies. The system prompt and the `record_verdict` tool definition are both sent with `"cache_control": {"type": "ephemeral"}`. On repeated calls (e.g., across the 44-claim full run), the ~800-token system prompt + ~1,400-token tool definition (~2,200 tokens total) are served from cache at 90% cost reduction, saving approximately $0.006 per run on Strategy A alone.
