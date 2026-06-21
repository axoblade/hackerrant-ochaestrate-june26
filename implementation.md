# Implementation Journal

Append-only record of every significant decision, problem, and resolution.

---

## Format

```
### [TIMESTAMP] <Short title>
**Status:** done | in-progress | blocked
**Decision / Problem:** What happened.
**Root Cause (if problem):** Why it happened.
**Resolution:** What we did about it.
**Files affected:** list of files
```

---

## Current system state (as of 2026-06-20)

### Architecture

| Layer | Detail |
|---|---|
| Strategy A | Claude claude-sonnet-4-6, tool_use (`record_verdict`), all images inline, async pipeline, semaphore=3 |
| Strategy B | Claude (stage 1a) + Gemini 2.5 Flash (stage 1b) in parallel → DeepSeek Chat arbitrates (stage 2), async pipeline, semaphore=3 |
| Full run judge | Per-claim: A==B → use A; A≠B → DeepSeek arbitrates with both verdicts |
| Sample run judge | Accuracy vs ground-truth labels → winner's output becomes sample_output.csv |
| Prompt caching | `cache_control: ephemeral` on system prompt + tool definition for all Claude calls |
| Batch API | `run_pipeline_batch()` in pipeline.py; activated with `--batch` flag (Strategy A only) |
| Claim cache | SHA-256-keyed JSON at `~/.cache/hackerrank_orchestrate/claims.json`; namespaced by strategy |
| Liveness cache | SHA-256-keyed JSON at `~/.cache/hackerrank_orchestrate/liveness.json`; 1-hour TTL |
| Image conversion | AVIF/HEIC detected via `ftyp` magic box; converted to JPEG via Pillow before API submission |

### Outputs

| Command | Writes |
|---|---|
| `python main.py` | `output_a.csv`, `output_b.csv`, `output.csv` (arbitrated) |
| `python main.py --sample` | `sample_output_a.csv`, `sample_output_b.csv`, `sample_output.csv` (winner) |
| `python main.py --batch` | Same as full run but Strategy A uses Batch API |

### Test suite

| Runner | Count | Command |
|---|---|---|
| Python 3.11 (venv or Homebrew) | **216 tests, all passing** | `python3.11 -m pytest code/tests/ -v` |

Test files: `test_schema`, `test_prompts`, `test_prompts_b`, `test_utils`, `test_liveness`, `test_pipeline`, `test_batch_pipeline`, `test_strategy_b`, `test_claim_cache`, `test_arbitration`

### Solution checklist vs problem_statement.md

| Requirement | Status |
|---|---|
| Read `claims.csv`, produce `output.csv` | ✅ |
| 14 required output columns in exact order | ✅ |
| Extract damage claim from conversation (multilingual) | ✅ |
| Inspect submitted images | ✅ |
| Evidence sufficiency decision | ✅ |
| Issue type from allowed list | ✅ |
| Object part per allowed list | ✅ |
| Claim status (supported / contradicted / not_enough_information) | ✅ |
| Supporting image IDs | ✅ |
| Risk flags (image, mismatch, authenticity, history) | ✅ |
| Severity estimate | ✅ |
| Image-grounded justifications | ✅ |
| `evidence_requirements.csv` integrated | ✅ |
| `user_history.csv` integrated | ✅ |
| `evaluation/` folder with eval script | ✅ |
| `evaluation_report.md` | ✅ |
| At least two strategies compared | ✅ (Strategy A + Strategy B) |
| Deterministic where possible | ✅ |
| Secrets via env vars only | ✅ |
| Adversarial prompt injection handling | ✅ |

---

## Entries

### [2026-06-20T03:09 IST] Project kickoff and onboarding
**Status:** done
**Decision:** System design locked in — Claude claude-sonnet-4-6 with tool_use for structured output, async pipeline with semaphore-guarded concurrency, single API call per claim (all images inline).
**Files affected:** `plan.md`

---

### [2026-06-20T03:12 IST] Log file location changed to project root
**Status:** done
**Decision:** Log lives at `./log.txt` (project root) rather than `$HOME/hackerrank_orchestrate/log.txt`. AGENTS.md §9.1 documents this override.
**Files affected:** `AGENTS.md`, `log.txt`

---

### [2026-06-20T03:30 IST] All core modules created — 67 initial tests pass
**Status:** done
**Decision:** Built schema, prompts, utils, pipeline, main, evaluation/main plus 67 unit tests.
**Root Cause of test failure:** `test_guess_unknown_defaults_to_jpeg` used `.bmp`; Python 3.12 `mimetypes` recognises `.bmp` → `image/bmp`, so the fallback was never reached. Fixed by switching to `.xyz`.
**Files affected:** `code/schema.py`, `code/prompts.py`, `code/utils.py`, `code/pipeline.py`, `code/main.py`, `code/evaluation/main.py`, `code/tests/`

---

### [2026-06-20T04:00 IST] Five design issues fixed
**Status:** done

1. **MAX_TOKENS 1024 → 2048** — 10 free-text fields in the tool response can exceed 1024 tokens on verbose claims. Raised to 2048; negligible cost impact.

2. **`tool_choice` tightened** — Changed from `{"type": "any"}` to `{"type": "tool", "name": "record_verdict"}` to force exactly the named tool on every call.

3. **Order restoration hardened** — `run_pipeline` was keying results by `(user_id, image_paths)`, which would silently overwrite duplicate rows. Changed `analyze_claim_async` to return `(row_index, result)` and restore order by integer index.

4. **Multi-part claims** — Added Rule 8 to system prompt: pick the primary damaged part, reference both in `claim_status_justification`. Schema remains single-verdict by design.

5. **`requirements.txt` and `.env.example` added** — Required for reproducibility.

**Files affected:** `code/pipeline.py`, `code/prompts.py`, `code/requirements.txt`, `code/.env.example`

---

### [2026-06-20] Strategy B redesigned — Claude+Gemini parallel → DeepSeek judge
**Status:** done
**Decision:** Replaced 2-model pipeline (Gemini → DeepSeek) with 3-model pipeline: Claude and Gemini analyze independently in parallel (Stage 1), DeepSeek arbitrates between both verdicts (Stage 2). Provides two independent visual reads before the logic-only judge.
**Resolution:**
- `prompts_b.py` rewritten: `build_gemini_verdict_prompt`, `DEEPSEEK_JUDGE_SYSTEM`, `build_deepseek_user_message`.
- `strategy_b.py` rewritten: `claude_analyze`, `gemini_analyze`, updated `deepseek_judge`, `analyze_claim_sync_b`.
- `_retry` bug fixed: `"rate" in msg` matched unrelated strings; replaced with explicit `ValueError/TypeError/AttributeError` re-raise + `"rate limit"` substring check.
- `schema.py`: added `RECORD_VERDICT_TOOL_OPENAI` for DeepSeek's OpenAI-compatible function_call format.
**Files affected:** `plan.md`, `prompts_b.py`, `strategy_b.py`, `schema.py`, `tests/test_strategy_b.py`, `tests/test_prompts_b.py`

---

### [2026-06-20] Unified pipeline + API key liveness checks
**Status:** done
**Decision:** Single `python main.py` command runs both strategies + judge instead of separate per-strategy commands. Liveness checks gate each strategy before API calls are made.
**Resolution:**
- `liveness.py` (new): 1-token ping per provider, `strategy_a_ready()` / `strategy_b_ready()` helpers.
- `main.py` rewritten as 5-phase unified pipeline (later replaced — see full-run redesign entry).
- `tests/test_liveness.py` (new): 25 tests.
**Files affected:** `liveness.py`, `main.py`, `tests/test_liveness.py`

---

### [2026-06-20] Liveness caching + rate-limit thundering-herd fix
**Status:** done
**Problem:** (1) Liveness checks re-pinged all 3 APIs on every run. (2) CONCURRENCY=5 workers all backed off by the same delay, causing cascading retry collisions.
**Root Cause:** (1) No cache in `liveness.py`. (2) Deterministic backoff — no jitter.
**Resolution:**
- `liveness.py`: Disk cache at `~/.cache/hackerrank_orchestrate/liveness.json`, 1-hour TTL, SHA-256 key hash (never plaintext). `✅ (cached)` printed on hit; failed checks never cached.
- `utils.py` + `strategy_b.py`: Jitter formula `delay = base * 2^attempt + uniform(0, base)`. `max_retries` 3→5, `base_delay` 2.0→3.0. `CONCURRENCY` 5→3 in both pipelines.
- `tests/test_liveness.py`: 14 new cache tests added (total 39).
**Files affected:** `liveness.py`, `utils.py`, `pipeline.py`, `strategy_b.py`, `tests/test_liveness.py`

---

### [2026-06-20] Claim result cache + sample_output.csv + evaluation report
**Status:** done
**Problem:** (1) Pipeline re-called APIs for all claims on restart. (2) `sample_output.csv` (winner's sample predictions) was never written. (3) `evaluation_report.md` was missing.
**Resolution:**
- `claim_cache.py` (new): SHA-256-keyed JSON cache namespaced by strategy (`"a"` / `"b"`). `get_cached_claim` / `set_cached_claim` / `cache_size`. All I/O non-fatal.
- `pipeline.py`, `strategy_b.py`: cache check at start of each claim; cache write before return.
- `main.py`: Phase 3 saves `_run_strategy` return values; Phase 4 writes `sample_output.csv` = winner's predictions.
- `evaluation/evaluation_report.md` (new): model calls, token estimates, cost (<$1/strategy for 44 claims), latency, rate limits, retry strategy, caching layers.
- `tests/test_claim_cache.py` (new): 14 tests.
- `tests/conftest.py` (new): `autouse` fixture patching claim cache I/O in all tests to prevent bleed between test cases.
**Files affected:** `claim_cache.py`, `pipeline.py`, `strategy_b.py`, `main.py`, `evaluation/evaluation_report.md`, `tests/test_claim_cache.py`, `tests/conftest.py`

---

### [2026-06-20] Batching + Prompt Caching
**Status:** done
**Decision:** Anthropic Batch API (50% cost reduction) and prompt caching (`cache_control: ephemeral`) added.
**Resolution:**
- `pipeline.py`: `run_pipeline_batch()` — cache-first, builds batch requests, polls until `processing_status == "ended"`, reassembles results in original order. `_get_system_cached()` / `_get_tools_cached()` lazy initializers attach `cache_control: ephemeral` to system prompt and tool.
- `strategy_b.py`: `claude_analyze()` updated to use same prompt-caching list form for system + tool.
- `main.py`: `--batch` flag routes Strategy A in full run through `run_pipeline_batch()`.
- `evaluation/evaluation_report.md`: §7 updated — both features now listed as implemented.
- `tests/test_batch_pipeline.py` (new): 19 tests.
**Files affected:** `pipeline.py`, `strategy_b.py`, `main.py`, `evaluation/evaluation_report.md`, `tests/test_batch_pipeline.py`

---

### [2026-06-20] AVIF image format crash
**Status:** done
**Problem:** `BadRequestError 400 — image/jpeg not supported` on `claims.csv` run. 8 test images are AVIF format stored as `.jpg`.
**Root Cause:** `_detect_media_type` matched only JPEG/PNG/WebP/GIF. AVIF uses a variable-offset ISO `ftyp` box — no fixed leading bytes — so detection fell through to extension-guessing and returned `image/jpeg` for files that aren't JPEG.
**Resolution:**
- `_detect_media_type`: added AVIF/HEIC/HEIF detection via `header[4:8] == b"ftyp"` + brand prefix check.
- `_convert_to_jpeg_b64()`: converts unsupported formats to JPEG via Pillow (quality 85); returns `None` if Pillow absent.
- `load_images_as_b64`: routes any type not in `_ANTHROPIC_SUPPORTED` through conversion; skips only if conversion returns `None`.
- Fixed Python ≤3.11 `SyntaxError` (backslash inside f-string).
- `requirements.txt`: added `Pillow>=10.0.0`.
**Files affected:** `utils.py`, `requirements.txt`

---

### [2026-06-20] Full run redesigned — per-claim arbitration
**Status:** done
**Problem:** Full run was wasting API calls running both strategies on `sample_claims.csv` before `claims.csv`. The `--sample` flag already covers sample evaluation. Full run also needed a judge that works without ground-truth labels.
**Resolution:**
- `arbitration.py` (new): `arbitrate_results(results_a, results_b, user_history, all_requirements)` — agrees pass through as A's result; disputes call `deepseek_judge()` from `strategy_b.py`. DeepSeek client is lazily initialised (zero extra calls if all agree). Falls back to A on any failure. Image IDs derived from path stems — no image bytes reloaded.
- `main.py` rewritten into two clean functions:
  - `run_full()`: liveness → load data → Strategy A on `claims.csv` → Strategy B on `claims.csv` → arbitrate → `output.csv`. Writes `output_a.csv` and `output_b.csv` as reference.
  - `run_sample()`: liveness → load data → Strategy A + B on `sample_claims.csv` → accuracy judge vs ground truth → `sample_output.csv`. Writes `sample_output_a.csv` and `sample_output_b.csv` as reference.
  - The two modes share no phases and do not touch each other's data.
- `tests/test_arbitration.py` (new): 13 tests.
- Total: **216 tests, all passing**.
**Files affected:** `arbitration.py`, `main.py`, `tests/test_arbitration.py`

---

### [2026-06-20] .gitignore added
**Status:** done
**Decision:** No `.gitignore` existed. Added one covering: `.env` / secrets, `__pycache__` / `.pyc`, `.venv`, `.pytest_cache`, generated output CSVs (`output*.csv`, `sample_output*.csv`), liveness/claim cache directory, `.DS_Store`, `.idea`, `.vscode`, `.claude`.
**Files affected:** `.gitignore`

---

### [2026-06-20T01:10 UTC] code/README.md created
**Status:** done
**Decision:** Generated the final README for the `code/` folder combining plan, instructions, and implementation journal.
**Files affected:** `code/README.md`
