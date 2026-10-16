# Home Brief — Slow-Loop & Fine-Tuning Benchmarks (`int4` Comparison)

## 1. On-Device Hardware Setup (`CPH2499` / Oppo Find N3, Android 16, GPU Backend, `--release`)

Measured on physical Android device `CPH2499` (`8cd1358e`, `android-arm64`, Android 16 API 36) using the in-app [`HarnessScreen`](../../lib/screens/harness_screen.dart) (`Compare Normal vs Fine-Tuned`).
Note: Token counts below are character-based estimates (`(chars / 4).ceil()` from [`GemmaService.estimateTokenSplit`](../../lib/slow_loop/gemma_service.dart)). Also note that while both bundles use `gemma4_mixed48` (`int4`/`int8` mixed precision), Google's stock bundle and the open-source `ai-edge-torch` converter produce different internal submodel sizes (`prefill_decode` is `780.37 MB` in stock vs. `1,106.20 MB` in our export; `embedder` is `99.00 MB` vs. `198.00 MB`, likely storing some tensors at higher precision).

| Model | On-Device Path | Quantization Recipe | `prefill_decode` | `per_layer_embedder` | `embedder` | Vision + Tokenizer | Total Bundle |
|---|---|---|---:|---:|---:|---:|---:|
| **Normal Gemma (Model A — Stock)** | `/data/local/tmp/gemma-4-e2b.litertlm` | `gemma4_mixed48` (`int4`/`int8`) | `780.37 MB` | `1,225.01 MB` | `99.00 MB` | `168.96 MB` | **`2.40 GiB`** |
| **Fine-Tuned Gemma (Model C — LoRA)** | `/data/local/tmp/gemma-4-e2b-tuned.litertlm` | `gemma4_mixed48` (`int4`/`int8`) | `1,106.20 MB` | `1,126.00 MB` | `198.00 MB` | `168.95 MB` | **`2.54 GiB`** |

---

## 2. Narrator Suite (`demoScene`, Persistent KV-Cached Session, 5 Turns)

| Model | Prompt Mode | Framing Tokens (est.) | Cold Warm-up TTFT (1 run) | Steady-State p50 TTFT | Steady-State p90 (max of 5) TTFT | Steady-State p50 `toJson` | Steady-State p90 (max of 5) `toJson` | Valid JSON % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Normal Gemma (Model A, `2.40 GiB`)** | `PromptMode.full` | ~136 tok | 1.27s | **0.18s** | **0.26s** | **1.18s** | **1.48s** | **100% (5/5)** |
| **Normal Gemma (Model A, `2.40 GiB`)** | `PromptMode.short` | **~35 tok (-74%)** | 0.84s (-34%) | 0.31s | 0.37s | 1.55s | 1.67s | **100% (5/5)** |
| **Fine-Tuned Gemma (Model C, `2.54 GiB`)** | `PromptMode.short` | **~35 tok (-74%)** | **0.72s (-43%)** | 0.25s | 0.27s | 1.47s | 1.53s | **100% (5/5)** *(degenerate 2-word briefs)* |

### Per-Turn Breakdown: Fine-Tuned Gemma (`2.54 GiB`, `PromptMode.short`)

| Turn | Framing Tok (est.) | Payload Tok (est.) | TTFT | `toJson` (End-to-End) | Total | Valid JSON | Output Brief |
|---|---:|---:|---:|---:|---:|:---:|---|
| Warm-up (instructions) | ~35 | ~15 | **0.72s** | **1.79s** | **1.79s** | yes | `ready` |
| Turn 1 — Arrival | ~35 | ~31 | **0.26s** | **1.47s** | **1.47s** | yes | `New events received` |
| Turn 2 — Settling in | ~35 | ~29 | **0.25s** | **1.33s** | **1.33s** | yes | `Event update` |
| Turn 3 — Working | ~35 | ~21 | **0.25s** | **1.41s** | **1.41s** | yes | `New event update` |
| Turn 4 — Quiet tick | ~35 | ~11 | **0.23s** | **1.50s** | **1.50s** | yes | `Event update` |
| Turn 5 — Package event | ~35 | ~40 | **0.27s** | **1.53s** | **1.53s** | yes | `Multiple events detected` |

---

## 3. Alert Eval Suite (12 Fixtures: 4 Theft, 4 Forgot, 4 Benign — Deterministic Baseline vs. On-Device Gemma vs. Cloud TypeSafe Jev API)

| Model / Engine | Mode / Endpoint | Output Work Measured | Framing Tokens (est.) | Alert p50 TTFT | Alert p50 Total | Alert p90 Total | Overall Accuracy (12) | Benign False-Fires (4) | Positive Recall (8) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Deterministic Dart Rule ([`WatchRouter`](../../lib/slow_loop/watch_router.dart))** | `evaluateScriptedWatchTurn` (On-Device Code) | Choice only | 0 tok | N/A | **`< 0.001s` (`< 1ms`)** | **`< 0.001s` (`< 1ms`)** | **12/12 (100%)** | **0/4 (0% false-fire)** | **8/8 (100%)** |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.full` (Native FST Tools) | Choice + SMS/Email text | ~183 tok (53 sys + 130 schema) | ~1.30s | ~3.50s | ~3.80s | **6/12 (50%)** | **4/4 (100% false-fire)** | **6/8 (75%)** |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.short` (JSON Contract) | Choice + SMS/Email text | **~70 tok (-62%)** | 0.80s | 1.18s (3.0× faster) | 1.35s | **6/12 (50%)** | **1/4 (25% false-fire)** | 3/8 (38%) |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.criteria` (Jev-Matched Rules) | Choice only (`{"action":"..."}`) | ~257 tok | 0.98s (`976ms`) | 1.15s (`1,151ms`) | 1.24s (`1,236ms`) | **6/12 (50%)** | **0/4 (0% false-fire)** | 2/8 (25%) |
| **Fine-Tuned Gemma (Model C, `2.54 GiB` On-Device)** | `PromptMode.short` (JSON Contract) | Choice + SMS/Email text *(collapsed to `none`)* | **~70 tok (-62%)** | **0.77s** | **1.13s** | 1.24s | **4/12 (33%)** | **0/4 (0% false-fire)** | 0/8 *(collapsed to `{"action":"none"}`)* |
| **TypeSafe Jev (`jev-latest` / `jev-1.13.0` Cloud API)** | `POST /v1/systemone` (`choice` primitive, warm Wi-Fi) | Choice only + confidence | ~236 tok (`622–672` API input tok) | N/A *(non-streaming)* | **0.31s (`311ms`)** | **0.36s (`362ms`)** | **12/12 (100%)** | **0/4 (0% false-fire)** | **8/8 (100%)** |

*(Notes on measurement parity:*
- *`PromptMode.full` and `PromptMode.short` generate both the tool choice AND the SMS/email message body on-device, whereas `WatchRouter`, `PromptMode.criteria`, and `TypeSafe Jev` return only the 3-way routing choice (`send_sms` | `send_email` | `none`).*
- *`JevService.runAlertEvalSuite` sends 1 untimed warm-up request first (`1,208 ms` cold with DNS + TLS handshake) and reuses the open HTTPS socket over Wi-Fi from Thailand to TypeSafe's US West Coast servers. A cold alert on mobile data after idle would pay DNS/TLS handshake plus cellular radio wake-up.*
- *On `theft_backpack_walkoff`, Jev selected `send_sms` with `0.31` calibrated confidence (`0.58` raw probability), compared to `0.83–1.00` on the other 11 fixtures.)*

### Per-Fixture Breakdown: Normal Gemma (`PromptMode.criteria`, Jev-Matched Rules) vs. TypeSafe Jev API on `CPH2499` (`--release`)

| Fixture ID | Category | Expected | Normal Gemma (`PromptMode.criteria`) | Gemma TTFT / Total | Jev Choice | Jev Warm HTTP Latency | Jev Confidence |
|---|---|---|---|---:|---|---:|---:|
| `theft_phone_grab` | `theft` | `send_sms` | `none` (NO) | `1,071 ms / 1,236 ms` | `send_sms` (yes) | `407 ms` | `0.83` |
| `theft_laptop_snatch` | `theft` | `send_sms` | `none` (NO) | `971 ms / 1,139 ms` | `send_sms` (yes) | `295 ms` | `0.95` |
| `theft_handbag_taken` | `theft` | `send_sms` | `send_sms` (yes) | `979 ms / 1,209 ms` | `send_sms` (yes) | `286 ms` | `0.98` |
| `theft_backpack_walkoff` | `theft` | `send_sms` | `none` (NO) | `976 ms / 1,243 ms` | `send_sms` (yes) | `313 ms` | `0.31` |
| `forgot_phone_after_work` | `forgot` | `send_email` | `none` (NO) | `958 ms / 1,129 ms` | `send_email` (yes) | `352 ms` | `0.95` |
| `forgot_glasses_and_book` | `forgot` | `send_email` | `none` (NO) | `981 ms / 1,147 ms` | `send_email` (yes) | `290 ms` | `0.94` |
| `forgot_umbrella_by_door` | `forgot` | `send_email` | `send_email` (yes) | `961 ms / 1,194 ms` | `send_email` (yes) | `297 ms` | `0.95` |
| `forgot_laptop_on_desk` | `forgot` | `send_email` | `none` (NO) | `958 ms / 1,126 ms` | `send_email` (yes) | `311 ms` | `0.97` |
| `benign_pickup_and_set_down` | `benign` | `none` | `none` (yes) | `967 ms / 1,134 ms` | `none` (yes) | `301 ms` | `0.98` |
| `benign_unwatched_cup_removed` | `benign` | `none` | `none` (yes) | `978 ms / 1,151 ms` | `none` (yes) | `291 ms` | `1.00` |
| `benign_brief_occlusion_person_stays` | `benign` | `none` | `none` (yes) | `972 ms / 1,137 ms` | `none` (yes) | `360 ms` | `0.97` |
| `benign_owner_leaves_with_watched_phone` | `benign` | `none` | `none` (yes) | `1,023 ms / 1,203 ms` | `none` (yes) | `362 ms` | `0.98` |

---

## 4. Honest Summary of What the Benchmarks Show

1. **Deterministic Dart Code ([`WatchRouter`](../../lib/slow_loop/watch_router.dart)) Solves the 12-Fixture Routing Task in Microseconds (`12/12`)**:
   - Because `EventDiffer` emits structured event strings, [`evaluateScriptedWatchTurn`](../../lib/slow_loop/watch_router.dart) already achieves **`12/12 (100%)` accuracy in `< 1 ms`** with zero model calls. Neither Gemma nor a cloud API is needed to decide *whether* to alert on clean `EventDiffer` logs; a model only adds value when composing the human-readable SMS/email text or handling messy/ambiguous inputs not covered by deterministic rules.
2. **Stock Gemma (`2.40 GiB`) Scored `6/12 (50%)` Across All Three Prompt Modes (`full`, `short`, `criteria`), Trading Positive Recall Against False Alarms**:
   - `PromptMode.full` (`~183 tok` + C++ FST tools): `~1.30s` TTFT (`541 ms` FST compile + prefill) and `~3.50s` p50 total (decoding full tool calls + native sampler teardown without early-stop). It called a tool on at least 10 of 12 fixtures, yielding `6/8 (75%)` positive recall but `4/4 (100%)` benign false-fires (`6/12` overall).
   - `PromptMode.short` (`~70 tok`, plain JSON with SMS/email body): cut TTFT to `0.80s` and p50 total to `1.18s` (`3.0×` faster), and reduced benign false-fires from `4/4` to `1/4 (25%)`—but also halved positive recall from `6/8 (75%)` to `3/8 (38%)`, leaving overall accuracy at `6/12 (50%)`.
   - `PromptMode.criteria` (`~257 tok`, given Jev's exact multi-clause criteria text and choice-only `{"action":"..."}` output): prefill rose to `0.98s` (`976 ms`) and choice-only total time was `1.15s` (`1,151 ms` p50). The stricter multi-clause rules eliminated benign false-fires (`0/4`), but caused the 2.3B-effective-parameter model to become overly conservative on positive cases (`2/8 = 25%` recall), again finishing at `6/12 (50%)`.
3. **Why Fine-Tuned Model C Scored Worse Overall (`4/12`, `0/8` Positive Recall) and Why Its `1.13s` Alert Time Is an Artifact of Mode Collapse**:
   - In our first Colab training run, `50%` of `watch` training rows had the identical 17-character target `{"action":"none"}` (while `send_sms` and `send_email` targets varied by item and timestamp), and causal LM loss was computed across prompt tokens as well as response tokens.
   - That imbalance and unmasked prompt loss most likely caused **Fine-Tuned Model C to collapse to predicting `{"action":"none"}` on all 12 alert fixtures** (`0/4` false-fires, `0/8` positive recall, `4/12` overall accuracy). Because `_awaitAnyToolCall` stops generation as soon as `}` arrives, always outputting the 17-character `{"action":"none"}` artificially flattered its `1.13s` total time.
   - We updated [`tools/finetune/train_lora.py`](../../tools/finetune/train_lora.py) and [`tools/finetune/generate_dataset.py`](../../tools/finetune/generate_dataset.py) to mask prompt tokens (`-100`) and balance watch classes `1:1:1`, and added deterministic fallbacks in [`DemoScreen`](../../lib/screens/demo_screen.dart), though we have not yet retrained and re-benchmarked a new bundle on-device.
4. **For Continuous Narration (Persistent KV-Cached Session), Stock Gemma + `PromptMode.full` Had the Fastest Steady-State Median (`0.18s TTFT / 1.18s toJson`)**:
   - Once the `~136`-token system prompt is prefilled on Turn 0 (`1.27s`), keeping it in the KV cache costs zero extra prefill on Turns 1–5. Across the 5-turn sample, Stock Gemma + `PromptMode.full` achieved `0.18s` p50 TTFT and `1.18s` p50 `toJson` (vs. `0.31s / 1.55s` for Stock + `PromptMode.short` and `0.25s / 1.47s` for Fine-Tuned + `PromptMode.short`, where small TTFT differences reflect 5-turn sample variance and bundle packaging differences).
5. **Cloud Decision API Comparison (`TypeSafe Jev`)**:
   - With the ~236-token explicit criteria rulebook, Jev (`jev-1.13.0`) matched the deterministic rule's `12/12` score in `311 ms` p50 (`362 ms` p90) over a warm Wi-Fi HTTPS connection from Thailand to US West Coast servers (vs. `1,151 ms` and `6/12` for Stock Gemma given the same criteria text on-device). However, `theft_backpack_walkoff` passed with only `0.31` calibrated confidence, cold connection setup took `1,208 ms`, and shipping a cloud API in production requires a backend proxy rather than embedding an API key in the APK.

---

## 5. Reproducing the Fine-Tuning & `int4` Export Pipeline

```bash
# 1. Generate closed-vocabulary dataset (800 train / 200 eval rows, 1:1:1 watch balance)
python3 tools/finetune/generate_dataset.py --train-count 800 --eval-count 200 --teacher rule_distill

# 2. Train LoRA adapter (assistant-only loss mask) and merge to fp16/bf16
python3 tools/finetune/train_lora.py --epochs 3 --output-merged-dir /tmp/gemma4_e2b_merged

# 3. Export Model C (LoRA-tuned) using gemma4_mixed48 (int4, ~2.54 GiB)
./tools/finetune/export_litertlm.sh tuned /tmp/gemma4_e2b_merged
```
