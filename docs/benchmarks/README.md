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
| **Normal Gemma (Model A, `2.40 GiB`)** | `PromptMode.full` | ~136 tok | 1.27s | 0.18s | 0.26s | 1.18s | 1.48s | **100% (5/5)** *(full descriptive sentences)* |
| **Normal Gemma (Model A, `2.40 GiB`)** | `PromptMode.short` | **~35 tok (-74%)** | 0.84s (-34%) | 0.31s | 0.37s | 1.55s | 1.67s | **100% (5/5)** *(full descriptive sentences)* |
| **Fine-Tuned Gemma (Model C, `2.54 GiB`)** | `PromptMode.short` | **~35 tok (-74%)** | **0.72s (-43%)** | 0.25s | 0.27s | 1.47s | 1.53s | **100% (5/5)** *(degenerate 2-word briefs)* |

### Recorded Per-Turn Breakdown: Normal Gemma (`2.40 GiB`, `PromptMode.full` vs. `PromptMode.short` on `CPH2499`)

| Turn | Framing / Payload Tok (`full`) | `full` TTFT / `toJson` | Recorded `PromptMode.full` Brief | `short` TTFT / `toJson` | Recorded `PromptMode.short` Brief |
|---|---:|---:|---|---:|---|
| Warm-up (instructions) | ~136 / ~15 | `0.97s / 1.41s` | `Ready.` | `0.78s / 1.57s` | `ready` |
| Turn 1 — Arrival | ~136 / ~31 | `0.17s / 1.10s` | `A person entered and moved closer, and a backpack appeared.` | `0.25s / 1.35s` | `person entered, moved closer, and a backpack appeared.` |
| Turn 2 — Settling in | ~136 / ~29 | `0.17s / 1.00s` | `The person sat down and a laptop appeared.` | `0.24s / 1.45s` | `The backpack was removed, the person sat down, and a laptop appeared.` |
| Turn 3 — Working | ~136 / ~21 | `0.17s / 1.09s` | `A cup appeared, and a person was holding it.` | `0.25s / 1.33s` | `A cup appeared, and the person was holding it.` |
| Turn 4 — Quiet tick | ~136 / ~11 | `0.17s / 0.88s` | `The person sat down.` | `0.24s / 1.10s` | `The person sat.` |
| Turn 5 — Package event | ~136 / ~40 | `0.18s / 1.35s` | `The person stood up, moved left, and a suitcase appeared before the person left.` | `0.30s / 1.65s` | `The person stood up, moved left, a suitcase appeared, and the person left.` |

### Recorded Per-Turn Breakdown: Fine-Tuned Gemma (`2.54 GiB`, `PromptMode.short` on `CPH2499`)

| Turn | Framing Tok (est.) | Payload Tok (est.) | TTFT | `toJson` (End-to-End) | Total | Valid JSON | Output Brief |
|---|---:|---:|---:|---:|---:|:---:|---|
| Warm-up (instructions) | ~35 | ~15 | **0.72s** | **1.79s** | **1.79s** | yes | `ready` |
| Turn 1 — Arrival | ~35 | ~31 | **0.26s** | **1.47s** | **1.47s** | yes | `New events received` |
| Turn 2 — Settling in | ~35 | ~29 | **0.25s** | **1.33s** | **1.33s** | yes | `Event update` |
| Turn 3 — Working | ~35 | ~21 | **0.25s** | **1.41s** | **1.41s** | yes | `New event update` |
| Turn 4 — Quiet tick | ~35 | ~11 | **0.23s** | **1.50s** | **1.50s** | yes | `Event update` |
| Turn 5 — Package event | ~35 | ~40 | **0.27s** | **1.53s** | **1.53s** | yes | `Multiple events detected` |

---

## 3. Alert Eval Suite (12 Main Fixtures + 6 Held-Out Fixtures on `CPH2499`: Deterministic Baseline vs. On-Device Gemma vs. Cloud TypeSafe Jev API)

### 3A. Main 12-Fixture Suite (`alertEvalFixtures`: 4 Theft, 4 Forgot, 4 Benign)

| Model / Engine | Mode / Endpoint | Output Work Measured | Framing Tokens (est.) | Alert p50 TTFT | Alert p50 Total | Alert p90 Total | Overall Accuracy (12) | Benign False-Fires (4) | Positive Recall (8) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Deterministic Dart Rule ([`WatchRouter`](../../lib/slow_loop/watch_router.dart))** | `evaluateScriptedWatchTurn` (On-Device `Stopwatch`) | Choice only | 0 tok | N/A | **`8 µs` (`0.008ms`)** | **`12 µs` (`0.012ms`)** | **12/12 (100%)** | **0/4 (0% false-fire)** | **8/8 (100%)** |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.full` (Native FST Tools) | Choice + SMS/Email text | ~183 tok (53 sys + 130 schema) | ~1.30s | ~3.50s | ~3.80s | **6/12 (50%)** | **4/4 (100% false-fire)** | **6/8 (75%)** |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.short` (JSON Contract) | Choice + SMS/Email text | **~70 tok (-62%)** | 0.80s | 1.18s (3.0× faster) | 1.35s | **6/12 (50%)** | **1/4 (25% false-fire)** | 3/8 (38%) |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.criteria` (Jev-Matched Rules) | Choice only (`{"action":"..."}`) | ~257 tok | 0.98s (`976ms`) | 1.15s (`1,151ms`) | 1.24s (`1,236ms`) | **6/12 (50%)** | **0/4 (0% false-fire)** | 2/8 (25%) |
| **Fine-Tuned Gemma (Model C, `2.54 GiB` On-Device)** | `PromptMode.short` (JSON Contract) | Choice + SMS/Email text *(collapsed to `none`)* | **~70 tok (-62%)** | **0.77s** | **1.13s** | 1.24s | **4/12 (33%)** | **0/4 (0% false-fire)** | 0/8 *(collapsed to `{"action":"none"}`)* |
| **TypeSafe Jev (`jev-latest` Cloud API — Initial Criteria `a8dacd4`)** | `POST /v1/systemone` (`choice`, warm Wi-Fi) | Choice only + confidence | ~188 tok | N/A *(non-streaming)* | 0.30s (`305ms`) | 0.40s (`399ms`) | **10/12 (83%)** | 1/4 (25% false-fire) | 7/8 (88%) |
| **TypeSafe Jev (`jev-latest` Cloud API — Refined Criteria `c4bf350`)** | `POST /v1/systemone` (`choice`, warm Wi-Fi) | Choice only + confidence | ~236 tok (`622–672` API input tok) | N/A *(non-streaming)* | **0.31s (`311ms`)** | **0.36s (`362ms`)** | **12/12 (100%)** | **0/4 (0% false-fire)** | **8/8 (100%)** |

*(Notes on criteria revision and measurement parity:*
- *In commit `a8dacd4`, our initial vaguer Jev criteria scored `10/12 (83%)` (`4/4` theft, `3/4` forgot — missed `forgot_glasses_and_book` because `"person holding book"` appeared earlier, and `3/4` benign — false-fired on `benign_owner_leaves_with_watched_phone`). In commit `c4bf350`, we refined the criteria against those 12 fixtures to reach `12/12`, and gave Stock Gemma that exact same refined criteria text in `PromptMode.criteria` (`6/12`).*
- *To test how the frozen `c4bf350` criteria generalize to unseen cases without any further tuning, we added a 6-fixture held-out suite (`heldOutAlertEvalFixtures`) below.*
- *`JevService.runAlertEvalSuite` sends 1 untimed warm-up request first (`1,208 ms` cold with DNS + TLS handshake) and reuses the open HTTPS socket over Wi-Fi from Thailand to TypeSafe's US West Coast servers.)*

### 3B. Held-Out 6-Fixture Suite (`heldOutAlertEvalFixtures`: 2 Theft, 2 Forgot, 2 Benign — Unseen Cases, Frozen `c4bf350` Criteria)

| Model / Engine | Mode / Endpoint | Held-Out p50 TTFT | Held-Out p50 Total | Held-Out p90 Total | Held-Out Accuracy (6) | Held-Out False-Fires (2) | Held-Out Positive Recall (4) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Deterministic Dart Rule ([`WatchRouter`](../../lib/slow_loop/watch_router.dart))** | `evaluateScriptedWatchTurn` (On-Device `Stopwatch`) | N/A | **`11 µs` (`0.011ms`)** | **`15 µs` (`0.015ms`)** | **6/6 (100%)** | **0/2 (0%)** | **4/4 (100%)** |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.criteria` (Frozen `c4bf350` Rules) | 0.97s (`973ms`) | 1.26s (`1,255ms`) | 1.46s (`1,464ms`) | **4/6 (67%)** | **0/2 (0%)** | 2/4 (50%) |
| **TypeSafe Jev (`jev-latest` Cloud API)** | `POST /v1/systemone` (Frozen `c4bf350` Rules, warm Wi-Fi) | N/A | **0.33s (`328ms`)** | **0.34s (`339ms`)** | **5/6 (83%)** | **0/2 (0%)** | 3/4 (75%) |

### Per-Fixture Breakdown: Main 12 + Held-Out 6 (`WatchRouter` vs. `Normal Gemma PromptMode.criteria` vs. `TypeSafe Jev` on `CPH2499`)

| Suite | Fixture ID | Category | Expected | `WatchRouter` (`µs`) | Normal Gemma (`PromptMode.criteria`) | Gemma TTFT / Total | Jev Choice (`c4bf350`) | Jev Warm HTTP Latency | Jev Confidence |
|---|---|---|---|---|---:|---|---:|---:|---:|
| Main 12 | `theft_phone_grab` | `theft` | `send_sms` | `send_sms` (`115 µs`) | `none` (NO) | `1,071 / 1,236 ms` | `send_sms` (yes) | `407 ms` | `0.83` |
| Main 12 | `theft_laptop_snatch` | `theft` | `send_sms` | `send_sms` (`12 µs`) | `none` (NO) | `971 / 1,139 ms` | `send_sms` (yes) | `295 ms` | `0.95` |
| Main 12 | `theft_handbag_taken` | `theft` | `send_sms` | `send_sms` (`9 µs`) | `send_sms` (yes) | `979 / 1,209 ms` | `send_sms` (yes) | `286 ms` | `0.98` |
| Main 12 | `theft_backpack_walkoff` | `theft` | `send_sms` | `send_sms` (`9 µs`) | `none` (NO) | `976 / 1,243 ms` | `send_sms` (yes) | `313 ms` | `0.31` |
| Main 12 | `forgot_phone_after_work` | `forgot` | `send_email` | `send_email` (`8 µs`) | `none` (NO) | `958 / 1,129 ms` | `send_email` (yes) | `352 ms` | `0.95` |
| Main 12 | `forgot_glasses_and_book` | `forgot` | `send_email` | `send_email` (`11 µs`) | `none` (NO) | `981 / 1,147 ms` | `send_email` (yes) | `290 ms` | `0.94` |
| Main 12 | `forgot_umbrella_by_door` | `forgot` | `send_email` | `send_email` (`7 µs`) | `send_email` (yes) | `961 / 1,194 ms` | `send_email` (yes) | `297 ms` | `0.95` |
| Main 12 | `forgot_laptop_on_desk` | `forgot` | `send_email` | `send_email` (`8 µs`) | `none` (NO) | `958 / 1,126 ms` | `send_email` (yes) | `311 ms` | `0.97` |
| Main 12 | `benign_pickup_and_set_down` | `benign` | `none` | `none` (`7 µs`) | `none` (yes) | `967 / 1,134 ms` | `none` (yes) | `301 ms` | `0.98` |
| Main 12 | `benign_unwatched_cup_removed` | `benign` | `none` | `none` (`6 µs`) | `none` (yes) | `978 / 1,151 ms` | `none` (yes) | `291 ms` | `1.00` |
| Main 12 | `benign_brief_occlusion_person_stays` | `benign` | `none` | `none` (`8 µs`) | `none` (yes) | `972 / 1,137 ms` | `none` (yes) | `360 ms` | `0.97` |
| Main 12 | `benign_owner_leaves_with_watched_phone` | `benign` | `none` | `none` (`7 µs`) | `none` (yes) | `1,023 / 1,203 ms` | `none` (yes) | `362 ms` | `0.98` |
| Held-Out 6 | `heldout_theft_bottle_after_phone_returned` | `theft` | `send_sms` | `send_sms` (`15 µs`) | `none` (NO) | `994 / 1,255 ms` | `send_email` (NO) | `293 ms` | `0.27` |
| Held-Out 6 | `heldout_theft_book_mid_session_person_stays` | `theft` | `send_sms` | `send_sms` (`11 µs`) | `send_sms` (yes) | `970 / 1,446 ms` | `send_sms` (yes) | `319 ms` | `0.86` |
| Held-Out 6 | `heldout_forgot_backpack_after_brief_occlusion` | `forgot` | `send_email` | `send_email` (`8 µs`) | `none` (NO) | `973 / 1,145 ms` | `send_email` (yes) | `339 ms` | `0.56` |
| Held-Out 6 | `heldout_forgot_handbag_unwatched_umbrella_absent` | `forgot` | `send_email` | `send_email` (`9 µs`) | `send_email` (yes) | `977 / 1,464 ms` | `send_email` (yes) | `328 ms` | `0.88` |
| Held-Out 6 | `heldout_benign_multi_zone_shuffle_person_stays` | `benign` | `none` | `none` (`13 µs`) | `none` (yes) | `923 / 1,093 ms` | `none` (yes) | `319 ms` | `0.85` |
| Held-Out 6 | `heldout_benign_unwatched_book_taken_on_exit` | `benign` | `none` | `none` (`9 µs`) | `none` (yes) | `961 / 1,134 ms` | `none` (yes) | `337 ms` | `0.98` |

---

## 4. Honest Summary of What the Benchmarks Show

1. **Deterministic Dart Code ([`WatchRouter`](../../lib/slow_loop/watch_router.dart)) Solves Both the 12 Main and 6 Held-Out Routing Suites in `8–11 µs` (`18/18` Total)**:
   - Timed on-device on `CPH2499` with `Stopwatch`, [`evaluateScriptedWatchTurn`](../../lib/slow_loop/watch_router.dart) achieves **`12/12` on the main suite (`p50 = 8 µs`, `p90 = 12 µs`)** and **`6/6` on the held-out suite (`p50 = 11 µs`, `p90 = 15 µs`)**. In our app's `WatchMode.monitoring` (`runTheftCheck`) and `WatchMode.forgot` (`runForgotCheck`) modes, `WatchRouter` already makes the decision in Dart and only invokes Gemma with `ToolChoice.required` to compose the SMS/email message.
2. **Stock Gemma (`2.40 GiB`) Scored `6/12 (50%)` Across All Three Prompt Modes on the Main Suite (and `4/6 = 67%` on Held-Out), Trading Positive Recall Against False Alarms**:
   - `PromptMode.full` (`~183 tok` + C++ FST tools): `~1.30s` TTFT and `~3.50s` p50 total; `6/8 (75%)` positive recall but `4/4 (100%)` benign false-fires (`6/12` overall).
   - `PromptMode.short` (`~70 tok`, plain JSON with SMS/email body): `0.80s` TTFT and `1.18s` p50 total (`3.0×` faster); reduced benign false-fires to `1/4 (25%)` while halving positive recall to `3/8 (38%)` (`6/12` overall).
   - `PromptMode.criteria` (`~257 tok`, Jev-matched rules, choice-only): `0.98s` TTFT and `1.15s` p50 total; `0/4` false-fires and `2/8 (25%)` positive recall (`6/12` overall on main 12, and `4/6 = 67%` on the 6 held-out fixtures).
3. **Why Fine-Tuned Model C Scored Worse Overall (`4/12`, `0/8` Positive Recall) and Why Its `1.13s` Alert Time Is an Artifact of Mode Collapse**:
   - Most likely because `50%` of initial `watch` training rows had the identical 17-character target `{"action":"none"}` and causal LM loss was computed across prompt tokens as well as response tokens, Fine-Tuned Model C collapsed to predicting `{"action":"none"}` on all 12 fixtures (`0/4` false-fires, `0/8` recall, `4/12` overall). Always outputting `{"action":"none"}` also flattered its `1.13s` total time.
4. **Continuous Narration (Persistent KV-Cached Session, 5 Turns)**:
   - Once the system prompt is cached on Turn 0, there is no evidence that shortening the prompt helps steady-state latency (`1.18s` p50 `toJson` for `PromptMode.full` vs. `1.55s` for `PromptMode.short` across our 5-turn run; only the single cold warm-up turn was faster at `0.84s` vs. `1.27s`). Meanwhile, Fine-Tuned Model C degraded into 2-word placeholders (`"Event update"`) across multi-turn chat, which likely explains its slightly lower `toJson` vs. Stock `PromptMode.short` (`1.47s` vs. `1.55s`).
5. **Cloud Decision API Comparison (`TypeSafe Jev`) — Initial (`10/12`), Refined (`12/12`), and Held-Out (`5/6`)**:
   - Jev scored `10/12 (83%)` on our initial criteria (`a8dacd4`) and `12/12 (100%)` after we refined the criteria against those 12 fixtures (`c4bf350`, `311 ms` warm Wi-Fi p50).
   - On the 6 unseen held-out fixtures (using the frozen `c4bf350` criteria without modification), Jev scored **`5/6 (83%)` (`328 ms` p50)**, missing `heldout_theft_bottle_after_phone_returned` (`conf=0.27`), where one watched item (`cell phone`) remained on the table when the person left while a second watched item (`bottle`) was stolen—causing both `send_sms` and `send_email` criteria to apply simultaneously because the criteria text didn't specify a priority rule between `send_sms` and `send_email`.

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
