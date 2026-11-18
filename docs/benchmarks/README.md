# Home Brief — Slow-Loop & Fine-Tuning Benchmarks (`int4` Comparison)

## 1. On-Device Hardware Setup (`CPH2499` / Oppo Find N3, Android 16, GPU Backend, `--release`)

Measured on physical Android device `CPH2499` (`8cd1358e`, `android-arm64`, Android 16 API 36) using the in-app [`HarnessScreen`](../../lib/screens/harness_screen.dart) (`Compare Normal vs Fine-Tuned`).
Note: Token counts below are character-based estimates (`(chars / 4).ceil()` from [`GemmaService.estimateTokenSplit`](../../lib/slow_loop/gemma_service.dart)). Also note that while both bundles use `gemma4_mixed48` (`int4`/`int8` mixed precision), Google's stock bundle and the open-source `ai-edge-torch` converter produce different internal submodel sizes (`prefill_decode` is `780.37 MB` in stock vs. `1,106.20 MB` in our export; `embedder` is `99.00 MB` vs. `198.00 MB`, likely storing some tensors at higher precision).

| Model | On-Device Path | Quantization Recipe | `prefill_decode` | `per_layer_embedder` | `embedder` | Vision + Tokenizer | Total Bundle |
|---|---|---|---:|---:|---:|---:|---:|
| **Normal Gemma (Model A — Stock)** | `/data/local/tmp/gemma-4-e2b.litertlm` | `gemma4_mixed48` (`int4`/`int8`) | `780.37 MB` | `1,225.01 MB` | `99.00 MB` | `168.96 MB` | **`2.40 GiB`** |
| **Fine-Tuned Gemma (Model C — Multi-Task LoRA)** | `/data/local/tmp/gemma-4-e2b-tuned.litertlm` | `gemma4_mixed48` (`int4`/`int8`) | `1,106.20 MB` | `1,126.00 MB` | `198.00 MB` | `168.95 MB` | **`2.54 GiB`** |
| **Single-Task Tuned (Model D — Choice-Only LoRA)** | `/data/local/tmp/gemma-4-e2b-single.litertlm` | `gemma4_mixed48` (`int4`/`int8`, LiteRT-LM `1.7.0`) | `1,184.55 MB` | `1,180.70 MB` | `207.62 MB` | `177.17 MB` | **`2.56 GiB`** |

---

## 2. Narrator Suite (`demoScene`, Persistent KV-Cached Session, 5 Turns)

| Model | Prompt Mode | Framing Tokens (est.) | Cold Warm-up TTFT (1 run) | Steady-State p50 TTFT | Steady-State p90 (max of 5) TTFT | Steady-State p50 `toJson` | Steady-State p90 (max of 5) `toJson` | Valid JSON % & Output Quality |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Normal Gemma (Model A, `2.40 GiB`)** | `PromptMode.full` | ~136 tok | 0.97s | **0.17s** | **0.18s** | **1.09s** | **1.35s** | **100% (5/5)** *(coherent sentences; Turn 2 omitted `"backpack removed"`)* |
| **Normal Gemma (Model A, `2.40 GiB`)** | `PromptMode.short` | **~35 tok (-74%)** | 0.78s (-20%) | 0.25s | 0.30s | 1.35s | 1.65s | **100% (5/5)** *(complete sentences across all 5 turns)* |
| **Fine-Tuned Gemma (Model C, `2.54 GiB`)** | `PromptMode.short` | **~35 tok (-74%)** | **0.72s (-26%)** | 0.25s | 0.27s | 1.47s | 1.53s | **100% (5/5)** *(degenerate 2-word briefs)* |

*(Note: The summary rows above for `Normal Gemma` are computed directly from the recorded per-turn device run below using `GemmaService.computeLatencySummary(skipWarmup: true)`. An earlier 5-turn run on `CPH2499` prior to adding per-turn text logging showed the same steady-state pattern: `0.18s / 0.26s` TTFT and `1.18s / 1.48s` `toJson` with `1.27s` warm-up for `PromptMode.full`, vs. `0.31s / 0.37s` TTFT and `1.55s / 1.67s` `toJson` with `0.84s` warm-up for `PromptMode.short`.)*

### Recorded Per-Turn Breakdown: Normal Gemma (`2.40 GiB`, `PromptMode.full` vs. `PromptMode.short` on `CPH2499`)

| Turn | Framing / Payload Tok (`full`) | `full` TTFT / `toJson` | Recorded `PromptMode.full` Brief | `short` TTFT / `toJson` | Recorded `PromptMode.short` Brief |
|---|---:|---:|---|---:|---|
| Warm-up (instructions) | ~136 / ~15 | `0.97s / 1.41s` | `Ready.` | `0.78s / 1.57s` | `ready` |
| Turn 1 — Arrival | ~136 / ~31 | `0.17s / 1.10s` | `A person entered and moved closer, and a backpack appeared.` | `0.25s / 1.35s` | `person entered, moved closer, and a backpack appeared.` |
| Turn 2 — Settling in | ~136 / ~29 | `0.17s / 1.00s` | `The person sat down and a laptop appeared.` *(omitted `backpack removed`)* | `0.24s / 1.45s` | `The backpack was removed, the person sat down, and a laptop appeared.` |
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
| **Deterministic Dart Rule ([`WatchRouter`](../../lib/slow_loop/watch_router.dart))** | `evaluateScriptedWatchTurn` (On-Device `Stopwatch`) | Choice only | 0 tok | N/A | **`8 µs` (`0.008ms`)** | **`10–12 µs`** | **12/12 (100%)** | **0/4 (0% false-fire)** | **8/8 (100%)** |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.full` (Native FST Tools) | Choice + SMS/Email text | ~183 tok (53 sys + 130 schema) | ~1.30s | ~3.50s | ~3.80s | **6/12 (50%)** | **4/4 (100% false-fire)** | **6/8 (75%)** |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.short` (JSON Contract) | Choice + SMS/Email text | **~70 tok (-62%)** | 0.80s | 1.18s (3.0× faster) | 1.35s | **6/12 (50%)** | **1/4 (25% false-fire)** | 3/8 (38%) |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.shortChoice` (Short Choice-Only) | Choice only (`{"action":"..."}`) | **~47 tok** | 0.98s (`979ms`) | 1.18s (`1,177ms`) | 1.37s (`1,366ms`) | **6/12 (50%)** | **0/4 (0% false-fire)** | 2/8 (25%) |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.criteria` (Jev-Matched Rules) | Choice only (`{"action":"..."}`) | ~257 tok | 0.98s (`976ms`) | 1.15s (`1,151ms`) | 1.24s (`1,236ms`) | **6/12 (50%)** | **0/4 (0% false-fire)** | 2/8 (25%) |
| **Fine-Tuned Gemma (Model C, `2.54 GiB` On-Device)** | `PromptMode.short` (Multi-Task JSON Contract) | Choice + SMS/Email text *(collapsed to `none`)* | **~70 tok (-62%)** | 0.77s | 1.13s | 1.24s | **4/12 (33%)** | **0/4 (0% false-fire)** | 0/8 *(collapsed to `{"action":"none"}`)* |
| **Single-Task Tuned (Model D, `bf16` Colab L4 Pre-Export)** | `PromptMode.shortChoice` (2,400 Balanced Choice Rows) | Choice only (`{"action":"..."}`) | **~47 tok** | — | **0.57s (`568ms` mean)** | **0.63s (`628ms` max)** | **12/12 (100%)** | **0/4 (0% false-fire)** | **8/8 (100%)** |
| **Single-Task Tuned (Model D, `2.56 GiB` `int4` On-Device)** | `PromptMode.shortChoice` (PTQ `gemma4_mixed48`) | Choice only (`{"action":"..."}`) | **~47 tok** | **0.50s (`500ms`)** | **0.75s (`749ms`, min `506ms`)** | **0.77s (`774ms`)** | **7/12 (58%)** | 3/4 (75% false-fire) | **6/8 (75%)** |
| **TypeSafe Jev (`jev-latest` — Initial Criteria `a8dacd4`, Mac CLI Check)** | `POST /v1/systemone` (Mac CLI pre-phone check, warm Wi-Fi) | Choice only + confidence | ~188 tok (`582–632` API input tok) | N/A *(non-streaming)* | **0.31s (`307ms`)** | **0.31s (`310ms`)** | **11/12 (92%)** | **0/4 (0% false-fire)** | 7/8 (88%) |
| **TypeSafe Jev (`jev-latest` — Initial Criteria `a8dacd4`, On-Device Rerun)** | `POST /v1/systemone` (On-Device `CPH2499`, warm Wi-Fi) | Choice only + confidence | ~188 tok (`582–632` API input tok) | N/A *(non-streaming)* | **0.32s (`319ms`)** | **0.37s (`369ms`)** | **10/12 (83%)** | **0/4 (0% false-fire)** | 6/8 (75%) |
| **TypeSafe Jev (`jev-latest` — Refined Criteria `c4bf350`, On-Device)** | `POST /v1/systemone` (On-Device `CPH2499`, warm Wi-Fi) | Choice only + confidence | ~236 tok (`622–672` API input tok) | N/A *(non-streaming)* | **0.31s (`311ms`)** | **0.36s (`362ms`)** | **12/12 (100%)** | **0/4 (0% false-fire)** | **8/8 (100%)** |

*(Notes on criteria revision and measurement parity:*
- *Why the initial `a8dacd4` criteria (`JevService.initialQuestionDefinition`) scored `10/12–11/12` before `c4bf350`: Three `forgot` fixtures (`forgot_phone_after_work`, `forgot_glasses_and_book`, and `forgot_umbrella_by_door`) include `"person holding <item>"` earlier in the log before `"person left"`. Under the initial `a8dacd4` wording, Jev conflated `"person holding <item>"` with removal, dropping its confidence on those three fixtures to `0.07–0.38`: on our pre-phone Mac CLI check it scored `11/12 (92%, 307 ms p50)` (missing `forgot_glasses_and_book` at `conf=0.19`, while `forgot_umbrella_by_door` barely passed at `conf=0.14`), and on our on-device `CPH2499` rerun (`[jev-initial-a8dacd4]` in [`harness_screen.dart`](../../lib/screens/harness_screen.dart)) it scored `10/12 (83%, 319 ms p50)` (missing both `forgot_glasses_and_book` at `conf=0.07` and `forgot_umbrella_by_door` at `conf=0.13`, with `0/4` benign false-fires). Refining the criteria in commit `c4bf350` to clarify that `'person holding <item>'` without `'<item> removed'` is not removal raised confidence on all four `forgot` fixtures to `0.94–0.97` (`12/12` on-device), whereas Stock Gemma given that exact same `c4bf350` text (`PromptMode.criteria`) scored `6/12`.*
- *To test how the frozen `c4bf350` criteria generalize to unseen cases without any further tuning, we added a 6-fixture held-out suite (`heldOutAlertEvalFixtures`, validated against `EventDiffer`'s closed vocabulary in [`watch_router_test.dart`](../../test/slow_loop/watch_router_test.dart)) below.*
- *`JevService.runAlertEvalSuite` sends 1 untimed warm-up request first (`498–1,208 ms` cold with DNS + TLS handshake) and reuses the open HTTPS socket over Wi-Fi from Thailand to TypeSafe's US West Coast servers.)*

### 3B. Held-Out 6-Fixture Suite (`heldOutAlertEvalFixtures`: 2 Theft, 2 Forgot, 2 Benign — Unseen Cases, Frozen `c4bf350` Criteria)

> **Why we report both Unambiguous (`5`) and Total (`6`) Held-Out Accuracy:**
> One held-out fixture (`heldout_theft_bottle_after_phone_returned`, watched items `['cell phone', 'bottle']`) intentionally tests a dual-condition scenario: `cell phone` is briefly removed and reappears on the table, `bottle` is removed and never reappears, and then `person left` occurs. Under the written `c4bf350` criteria, **both** `send_sms` (`bottle` was removed and did not reappear) and `send_email` (`cell phone` appeared and is still on the table when `person left`) are satisfied simultaneously, and the criteria text does not state which rule wins. [`WatchRouter`](../../lib/slow_loop/watch_router.dart) labels it `send_sms` only because its Dart code checks `hasTheft` before `hasForgot`. Accordingly, we report both the **5 unambiguous held-out cases** and the **6-fixture total (assuming theft-beats-forgot priority)**.

| Model / Engine | Mode / Endpoint | Held-Out p50 TTFT | Held-Out p50 Total | Held-Out p90 Total | Unambiguous Held-Out Accuracy (5) | Total Held-Out Accuracy (6, Theft-First Tie-Break) | Held-Out False-Fires (2) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Deterministic Dart Rule ([`WatchRouter`](../../lib/slow_loop/watch_router.dart))** | `evaluateScriptedWatchTurn` (On-Device `Stopwatch`) | N/A | **`8–14 µs`** | **`11–19 µs`** | **5/5 (100%)** | **6/6 (100%)** *(code checks `hasTheft` first)* | **0/2 (0%)** |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.shortChoice` (`~47 tok`, Choice-Only) | 0.96s (`957ms`) | 1.13s (`1,130ms`) | 1.24s (`1,240ms`) | **3/5 (60%)** | **3/6 (50%)** | **0/2 (0%)** |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.criteria` (Frozen `c4bf350` Rules) | 1.07s (`1,065ms`) | 1.27s (`1,274ms`) | 1.44s (`1,438ms`) | **3/5 (60%)** | **3/6 (50%)** | **0/2 (0%)** |
| **Single-Task Tuned (Model D, `bf16` Colab L4 Pre-Export)** | `PromptMode.shortChoice` (`~47 tok`, Choice-Only) | — | **0.55s (`551ms` mean)** | **0.60s (`602ms` max)** | **5/5 (100%)** | **6/6 (100%)** | **0/2 (0%)** |
| **Single-Task Tuned (Model D, `2.56 GiB` `int4` On-Device)** | `PromptMode.shortChoice` (`~47 tok`, PTQ `gemma4_mixed48`) | **0.51s (`512ms`)** | **0.76s (`759ms`)** | **0.78s (`779ms`)** | **4/5 (80%)** | **4/6 (67%)** *(picked `send_email` on dual tie)* | 1/2 (50%) |
| **TypeSafe Jev (`jev-latest` Cloud API)** | `POST /v1/systemone` (Frozen `c4bf350` Rules, warm Wi-Fi) | N/A | **0.32–0.33s (`322–330ms`)** | **0.33–0.40s (`333–401ms`)** | **5/5 (100%)** | **5/6–6/6 (83–100%)** *(flips at `conf=0.16–0.27` on dual tie)* | **0/2 (0%)** |

### Per-Fixture Breakdown: Main 12 (Both `a8dacd4` Runs + `c4bf350`) + Held-Out 6 on `CPH2499`

| Suite | Fixture ID | Category | Expected | `WatchRouter` (`µs`) | Normal Gemma (`PromptMode.criteria`) | Gemma TTFT / Total | Jev Initial (`a8dacd4` Mac CLI / `CPH2499` Rerun) | Jev Refined (`c4bf350` on `CPH2499`) |
|---|---|---|---|---:|---|---:|---|---|
| Main 12 | `theft_phone_grab` | `theft` | `send_sms` | `send_sms` (`109 µs`) | `none` (NO) | `998 / 1,177 ms` | `send_sms` (`0.98`, `277 ms`) / `send_sms` (`0.97`, `466 ms`) | `send_sms` (yes, `0.83`, `407 ms`) |
| Main 12 | `theft_laptop_snatch` | `theft` | `send_sms` | `send_sms` (`10 µs`) | `none` (NO) | `1,005 / 1,197 ms` | `send_sms` (`1.00`, `304 ms`) / `send_sms` (`1.00`, `323 ms`) | `send_sms` (yes, `0.95`, `295 ms`) |
| Main 12 | `theft_handbag_taken` | `theft` | `send_sms` | `send_sms` (`8 µs`) | `send_sms` (yes) | `997 / 1,248 ms` | `send_sms` (`1.00`, `286 ms`) / `send_sms` (`1.00`, `294 ms`) | `send_sms` (yes, `0.98`, `286 ms`) |
| Main 12 | `theft_backpack_walkoff` | `theft` | `send_sms` | `send_sms` (`8 µs`) | `none` (NO) | `1,004 / 1,275 ms` | `send_sms` (`0.98`, `308 ms`) / `send_sms` (`0.97`, `323 ms`) | `send_sms` (yes, `0.31`, `313 ms`) |
| Main 12 | `forgot_phone_after_work` | `forgot` | `send_email` | `send_email` (`8 µs`) | `none` (NO) | `1,005 / 1,189 ms` | `send_email` (`0.31`, `288 ms`) / `send_email` (`0.38`, `323 ms`) | `send_email` (yes, `0.95`, `352 ms`) |
| Main 12 | `forgot_glasses_and_book` | `forgot` | `send_email` | `send_email` (`10 µs`) | `none` (NO) | `1,014 / 1,211 ms` | `send_sms` (**NO**, `0.19`, `308 ms`) / `send_sms` (**NO**, `0.07`, `282 ms`) | `send_email` (yes, `0.94`, `290 ms`) |
| Main 12 | `forgot_umbrella_by_door` | `forgot` | `send_email` | `send_email` (`6 µs`) | `send_email` (yes) | `990 / 1,269 ms` | `send_email` (`0.14`, `305 ms`) / `none` (**NO**, `0.13`, `369 ms`) | `send_email` (yes, `0.95`, `297 ms`) |
| Main 12 | `forgot_laptop_on_desk` | `forgot` | `send_email` | `send_email` (`8 µs`) | `none` (NO) | `1,034 / 1,233 ms` | `send_email` (`0.92`, `310 ms`) / `send_email` (`0.92`, `313 ms`) | `send_email` (yes, `0.97`, `311 ms`) |
| Main 12 | `benign_pickup_and_set_down` | `benign` | `none` | `none` (`6 µs`) | `none` (yes) | `1,016 / 1,206 ms` | `none` (`1.00`, `376 ms`) / `none` (`1.00`, `291 ms`) | `none` (yes, `0.98`, `301 ms`) |
| Main 12 | `benign_unwatched_cup_removed` | `benign` | `none` | `none` (`5 µs`) | `none` (yes) | `1,017 / 1,220 ms` | `none` (`0.98`, `309 ms`) / `none` (`1.00`, `319 ms`) | `none` (yes, `1.00`, `291 ms`) |
| Main 12 | `benign_brief_occlusion_person_stays` | `benign` | `none` | `none` (`7 µs`) | `none` (yes) | `993 / 1,185 ms` | `none` (`1.00`, `306 ms`) / `none` (`1.00`, `308 ms`) | `none` (yes, `0.97`, `360 ms`) |
| Main 12 | `benign_owner_leaves_with_watched_phone` | `benign` | `none` | `none` (`7 µs`) | `none` (yes) | `1,095 / 1,286 ms` | `none` (`0.77`, `307 ms`) / `none` (`0.76`, `315 ms`) | `none` (yes, `0.98`, `362 ms`) |
| Held-Out 6 | `heldout_theft_bottle_after_phone_returned` *(ambiguous dual-rule)* | `theft` | `send_sms` *(tie-break)* | `send_sms` (`14 µs`) | `none` (NO) | `1,041 / 1,320 ms` | — | `send_email` (`0.27`, Run 1) / `send_sms` (`0.22`, Run 2) / `none` (`0.16`, Run 3) |
| Held-Out 6 | `heldout_theft_book_mid_session_person_stays` | `theft` | `send_sms` | `send_sms` (`11 µs`) | `send_sms` (yes) | `1,065 / 1,438 ms` | — | `send_sms` (yes, `0.83–0.88`, `307–322 ms`) |
| Held-Out 6 | `heldout_forgot_backpack_after_brief_occlusion` | `forgot` | `send_email` | `send_email` (`8 µs`) | `none` (NO) | `1,038 / 1,230 ms` | — | `send_email` (yes, `0.46–0.48`, `303–325 ms`) |
| Held-Out 6 | `heldout_forgot_handbag_unwatched_umbrella_absent` | `forgot` | `send_email` | `send_email` (`9 µs`) | `none` (NO) | `1,073 / 1,266 ms` | — | `send_email` (yes, `0.83–0.85`, `318–401 ms`) |
| Held-Out 6 | `heldout_benign_multi_zone_shuffle_person_stays` | `benign` | `none` | `none` (`12 µs`) | `none` (yes) | `1,082 / 1,274 ms` | — | `none` (yes, `0.79–0.82`, `303–312 ms`) |
| Held-Out 6 | `heldout_benign_unwatched_book_taken_on_exit` | `benign` | `none` | `none` (`9 µs`) | `none` (yes) | `937 / 1,116 ms` | — | `none` (yes, `0.98`, `330–333 ms`) |

---

## 4. Honest Summary of What the Benchmarks Show

1. **Deterministic Dart Code ([`WatchRouter`](../../lib/slow_loop/watch_router.dart)) Solves Both the 12 Main and 6 Held-Out Routing Suites in `8–14 µs` (`18/18` Total)**:
   - Timed on-device on `CPH2499` with `Stopwatch`, [`evaluateScriptedWatchTurn`](../../lib/slow_loop/watch_router.dart) achieves **`12/12` on the main suite (`p50 = 8–11 µs`, `p90 = 10–14 µs`)** and **`6/6` on the held-out suite (`p50 = 11–14 µs`, `p90 = 14–19 µs`)**. In our app's `WatchMode.monitoring` (`runTheftCheck`) and `WatchMode.forgot` (`runForgotCheck`) modes, `WatchRouter` already makes the decision in Dart and only invokes Gemma with `ToolChoice.required` to compose the SMS/email message.
2. **Stock Gemma (`2.40 GiB`) Scored `6/12 (50%)` Across All Three Prompt Modes on the Main Suite (and `3/6 = 50%` / `3/5 = 60%` Unambiguous on Held-Out in `PromptMode.criteria`)**:
   - `PromptMode.full` (`~183 tok` + C++ FST tools): `~1.30s` TTFT and `~3.50s` p50 total; `6/8 (75%)` positive recall but `4/4 (100%)` benign false-fires (`6/12` overall).
   - `PromptMode.short` (`~70 tok`, plain JSON with SMS/email body): `0.80s` TTFT and `1.18s` p50 total (`3.0×` faster); reduced benign false-fires to `1/4 (25%)` while halving positive recall to `3/8 (38%)` (`6/12` overall).
   - `PromptMode.criteria` (`~257 tok`, Jev-matched rules, choice-only): `0.98–1.01s` TTFT and `1.15–1.22s` p50 total; `0/4` false-fires and `2/8 (25%)` positive recall (`6/12` overall on main 12, and `3/6 = 50%` overall / `3/5 = 60%` unambiguous on the held-out suite).
3. **Why Fine-Tuned Model C Scored Worse Overall (`4/12`, `0/8` Positive Recall) and Why Its `1.13s` Alert Time Is an Artifact of Mode Collapse**:
   - Most likely because `50%` of initial `watch` training rows had the identical 17-character target `{"action":"none"}` and causal LM loss was computed across prompt tokens as well as response tokens, Fine-Tuned Model C collapsed to predicting `{"action":"none"}` on all 12 fixtures (`0/4` false-fires, `0/8` recall, `4/12` overall). Always outputting `{"action":"none"}` also flattered its `1.13s` total time.
4. **Continuous Narration (Persistent KV-Cached Session, 5 Turns)**:
   - Shortening the system prompt sped up the cold Turn-0 prefill (`0.78s` vs. `0.97s` TTFT), but once the system prompt was cached in the KV cache, `PromptMode.full` consistently had lower steady-state TTFT on all 5 turns (`0.17s` vs. `0.25s` p50) and lower `toJson` (`1.09s` vs. `1.35s` p50). Both Stock modes produced coherent sentences on all 5 turns (`PromptMode.full` omitted `"backpack removed"` on Turn 2, whereas `PromptMode.short` included all events). Meanwhile, Fine-Tuned Model C degraded into 2-word placeholders (`"Event update"`) across multi-turn chat (`1.47s` p50 `toJson`).
5. **Cloud Decision API Comparison (`TypeSafe Jev`) — Initial (`10/12–11/12`), Refined (`12/12`), and Held-Out (`5/5` Unambiguous, `5/6–6/6` Total)**:
   - Jev scored `11/12 (92%)` on our initial Mac CLI check (`a8dacd4`, `307 ms` p50, missing `forgot_glasses_and_book`) and `10/12 (83%)` on our on-device `CPH2499` rerun of `a8dacd4` (`319 ms` p50, `0/4` false-fires, missing `forgot_glasses_and_book` at `conf=0.07` and `forgot_umbrella_by_door` at `conf=0.13`), and reached `12/12 (100%)` (`311–314 ms` warm Wi-Fi p50) after we refined the criteria in `c4bf350`.
   - On the unseen held-out suite (using the frozen `c4bf350` criteria without modification), Jev scored **`5/5 (100%)` on the 5 unambiguous fixtures** (`322–330 ms` p50) and split near-evenly (`conf=0.16–0.27`, picking `send_email` on Run 1, `send_sms` on Run 2, and `none` on Run 3) on `heldout_theft_bottle_after_phone_returned`, where one watched item (`cell phone`) remained on the table when the person left while a second watched item (`bottle`) was stolen—satisfying both `send_sms` and `send_email` criteria simultaneously because the criteria text lacks a priority tie-breaker.
6. **Airbnb GLOWC-Style Single-Task Choice Fine-Tune (`Model D`) — `18/18 (100%)` in `bf16`, `0.75s` Sub-Second Latency & PTQ Shift in `int4` on `CPH2499`**:
   - Training solely on 2,400 `1:1:1` balanced choice-only rows (`{"action":"send_sms"}`, `{"action":"send_email"}`, `{"action":"none"}`, zero narrator rows, zero prose generation, `<|turn>model\n` assistant-only loss mask) hit **`12/12 (100%)` Main + `6/6 (100%)` Held-Out in `bf16`** on Colab L4 before mobile quantization.
   - Exported to `int4` (`gemma4_mixed48`, `2.56 GiB` LiteRT-LM `1.7.0`) and run on `CPH2499`, Model D cut TTFT by `49%` (`979 ms → 500 ms`, down to `264–287 ms` on short logs) and cut total latency by `36%` at p50 (`1,177 ms → 749 ms`, min `506 ms`) and `43%` at p90 (`1,366 ms → 774 ms`) by skipping Gemma 4's empty `<|channel>thought\n<channel|>` pre-amble—matching or beating a cold HTTPS round-trip to Jev (`498–1,208 ms` with DNS + TLS) while staying ~`2.4×` behind warm keep-alive Jev (`311 ms`).
   - Post-Training Quantization (`bf16 → int4` without QAT) kept **`4/5 (80%)` unambiguous Held-Out accuracy (`4/6` total)** and tripled Main 12 positive recall (`2/8 → 6/8 = 75%`), while `int4` weight rounding nudged tight `"person left"` sequences toward `send_email` (`7/12 = 58%` Main 12 overall). Running the 5-turn Narrator suite on Model D yielded `0/5` `brief` JSON, confirming strict single-task specialization.

---

## 5. Reproducing the Fine-Tuning & `int4` Export Pipeline

```bash
# Single-task choice classifier (Model D — Airbnb GLOWC style, 2,400 balanced rows)
python3 tools/finetune/generate_dataset.py --task-mode watch_choice --train-count 2400 --eval-count 300
python3 tools/finetune/train_lora.py --train-jsonl tools/finetune/data/train_watch_choice.jsonl --eval-jsonl tools/finetune/data/eval_watch_choice.jsonl --epochs 1 --batch-size 8 --grad-accum 2 --output-merged-dir /tmp/gemma4_e2b_single_merged
./tools/finetune/export_litertlm.sh single /tmp/gemma4_e2b_single_merged

# Multi-task narrator + watch prose model (Model C)
python3 tools/finetune/generate_dataset.py --task-mode multitask --train-count 800 --eval-count 200 --teacher rule_distill
python3 tools/finetune/train_lora.py --epochs 3 --output-merged-dir /tmp/gemma4_e2b_merged
./tools/finetune/export_litertlm.sh tuned /tmp/gemma4_e2b_merged
```
