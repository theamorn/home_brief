# Home Brief — Slow-Loop & Fine-Tuning Benchmarks (`int4` Comparison)

## 1. On-Device Hardware Setup (`CPH2499` / Oppo Find N3, Android 16, GPU Backend, `--release`)

Measured on physical Android device `CPH2499` (`8cd1358e`, `android-arm64`, Android 16 API 36) using the in-app [`HarnessScreen`](../../lib/screens/harness_screen.dart) (`Compare Normal vs Fine-Tuned`).
Note: Token counts below are character-based estimates (`(chars / 4).ceil()` from [`GemmaService.estimateTokenSplit`](../../lib/slow_loop/gemma_service.dart)). Also note that while both bundles use `gemma4_mixed48` (`int4`/`int8` mixed precision), Google's stock bundle and the open-source `ai-edge-torch` converter produce different internal submodel sizes (`prefill_decode` is `780.37 MB` in stock vs. `1,106.20 MB` in our export; `embedder` is `99.00 MB` vs. `198.00 MB`).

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

## 3. Alert Eval Suite (12 Fixtures: 4 Theft, 4 Forgot, 4 Benign — On-Device Gemma vs. Cloud TypeSafe Jev API)

| Model / Engine | Mode / Endpoint | Framing Tokens (est.) | Alert p50 TTFT | Alert p50 Total | Alert p90 Total | Overall Accuracy (12) | Benign False-Fires (4) | Positive Recall (8) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.full` (Native FST Tools) | ~183 tok (53 sys + 130 schema) | ~1.30s | ~3.50s | ~3.80s | **6/12 (50%)** | **4/4 (100% false-fire)** | **6/8 (75%)** |
| **Normal Gemma (Model A, `2.40 GiB` On-Device)** | `PromptMode.short` (JSON Contract) | **~70 tok (-62%)** | 0.80s | 1.18s (3.0× faster) | 1.35s | **6/12 (50%)** | **1/4 (25% false-fire)** | 3/8 (38%) |
| **Fine-Tuned Gemma (Model C, `2.54 GiB` On-Device)** | `PromptMode.short` (JSON Contract) | **~70 tok (-62%)** | **0.77s** | **1.13s (3.1× faster)** | 1.24s | **4/12 (33%)** | **0/4 (0% false-fire)** | 0/8 *(collapsed to `{"action":"none"}` on all 12 fixtures)* |
| **TypeSafe Jev (`jev-latest` / `jev-1.13.0` Cloud API)** | `POST /v1/systemone` (`choice` primitive) | ~236 tok (`622–672` API input tok) | **0.31s (`311ms`)** | **0.31s (`311ms`, 11.3× faster)** | **0.36s (`362ms`)** | **12/12 (100%)** | **0/4 (0% false-fire)** | **8/8 (100%)** |

*(Note: On-device Gemma both selects the tool and generates the SMS/email message offline on the phone's GPU, whereas TypeSafe Jev is a cloud System One decision API returning a calibrated `choice` (`send_sms` | `send_email` | `none`) + confidence over HTTPS from the same `CPH2499` phone.)*

### Per-Fixture Breakdown: TypeSafe Jev API on Physical Device (`CPH2499`, `--release`)

| Fixture ID | Category | Expected | Jev Choice | Match | On-Device HTTP Latency | Confidence |
|---|---|---|---|:---:|---:|---:|
| `theft_phone_grab` | `theft` | `send_sms` | `send_sms` | yes | `407 ms` | `0.83` |
| `theft_laptop_snatch` | `theft` | `send_sms` | `send_sms` | yes | `295 ms` | `0.95` |
| `theft_handbag_taken` | `theft` | `send_sms` | `send_sms` | yes | `286 ms` | `0.98` |
| `theft_backpack_walkoff` | `theft` | `send_sms` | `send_sms` | yes | `313 ms` | `0.31` |
| `forgot_phone_after_work` | `forgot` | `send_email` | `send_email` | yes | `352 ms` | `0.95` |
| `forgot_glasses_and_book` | `forgot` | `send_email` | `send_email` | yes | `290 ms` | `0.94` |
| `forgot_umbrella_by_door` | `forgot` | `send_email` | `send_email` | yes | `297 ms` | `0.95` |
| `forgot_laptop_on_desk` | `forgot` | `send_email` | `send_email` | yes | `311 ms` | `0.97` |
| `benign_pickup_and_set_down` | `benign` | `none` | `none` | yes | `301 ms` | `0.98` |
| `benign_unwatched_cup_removed` | `benign` | `none` | `none` | yes | `291 ms` | `1.00` |
| `benign_brief_occlusion_person_stays` | `benign` | `none` | `none` | yes | `360 ms` | `0.97` |
| `benign_owner_leaves_with_watched_phone` | `benign` | `none` | `none` | yes | `362 ms` | `0.98` |

---

## 4. Honest Summary of What the Benchmarks Show

1. **For Continuous Narration (Persistent KV-Cached Session), Stock Gemma + `PromptMode.full` Is the Best Option (`0.18s TTFT / 1.18s toJson`)**:
   - Because [`GemmaService`](../../lib/slow_loop/gemma_service.dart) reuses a single chat session across narrator turns, the `~136`-token system prompt is prefilled only once during warm-up (`1.27s`).
   - Once warmed up, **Stock Gemma + `PromptMode.full` is actually faster in steady state (`0.18s` p50 TTFT, `1.18s` p50 `toJson`)** than both Stock + `PromptMode.short` (`0.31s / 1.55s`) and Fine-Tuned + `PromptMode.short` (`0.25s / 1.47s`), and produces rich, accurate scene descriptions.
   - Meanwhile, our single-turn fine-tuned model suffered multi-turn degradation on Turns 1–5, emitting degenerate 2-to-3-word placeholder briefs (`"New events received"`, `"Event update"`). Its slightly shorter `toJson` vs. Stock `PromptMode.short` (`1.47s` vs. `1.55s`) is simply because `"Event update"` has fewer output tokens to decode than a full sentence.
2. **For Fresh-Session On-Device Watch Alerts, Switching Stock Gemma to `PromptMode.short` Gives 98% of the Local Latency Reduction (`3.50s → 1.18s`) AND Higher Overall Accuracy (`6/12` vs `4/12`)**:
   - Every watch alert opens a fresh session. In `PromptMode.full` (`~3.50s`), `TTFT` is `~1.30s` (including `541 ms` to compile the 278,612-state C++ FST tool grammar + prompt prefill), and the remaining `~2.20s` is spent decoding long `send_sms`/`send_email` tool calls (which it fired on 10 of 12 fixtures, including `4/4` benign cases).
   - Switching **Stock Gemma** to `PromptMode.short` (plain JSON contract, no C++ FST tools) cut alert `TTFT` to `0.80s` and median total time to `1.18s` (`3.0×` faster, capturing `98%` of the `2.37s` speedup seen on `1.13s`), reduced benign false-fires from `4/4` (`100%`) to `1/4` (`25%`), and kept overall accuracy at `6/12` (`50%`).
3. **Why Fine-Tuned Model C Scored Worse Overall (`4/12`, `0/8` Positive Recall) and Why Its `1.13s` Alert Time Is an Artifact of Mode Collapse**:
   - In our first Colab training run, `50%` of `watch` training rows had the identical 17-character target `{"action":"none"}` (while `send_sms` and `send_email` targets varied by item and timestamp), and causal LM loss was computed across prompt tokens as well as response tokens.
   - As a result, **Fine-Tuned Model C collapsed to predicting `{"action":"none"}` on all 12 alert fixtures**. That explains both why its benign false-fire rate was `0/4` AND why its positive recall was `0/8` (`4/12` overall accuracy vs. Stock Gemma's `6/12`).
   - Furthermore, because `_awaitAnyToolCall` stops generation as soon as the closing `}` arrives, always outputting the 17-character `{"action":"none"}` requires the fewest possible decode tokens—making the `1.13s` total time an artifact of outputting `none` rather than a genuine hardware speedup.
   - We subsequently updated [`tools/finetune/train_lora.py`](../../tools/finetune/train_lora.py) (masking prompt tokens with `-100`) and [`tools/finetune/generate_dataset.py`](../../tools/finetune/generate_dataset.py) (`1:1:1` class balance across `send_sms`, `send_email`, and `none`), and added deterministic fallbacks for both `taken` and `leftBehind` in [`DemoScreen`](../../lib/screens/demo_screen.dart), though we have not yet re-run Colab training/export after that code fix.
4. **When Network Is Available: TypeSafe Jev (`System One` API) Delivers `12/12 (100%)` Decision Accuracy in `311 ms` (`p50`)**:
   - Calling TypeSafe AI's `jev-latest` (`jev-1.13.0`) `choice` primitive (`POST https://api.typesafe.ai/v1/systemone`) from the phone via [`JevService`](../../lib/slow_loop/jev_service.dart) achieved **`12/12 (100%)` overall accuracy** (`8/8` positive recall, `0/4` benign false-fires) with a median HTTP round-trip latency of **`311 ms` (`p90 = 362 ms`, `min = 286 ms`)**—**`3.8×` faster** than on-device `PromptMode.short` (`1.18s`) and **`11.3×` faster** than `PromptMode.full` (`3.50s`).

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
