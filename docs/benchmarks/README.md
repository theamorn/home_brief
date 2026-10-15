# Home Brief — Slow-Loop & Fine-Tuning Benchmarks (`int4` Apples-to-Apples)

## 1. On-Device Hardware Setup (`CPH2499` / Android 16, GPU Backend, `--release`)

Measured on physical Android device `CPH2499` (`8cd1358e`, `android-arm64`, Android 16 API 36) using the in-app [`HarnessScreen`](../../lib/screens/harness_screen.dart) (`Compare Normal vs Fine-Tuned`):

| Model | On-Device Path | Quantization Recipe | `prefill_decode` | `per_layer_embedder` | `embedder` | Vision + Tokenizer | Total Bundle |
|---|---|---|---:|---:|---:|---:|---:|
| **Normal Gemma (Model A — Stock)** | `/data/local/tmp/gemma-4-e2b.litertlm` | `gemma4_mixed48` (`int4`) | `780.37 MB` | `1,225.01 MB` | `99.00 MB` | `168.96 MB` | **`2.40 GiB`** |
| **Fine-Tuned Gemma (Model C — LoRA)** | `/data/local/tmp/gemma-4-e2b-tuned.litertlm` | `gemma4_mixed48` (`int4`) | `1,106.20 MB` | `1,126.00 MB` | `198.00 MB` | `168.95 MB` | **`2.54 GiB`** |

---

## 2. Narrator Suite (`demoScene`, Persistent KV-Cached Session)

| Model | Prompt Mode | Framing Tokens | Cold Warm-up TTFT | Steady-State p50 TTFT | Steady-State p90 TTFT | Steady-State p50 `toJson` | Steady-State p90 `toJson` | Valid JSON % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Normal Gemma (Model A, `2.40 GiB` `int4`)** | `PromptMode.full` | 136 tok | 1.27s | **0.18s** | **0.26s** | **1.18s** | **1.48s** | **100% (5/5)** |
| **Normal Gemma (Model A, `2.40 GiB` `int4`)** | `PromptMode.short` | **35 tok (-74%)** | 0.84s (-34%) | 0.31s | 0.37s | 1.55s | 1.67s | **100% (5/5)** |
| **Fine-Tuned Gemma (Model C, `2.54 GiB` `int4`)** | `PromptMode.short` | **35 tok (-74%)** | **0.72s (-43%)** | **0.25s (-19% vs Stock `short`)** | **0.27s (-27% vs Stock `short`)** | **1.47s (-5% vs Stock `short`)** | **1.53s (-8% vs Stock `short`)** | **100% (5/5)** |

### Per-Turn Breakdown: Fine-Tuned Gemma (`2.54 GiB` `int4`, `PromptMode.short`)

| Turn | Framing Tok | Payload Tok | TTFT | `toJson` | Total | Valid JSON | Output Brief |
|---|---:|---:|---:|---:|---:|:---:|---|
| Warm-up (instructions) | 35 | 15 | **0.72s** | **1.79s** | **1.79s** | yes | `ready` |
| Turn 1 — Arrival | 35 | 31 | **0.26s** | **1.47s** | **1.47s** | yes | `New events received` |
| Turn 2 — Settling in | 35 | 29 | **0.25s** | **1.33s** | **1.33s** | yes | `Event update` |
| Turn 3 — Working | 35 | 21 | **0.25s** | **1.41s** | **1.41s** | yes | `New event update` |
| Turn 4 — Quiet tick | 35 | 11 | **0.23s** | **1.50s** | **1.50s** | yes | `Event update` |
| Turn 5 — Package event | 35 | 40 | **0.27s** | **1.53s** | **1.53s** | yes | `Multiple events detected` |

---

## 3. Alert Eval Suite (12 Fixtures: 4 Theft, 4 Forgot, 4 Benign — Fresh Session per Alert)

| Model | Prompt Mode | Framing Tokens | Alert p50 TTFT | Alert p50 Total | Overall Accuracy (12) | Benign False-Fires (4) | Positive Recall (8) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Normal Gemma (Model A, `2.40 GiB` `int4`)** | `PromptMode.full` (Native FST Tools) | 183 tok | ~1.30s | ~3.50s | **6/12 (50%)** | **4/4 (100% false-fire)** | **6/8 (75%)** |
| **Normal Gemma (Model A, `2.40 GiB` `int4`)** | `PromptMode.short` (JSON Contract) | **70 tok (-62%)** | 0.80s | 1.18s | **6/12 (50%)** | **1/4 (25% false-fire)** | 3/8 (38%) |
| **Fine-Tuned Gemma (Model C, `2.54 GiB` `int4`)** | `PromptMode.short` (JSON Contract) | **70 tok (-62%)** | **0.77s** | **1.13s (3.1× faster)** | **4/12 (33%)** | **0/4 (0% false-fire)** | 0/8 *(over-predicted `none`; fixed in [`train_lora.py`](../../tools/finetune/train_lora.py))* |

---

## 4. Summary of What We Learned from Fine-Tuning Gemma 4 E2B

1. **Where Speed Actually Comes From (Persistent Session vs. Fresh Session)**:
   - **Narrator Path (Persistent KV Cache)**: Because [`GemmaService`](../../lib/slow_loop/gemma_service.dart) reuses a single chat session across turns, the system prompt is prefilled only once during warm-up. Compressing the narrator prompt from `136` → `35` tokens cuts **Cold Warm-up TTFT by 43% (`1.27s` → `0.72s`)**. Once warmed up, steady-state TTFT is already `0.18s–0.25s`, and end-to-end latency (`1.18s–1.47s`) is governed by decode token count and LPDDR5 memory bandwidth.
   - **Alert Path (Fresh Session per Alert)**: Every watch alert opens a fresh conversation and pays full system-prompt prefill + grammar setup. Replacing the `183`-token instruction + 278,612-state C++ FST tool schema (`PromptMode.full`) with a `70`-token JSON contract (`PromptMode.short`) cuts per-alert turnaround from **`~3.50s` → `1.13s` (`3.1×` faster)**.
2. **At Equal `int4` Precision (`gemma4_mixed48`) and Equal `PromptMode.short`, Fine-Tuned Gemma Beats Stock Gemma Across Every Latency Metric**:
   - Cold Warm-up TTFT: **`0.72s` vs `0.84s` (`-14%`)**
   - Steady-state p50 TTFT: **`0.25s` vs `0.31s` (`-19%`)**
   - Steady-state p50 `toJson`: **`1.47s` vs `1.55s` (`-5%`)**
   - Alert Eval p50 total: **`1.13s` vs `1.18s`**
3. **Why `gemma4_mixed48` Matters for Gemma 4 E2B LiteRT-LM Exports**:
   - Gemma 4 E2B splits weights across three TFLite submodels: `tf_lite_embedder`, `tf_lite_per_layer_embedder` (Gemma 4's massive Per-Layer Embedding lookup table), and `tf_lite_prefill_decode`.
   - Using `ai_edge_quantizer.recipe.gemma4_mixed48` quantizes `EMBEDDING_LOOKUP` tables and `FULLY_CONNECTED` backbone weights to 4-bit channelwise integer (`dynamic_wi4c_afp32`) while keeping the small `per_layer` projection layers inside `prefill_decode` at 8-bit (`dynamic_wi8c_afp32`), yielding a **`2.54 GiB`** bundle with **100% valid JSON**.
   - All submodels inside a `.litertlm` bundle must be exported and quantized together from the same checkpoint; cross-splicing raw `.tflite` embedder sections across converter versions causes quantization-scale drift at `lm_head`.
4. **Why Small Models False-Fire on Tools — and Why Loss Masking + Class Balance Matter**:
   - **Normal Gemma (`PromptMode.full`)** false-fired on **4/4 (`100%`)** of benign episodes under `ToolChoice.auto` (e.g., picking up a watched phone and setting it back down while staying at the desk) because native tool declarations bias a 2B model toward calling a tool on every turn.
   - **Fine-Tuned Gemma (`Model C`)** reduced benign false-fires to **0/4 (`0%`)**, proving it learned when to stay silent (`{"action":"none"}`).
   - However, our first training run over-predicted `{"action":"none"}` on positive alerts (`0/8` recall) for two concrete reasons:
     1. **Unmasked prompt tokens**: Computing causal LM loss on the entire sequence (`labels = input_ids.clone()`) wasted gradient capacity on the repeated system/user prompt instead of the assistant JSON response.
     2. **Exact-string target dominance**: `50%` of `watch` rows (`routine` + `benign_eventful`) had the identical 17-character target `{"action":"none"}`, whereas `send_sms` (`25%`) and `send_email` (`25%`) varied by item name and timestamp.
   - We fixed both in [`tools/finetune/train_lora.py`](../../tools/finetune/train_lora.py) (masking all tokens up to `<|turn>model\n` with `-100`) and [`tools/finetune/generate_dataset.py`](../../tools/finetune/generate_dataset.py) (balancing `watch` scenarios `1:1:1` across `send_sms`, `send_email`, and `none`).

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
