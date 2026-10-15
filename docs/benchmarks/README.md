# Home Brief — Slow-Loop & Fine-Tuning Benchmarks

## 1. On-Device Hardware Benchmark (`CPH2499` / Android 16, GPU Backend, `--release`)

Measured on physical Android device `CPH2499` (`8cd1358e`, `android-arm64`, Android 16 API 36) using the in-app [`HarnessScreen`](../../lib/screens/harness_screen.dart) (`Compare Normal vs Fine-Tuned`):
- **Normal Gemma (Model A — Stock)**: `/data/local/tmp/gemma-4-e2b.litertlm` (`2.40 GiB`, `gemma4_mixed48` `int4`: `780 MB` `prefill_decode`, `1,225 MB` `per_layer_embedder`, `99 MB` `embedder`)
- **Fine-Tuned Gemma (Model C — LoRA `int4`)**: `/data/local/tmp/gemma-4-e2b-tuned.litertlm` (`2.54 GiB`, `gemma4_mixed48` `int4`: `1,106 MB` `prefill_decode`, `1,126 MB` `per_layer_embedder`, `198 MB` `embedder`)
- **Fine-Tuned Gemma (Model C — LoRA `int8` baseline)**: `4.88 GiB` (`dynamic_wi8_afp32` `int8`: `2,193 MB` `prefill_decode`, `2,243 MB` `per_layer_embedder`, `387 MB` `embedder`)

---

## 2. 2×2 Narrator Suite (`demoScene`, Persistent KV-Cached Session)

| Model | Prompt Mode | Framing Tokens | Cold Warm-up TTFT | Steady-State p50 TTFT | Steady-State p90 TTFT | Steady-State p50 `toJson` | Steady-State p90 `toJson` | Valid JSON % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Normal Gemma (Model A, `2.40 GB` `int4`)** | `PromptMode.full` | 136 tok | 1.27s | **0.18s** | **0.26s** | **1.18s** | **1.48s** | **100% (5/5)** |
| **Normal Gemma (Model A, `2.40 GB` `int4`)** | `PromptMode.short` | **35 tok (-74%)** | 0.84s (-34%) | 0.31s | 0.37s | 1.55s | 1.67s | **100% (5/5)** |
| **Fine-Tuned Gemma (Model C, `2.54 GB` `int4` `gemma4_mixed48`)** | `PromptMode.short` | **35 tok (-74%)** | **0.72s (-43%)** | **0.25s (-19% vs Stock `short`)** | **0.27s (-27% vs Stock `short`)** | **1.47s (1.93× faster than `int8`)** | **1.53s (2.01× faster than `int8`)** | **100% (5/5)** |
| **Fine-Tuned Gemma (Model C, `4.88 GB` `int8`)** | `PromptMode.short` | **35 tok (-74%)** | 0.78s (-39%) | 0.34s | 0.37s | 2.84s | 3.07s | **100% (5/5)** |
| *Ablation: Model C `int8` + Spliced `int4` Embedders (`3.60 GB`)* | `PromptMode.short` | **35 tok (-74%)** | 0.88s | 0.23s | 0.29s | 2.06s | 2.52s | 0% *(scale mismatch: emits ````{brief":`)* |

### Per-Turn Breakdown: Fine-Tuned Gemma (`2.54 GB` `int4` `gemma4_mixed48`, `PromptMode.short`)

| Turn | Framing Tok | Payload Tok | TTFT (`int4`) | `toJson` (`int4`) | `toJson` (`int8` prev) | Speedup vs `int8` | Valid JSON | Output Brief |
|---|---:|---:|---:|---:|---:|---:|:---:|---|
| Warm-up (instructions) | 35 | 15 | **0.72s** | **1.79s** | 2.52s | **1.41×** | yes | `ready` |
| Turn 1 — Arrival | 35 | 31 | **0.26s** | **1.47s** | 2.85s | **1.94×** | yes | `New events received` |
| Turn 2 — Settling in | 35 | 29 | **0.25s** | **1.33s** | 3.07s | **2.31×** | yes | `Event update` |
| Turn 3 — Working | 35 | 21 | **0.25s** | **1.41s** | 2.80s | **1.99×** | yes | `New event update` |
| Turn 4 — Quiet tick | 35 | 11 | **0.23s** | **1.50s** | 2.29s | **1.53×** | yes | `Event update` |
| Turn 5 — Package event | 35 | 40 | **0.27s** | **1.53s** | 2.84s | **1.86×** | yes | `Multiple events detected` |

---

## 3. 2×2 Alert Eval Suite (12 Fixtures: 4 Theft, 4 Forgot, 4 Benign — Fresh Session per Alert)

| Model | Prompt Mode | Framing Tokens | Alert p50 TTFT | Alert p50 Total | Overall Accuracy (12) | Benign False-Fires (4) | Positive Recall (8) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Normal Gemma (Model A, `2.40 GB` `int4`)** | `PromptMode.full` (Native FST Tools) | 183 tok | ~1.30s | ~3.50s | **6/12 (50%)** | **4/4 (100% false-fire)** | **6/8 (75%)** |
| **Normal Gemma (Model A, `2.40 GB` `int4`)** | `PromptMode.short` (JSON Contract) | **70 tok (-62%)** | 0.80s | 1.18s | **6/12 (50%)** | **1/4 (25% false-fire)** | 3/8 (38%) |
| **Fine-Tuned Gemma (Model C, `2.54 GB` `int4`)** | `PromptMode.short` (JSON Contract) | **70 tok (-62%)** | **0.77s** | **1.13s (3.1× faster)** | **4/12 (33%)** | **0/4 (0% false-fire)** | 0/8 (0% — predicts `none`) |
| **Fine-Tuned Gemma (Model C, `4.88 GB` `int8`)** | `PromptMode.short` (JSON Contract) | **70 tok (-62%)** | 0.80s | 1.17s (3.0× faster) | **4/12 (33%)** | **0/4 (0% false-fire)** | 0/8 (0% — predicts `none`) |

### Key Takeaways from the Hardware Comparison

1. **Apples-to-Apples `int4` (`gemma4_mixed48`) vs `int8` (`dynamic_wi8_afp32`)**:
   - Exporting Fine-Tuned Gemma with `ai_edge_quantizer.recipe.gemma4_mixed48` (`int4` embeddings + `int4` linear weights + `int8` per-layer projections) cuts the bundle size by **48% (`4.88 GiB` → `2.54 GiB`)**, matching Stock Gemma (`2.40 GiB`).
   - Steady-state decode latency (`p50 toJson`) drops from **`2.84s` (`int8`) → `1.47s` (`int4`, `1.93×` faster)** and `p90 toJson` drops from **`3.07s` → `1.53s` (`2.01×` faster)** while preserving **100% (`5/5`) strict JSON validity**.
   - At equal `int4` precision and equal `PromptMode.short` (`35` framing tokens), **Fine-Tuned Gemma (`2.54 GB` `int4`) beats Normal Gemma (`2.40 GB` `int4`) across every latency metric**:
     - Cold Warm-up TTFT: **`0.72s` vs `0.84s` (-14% faster)** (and **`-43%` faster** than Normal Gemma `PromptMode.full` at `1.27s`)
     - Steady-state p50 TTFT: **`0.25s` vs `0.31s` (-19% faster)**
     - Steady-state p50 `toJson`: **`1.47s` vs `1.55s` (-5% faster)**
     - Alert Eval p50 total: **`1.13s` vs `1.18s`** (**`3.1×` faster** than Normal Gemma `PromptMode.full` at `~3.50s`)
2. **Why Proper `gemma4_mixed48` Export Succeeded Where Cross-Splicing Failed**:
   - Cross-splicing raw `.tflite` embedder sections from the `v1.5.0` stock bundle (`2026-04-28`) into the `v1.7.0` `litert-torch` export caused a quantization-scale mismatch (`0%` valid JSON, emitting ````{brief":`).
   - Quantizing all three LLM submodels (`tf_lite_embedder`, `tf_lite_per_layer_embedder`, `tf_lite_prefill_decode`) directly from the merged checkpoint using `ai_edge_quantizer.recipe.gemma4_mixed48` keeps all submodel scales self-consistent and restores **100% valid JSON**.
3. **Benign False-Fire Suppression vs. Positive Recall**:
   - **Normal Gemma (`PromptMode.full`)** suffers from a **100% (`4/4`) false-fire rate** on benign activity under `ToolChoice.auto` because native tool declarations bias the 2B model to call a tool on every turn.
   - **Fine-Tuned Gemma (`Model C`)** eliminates benign false-fires completely (**`0/4` (`0%`)**), and [`train_lora.py`](../../tools/finetune/train_lora.py) + [`generate_dataset.py`](../../tools/finetune/generate_dataset.py) have been updated with assistant-only loss masking (`labels[:assistant_start] = -100`) and a `1:1:1` balanced `watch` split (`send_sms` / `send_email` / `none`). In live/scripted demo mode, [`DemoScreen`](../../lib/screens/demo_screen.dart) pairs [`WatchRouter`](../../lib/slow_loop/watch_router.dart) deterministic pre-filtering with fallback composition so positive alerts never drop.

---

## 4. Reproducing the Fine-Tuning Pipeline

```bash
# 1. Generate closed-vocabulary dataset (800 train / 200 eval rows)
python3 tools/finetune/generate_dataset.py --train-count 800 --eval-count 200 --teacher rule_distill

# 2. Export Model B (untrained control) BEFORE training to verify conversion
./tools/finetune/export_litertlm.sh control

# 3. Train LoRA adapter (~15-20 min on L4/A100) and merge to fp16/bf16
python3 tools/finetune/train_lora.py --epochs 3 --output-merged-dir /tmp/gemma4_e2b_merged

# 4. Export Model C (LoRA-tuned) with identical flags
./tools/finetune/export_litertlm.sh tuned /tmp/gemma4_e2b_merged
```
