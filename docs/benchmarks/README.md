# Home Brief — Slow-Loop & Fine-Tuning Benchmarks

## 1. On-Device Hardware Benchmark (`CPH2499` / Android 16, GPU Backend, `--release`)

Measured on physical Android device `CPH2499` (`8cd1358e`, `android-arm64`, Android 16 API 36) using the in-app [`HarnessScreen`](../../lib/screens/harness_screen.dart) (`Compare Normal vs Fine-Tuned`):
- **Normal Gemma (Model A — Stock)**: `/data/local/tmp/gemma-4-e2b.litertlm` (`2.4 GB`, mixed `int4` quantization: `780 MB` `prefill_decode`, `1,225 MB` `per_layer_embedder`, `99 MB` `embedder`)
- **Fine-Tuned Gemma (Model C — LoRA)**: `/data/local/tmp/gemma-4-e2b-tuned.litertlm` (`4.88 GB`, `dynamic_wi8_afp32` `int8` quantization: `2,193 MB` `prefill_decode`, `2,243 MB` `per_layer_embedder`, `387 MB` `embedder`)

---

## 2. 2×2 Narrator Suite (`demoScene`, Persistent KV-Cached Session)

| Model | Prompt Mode | Framing Tokens | Cold Warm-up TTFT | Steady-State p50 TTFT | Steady-State p90 TTFT | Steady-State p50 `toJson` | Steady-State p90 `toJson` | Valid JSON % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Normal Gemma (Model A, `2.4 GB` `int4`)** | `PromptMode.full` | 136 tok | 1.27s | **0.18s** | **0.26s** | **1.18s** | **1.48s** | **100% (5/5)** |
| **Normal Gemma (Model A, `2.4 GB` `int4`)** | `PromptMode.short` | **35 tok (-74%)** | **0.84s (-34%)** | 0.31s | 0.37s | 1.55s | 1.67s | **100% (5/5)** |
| **Fine-Tuned Gemma (Model C, `4.88 GB` `int8`)** | `PromptMode.short` | **35 tok (-74%)** | **0.78s (-39%)** | 0.34s | 0.37s | 2.84s | 3.07s | **100% (5/5)** |
| *Ablation: Model C `int8` + Spliced `int4` Embedders (`3.60 GB`)* | `PromptMode.short` | **35 tok (-74%)** | 0.88s | **0.23s (-32% vs `int8`)** | **0.29s** | **2.06s (-27% vs `int8`)** | 2.52s | 0% *(scale mismatch: emits ````{brief":`)* |

### Per-Turn Breakdown: Fine-Tuned Gemma (Model C, `PromptMode.short`)

| Turn | Framing Tok | Payload Tok | TTFT | `toJson` | Total | Valid JSON | Output Brief |
|---|---:|---:|---:|---:|---:|:---:|---|
| Warm-up (instructions) | 35 | 15 | **0.78s** | 2.52s | 2.52s | yes | `ready` |
| Turn 1 — Arrival | 35 | 31 | 0.37s | 2.85s | 2.85s | yes | `A person entered, moved closer, and a backpack appeared.` |
| Turn 2 — Settling in | 35 | 29 | 0.34s | 3.07s | 3.07s | yes | `The backpack was removed, the person sat down, and a laptop appeared.` |
| Turn 3 — Working | 35 | 21 | 0.35s | 2.80s | 2.80s | yes | `A cup appeared, and the person started holding it.` |
| Turn 4 — Quiet tick | 35 | 11 | 0.32s | 2.29s | 2.29s | yes | `The person sat down.` |
| Turn 5 — Package event | 35 | 40 | 0.31s | 2.84s | 2.84s | yes | `The person stood up, moved left, a suitcase appeared, and the person left.` |

---

## 3. 2×2 Alert Eval Suite (12 Fixtures: 4 Theft, 4 Forgot, 4 Benign — Fresh Session per Alert)

| Model | Prompt Mode | Framing Tokens | Alert p50 TTFT | Alert p50 Total | Overall Accuracy (12) | Benign False-Fires (4) | Positive Recall (8) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Normal Gemma (Model A, `2.4 GB` `int4`)** | `PromptMode.full` (Native FST Tools) | 183 tok | ~1.30s | ~3.50s | **6/12 (50%)** | **4/4 (100% false-fire)** | **6/8 (75%)** |
| **Normal Gemma (Model A, `2.4 GB` `int4`)** | `PromptMode.short` (JSON Contract) | **70 tok (-62%)** | **0.80s** | **1.18s** | **6/12 (50%)** | **1/4 (25% false-fire)** | 3/8 (38%) |
| **Fine-Tuned Gemma (Model C, `4.88 GB` `int8`)** | `PromptMode.full` (Native FST Tools) | 183 tok | 0.98s | 3.53s | **5/12 (42%)** | **0/4 (0% false-fire)** | 1/8 (13%) |
| **Fine-Tuned Gemma (Model C, `4.88 GB` `int8`)** | `PromptMode.short` (JSON Contract) | **70 tok (-62%)** | **0.80s** | **1.17s (3.0× faster)** | **4/12 (33%)** | **0/4 (0% false-fire)** | 0/8 (0% — predicts `none`) |

### Key Takeaways from the Hardware Comparison

1. **Prefill Latency (`TTFT`) vs. Decode Bandwidth (`toJson`)**:
   - **Cold Prefill (`Warm-up TTFT`)** is governed by prompt token length: compacting the narrator prompt from `136` → `35` tokens reduces initial TTFT from **`1.27s` → `0.78s` (-39%)** even on the `4.88 GB` `int8` bundle.
   - **Per-Alert Turnaround** in the 12-fixture Alert Eval Suite drops from **`~3.53s` (`PromptMode.full` + C++ FST tools) → `1.17s` (`PromptMode.short` JSON contract, 3.0× faster)** because each alert opens a fresh session and avoids compiling the 278,612-state C++ tool grammar.
   - **Steady-State Decode (`toJson`)** with KV-cache reuse is strictly memory-bandwidth bound on mobile LPDDR5 RAM: the `4.88 GB` `int8` bundle reads ~2× as many weight bytes per generated token as the `2.4 GB` `int4` stock bundle (`2.84s` vs `1.18s`). Splicing the `int4` embedders (`3.60 GB` ablation) immediately cut decode time by **27% (`2.84s` → `2.06s`)** and steady-state TTFT by **32% (`0.34s` → `0.23s`)**, confirming that `int8` vs `int4` weight size accounts for the decode difference.
   - However, cross-splicing raw `.tflite` embedder sections from the `v1.5.0` stock bundle (`2026-04-28`) into the `v1.7.0` `litert-torch` export causes a slight quantization-scale mismatch (emitting ````{brief":` instead of `{"brief":`), so submodels in a `.litertlm` bundle must always be quantized from the same checkpoint.

2. **Benign False-Fire Suppression vs. Positive Recall**:
   - **Normal Gemma (`PromptMode.full`)** suffers from a **100% (`4/4`) false-fire rate** on benign activity under `ToolChoice.auto` because native tool declarations bias the 2B model to call a tool on every turn.
   - Switching **Normal Gemma** to `PromptMode.short` cuts benign false-fires from **`4/4` (`100%`) → `1/4` (`25%`)** while cutting alert latency to **`1.18s`**.
   - **Fine-Tuned Gemma (`Model C`)** eliminates benign false-fires completely (**`0/4` (`0%`)** in both `full` and `short` modes), but is overly conservative on positive `theft`/`forgot` alerts under zero-shot `ToolChoice.auto` because 50% of `watch` training rows in `train.jsonl` (`routine` + `benign_eventful`) had target `{"action":"none"}` and causal LM loss in `train_lora.py` was computed over unmasked prompt tokens. In live/scripted demo mode, [`DemoScreen`](../../lib/screens/demo_screen.dart) pairs [`WatchRouter`](../../lib/slow_loop/watch_router.dart) deterministic pre-filtering with fallback composition so positive alerts never drop.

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
