# Home Brief — Slow-Loop & Fine-Tuning Benchmarks

Paste the markdown tables exported from `HarnessScreen` (**Copy results** button) here after running on your Android test device in **Airplane Mode (`--profile`)**.

## 1. Three-Model Control Group (`PromptMode.short`, GPU, KV Cache ON)

| Bundle | Description | Narrator p50 TTFT | Narrator p50 `toJson` | Narrator p90 `toJson` | JSON Valid % | Alert Eval Accuracy (`ToolChoice.auto`) | Benign False-Fire Rate |
|---|---|---|---|---|---|---|---|
| **Model A** | Google stock `gemma-4-E2B-it.litertlm` | TBD | TBD | TBD | TBD | TBD | TBD |
| **Model B** | Untrained `google/gemma-4-E2B-it` (`./tools/finetune/export_litertlm.sh control`) | TBD | TBD | TBD | TBD | TBD | TBD |
| **Model C** | LoRA-tuned + merged (`./tools/finetune/export_litertlm.sh tuned`) | TBD | TBD | TBD | TBD | TBD | TBD |

- **A → C:** Total user-perceived improvement over Google's stock bundle.
- **B → C:** Pure LoRA fine-tuning effect (identical `litert-torch` conversion flags and quantization recipe).

## 2. 2×2 Prompt-Compression vs. Fine-Tuning Ablation Grid

| Model \ Prompt Framing | `PromptMode.full` (~1,000 framing tok) | `PromptMode.short` (~40 framing tok) |
|---|---|---|
| **Model B (Untrained Control)** | p50 `toJson`: TBD · JSON ok: TBD · Alert acc: TBD | p50 `toJson`: TBD · JSON ok: TBD · Alert acc: TBD |
| **Model C (LoRA Fine-Tuned)** | p50 `toJson`: TBD · JSON ok: TBD · Alert acc: TBD | p50 `toJson`: TBD · JSON ok: TBD · Alert acc: TBD |

## 3. Reproducing the Pipeline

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
