#!/usr/bin/env python3
"""LoRA fine-tuning script for `google/gemma-4-E2B-it` on `home_brief` JSON events.

Trains a rank-16 LoRA adapter on `tools/finetune/data/train.jsonl`, evaluates on
`tools/finetune/data/eval.jsonl`, and writes a **merged fp16/bf16** HuggingFace
checkpoint (`/tmp/gemma4_e2b_merged`) ready for `litert-torch export_hf`.

Handles three Gemma 4 multimodal specifics automatically:
1. `Gemma4ClippableLinear` wrappers: resolves exact `torch.nn.Linear` submodule
   paths (e.g. `...q_proj.linear` or `...q_proj`) in the language backbone while
   skipping `vision_tower` / `audio_tower` and `Gemma4ClippableLinear` containers.
2. `mm_token_type_ids` / `token_type_ids`: injects zero tensors in the data
   collator when required by `Gemma4ForConditionalGeneration.forward()`.
3. Pre-renders `messages` via `tokenizer.apply_chat_template(..., tokenize=False)`
   so `TRL` does not inject tool schemas from the metadata columns.
"""

from __future__ import annotations

import argparse
import fnmatch
import inspect
from pathlib import Path
import shutil
from typing import Any

from verify_bundle import verify_merged_weights_not_packed4bit

TOKENIZER_ASSET_PATTERNS: tuple[str, ...] = (
    "*token*",
    "*.model",
    "*.jinja",
    "*processor*",
    "generation_config.json",
)

FORBIDDEN_OVERWRITE_SUFFIXES: tuple[str, ...] = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".index.json",
)


def copy_missing_tokenizer_assets(src_snap: Path, output_merged_dir: Path) -> list[str]:
    """Copy tokenizer/template metadata from HF cache without touching model weights.

    `snapshot_download(base_model, allow_patterns=...)` returns the shared snapshot
    directory, which already contains the base `model.safetensors` downloaded by
    `from_pretrained()`. Iterating blindly over `src_snap.iterdir()` would overwrite
    our freshly merged LoRA `model.safetensors` with untrained base weights!
    """
    copied: list[str] = []
    for item in sorted(src_snap.iterdir()):
        if not item.is_file():
            continue
        name = item.name
        if name == "config.json" or any(
            name.endswith(sfx) for sfx in FORBIDDEN_OVERWRITE_SUFFIXES
        ):
            continue
        if not any(fnmatch.fnmatch(name, pat) for pat in TOKENIZER_ASSET_PATTERNS):
            continue
        dst = output_merged_dir / name
        if not dst.exists():
            shutil.copy2(item, dst)
            copied.append(name)
    return copied

TARGET_PROJECTION_NAMES: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
)

SKIP_MULTIMODAL_SUBTREES: tuple[str, ...] = (
    "vision_tower",
    "audio_tower",
    "embed_vision",
    "embed_audio",
    "multi_modal_projector",
)


def find_language_linear_modules(model: Any, linear_cls: type) -> list[str]:
    """Return exact full module names of `torch.nn.Linear` layers in the text backbone.

    In `google/gemma-4-E2B-it`, projections may be wrapped in `Gemma4ClippableLinear`
    whose child `.linear` is the actual `torch.nn.Linear`. Matching `"q_proj"`
    directly hits the outer `Gemma4ClippableLinear` and raises a PEFT `ValueError`.
    By filtering on `isinstance(module, torch.nn.Linear)` and returning full module
    paths, PEFT only ever wraps supported `torch.nn.Linear` layers.
    """
    matched: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, linear_cls):
            continue
        parts = name.split(".")
        if any(skip in parts for skip in SKIP_MULTIMODAL_SUBTREES):
            continue
        if parts[-1] in TARGET_PROJECTION_NAMES or (
            len(parts) >= 2
            and parts[-1] == "linear"
            and parts[-2] in TARGET_PROJECTION_NAMES
        ):
            matched.append(name)
    if not matched:
        raise RuntimeError(
            "No language-backbone torch.nn.Linear modules matched TARGET_PROJECTION_NAMES."
        )
    return matched


def train_and_merge(
    base_model: str,
    train_jsonl: Path,
    eval_jsonl: Path,
    output_merged_dir: Path,
    epochs: int = 3,
    lora_r: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 2e-4,
    batch_size: int = 2,
    grad_accum: int = 8,
) -> None:
    from datasets import load_dataset  # type: ignore
    from peft import LoraConfig, get_peft_model  # type: ignore
    import peft.import_utils  # type: ignore
    import peft.tuners.lora.torchao  # type: ignore
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    from trl import SFTConfig, SFTTrainer  # type: ignore

    # Google Colab pre-installs torchao==0.10.0, which causes peft>=0.19.0's
    # dispatch_torchao() to raise ImportError instead of returning False.
    # We train in native bf16/fp16 (not torchao), so disable the torchao probe.
    peft.import_utils.is_torchao_available = lambda: False
    peft.tuners.lora.torchao.is_torchao_available = lambda: False

    # Tesla T4 (compute capability 7.5) does not support cuBLAS bf16->fp32 GEMM
    # used by TRL's chunked_logprob kernel, even though torch.cuda.is_bf16_supported()
    # returns True via emulation. Only use bf16 on Ampere+ (cc >= 8.0).
    has_native_bf16 = (
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    )
    use_bf16 = has_native_bf16
    use_fp16 = torch.cuda.is_available() and not has_native_bf16
    dtype = (
        torch.bfloat16
        if use_bf16
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )

    try:
        import trl.kernels.chunked_logprob as _clp  # type: ignore

        def _safe_addmm_fp32(
            acc: torch.Tensor, a: torch.Tensor, b: torch.Tensor
        ) -> None:
            try:
                if a.dtype != b.dtype:
                    a = a.to(b.dtype)
                if (
                    a.dtype == torch.bfloat16
                    and a.is_cuda
                    and torch.cuda.get_device_capability(a.device)[0] < 8
                ):
                    acc.add_(
                        torch.matmul(
                            a.to(torch.float16), b.to(torch.float16)
                        ).to(acc.dtype)
                    )
                else:
                    torch.addmm(acc, a, b, out_dtype=torch.float32, out=acc)
            except RuntimeError:
                acc.add_(torch.matmul(a.float(), b.float()).to(acc.dtype))

        _clp._addmm_fp32 = _safe_addmm_fp32
    except Exception:
        pass

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map="auto",
    )

    # Collect forward signature parameters before wrapping with PEFT so our
    # collator knows whether `token_type_ids` / `mm_token_type_ids` are needed.
    forward_params: set[str] = set(
        inspect.signature(model.forward).parameters.keys()
    )
    if hasattr(model, "model") and hasattr(model.model, "forward"):
        forward_params |= set(
            inspect.signature(model.model.forward).parameters.keys()
        )

    target_modules = find_language_linear_modules(model, nn.Linear)
    print(
        f"[train_lora] Matched {len(target_modules)} torch.nn.Linear modules "
        f"(first 3: {target_modules[:3]}) | dtype={dtype}"
    )

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    raw_dataset = load_dataset(
        "json",
        data_files={"train": str(train_jsonl), "eval": str(eval_jsonl)},
    )

    def _to_text(example: dict[str, Any]) -> dict[str, str]:
        rendered = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": rendered}

    remove_cols = list(raw_dataset["train"].column_names)
    dataset = raw_dataset.map(_to_text, remove_columns=remove_cols)

    model_turn_ids: list[int] = tokenizer.encode(
        "<|turn>model\n", add_special_tokens=False
    )

    def gemma4_data_collator(features: list[dict[str, Any]]) -> dict[str, Any]:
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        id_tensors = [
            f["input_ids"].detach().clone().long()
            if isinstance(f["input_ids"], torch.Tensor)
            else torch.tensor(f["input_ids"], dtype=torch.long)
            for f in features
        ]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            id_tensors, batch_first=True, padding_value=pad_id
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            [torch.ones_like(t) for t in id_tensors],
            batch_first=True,
            padding_value=0,
        )
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        # Mask system + user prompt tokens up to and including `<|turn>model\n`
        # so causal LM loss is computed strictly on the assistant JSON output.
        pat_len = len(model_turn_ids)
        if pat_len > 0:
            pat = torch.tensor(model_turn_ids, dtype=torch.long)
            for row_idx in range(input_ids.size(0)):
                row = input_ids[row_idx]
                for pos in range(row.size(0) - pat_len + 1):
                    if torch.equal(row[pos : pos + pat_len], pat):
                        labels[row_idx, : pos + pat_len] = -100
                        break
        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

        # Gemma 3 / Gemma 4 multimodal causal LM forward pass requires
        # token_type_ids / mm_token_type_ids during training even on text-only data.
        if "token_type_ids" in forward_params:
            batch["token_type_ids"] = torch.zeros_like(input_ids)
        if "mm_token_type_ids" in forward_params:
            batch["mm_token_type_ids"] = torch.zeros_like(input_ids)
        return batch

    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(output_merged_dir.parent / "lora_checkpoints"),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 5,
        "logging_steps": 10,
        "eval_strategy": "epoch",
        "save_strategy": "no",
        "report_to": "none",
        "bf16": use_bf16,
        "fp16": use_fp16,
        "seed": 42,
    }
    if "max_length" in sft_sig:
        sft_kwargs["max_length"] = 1024
    elif "max_seq_length" in sft_sig:
        sft_kwargs["max_seq_length"] = 1024
    if "dataset_text_field" in sft_sig:
        sft_kwargs["dataset_text_field"] = "text"

    sft_args = SFTConfig(**sft_kwargs)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["eval"],
        data_collator=gemma4_data_collator,
        args=sft_args,
    )
    trainer.train()

    # Snapshot a single reference projection tensor before merging so we can
    # prove on disk that save_pretrained() wrote merged LoRA weights.
    ref_weight_key = "model.language_model.layers.0.self_attn.q_proj.weight"
    ref_base_tensor = None
    for k, v in trainer.model.state_dict().items():
        if k.endswith("language_model.layers.0.self_attn.q_proj.base_layer.weight"):
            ref_base_tensor = v.detach().float().cpu().clone()
            break

    # Merge LoRA weights back into fp16/bf16 base weights for litert-torch export
    output_merged_dir.mkdir(parents=True, exist_ok=True)
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(output_merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_merged_dir)

    # Ensure raw tokenizer.json / tokenizer.model / chat_template.jinja from base_model
    # are present in output_merged_dir (transformers 5.x fast-tokenizer save quirk),
    # WITHOUT ever overwriting merged model.safetensors or config.json!
    try:
        from huggingface_hub import snapshot_download  # type: ignore

        src_snap = Path(
            snapshot_download(
                base_model,
                allow_patterns=list(TOKENIZER_ASSET_PATTERNS),
            )
        )
        copied = copy_missing_tokenizer_assets(src_snap, output_merged_dir)
        print(f"[train_lora] Copied missing tokenizer assets: {copied}")
    except Exception as exc:
        print(f"[train_lora] Warning copying base tokenizer files: {exc}")

    if ref_base_tensor is not None and (output_merged_dir / "model.safetensors").exists():
        from safetensors import safe_open  # type: ignore

        with safe_open(str(output_merged_dir / "model.safetensors"), framework="pt", device="cpu") as sf:
            if ref_weight_key in sf.keys():
                saved_diff = (sf.get_tensor(ref_weight_key).float() - ref_base_tensor).abs().max().item()
                print(f"[train_lora] Verified on-disk LoRA weight delta ({ref_weight_key}): max_diff={saved_diff:.6f}")
                if saved_diff <= 1e-5:
                    raise RuntimeError(
                        f"Merged {ref_weight_key} has zero delta ({saved_diff}); LoRA weights were not saved!"
                    )

    verify_merged_weights_not_packed4bit(output_merged_dir)
    print(f"Merged fp16/bf16 checkpoint saved and verified at: {output_merged_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="google/gemma-4-E2B-it")
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path(__file__).resolve().parent / "data/train.jsonl",
    )
    parser.add_argument(
        "--eval-jsonl",
        type=Path,
        default=Path(__file__).resolve().parent / "data/eval.jsonl",
    )
    parser.add_argument(
        "--output-merged-dir",
        type=Path,
        default=Path("/tmp/gemma4_e2b_merged"),
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    args = parser.parse_args()

    train_and_merge(
        base_model=args.base_model,
        train_jsonl=args.train_jsonl,
        eval_jsonl=args.eval_jsonl,
        output_merged_dir=args.output_merged_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
    )


if __name__ == "__main__":
    main()
