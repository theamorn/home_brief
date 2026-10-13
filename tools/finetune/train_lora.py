#!/usr/bin/env python3
"""LoRA fine-tuning script for `google/gemma-4-E2B-it` on `home_brief` JSON events.

Trains a rank-16 LoRA adapter on `tools/finetune/data/train.jsonl`, evaluates on
`tools/finetune/data/eval.jsonl`, and writes a **merged fp16/bf16** HuggingFace
checkpoint (`/tmp/gemma4_e2b_merged`) ready for `litert-torch export_hf`.

IMPORTANT: Never pass unmerged PEFT adapters or 4-bit packed BitsAndBytes
weights directly to `litert-torch`; this script always merges the adapter into
fp16/bf16 weights and runs `verify_merged_weights_not_packed4bit()` before exit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from verify_bundle import verify_merged_weights_not_packed4bit


def train_and_merge(
    base_model: str,
    train_jsonl: Path,
    eval_jsonl: Path,
    output_merged_dir: Path,
    epochs: int = 3,
    lora_r: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 2e-4,
) -> None:
    from datasets import load_dataset  # type: ignore
    from peft import LoraConfig, get_peft_model  # type: ignore
    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    from trl import SFTConfig, SFTTrainer  # type: ignore

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map="auto",
    )

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    dataset = load_dataset(
        "json",
        data_files={"train": str(train_jsonl), "eval": str(eval_jsonl)},
    )

    sft_args = SFTConfig(
        output_dir=str(output_merged_dir.parent / "lora_checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        max_seq_length=1024,
        bf16=torch.cuda.is_available(),
        fp16=not torch.cuda.is_available(),
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["eval"],
        args=sft_args,
    )
    trainer.train()

    # Merge LoRA weights back into fp16/bf16 base weights for litert-torch export
    output_merged_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(output_merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_merged_dir)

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
    args = parser.parse_args()

    train_and_merge(
        base_model=args.base_model,
        train_jsonl=args.train_jsonl,
        eval_jsonl=args.eval_jsonl,
        output_merged_dir=args.output_merged_dir,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
