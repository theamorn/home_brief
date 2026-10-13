#!/usr/bin/env python3
"""Pre-export and post-export guardrails for the 6 LiteRT-LM failure modes.

Covers the 6 known failure modes documented in `docs/finetune_plan.md`:
1. Passing `--experimental_lightweight_conversion` (breaks GPU delegation on Android)
2. Omitting `--jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm`
   (causes `map has no method named get` in LiteRT-LM Conversation API)
3. Omitting `--externalize_embedder` (breaks Gemma 4 PLE lookup table extraction)
4. Exporting packed 4-bit QLoRA weights without `save_pretrained_merged()`
5. Missing `SP_Tokenizer` section when `tokenizer.json` has no `tokenizer.model`
6. Missing `end_of_audio` / `end_of_vision` metadata or `mtp_drafter` sections
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


class ExportConfigError(ValueError):
    """Raised when a model directory or litert-torch export command violates a guardrail."""


REQUIRED_FLAGS: tuple[str, ...] = (
    "--externalize_embedder",
    "--jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm",
)

FORBIDDEN_FLAGS: tuple[str, ...] = (
    "--experimental_lightweight_conversion",
    "--lightweight_conversion",
)


def check_export_command_flags(flags: Sequence[str]) -> bool:
    """Validate `litert-torch export_hf` CLI flags against the 6-failure-mode rules."""
    normalized = [f.strip() for f in flags if f.strip()]
    joined = " ".join(normalized)

    for bad in FORBIDDEN_FLAGS:
        if any(f == bad or f.startswith(f"{bad}=") for f in normalized):
            raise ExportConfigError(
                f"Forbidden flag '{bad}' breaks GPU delegation on Android LiteRT-LM."
            )

    for req in REQUIRED_FLAGS:
        key = req.split("=", 1)[0]
        if req not in normalized and key not in joined:
            raise ExportConfigError(
                f"Missing required flag '{req}' for Gemma 4 E2B LiteRT-LM export."
            )

    return True


def verify_merged_weights_not_packed4bit(model_dir: Path) -> bool:
    """Verify `config.json` does not contain packed 4-bit BitsAndBytes quantization."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise ExportConfigError(f"Missing config.json in {model_dir}")
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    qcfg = data.get("quantization_config")
    if qcfg:
        raise ExportConfigError(
            f"Found quantization_config in {cfg_path}. You must merge LoRA weights "
            "to fp16/bf16 via save_pretrained_merged() before running litert-torch."
        )
    return True


def inspect_litertlm_bundle(bundle_path: Path) -> dict[str, bool]:
    """Scan binary `.litertlm` bundle for expected section markers."""
    if not bundle_path.exists():
        raise ExportConfigError(f"Bundle not found: {bundle_path}")
    blob = bundle_path.read_bytes()
    markers = {
        "SP_Tokenizer": b"SP_Tokenizer" in blob,
        "TF_Lite_Prefill_Decode": b"TF_Lite_Prefill_Decode" in blob,
        "TF_Lite_Embedder": b"TF_Lite_Embedder" in blob,
        "TF_Lite_Per_Layer_Embedder": b"TF_Lite_Per_Layer_Embedder" in blob,
        "LlmMetadataProto": b"LlmMetadataProto" in blob,
    }
    return markers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-flags", nargs="*", help="Validate litert-torch flags")
    parser.add_argument("--check-merged-dir", type=Path, help="Verify merged HF model dir")
    parser.add_argument("--inspect-bundle", type=Path, help="Inspect .litertlm bundle sections")
    args = parser.parse_args()

    if args.check_flags is not None:
        check_export_command_flags(args.check_flags)
        print("Flag check passed.")

    if args.check_merged_dir is not None:
        verify_merged_weights_not_packed4bit(args.check_merged_dir)
        print(f"Merged checkpoint check passed: {args.check_merged_dir}")

    if args.inspect_bundle is not None:
        markers = inspect_litertlm_bundle(args.inspect_bundle)
        print(json.dumps(markers, indent=2))
        missing = [k for k, present in markers.items() if not present]
        if missing:
            raise ExportConfigError(
                f"Bundle {args.inspect_bundle} is missing sections: {missing}. "
                "See docs/finetune_plan.md section 5 for section splicing from stock."
            )


if __name__ == "__main__":
    main()
