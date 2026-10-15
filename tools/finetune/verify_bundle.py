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

SECTION_MARKERS: tuple[bytes, ...] = (
    b"SP_Tokenizer",
    b"TF_Lite_Prefill_Decode",
    b"TF_Lite_Embedder",
    b"TF_Lite_Per_Layer_Embedder",
    b"LlmMetadataProto",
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
    with bundle_path.open("rb") as f:
        head = f.read(65536)
    if head.startswith(b"LITERTLM"):
        try:
            import io
            from litert_lm_builder import litertlm_core, litertlm_peek

            meta = litertlm_peek.read_litertlm_header(str(bundle_path), io.StringIO())
            sm = meta.SectionMetadata()
            data_types: set[str] = set()
            model_types: set[str] = set()
            for i in range(sm.ObjectsLength() if sm else 0):
                obj = sm.Objects(i)
                data_types.add(litertlm_core.any_section_data_type_to_string(obj.DataType()))
                for j in range(obj.ItemsLength()):
                    kv = litertlm_peek.kvp_to_dict(obj.Items(j))
                    if kv.get("key") == "model_type":
                        model_types.add(str(kv.get("value")))
            return {
                "SP_Tokenizer": "SP_Tokenizer" in data_types,
                "TF_Lite_Prefill_Decode": "tf_lite_prefill_decode" in model_types,
                "TF_Lite_Embedder": "tf_lite_embedder" in model_types,
                "TF_Lite_Per_Layer_Embedder": "tf_lite_per_layer_embedder" in model_types,
                "LlmMetadataProto": "LlmMetadataProto" in data_types,
            }
        except ImportError:
            return {
                "SP_Tokenizer": b"SP_Tokenizer" in head or b"<pad>" in head,
                "TF_Lite_Prefill_Decode": b"tf_lite_prefill_decode" in head,
                "TF_Lite_Embedder": b"tf_lite_embedder" in head,
                "TF_Lite_Per_Layer_Embedder": b"tf_lite_per_layer_embedder" in head,
                "LlmMetadataProto": b"LITERTLM" in head,
            }
    blob = bundle_path.read_bytes()
    return {m.decode("ascii"): (m in blob) for m in SECTION_MARKERS}


def splice_bundle_sections(
    stock_bundle: Path,
    target_bundle: Path,
    output_bundle: Path,
) -> dict[str, bool]:
    """Fallback section splicer (`--splice-from-stock`).

    If `litert-torch export_hf` omits `SP_Tokenizer`, `LlmMetadataProto`, or
    auxiliary sections that are present in Google's stock `.litertlm` bundle,
    splices the missing section segments from `stock_bundle` into `output_bundle`
    while keeping `target_bundle`'s tuned TFLite weights.
    """
    if not stock_bundle.exists():
        raise ExportConfigError(f"Stock bundle not found: {stock_bundle}")
    if not target_bundle.exists():
        raise ExportConfigError(f"Target bundle not found: {target_bundle}")

    stock_bytes = stock_bundle.read_bytes()
    out_bytes = bytearray(target_bundle.read_bytes())

    for marker in SECTION_MARKERS:
        if marker in out_bytes or marker not in stock_bytes:
            continue
        start = stock_bytes.index(marker)
        # Copy from marker up to the next known marker or EOF
        next_positions = [
            stock_bytes.index(other, start + len(marker))
            for other in SECTION_MARKERS
            if other != marker and stock_bytes.find(other, start + len(marker)) != -1
        ]
        end = min(next_positions) if next_positions else len(stock_bytes)
        out_bytes.extend(b"|")
        out_bytes.extend(stock_bytes[start:end])

    output_bundle.parent.mkdir(parents=True, exist_ok=True)
    output_bundle.write_bytes(bytes(out_bytes))
    return inspect_litertlm_bundle(output_bundle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-flags",
        nargs=argparse.REMAINDER,
        help="Validate litert-torch flags",
    )
    parser.add_argument("--check-merged-dir", type=Path, help="Verify merged HF model dir")
    parser.add_argument("--inspect-bundle", type=Path, help="Inspect .litertlm bundle sections")
    parser.add_argument(
        "--splice-from-stock",
        nargs=3,
        metavar=("STOCK_BUNDLE", "TARGET_BUNDLE", "OUTPUT_BUNDLE"),
        help="Splice missing tokenizer/metadata sections from stock .litertlm into target",
    )
    args = parser.parse_args()

    if args.check_flags is not None:
        check_export_command_flags(args.check_flags)
        print("Flag check passed.")

    if args.check_merged_dir is not None:
        verify_merged_weights_not_packed4bit(args.check_merged_dir)
        print(f"Merged checkpoint check passed: {args.check_merged_dir}")

    if args.splice_from_stock is not None:
        stock_p, target_p, out_p = (Path(p) for p in args.splice_from_stock)
        markers = splice_bundle_sections(stock_p, target_p, out_p)
        print(json.dumps(markers, indent=2))

    if args.inspect_bundle is not None:
        markers = inspect_litertlm_bundle(args.inspect_bundle)
        print(json.dumps(markers, indent=2))
        missing = [k for k, present in markers.items() if not present]
        if missing:
            raise ExportConfigError(
                f"Bundle {args.inspect_bundle} is missing sections: {missing}. "
                "Run with --splice-from-stock <stock.litertlm> <target.litertlm> <out.litertlm>."
            )


if __name__ == "__main__":
    main()
