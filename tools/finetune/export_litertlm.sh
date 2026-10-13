#!/bin/sh
# Exports either:
#   Model B (untrained control): ./tools/finetune/export_litertlm.sh control
#   Model C (LoRA-tuned merged): ./tools/finetune/export_litertlm.sh tuned /tmp/gemma4_e2b_merged
#
# Both modes use the exact same litert-torch flags so Model B vs Model C isolates
# the pure fine-tuning effect (while Model A vs Model C shows the total speedup
# vs Google's stock .litertlm bundle).

set -eu

MODE="${1:-control}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_ROOT="${OUT_ROOT:-/tmp/litertlm_out}"

FLAGS="
  --task=image_text_to_text
  --quantization_recipe=dynamic_wi8_afp32
  --externalize_embedder
  --jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm
  --bundle_litert_lm
"

# Pre-flight flag verification (rejects --experimental_lightweight_conversion, etc.)
# shellcheck disable=SC2086
python3 "$SCRIPT_DIR/verify_bundle.py" --check-flags $FLAGS

if [ "$MODE" = "control" ]; then
  MODEL_SRC="google/gemma-4-E2B-it"
  OUT_DIR="$OUT_ROOT/model_b_control"
  echo "[export_litertlm] Exporting Model B (untrained control) from $MODEL_SRC -> $OUT_DIR"
elif [ "$MODE" = "tuned" ]; then
  MODEL_SRC="${2:-/tmp/gemma4_e2b_merged}"
  OUT_DIR="$OUT_ROOT/model_c_tuned"
  python3 "$SCRIPT_DIR/verify_bundle.py" --check-merged-dir "$MODEL_SRC"
  echo "[export_litertlm] Exporting Model C (LoRA-tuned merged) from $MODEL_SRC -> $OUT_DIR"
else
  echo "Usage: $0 [control|tuned] [merged_checkpoint_dir]" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

# shellcheck disable=SC2086
litert-torch export_hf "$MODEL_SRC" \
  --output_dir="$OUT_DIR" \
  $FLAGS

BUNDLE="$(find "$OUT_DIR" -name '*.litertlm' | head -n 1)"
if [ -n "$BUNDLE" ]; then
  python3 "$SCRIPT_DIR/verify_bundle.py" --inspect-bundle "$BUNDLE"
  echo "[export_litertlm] Verified .litertlm bundle: $BUNDLE"
fi
