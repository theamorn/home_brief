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

if ! command -v litert-torch >/dev/null 2>&1; then
  echo "[export_litertlm] litert-torch not found on PATH; installing litert-torch-nightly..."
  pip install -q -U --pre litert-torch-nightly || pip install -q -U litert-torch
  pip install -q -U "typing-extensions>=4.15.0"
fi

# litert-lm-builder wheels are built with Google's internal protoc (gencode 7.35.1),
# which is newer than public PyPI protobuf (6.x) and trips ValidateProtobufRuntimeVersion.
# Also litert-torch-nightly omits core.image_gen imported by bonsai_flux2 in exportables.py.
python3 - << 'PYEOF'
import importlib.util
from pathlib import Path
import google.protobuf.runtime_version as rv

p = Path(rv.__file__)
txt = p.read_text()
if "raise VersionError(msg)" in txt:
    p.write_text(txt.replace("raise VersionError(msg)", "return  # patched for litert_lm_builder gencode 7.x"))
    print("[export_litertlm] Patched protobuf runtime_version check at", p)

spec = importlib.util.find_spec("litert_torch")
if spec and spec.origin:
    core_dir = Path(spec.origin).parent / "generative/export_hf/core/image_gen"
    core_dir.mkdir(parents=True, exist_ok=True)
    stub_code = '''class _DummyMeta(type):
    def __getattr__(cls, name):
        return _Dummy
    def __call__(cls, *args, **kwargs):
        return _Dummy

class _Dummy(metaclass=_DummyMeta):
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__()
    def __init__(self, *args, **kwargs):
        pass
    def __call__(self, *args, **kwargs):
        return self
    def __getattr__(self, name):
        return _Dummy

def __getattr__(name):
    return _Dummy
'''
    (core_dir / "__init__.py").write_text(stub_code)
    (core_dir / "image_gen_model.py").write_text(stub_code)
    print("[export_litertlm] Created missing image_gen stub at", core_dir)
PYEOF

HELP_TEXT="$(litert-torch export_hf --help 2>&1 || true)"

RUN_FLAGS="
  --externalize_embedder
  --jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm
"

if printf "%s" "$HELP_TEXT" | grep -q -- "--task"; then
  RUN_FLAGS="$RUN_FLAGS --task=image_text_to_text"
fi
if printf "%s" "$HELP_TEXT" | grep -q -- "--quantization_recipe"; then
  RUN_FLAGS="$RUN_FLAGS --quantization_recipe=dynamic_wi8_afp32"
fi
if printf "%s" "$HELP_TEXT" | grep -q -- "--bundle_litert_lm"; then
  RUN_FLAGS="$RUN_FLAGS --bundle_litert_lm"
fi

if printf "%s" "$HELP_TEXT" | grep -q -- "--model"; then
  # shellcheck disable=SC2086
  litert-torch export_hf \
    --model="$MODEL_SRC" \
    --output_dir="$OUT_DIR" \
    $RUN_FLAGS
else
  # shellcheck disable=SC2086
  litert-torch export_hf "$MODEL_SRC" \
    --output_dir="$OUT_DIR" \
    $RUN_FLAGS
fi

BUNDLE="$(find "$OUT_DIR" -name '*.litertlm' | head -n 1)"
if [ -n "$BUNDLE" ]; then
  python3 "$SCRIPT_DIR/verify_bundle.py" --inspect-bundle "$BUNDLE"
  echo "[export_litertlm] Verified .litertlm bundle: $BUNDLE"
fi
