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

ao_spec = importlib.util.find_spec("torchao")
if ao_spec and ao_spec.origin:
    ao_dir = Path(ao_spec.origin).parent
    for init_rel in ("__init__.py", "quantization/__init__.py"):
        init_p = ao_dir / init_rel
        if init_p.exists():
            raw = init_p.read_text()
            if "# patched_for_colab_torch" not in raw:
                indented = "\n".join("    " + line for line in raw.splitlines())
                init_p.write_text(
                    "# patched_for_colab_torch\ntry:\n"
                    + indented
                    + "\nexcept Exception:\n    pass\n"
                )
                print("[export_litertlm] Guarded", init_p)
PYEOF

# Create a 32 GB file-backed mmap pool (/content/mmap_swap.bin) and register a
# sitecustomize.py hook so CPU nn.Parameters live in evictable page-cache (MAP_SHARED)
# instead of un-swappable anonymous RAM on 12.7 GB Colab Free tier VMs.
MMAP_HOOK_DIR="/tmp/litert_mmap_hook"
mkdir -p "$MMAP_HOOK_DIR"
cat << 'PYEOF' > "$MMAP_HOOK_DIR/sitecustomize.py"
import os
from pathlib import Path

if os.environ.get("LITERT_USE_MMAP_SWAP") == "1":
    try:
        import torch
        import torch.nn as nn

        swap_path = Path(os.environ.get("LITERT_MMAP_FILE", "/tmp/litert_mmap_swap.bin"))
        swap_path.parent.mkdir(parents=True, exist_ok=True)
        cap_bytes = int(os.environ.get("LITERT_MMAP_GB", "32")) * (1024 ** 3)
        with open(swap_path, "wb") as f:
            f.truncate(cap_bytes)

        _pool = torch.from_file(str(swap_path), shared=True, size=cap_bytes, dtype=torch.uint8)
        _offset = 0
        _mmap_ptrs = set()

        def _move_to_mmap(t: torch.Tensor) -> torch.Tensor:
            global _offset
            if (
                not isinstance(t, torch.Tensor)
                or t.is_meta
                or t.device.type != "cpu"
                or t.numel() < 16384
                or t.data_ptr() in _mmap_ptrs
            ):
                return t
            nbytes = t.numel() * t.element_size()
            _offset = (_offset + 63) & ~63
            if _offset + nbytes > cap_bytes:
                return t
            sl = _pool[_offset : _offset + nbytes]
            _offset += nbytes
            view = sl.view(t.dtype).reshape(t.shape)
            view.copy_(t.detach())
            _mmap_ptrs.add(view.data_ptr())
            return view

        _orig_param_new = nn.Parameter.__new__

        def _mmap_param_new(cls, data=None, requires_grad=True):
            if isinstance(data, torch.Tensor):
                data = _move_to_mmap(data)
            return _orig_param_new(cls, data, requires_grad)

        nn.Parameter.__new__ = staticmethod(_mmap_param_new)

        _orig_setattr = nn.Module.__setattr__

        def _mmap_setattr(self, name, value):
            if isinstance(value, nn.Parameter):
                value.data = _move_to_mmap(value.data)
            _orig_setattr(self, name, value)

        nn.Module.__setattr__ = _mmap_setattr

        _orig_reg_buf = nn.Module.register_buffer

        def _mmap_reg_buf(self, name, tensor, persistent=True):
            if isinstance(tensor, torch.Tensor):
                tensor = _move_to_mmap(tensor)
            return _orig_reg_buf(self, name, tensor, persistent=persistent)

        nn.Module.register_buffer = _mmap_reg_buf

        _orig_apply = nn.Module._apply

        def _mmap_apply(self, fn, recurse=True):
            res = _orig_apply(self, fn, recurse=recurse)
            for k, p in list(self._parameters.items()):
                if p is not None:
                    p.data = _move_to_mmap(p.data)
            for k, b in list(self._buffers.items()):
                if b is not None:
                    self._buffers[k] = _move_to_mmap(b)
            return res

        nn.Module._apply = _mmap_apply
        print(f"[mmap_swap] Active: {cap_bytes // (1024**3)} GB file-backed tensor pool at {swap_path}")
    except Exception as exc:
        print(f"[mmap_swap] Warning: {exc}")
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

export PYTHONPATH="$MMAP_HOOK_DIR:${PYTHONPATH:-}"
export LITERT_USE_MMAP_SWAP="${LITERT_USE_MMAP_SWAP:-1}"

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

rm -f "${LITERT_MMAP_FILE:-/tmp/litert_mmap_swap.bin}"

BUNDLE="$(find "$OUT_DIR" -name '*.litertlm' | head -n 1)"
if [ -n "$BUNDLE" ]; then
  python3 "$SCRIPT_DIR/verify_bundle.py" --inspect-bundle "$BUNDLE"
  echo "[export_litertlm] Verified .litertlm bundle: $BUNDLE"
fi
