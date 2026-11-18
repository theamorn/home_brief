#!/bin/sh
# Exports either:
#   Model B (untrained control):         ./tools/finetune/export_litertlm.sh control
#   Model C (multi-task LoRA merged):    ./tools/finetune/export_litertlm.sh tuned /content/gemma4_e2b_merged
#   Model D (single-task watch choice):  ./tools/finetune/export_litertlm.sh single /content/gemma4_e2b_single_merged
#
# Uses multi-stage isolated subprocesses + Converter V2 (`tf-nightly`) so each
# submodel export and quantization runs within 52 GiB Colab L4 RAM without OOM,
# extracts `SP_Tokenizer` (`tokenizer.model`) from Google's official stock bundle
# if missing in the merged checkpoint, and verifies all 5 `.litertlm` sections.

set -eu

MODE="${1:-control}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_ROOT="${OUT_ROOT:-/tmp/litertlm_out}"
WORK_DIR="${WORK_DIR:-/tmp/litertlm_saved_$MODE}"
QUANT_RECIPE="${QUANT_RECIPE:-gemma4_mixed48}"

FLAGS="
  --task=image_text_to_text
  --quantization_recipe=$QUANT_RECIPE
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
  BUNDLE_NAME="gemma-4-E2B-it-control.litertlm"
  echo "[export_litertlm] Exporting Model B (untrained control) from $MODEL_SRC -> $OUT_DIR"
elif [ "$MODE" = "tuned" ]; then
  MODEL_SRC="${2:-/tmp/gemma4_e2b_merged}"
  OUT_DIR="$OUT_ROOT/model_c_tuned"
  BUNDLE_NAME="gemma-4-E2B-it-tuned.litertlm"
  python3 "$SCRIPT_DIR/verify_bundle.py" --check-merged-dir "$MODEL_SRC"
  echo "[export_litertlm] Exporting Model C (LoRA-tuned merged) from $MODEL_SRC -> $OUT_DIR"
elif [ "$MODE" = "single" ]; then
  MODEL_SRC="${2:-/tmp/gemma4_e2b_single_merged}"
  OUT_DIR="$OUT_ROOT/model_d_single"
  BUNDLE_NAME="gemma-4-e2b-single.litertlm"
  python3 "$SCRIPT_DIR/verify_bundle.py" --check-merged-dir "$MODEL_SRC"
  echo "[export_litertlm] Exporting Model D (Single-Task Watch Choice) from $MODEL_SRC -> $OUT_DIR"
else
  echo "Usage: $0 [control|tuned|single] [merged_checkpoint_dir]" >&2
  exit 1
fi

mkdir -p "$OUT_DIR" "$WORK_DIR"

echo "[export_litertlm] Ensuring LiteRT + Converter V2 (tf-nightly) packages are installed..."
pip install -q --no-deps \
  litert-torch-nightly \
  litert-converter \
  litert-lm-builder \
  litert-quantizer-nightly \
  ai-edge-quantizer-nightly \
  ai-edge-litert-nightly \
  xdsl==0.28.0 \
  "torchao>=0.17.0" \
  tf-nightly
pip install -q "typing-extensions>=4.16.0" multipledispatch jaxtyping fire backports.strenum lark tomli tomli-w "protobuf>=7.35.1"

python3 - << 'PYEOF'
import importlib.util
from pathlib import Path

spec = importlib.util.find_spec("litert_torch")
if spec and spec.origin:
    exp_p = Path(spec.origin).parent / "generative/export_hf/model_ext/exportables.py"
    if exp_p.exists():
        t = exp_p.read_text()
        t = t.replace("from litert_torch.generative.export_hf.model_ext.bonsai_flux2 import bonsai_flux2 as bonsai_flux2_lib", "bonsai_flux2_lib = None")
        t = t.replace("from litert_torch.generative.export_hf.model_ext.flux2_klein import flux2_klein as flux2_klein_lib", "flux2_klein_lib = None")
        exp_p.write_text(t)

tf_spec = importlib.util.find_spec("transformers")
if tf_spec and tf_spec.origin:
    het_p = Path(tf_spec.origin).parent / "integrations/heterogeneity/configuration_utils.py"
    if het_p.exists():
        t2 = het_p.read_text()
        t2 = t2.replace("raise AmbiguousGlobalPerLayerAttributeError(", "return; raise AmbiguousGlobalPerLayerAttributeError(")
        het_p.write_text(t2)
PYEOF

echo "[export_litertlm] [1/5] Exporting embedder + per_layer_embedder (Converter V2)..."
python3 -u - "$MODEL_SRC" "$WORK_DIR" "$QUANT_RECIPE" << 'PYEOF'
import os, sys
from litert_quantizer import quantizer as quantizer_lib, recipe as recipe_lib
from litert_torch.generative.export_hf.core import export_lib, exportable_module

model_src, work_dir, quant_recipe = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = exportable_module.ExportableModuleConfig(
    model=model_src,
    output_dir=work_dir,
    work_dir=work_dir,
    task="text_generation",
    quantization_recipe=None,
    prefill_lengths=[128],
    cache_length=512,
    externalize_embedder=True,
    export_vision_encoder=True,
    export_audio_encoder=False,
    bundle_litert_lm=True,
    use_v2=True,
    delete_in_memory_params=True,
    experimental_use_mixed_precision=False,
)
src = export_lib.load_model(cfg.model, cfg)
art = export_lib.ExportedModelArtifacts()
emb_q = os.path.join(work_dir, "embedder_quantized.tflite")
if not os.path.exists(emb_q):
    art = export_lib.export_embedder_model(src, cfg, art)
    emb_f = os.path.join(work_dir, "embedder.tflite")
    r = getattr(recipe_lib, quant_recipe)()
    if isinstance(r, dict):
        qt = quantizer_lib.Quantizer(emb_f)
        qt.load_quantization_recipe(r["tf_lite_embedder"])
        qt.quantize().export_model(emb_q, overwrite=True)
    else:
        export_lib.maybe_quantize_model(emb_f, quant_recipe)
    os.remove(emb_f)
if not os.path.exists(os.path.join(work_dir, "per_layer_embedder_quantized.tflite")):
    art = export_lib.export_additional_models(src, cfg, art)
PYEOF

if [ -f "$WORK_DIR/per_layer_embedder.tflite" ] && [ ! -f "$WORK_DIR/per_layer_embedder_quantized.tflite" ]; then
  echo "[export_litertlm] [2/5] Quantizing per_layer_embedder ($QUANT_RECIPE) in isolated process..."
  python3 -u - "$WORK_DIR" "$QUANT_RECIPE" << 'PYEOF'
import os, sys
from litert_quantizer import quantizer as quantizer_lib, recipe as recipe_lib
from litert_torch.generative.export_hf.core import export_lib

work_dir, quant_recipe = sys.argv[1], sys.argv[2]
ple_f = os.path.join(work_dir, "per_layer_embedder.tflite")
ple_q = os.path.join(work_dir, "per_layer_embedder_quantized.tflite")
r = getattr(recipe_lib, quant_recipe)()
if isinstance(r, dict):
    qt = quantizer_lib.Quantizer(ple_f)
    qt.load_quantization_recipe(r["tf_lite_per_layer_embedder"])
    qt.quantize().export_model(ple_q, overwrite=True)
else:
    export_lib.maybe_quantize_model(ple_f, quant_recipe)
os.remove(ple_f)
PYEOF
fi

if [ ! -f "$WORK_DIR/model_quantized.tflite" ]; then
  echo "[export_litertlm] [3/5] Exporting prefill_decode (Converter V2 + tf-nightly)..."
  python3 -u - "$MODEL_SRC" "$WORK_DIR" << 'PYEOF'
import sys
from litert_torch.generative.export_hf.core import export_lib, exportable_module

model_src, work_dir = sys.argv[1], sys.argv[2]
cfg = exportable_module.ExportableModuleConfig(
    model=model_src,
    output_dir=work_dir,
    work_dir=work_dir,
    task="text_generation",
    quantization_recipe=None,
    prefill_lengths=[128],
    cache_length=512,
    externalize_embedder=True,
    export_vision_encoder=True,
    export_audio_encoder=False,
    bundle_litert_lm=True,
    use_v2=True,
    delete_in_memory_params=True,
    experimental_use_mixed_precision=False,
)
src = export_lib.load_model(cfg.model, cfg)
art = export_lib.ExportedModelArtifacts()
export_lib.export_text_prefill_decode_model(src, cfg, art)
PYEOF
  rm -rf "$WORK_DIR/model_intermediates"

  echo "[export_litertlm] [4/5] Quantizing prefill_decode ($QUANT_RECIPE) in isolated process..."
  python3 -u - "$WORK_DIR" "$QUANT_RECIPE" << 'PYEOF'
import os, sys
from litert_quantizer import quantizer as quantizer_lib, recipe as recipe_lib
from litert_torch.generative.export_hf.core import export_lib

work_dir, quant_recipe = sys.argv[1], sys.argv[2]
pd_f = os.path.join(work_dir, "model.tflite")
pd_q = os.path.join(work_dir, "model_quantized.tflite")
r = getattr(recipe_lib, quant_recipe)()
if isinstance(r, dict):
    qt = quantizer_lib.Quantizer(pd_f)
    qt.load_quantization_recipe(r["tf_lite_prefill_decode"])
    qt.quantize().export_model(pd_q, overwrite=True)
else:
    export_lib.maybe_quantize_model(pd_f, quant_recipe)
os.remove(pd_f)
PYEOF
fi

echo "[export_litertlm] [5/5] Exporting vision encoder/adapter/eoi + SP_Tokenizer and packaging .litertlm..."
python3 -u - "$MODEL_SRC" "$WORK_DIR" "$OUT_DIR/$BUNDLE_NAME" << 'PYEOF'
import gc, io, os, shutil, sys, torch, transformers, urllib.request
from litert_lm_builder import litertlm_builder as raw_lm_builder, litertlm_core, litertlm_peek
from litert_torch.generative.export_hf.core import export_lib, exportable_module, litert_lm_builder
from litert_torch.generative.export_hf.model_ext import exportables as model_ext_exportables

# Keep TFLite weights inline (LiteRT-LM v1.7 format) for Android flutter_gemma_litertlm compatibility.
litertlm_core.LITERTLM_MINOR_VERSION = 7
if hasattr(raw_lm_builder, "DEFAULT_WEIGHTS_IN_MODEL_GRAPH"):
    raw_lm_builder.DEFAULT_WEIGHTS_IN_MODEL_GRAPH = True
if hasattr(raw_lm_builder, "DEFAULT_DEDUPE_SHARED_WEIGHTS"):
    raw_lm_builder.DEFAULT_DEDUPE_SHARED_WEIGHTS = False

model_src, work_dir, out_bundle = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = exportable_module.ExportableModuleConfig(
    model=model_src,
    output_dir=work_dir,
    work_dir=work_dir,
    task=export_lib.ExportTask.IMAGE_TEXT_TO_TEXT,
    quantization_recipe="dynamic_wi8_afp32",
    vision_encoder_quantization_recipe="dynamic_wi8_afp32",
    prefill_lengths=[128],
    cache_length=512,
    externalize_embedder=True,
    export_vision_encoder=True,
    export_audio_encoder=False,
    bundle_litert_lm=True,
    jinja_chat_template_override="litert-community/gemma-4-E2B-it-litert-lm",
    use_v2=False,
)
src = export_lib.load_model(cfg.model, cfg, task=export_lib.ExportTask.IMAGE_TEXT_TO_TEXT)
src.model.model.language_model.layers = torch.nn.ModuleList()
src.model.model.language_model.embed_tokens_per_layer = None
if hasattr(src.model.model, "audio_tower"):
    src.model.model.audio_tower = None
if hasattr(src.model.model, "embed_audio"):
    src.model.model.embed_audio = None
gc.collect()

art = export_lib.ExportedModelArtifacts(
    prefill_decode_model_path=os.path.join(work_dir, "model_quantized.tflite"),
    embedder_model_path=os.path.join(work_dir, "embedder_quantized.tflite"),
    additional_model_paths={
        "per_layer_embedder": os.path.join(work_dir, "per_layer_embedder_quantized.tflite"),
    },
)
art = export_lib.export_vision_encoder_models(src, cfg, art)

sp_path = os.path.join(work_dir, "tokenizer.model")
if not os.path.exists(sp_path):
    url = "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm"
    head_path = os.path.join(work_dir, "_stock_head.bin")
    req = urllib.request.Request(url, headers={"Range": "bytes=0-65535"})
    with urllib.request.urlopen(req) as r, open(head_path, "wb") as f:
        f.write(r.read())
    m = litertlm_peek.read_litertlm_header(head_path, io.StringIO())
    s1 = m.SectionMetadata().Objects(1)
    beg, end = s1.BeginOffset(), s1.EndOffset()
    req2 = urllib.request.Request(url, headers={"Range": f"bytes={beg}-{end-1}"})
    with urllib.request.urlopen(req2) as r2, open(sp_path, "wb") as f2:
        f2.write(r2.read())

art = export_lib.ExportedModelArtifacts(
    prefill_decode_model_path=art.prefill_decode_model_path,
    embedder_model_path=art.embedder_model_path,
    vision_encoder_model_path=art.vision_encoder_model_path,
    vision_adapter_model_path=art.vision_adapter_model_path,
    eoi_model_path=art.eoi_model_path,
    tokenizer_model_path=sp_path,
    additional_model_paths=art.additional_model_paths,
)
art = litert_lm_builder.package_model(src, cfg, art)
shutil.copy2(art.litert_lm_model_path, out_bundle)
PYEOF

python3 "$SCRIPT_DIR/verify_bundle.py" --inspect-bundle "$OUT_DIR/$BUNDLE_NAME"
echo "[export_litertlm] Verified .litertlm bundle: $OUT_DIR/$BUNDLE_NAME"
