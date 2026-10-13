import json
from pathlib import Path
import tempfile
import unittest

from verify_bundle import (
    ExportConfigError,
    check_export_command_flags,
    inspect_litertlm_bundle,
    splice_bundle_sections,
    verify_merged_weights_not_packed4bit,
)


class TestVerifyBundle(unittest.TestCase):
    def test_rejects_experimental_lightweight_conversion(self):
        with self.assertRaises(ExportConfigError):
            check_export_command_flags(["--experimental_lightweight_conversion"])

    def test_requires_jinja_override_and_externalize_embedder(self):
        with self.assertRaises(ExportConfigError):
            check_export_command_flags(["--externalize_embedder"])
        ok = check_export_command_flags(
            [
                "--externalize_embedder",
                "--jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm",
                "--quantization_recipe=dynamic_wi8_afp32",
                "--task=image_text_to_text",
            ]
        )
        self.assertTrue(ok)

    def test_rejects_packed_4bit_quantization_config_in_merged_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_text(
                json.dumps({"quantization_config": {"load_in_4bit": True}}),
                encoding="utf-8",
            )
            with self.assertRaises(ExportConfigError):
                verify_merged_weights_not_packed4bit(Path(tmp))

            cfg.write_text(
                json.dumps({"architectures": ["Gemma4ForConditionalGeneration"]}),
                encoding="utf-8",
            )
            self.assertTrue(verify_merged_weights_not_packed4bit(Path(tmp)))

    def test_splice_bundle_sections_copies_missing_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            stock = Path(tmp) / "stock.litertlm"
            target = Path(tmp) / "target.litertlm"
            out = Path(tmp) / "spliced.litertlm"
            stock.write_bytes(
                b"HEADER|SP_Tokenizer:tokbytes|TF_Lite_Prefill_Decode:main|"
                b"TF_Lite_Embedder:emb|TF_Lite_Per_Layer_Embedder:ple|LlmMetadataProto:meta"
            )
            target.write_bytes(
                b"HEADER|TF_Lite_Prefill_Decode:tuned_main|"
                b"TF_Lite_Embedder:tuned_emb|TF_Lite_Per_Layer_Embedder:tuned_ple"
            )
            splice_bundle_sections(stock, target, out)
            markers = inspect_litertlm_bundle(out)
            self.assertTrue(all(markers.values()))

    def test_find_language_linear_modules_handles_gemma4_clippable_linear(self):
        from train_lora import find_language_linear_modules

        class FakeLinear:
            pass

        class FakeGemma4ClippableLinear:
            pass

        class FakeModel:
            def named_modules(self):
                return [
                    ("model.vision_tower.layers.0.self_attn.q_proj", FakeGemma4ClippableLinear()),
                    ("model.vision_tower.layers.0.self_attn.q_proj.linear", FakeLinear()),
                    ("model.audio_tower.layers.0.self_attn.k_proj", FakeGemma4ClippableLinear()),
                    ("model.audio_tower.layers.0.self_attn.k_proj.linear", FakeLinear()),
                    ("model.language_model.layers.0.self_attn.q_proj", FakeGemma4ClippableLinear()),
                    ("model.language_model.layers.0.self_attn.q_proj.linear", FakeLinear()),
                    ("model.language_model.layers.0.mlp.gate_proj", FakeLinear()),
                ]

        matched = find_language_linear_modules(FakeModel(), FakeLinear)
        self.assertEqual(
            matched,
            [
                "model.language_model.layers.0.self_attn.q_proj.linear",
                "model.language_model.layers.0.mlp.gate_proj",
            ],
        )


if __name__ == "__main__":
    unittest.main()
