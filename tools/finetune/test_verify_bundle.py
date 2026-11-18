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

    def test_export_litertlm_script_supports_single_mode_for_model_d(self):
        script = (Path(__file__).resolve().parent / "export_litertlm.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn('[ "$MODE" = "single" ]', script)
        self.assertIn("gemma-4-e2b-single.litertlm", script)

    def test_single_task_colab_notebook_is_valid_and_embeds_latest_scripts(self):
        nb_path = (
            Path(__file__).resolve().parent
            / "Home_Brief_Gemma4_E2B_SingleTask_Colab.ipynb"
        )
        self.assertTrue(nb_path.exists(), f"Missing notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        joined = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
        self.assertIn("--task-mode watch_choice", joined)
        self.assertIn("train_watch_choice.jsonl", joined)
        self.assertIn("export_litertlm.sh single", joined)
        self.assertIn("gemma-4-e2b-single.litertlm", joined)
        self.assertIn("heldout_theft_bottle_after_phone_returned", joined)

    def test_copy_missing_tokenizer_assets_never_overwrites_merged_weights(self):
        import tempfile
        from train_lora import copy_missing_tokenizer_assets

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = root / "hf_snap"
            out = root / "merged_out"
            snap.mkdir()
            out.mkdir()

            # Simulate cached HF snapshot that already contains base model.safetensors
            (snap / "model.safetensors").write_bytes(b"BASE_WEIGHTS")
            (snap / "config.json").write_text('{"base":true}', encoding="utf-8")
            (snap / "tokenizer.model").write_bytes(b"SP_MODEL")
            (snap / "chat_template.jinja").write_text("JINJA", encoding="utf-8")

            # Simulate merged LoRA checkpoint already written by save_pretrained()
            (out / "model.safetensors").write_bytes(b"TUNED_WEIGHTS")
            (out / "config.json").write_text('{"tuned":true}', encoding="utf-8")

            copy_missing_tokenizer_assets(snap, out)

            self.assertEqual((out / "model.safetensors").read_bytes(), b"TUNED_WEIGHTS")
            self.assertEqual((out / "config.json").read_text(encoding="utf-8"), '{"tuned":true}')
            self.assertEqual((out / "tokenizer.model").read_bytes(), b"SP_MODEL")
            self.assertEqual((out / "chat_template.jinja").read_text(encoding="utf-8"), "JINJA")


if __name__ == "__main__":
    unittest.main()
