import json
from pathlib import Path
import tempfile
import unittest

from verify_bundle import (
    ExportConfigError,
    check_export_command_flags,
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


if __name__ == "__main__":
    unittest.main()
