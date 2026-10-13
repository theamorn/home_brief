import json
from pathlib import Path
import unittest

from generate_dataset import VALID_EVENT_RE, build_dataset


class TestGenerateDataset(unittest.TestCase):
    def test_generated_events_match_event_differ_vocabulary(self):
        contract = Path(__file__).resolve().parents[2] / "assets/prompts/prompt_contract.json"
        train_rows, eval_rows = build_dataset(
            train_count=40,
            eval_count=12,
            contract_path=contract,
            teacher_mode="rule_distill",
        )
        self.assertEqual(len(train_rows), 40)
        self.assertEqual(len(eval_rows), 12)
        train_inputs = {r["input_events_json"] for r in train_rows}
        eval_inputs = {r["input_events_json"] for r in eval_rows}
        self.assertTrue(
            train_inputs.isdisjoint(eval_inputs),
            "Train and eval episodes must not overlap",
        )

        contract_data = json.loads(contract.read_text(encoding="utf-8"))
        expected_keys = {"task", "scenario", "expected_tool", "input_events_json", "tools", "messages"}
        for row in train_rows + eval_rows:
            self.assertEqual(set(row.keys()), expected_keys)
            events = json.loads(row["input_events_json"])
            for ev in events:
                self.assertIsNotNone(
                    VALID_EVENT_RE.match(ev["e"]),
                    f"Illegal event string: {ev['e']}",
                )
            if row["task"] == "narrator":
                self.assertEqual(
                    row["messages"][0]["content"],
                    contract_data["short_narrator_system"],
                )
            else:
                self.assertEqual(
                    row["messages"][0]["content"],
                    contract_data["short_watch_system"],
                )


if __name__ == "__main__":
    unittest.main()
