from collections import Counter
import json
from pathlib import Path
import re
import unittest

from generate_dataset import (
    VALID_EVENT_RE,
    build_dataset,
    compute_expected_watch_action,
)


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

    def test_watch_choice_single_task_is_balanced_choice_only_and_matches_router(self):
        repo_root = Path(__file__).resolve().parents[2]
        contract = repo_root / "assets/prompts/prompt_contract.json"
        contract_data = json.loads(contract.read_text(encoding="utf-8"))
        self.assertIn("short_watch_choice_system", contract_data)

        train_rows, eval_rows = build_dataset(
            train_count=120,
            eval_count=30,
            contract_path=contract,
            teacher_mode="rule_distill",
            task_mode="watch_choice",
        )
        self.assertEqual(len(train_rows), 120)
        self.assertEqual(len(eval_rows), 30)

        train_counts = Counter(r["expected_tool"] for r in train_rows)
        eval_counts = Counter(r["expected_tool"] for r in eval_rows)
        self.assertEqual(train_counts, {"send_sms": 40, "send_email": 40, "none": 40})
        self.assertEqual(eval_counts, {"send_sms": 10, "send_email": 10, "none": 10})

        allowed_targets = {
            '{"action":"send_sms"}',
            '{"action":"send_email"}',
            '{"action":"none"}',
        }
        seen_subkinds: set[str] = set()
        for row in train_rows + eval_rows:
            self.assertEqual(row["task"], "watch_choice")
            self.assertEqual(row["tools"], [])
            self.assertEqual(
                row["messages"][0]["content"],
                contract_data["short_watch_choice_system"],
            )
            assistant_out = row["messages"][2]["content"]
            self.assertIn(assistant_out, allowed_targets)
            self.assertEqual(
                assistant_out,
                json.dumps({"action": row["expected_tool"]}, separators=(",", ":")),
            )

            # Parse watched items back out of user message and verify WatchRouter ground truth
            user_msg = row["messages"][1]["content"]
            m = re.match(r"^Watched: (.+?)\. Events: (\[.+\])$", user_msg)
            self.assertIsNotNone(m, f"Unexpected user_msg format: {user_msg}")
            assert m is not None
            watched_items = [w.strip() for w in m.group(1).split(",")]
            events = json.loads(m.group(2))
            for ev in events:
                self.assertIsNotNone(VALID_EVENT_RE.match(ev["e"]))
            router_action = compute_expected_watch_action(watched_items, events)
            self.assertEqual(
                row["expected_tool"],
                router_action,
                f"Label mismatch on scenario={row['scenario']}: {row['expected_tool']} vs {router_action}",
            )
            seen_subkinds.add(row["scenario"])

        # Verify rich edge-case curriculum coverage across the 150 generated rows
        self.assertTrue(
            {"theft", "forgot", "routine", "benign_eventful"}.issubset(seen_subkinds)
        )


if __name__ == "__main__":
    unittest.main()
