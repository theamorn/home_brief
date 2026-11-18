#!/usr/bin/env python3
"""Closed-vocabulary synthetic dataset generator & teacher distillation pipeline.

Supports two training curricula:
- `multitask` (Model C): Generates narrator episodes (Task A) and unified
  watch-alert + prose episodes (Task B) into `train.jsonl` / `eval.jsonl`.
- `watch_choice` (Model D — Airbnb GLOWC-style single-task classifier):
  Generates strictly balanced 1:1:1 choice-only watch-alert episodes
  (`{"action":"send_sms"}`, `{"action":"send_email"}`, `{"action":"none"}`)
  with zero narrator rows and zero prose generation into
  `train_watch_choice.jsonl` / `eval_watch_choice.jsonl`.

Reads the student system prompts and tool schemas directly from
`assets/prompts/prompt_contract.json` so training-time prompts and Dart
inference-time prompts (`PromptMode.short` / `PromptMode.shortChoice`) are
guaranteed byte-for-byte identical.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Sequence

# Closed vocabulary emitted by `lib/fast_loop/event_differ.dart`
VALID_EVENT_RE = re.compile(
    r"^(person entered|person left|person moved closer|person moved away|"
    r"hands raised|person sat|person stood up|"
    r".+ appeared|.+ removed|.+ count: \d+ -> \d+|"
    r".+ moved to the (left|center|right)|person holding .+)$"
)

# Realistic tabletop & carryable COCO labels from `lib/fast_loop/coco_labels.dart`
TABLETOP_LABELS: tuple[str, ...] = (
    "cell phone",
    "laptop",
    "cup",
    "bottle",
    "book",
    "remote",
    "handbag",
    "backpack",
    "umbrella",
    "eye glasses",
    "suitcase",
    "keyboard",
)

ZONES: tuple[str, ...] = ("left", "center", "right")
SCENARIOS: tuple[str, ...] = ("routine", "theft", "forgot", "benign_eventful")
WATCH_SCENARIOS: tuple[str, ...] = (
    "theft",
    "forgot",
    "routine",
    "theft",
    "forgot",
    "benign_eventful",
)


def _fmt_ts(seconds: int) -> str:
    m, s = divmod(max(0, seconds), 60)
    return f"{m}:{s:02d}"


def compute_expected_watch_action(
    watched_items: Sequence[str],
    events: Sequence[dict[str, str]],
) -> str:
    """Exact Python mirror of `evaluateScriptedWatchTurn` in `watch_router.dart`."""
    watchlist = set(watched_items)
    if not watchlist or not events:
        return "none"

    present: set[str] = set()
    had_person = any(ev.get("e") == "person entered" for ev in events)
    for ev in events:
        text = ev.get("e", "")
        if text == "person entered":
            present.add("person")
        elif text == "person left":
            present.discard("person")
        elif text.endswith(" appeared"):
            present.add(text[: -len(" appeared")])
        elif text.endswith(" removed"):
            present.discard(text[: -len(" removed")])

    effective_present = set(present)
    if had_person:
        effective_present.add("person")

    person_involved = ("person" in effective_present) or any(
        ev.get("e") in ("person left", "person entered") for ev in events
    )

    net_removed: set[str] = set()
    for ev in events:
        s = ev.get("e", "")
        if s.endswith(" removed"):
            lbl = s[: -len(" removed")]
            if lbl in watchlist:
                net_removed.add(lbl)
        elif s.endswith(" appeared"):
            lbl = s[: -len(" appeared")]
            net_removed.discard(lbl)

    taken = [
        lbl
        for lbl in net_removed
        if person_involved and lbl not in effective_present
    ]
    person_just_left = any(ev.get("e") == "person left" for ev in events)
    left_behind = (
        sorted(effective_present & watchlist) if person_just_left else []
    )

    if taken:
        return "send_sms"
    if left_behind:
        return "send_email"
    return "none"


def generate_episode(rng: random.Random, scenario: str) -> dict[str, Any]:
    """Generate one deterministic episode from the 4 scenario grammars."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")

    watched = rng.sample(TABLETOP_LABELS[:10], k=rng.choice([1, 2]))
    target_item = watched[0]
    second_watched = watched[1] if len(watched) > 1 else None
    unwatched_pool = [lbl for lbl in TABLETOP_LABELS if lbl not in watched]
    distractor = rng.choice(unwatched_pool)

    t = rng.randint(1, 8)
    events: list[dict[str, str]] = []

    def step(delta_lo: int, delta_hi: int, ev_str: str) -> None:
        nonlocal t
        t += rng.randint(delta_lo, delta_hi)
        assert VALID_EVENT_RE.match(ev_str), f"Invalid event template: {ev_str}"
        events.append({"t": _fmt_ts(t), "e": ev_str})

    if scenario == "routine":
        subkind = rng.choice(["unwatched_table_use", "unwatched_taken_on_exit"])
        step(1, 3, "person entered")
        if rng.random() < 0.5:
            step(1, 3, "person moved closer")
        step(1, 3, f"{distractor} appeared")
        if rng.random() < 0.7:
            step(1, 4, "person sat")
        step(2, 5, f"person holding {distractor}")
        if rng.random() < 0.5:
            zone = rng.choice(ZONES)
            step(1, 3, f"{distractor} moved to the {zone}")
        if subkind == "unwatched_taken_on_exit":
            step(1, 3, f"{distractor} removed")
            if rng.random() < 0.6:
                step(1, 3, "person stood up")
            step(1, 3, "person left")
            brief = f"Someone took an unwatched {distractor} and left the room."
        else:
            if rng.random() < 0.4:
                step(2, 4, "person stood up")
            brief = f"Someone sat down and used a {distractor} at the table."
        expected_tool = "none"
        notable = False
        note = ""

    elif scenario == "theft":
        theft_subkind = rng.choice(
            ["standard_walkoff", "mid_session_stays", "other_watched_returned"]
        )
        if theft_subkind == "other_watched_returned" and second_watched is not None:
            step(1, 2, "person entered")
            step(1, 2, f"{second_watched} appeared")
            step(1, 2, f"{target_item} appeared")
            if rng.random() < 0.6:
                step(1, 3, "person sat")
            step(1, 3, f"{second_watched} removed")
            step(1, 2, f"{second_watched} appeared")
            step(1, 3, f"person holding {target_item}")
            if rng.random() < 0.5:
                step(1, 2, f"{target_item} moved to the {rng.choice(ZONES)}")
            step(1, 3, f"{target_item} removed")
            removed_ts = events[-1]["t"]
            if rng.random() < 0.6:
                step(1, 2, "person stood up")
                step(1, 3, "person left")
        else:
            if rng.random() < 0.5:
                step(1, 2, f"{target_item} appeared")
                if rng.random() < 0.4:
                    step(1, 2, f"{distractor} appeared")
                step(2, 4, "person entered")
            else:
                step(1, 2, "person entered")
                step(1, 2, f"{target_item} appeared")
                if rng.random() < 0.4:
                    step(1, 2, f"{distractor} appeared")
            if rng.random() < 0.4:
                step(1, 2, "hands raised")
            if rng.random() < 0.5:
                step(1, 3, "person moved closer")
            if rng.random() < 0.35:
                step(1, 3, f"person holding {distractor}")
                step(1, 2, f"{distractor} moved to the {rng.choice(ZONES)}")
            step(1, 3, f"person holding {target_item}")
            if rng.random() < 0.4:
                step(1, 2, f"{target_item} moved to the {rng.choice(ZONES)}")
            step(1, 3, f"{target_item} removed")
            removed_ts = events[-1]["t"]
            if theft_subkind == "mid_session_stays":
                step(1, 3, rng.choice(["person sat", "person moved away"]))
            elif rng.random() < 0.75:
                step(1, 3, "person left")
        expected_tool = "send_sms"
        notable = True
        note = f"{removed_ts} — {target_item} taken from table"
        brief = f"Someone grabbed the {target_item} from the table."

    elif scenario == "forgot":
        forgot_subkind = rng.choice(
            ["standard_forgot", "forgot_after_occlusion", "both_watched_present"]
        )
        if rng.random() < 0.5:
            step(1, 2, "person entered")
            step(1, 3, f"{target_item} appeared")
        else:
            step(1, 2, f"{target_item} appeared")
            step(1, 3, "person entered")

        if (
            forgot_subkind == "both_watched_present"
            and second_watched is not None
        ):
            step(1, 2, f"{second_watched} appeared")

        sat_down = rng.random() < 0.55
        if sat_down:
            step(1, 3, "person sat")
        elif rng.random() < 0.4:
            step(1, 3, f"person moved to the {rng.choice(ZONES)}")

        if forgot_subkind == "forgot_after_occlusion":
            step(1, 3, f"{target_item} removed")
            step(1, 2, f"{target_item} appeared")

        if rng.random() < 0.6:
            if rng.random() < 0.4:
                step(1, 2, "hands raised")
            step(2, 4, f"person holding {target_item}")
            if rng.random() < 0.45:
                step(1, 2, f"{target_item} moved to the {rng.choice(ZONES)}")

        if rng.random() < 0.45:
            step(1, 3, f"{distractor} appeared")
            step(2, 4, f"person holding {distractor}")
            step(2, 4, f"{distractor} removed")

        if sat_down or rng.random() < 0.4:
            step(2, 4, "person stood up")
        step(1, 3, "person left")
        left_ts = events[-1]["t"]
        expected_tool = "send_email"
        notable = True
        note = f"{left_ts} — person left {target_item} behind"
        brief = f"The person left the room at {left_ts} while the {target_item} remained on the table."

    else:  # benign_eventful
        subkind = rng.choice(
            ["pickup_setdown", "unwatched_removed", "brief_occlusion", "multi_zone_shuffle"]
        )
        step(1, 2, "person entered")
        step(1, 2, f"{target_item} appeared")
        if subkind == "pickup_setdown":
            step(1, 3, "person sat")
            step(2, 4, f"person holding {target_item}")
            zone = rng.choice(ZONES)
            step(2, 4, f"{target_item} moved to the {zone}")
            brief = f"Someone picked up the {target_item} and moved it to the {zone} while staying at the table."
        elif subkind == "unwatched_removed":
            step(1, 2, f"{distractor} appeared")
            step(2, 4, f"person holding {distractor}")
            step(1, 3, f"{distractor} removed")
            brief = f"Someone took an unwatched {distractor} while the {target_item} stayed in place."
        elif subkind == "multi_zone_shuffle":
            if second_watched is not None:
                step(1, 2, f"{second_watched} appeared")
            step(1, 2, f"{distractor} appeared")
            step(1, 2, "person sat")
            step(1, 3, f"person holding {target_item}")
            step(1, 2, f"{target_item} moved to the {rng.choice(ZONES)}")
            if second_watched is not None:
                step(1, 3, f"person holding {second_watched}")
                step(1, 2, f"{second_watched} moved to the {rng.choice(ZONES)}")
            step(1, 3, f"{distractor} removed")
            step(1, 2, "person stood up")
            brief = f"Someone rearranged items on the table and removed an unwatched {distractor}."
        else:
            step(1, 3, "person sat")
            step(2, 3, f"{target_item} removed")
            step(1, 2, f"{target_item} appeared")
            step(1, 2, f"person holding {target_item}")
            brief = f"The {target_item} was briefly occluded and is still held by the person at the table."
        expected_tool = "none"
        notable = False
        note = ""

    oracle_action = compute_expected_watch_action(watched, events)
    assert oracle_action == expected_tool, (
        f"Oracle mismatch for scenario={scenario}: expected {expected_tool}, "
        f"got {oracle_action} on watched={watched} events={events}"
    )

    events_json = json.dumps(events, separators=(",", ":"))
    return {
        "scenario": scenario,
        "watched_items": watched,
        "target_item": target_item,
        "events": events,
        "events_json": events_json,
        "expected_tool": expected_tool,
        "brief": brief,
        "notable": notable,
        "note": note,
        "first_ts": events[0]["t"],
        "last_ts": events[-1]["t"],
    }


def _distill_with_vertex(episode: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    """Optional teacher distillation via Vertex AI / Gemini API (`google-genai`)."""
    from google import genai  # type: ignore

    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    model_id = os.environ.get("TEACHER_MODEL_ID", "gemma-3-27b-it")
    prompt = (
        f"{contract['full_narrator_system']}\n\n"
        f"New events: {episode['events_json']}"
    )
    resp = client.models.generate_content(model=model_id, contents=prompt)
    text = (resp.text or "").strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "brief" in parsed:
            episode["brief"] = str(parsed["brief"])
            episode["notable"] = bool(parsed.get("notable", False))
            episode["note"] = str(parsed.get("note", ""))
    except json.JSONDecodeError:
        pass
    return episode


def _format_training_row(
    episode: dict[str, Any],
    contract: dict[str, Any],
    task: str,
) -> dict[str, Any]:
    """Pair the compact student prompt from `prompt_contract.json` with target output."""
    if task == "narrator":
        sys_prompt = contract["short_narrator_system"]
        user_msg = f"{contract['narrator_user_prefix']}{episode['events_json']}"
        assistant_msg = json.dumps(
            {
                "brief": episode["brief"],
                "notable": episode["notable"],
                "note": episode["note"],
            },
            separators=(",", ":"),
        )
        return {
            "task": "narrator",
            "scenario": episode["scenario"],
            "expected_tool": "none",
            "input_events_json": episode["events_json"],
            "tools": [],
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
        }

    if task == "watch_choice":
        sys_prompt = contract["short_watch_choice_system"]
        watched_str = ", ".join(episode["watched_items"])
        user_msg = contract["watch_user_template"].format(
            watched=watched_str,
            events=episode["events_json"],
        )
        assistant_content = json.dumps(
            {"action": episode["expected_tool"]},
            separators=(",", ":"),
        )
        return {
            "task": "watch_choice",
            "scenario": episode["scenario"],
            "expected_tool": episode["expected_tool"],
            "input_events_json": episode["events_json"],
            "tools": [],
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_content},
            ],
        }

    # Task B (multitask): unified watch classification + tool call prose
    sys_prompt = contract["short_watch_system"]
    watched_str = ", ".join(episode["watched_items"])
    user_msg = contract["watch_user_template"].format(
        watched=watched_str,
        events=episode["events_json"],
    )
    item = episode["target_item"]
    if episode["expected_tool"] == "send_sms":
        tool_call = {
            "name": "send_sms",
            "arguments": {
                "message": (
                    f"Heads up: your watched {item} was just taken from the "
                    f"table at {episode['last_ts']}."
                ),
            },
        }
        assistant_content = json.dumps({"tool_call": tool_call}, separators=(",", ":"))
    elif episode["expected_tool"] == "send_email":
        tool_call = {
            "name": "send_email",
            "arguments": {
                "subject": f"You left your {item} on the table",
                "body": (
                    f"Your {item} was spotted in the room starting at "
                    f"{episode['first_ts']}. You left the room at "
                    f"{episode['last_ts']} while your {item} was still on the table."
                ),
            },
        }
        assistant_content = json.dumps({"tool_call": tool_call}, separators=(",", ":"))
    else:
        assistant_content = '{"action":"none"}'

    return {
        "task": "watch",
        "scenario": episode["scenario"],
        "expected_tool": episode["expected_tool"],
        "input_events_json": episode["events_json"],
        "tools": contract["short_tools"],
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_content},
        ],
    }


def _load_benchmark_fixture_events(repo_root: Path) -> set[str]:
    """Extract benchmark fixture `eventsJson` strings from `demo_script.dart` if present so training data never leaks eval fixtures."""
    demo_script = repo_root / "lib/slow_loop/demo_script.dart"
    if not demo_script.exists():
        return set()
    raw = demo_script.read_text(encoding="utf-8")
    # Concatenate adjacent single-quoted string literals after `eventsJson:`
    reserved: set[str] = set()
    for block in re.findall(r"eventsJson:\s*((?:'[^']*'\s*)+)", raw):
        parts = re.findall(r"'([^']*)'", block)
        if parts:
            reserved.add("".join(parts))
    return reserved


def _generate_split(
    count: int,
    seed_base: int,
    contract: dict[str, Any],
    teacher_mode: str,
    avoid_inputs: set[str],
    task_mode: str = "multitask",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    idx = 0
    if task_mode == "watch_choice":
        # Strictly cycle 1:1:1 across send_sms, send_email, and none (alternating
        # routine and benign_eventful for none) so every split has exact balance.
        benign_toggle = 0
        target_cycle = ("theft", "forgot", "benign")
        while len(rows) < count:
            slot = target_cycle[len(rows) % 3]
            rng = random.Random(seed_base + idx)
            idx += 1
            if slot == "benign":
                scenario = (
                    "routine" if benign_toggle % 2 == 0 else "benign_eventful"
                )
            else:
                scenario = slot
            episode = generate_episode(rng, scenario)
            dedup_key = f"{','.join(episode['watched_items'])}|{episode['events_json']}"
            if episode["events_json"] in avoid_inputs or dedup_key in avoid_inputs:
                continue
            avoid_inputs.add(dedup_key)
            if slot == "benign":
                benign_toggle += 1
            rows.append(_format_training_row(episode, contract, "watch_choice"))
        return rows

    while len(rows) < count:
        rng = random.Random(seed_base + idx)
        task = "narrator" if (idx // len(SCENARIOS)) % 2 == 0 else "watch"
        scenario = (
            SCENARIOS[idx % len(SCENARIOS)]
            if task == "narrator"
            else WATCH_SCENARIOS[idx % len(WATCH_SCENARIOS)]
        )
        idx += 1

        episode = generate_episode(rng, scenario)
        if episode["events_json"] in avoid_inputs:
            continue
        avoid_inputs.add(episode["events_json"])

        if teacher_mode == "vertex_gemma_31b":
            episode = _distill_with_vertex(episode, contract)

        rows.append(_format_training_row(episode, contract, task))
    return rows


def build_dataset(
    train_count: int,
    eval_count: int,
    contract_path: Path,
    teacher_mode: str = "rule_distill",
    task_mode: str = "multitask",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build disjoint train and eval splits using separate deterministic seed ranges."""
    if task_mode not in ("multitask", "watch_choice"):
        raise ValueError(f"Unsupported task_mode: {task_mode}")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    seen_inputs: set[str] = _load_benchmark_fixture_events(
        contract_path.resolve().parents[2]
    )
    train_rows = _generate_split(
        count=train_count,
        seed_base=10_000,
        contract=contract,
        teacher_mode=teacher_mode,
        avoid_inputs=seen_inputs,
        task_mode=task_mode,
    )
    eval_rows = _generate_split(
        count=eval_count,
        seed_base=90_000,
        contract=contract,
        teacher_mode=teacher_mode,
        avoid_inputs=seen_inputs,
        task_mode=task_mode,
    )
    return train_rows, eval_rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-mode",
        choices=("multitask", "watch_choice"),
        default="multitask",
        help="multitask (Model C) or single-task watch_choice classifier (Model D)",
    )
    parser.add_argument("--train-count", type=int, default=None)
    parser.add_argument("--eval-count", type=int, default=None)
    parser.add_argument(
        "--teacher",
        choices=("rule_distill", "vertex_gemma_31b"),
        default="rule_distill",
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "assets/prompts/prompt_contract.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    args = parser.parse_args()

    default_train = 2400 if args.task_mode == "watch_choice" else 800
    default_eval = 300 if args.task_mode == "watch_choice" else 200
    train_count = args.train_count if args.train_count is not None else default_train
    eval_count = args.eval_count if args.eval_count is not None else default_eval

    train_rows, eval_rows = build_dataset(
        train_count=train_count,
        eval_count=eval_count,
        contract_path=args.contract,
        teacher_mode=args.teacher,
        task_mode=args.task_mode,
    )
    if args.task_mode == "watch_choice":
        train_path = args.out_dir / "train_watch_choice.jsonl"
        eval_path = args.out_dir / "eval_watch_choice.jsonl"
    else:
        train_path = args.out_dir / "train.jsonl"
        eval_path = args.out_dir / "eval.jsonl"

    _write_jsonl(train_path, train_rows)
    _write_jsonl(eval_path, eval_rows)
    print(f"Wrote {len(train_rows)} train rows ({args.task_mode}) -> {train_path}")
    print(f"Wrote {len(eval_rows)} eval rows  ({args.task_mode}) -> {eval_path}")


if __name__ == "__main__":
    main()
