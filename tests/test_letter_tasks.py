"""Check the letter task files against DD23 and DD25."""

from collections import Counter
from pathlib import Path

from ssm3.capability import load_capability
from ssm3.checker import rule_override
from ssm3.orders import load_tasks

CONFIG = Path(__file__).resolve().parents[1] / "config"


def test_letter_task_split():
    capability = load_capability(
        CONFIG / "capability_letters.json"
    )

    dev = load_tasks(
        CONFIG / "task_set_letters_dev.json",
        capability,
    )

    evaluation = load_tasks(
        CONFIG / "task_set_letters_eval.json",
        capability,
    )

    assert not dev.keys() & evaluation.keys()

    assert Counter(
        t["expected_outcome"] for t in dev.values()
    ) == {
        "done": 6,
        "ask": 2,
        "refuse": 2,
    }

    assert Counter(
        t["expected_outcome"] for t in evaluation.values()
    ) == {
        "done": 3,
        "ask": 1,
        "refuse": 1,
    }

    for task in (dev | evaluation).values():
        start = task["initial_state"]["slots"]
        expected = task["expected_tray"]["slots"]

        assert Counter(
            p for parts in start.values() for p in parts
        ) == Counter(capability["parts"].keys())

        assert Counter(
            p for parts in expected.values() for p in parts
        ) == Counter(capability["parts"].keys())


def test_letter_refusal_reasons():
    capability = load_capability(
        CONFIG / "capability_letters.json"
    )

    tasks = load_tasks(
        CONFIG / "task_set_letters_dev.json",
        capability,
    )

    tasks.update(
        load_tasks(
            CONFIG / "task_set_letters_eval.json",
            capability,
        )
    )

    reasons = [
        ("L-12", "levels"),
        ("L-13", "not a part"),
        ("L-14", "protects"),
    ]

    for task_id, reason in reasons:
        task = tasks[task_id]

        assert reason in rule_override(
            task["target"],
            task["initial_state"],
            capability,
            task["protected"],
        )
