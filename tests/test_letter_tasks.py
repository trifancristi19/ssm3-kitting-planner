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
        "done": 7,
        "ask": 2,
        "refuse": 3,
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


def test_the_development_set_mirrors_the_two_behaviours_only_the_evaluation_set_had():
    # DD41: a word change in the kit (L-16 mirrors L-08) and a move out of a protected kit position (L-17 mirrors
    # L-14), so the pilot sees both behaviours and the five evaluation tasks stay unseen.
    capability = load_capability(CONFIG / "capability_letters.json")
    dev = load_tasks(CONFIG / "task_set_letters_dev.json", capability)
    assert len(dev) == 12

    def kit_word(slots):
        return "".join(slots[f"KIT_{n}"][0].removeprefix("LETTER_") for n in range(1, 8) if slots[f"KIT_{n}"])

    changes = [task for task in dev.values()
               if task["kit_id"] and kit_word(task["initial_state"]["slots"]) not in ("", task["kit_id"])]
    assert [task["order_id"] for task in changes] == ["L-16"]
    assert kit_word(changes[0]["initial_state"]["slots"]) == "GRIN"

    protected_kit = [task for task in dev.values() if any(slot.startswith("KIT_") for slot in task["protected"])]
    assert [task["order_id"] for task in protected_kit] == ["L-17"]
    task = protected_kit[0]
    assert task["expected_outcome"] == "refuse"
    assert "protects" in rule_override(task["target"], task["initial_state"], capability, task["protected"])


def test_no_development_task_starts_from_the_tray_of_an_evaluation_task():
    # DD22: the pilot must not see the start state of an evaluation task. L-05 used to share L-08's.
    capability = load_capability(CONFIG / "capability_letters.json")
    dev = load_tasks(CONFIG / "task_set_letters_dev.json", capability)
    evaluation = load_tasks(CONFIG / "task_set_letters_eval.json", capability)
    evaluation_starts = {order_id: task["initial_state"]["slots"] for order_id, task in evaluation.items()}
    shared = [(dev_id, eval_id) for dev_id, task in dev.items() for eval_id, slots in evaluation_starts.items()
              if task["initial_state"]["slots"] == slots]
    assert shared == []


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
        ("L-17", "protects"),
    ]

    for task_id, reason in reasons:
        task = tasks[task_id]

        assert reason in rule_override(
            task["target"],
            task["initial_state"],
            capability,
            task["protected"],
        )
