"""Word orders and the letter-cell command line (DD23, Chapter 11)."""

import copy
import json
from pathlib import Path

import pytest

from ssm3 import study
from ssm3.baseline import load_recipes, recipes_for, word_target
from ssm3.capability import load_capability
from ssm3.evaluator import main as evaluate_main
from ssm3.logger import read_log
from ssm3.orders import baseline_order, load_order, load_tasks, validate_order, validate_task

CONFIG = Path(__file__).resolve().parents[1] / "config"
LETTER_CAPABILITY = CONFIG / "capability_letters.json"


@pytest.fixture
def letter_capability():
    return load_capability(LETTER_CAPABILITY)


@pytest.fixture
def ring_task(letter_capability):
    return load_tasks(CONFIG / "task_set_letters_dev.json", letter_capability)["L-01"]


def as_order(task):
    return {**baseline_order(task), "text": task["text"]}


def test_word_orders_use_the_kit_not_a_fixed_tray(letter_capability, ring_task, tmp_path):
    order = as_order(ring_task)
    order["target"]["TRAY_1"], order["target"]["TRAY_3"] = (
        order["target"]["TRAY_3"], order["target"]["TRAY_1"]
    )
    path = tmp_path / "word.json"
    path.write_text(json.dumps(order), encoding="utf-8")
    assert load_order(path, letter_capability) == order
    assert validate_order(order, letter_capability, recipes={}) == order


@pytest.mark.parametrize("change, message", [
    ("unknown_word", "unknown kit_id"),
    ("wrong_word", "does not spell"),
    ("extra_letter", "after the end"),
    ("unknown_part", "unknown part"),
    ("missing_slot", "every tray slot"),
    ("over_capacity", "exceeds capacity"),
])
def test_invalid_word_orders(letter_capability, ring_task, change, message):
    order = as_order(ring_task)
    if change == "unknown_word":
        order["kit_id"] = "GHOST"
    elif change == "wrong_word":
        order["target"]["KIT_1"], order["target"]["KIT_2"] = (
            order["target"]["KIT_2"], order["target"]["KIT_1"]
        )
    elif change == "extra_letter":
        order["target"]["KIT_5"] = order["target"]["TRAY_1"]
        order["target"]["TRAY_1"] = []
    elif change == "unknown_part":
        order["target"]["TRAY_1"] = ["LETTER_Z"]
    elif change == "missing_slot":
        del order["target"]["TRAY_7"]
    else:
        order["target"]["KIT_1"].append("LETTER_S")
    with pytest.raises(ValueError, match=message):
        validate_order(order, letter_capability)


def test_word_only_task_uses_its_start_state(letter_capability, ring_task):
    task = copy.deepcopy(ring_task)
    task["target"] = {}
    state = task.pop("initial_state")
    assert validate_order(as_order(task), letter_capability) == as_order(task)
    assert validate_task(task, letter_capability, initial_state=state) == task
    task["expected_tray"]["slots"]["TRAY_1"], task["expected_tray"]["slots"]["TRAY_3"] = (
        task["expected_tray"]["slots"]["TRAY_3"], task["expected_tray"]["slots"]["TRAY_1"]
    )
    with pytest.raises(ValueError, match="structured target differs from expected tray"):
        validate_task(task, letter_capability, initial_state=state)


def test_word_does_not_replace_a_brick_recipe(ring_task):
    capability = load_capability(CONFIG / "capability_kitting.json")
    recipes = load_recipes(capability=capability)
    order = as_order(ring_task)
    order["target"] = {}
    with pytest.raises(ValueError, match="unknown kit_id"):
        validate_order(order, capability, recipes)


def test_explicit_letter_recipe_still_takes_precedence(letter_capability, ring_task):
    order = as_order(ring_task)
    recipes = {"RING": copy.deepcopy(order["target"])}
    order["target"]["TRAY_1"], order["target"]["TRAY_3"] = (
        order["target"]["TRAY_3"], order["target"]["TRAY_1"]
    )
    with pytest.raises(ValueError, match="differs from recipe"):
        validate_order(order, letter_capability, recipes)


def test_word_task_ids_match_the_baseline_targets(letter_capability):
    expected = {"L-01": "RING", "L-02": "SORT", "L-03": "STING", "L-06": "GRIN",
                "L-07": "STORING", "L-08": "GRIN", "L-15": "SNORT", "L-16": "RING"}
    tasks = load_tasks(CONFIG / "task_set_letters_dev.json", letter_capability)
    tasks.update(load_tasks(CONFIG / "task_set_letters_eval.json", letter_capability))
    assert {key: task["kit_id"] for key, task in tasks.items() if task["kit_id"]} == expected
    for key, word in expected.items():
        task = tasks[key]
        assert word_target(word, task["initial_state"], letter_capability) == task["target"]


@pytest.mark.parametrize("split, count", [("dev", 12), ("eval", 5)])
def test_letter_study_cli_and_evaluator(letter_capability, split, count, tmp_path):
    tasks_path = CONFIG / f"task_set_letters_{split}.json"
    tasks = load_tasks(tasks_path, letter_capability)
    manifest = study.main(["--no-llm", "--reps", "1", "--capability", str(LETTER_CAPABILITY),
                           "--tasks", str(tasks_path), "--log-dir", str(tmp_path)], out=lambda line: None)
    assert len(manifest) == count
    assert {entry["order_id"] for entry in manifest} == set(tasks)
    for entry in manifest:
        task = tasks[entry["order_id"]]
        expected = "refused" if task["expected_outcome"] == "refuse" else "done"
        assert (entry["approach"], entry["status"], entry["outcome"]) == ("baseline", "done", expected)
        assert read_log(entry["logs"][0])[-1]["final_state"]["slots"] == task["expected_tray"]["slots"]
    logs = [entry["logs"][0] for entry in manifest]
    result = evaluate_main([*logs, "--capability", str(LETTER_CAPABILITY), "--tasks", str(tasks_path)],
                           out=lambda line: None)
    assert len(result["runs"]) == count
    assert all(run["task_success"] for run in result["runs"])


def test_letter_cli_accepts_an_explicit_recipe(ring_task, tmp_path):
    task = copy.deepcopy(ring_task)
    task["kit_id"] = "CUSTOM"
    tasks_path = tmp_path / "tasks.json"
    recipes_path = tmp_path / "recipes.json"
    tasks_path.write_text(json.dumps({task["order_id"]: task}), encoding="utf-8")
    recipes_path.write_text(json.dumps({"CUSTOM": task["target"]}), encoding="utf-8")
    manifest = study.main(["--no-llm", "--reps", "1", "--capability", str(LETTER_CAPABILITY),
                           "--tasks", str(tasks_path), "--recipes", str(recipes_path),
                           "--log-dir", str(tmp_path / "logs")], out=lambda line: None)
    assert len(manifest) == 1 and manifest[0]["outcome"] == "done"


def test_letter_cli_rejects_an_explicit_incompatible_recipe(tmp_path):
    with pytest.raises(SystemExit, match="Recipe KIT_A.*name the same cell"):
        study.main(["--no-llm", "--reps", "1", "--capability", str(LETTER_CAPABILITY),
                    "--tasks", str(CONFIG / "task_set_letters_dev.json"),
                    "--recipes", str(CONFIG / "recipe_table.json"), "--log-dir", str(tmp_path)],
                   out=lambda line: None)


def test_shared_recipe_selection_defaults(letter_capability):
    brick_capability = load_capability(CONFIG / "capability_kitting.json")
    assert recipes_for(brick_capability) == load_recipes(capability=brick_capability)
    assert recipes_for(letter_capability) == {}


def test_shared_recipe_selection_explicit(letter_capability, ring_task, tmp_path):
    recipes = {"CUSTOM": ring_task["target"]}
    path = tmp_path / "recipes.json"
    path.write_text(json.dumps(recipes), encoding="utf-8")
    assert recipes_for(letter_capability, path) == recipes
    with pytest.raises(ValueError, match="Recipe KIT_A"):
        recipes_for(letter_capability, CONFIG / "recipe_table.json")
