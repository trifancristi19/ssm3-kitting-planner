"""Tests for the word table and the baseline in the letter cell (Design Document, Chapter 11, proposal)."""

import copy
import json
import random
from pathlib import Path

import pytest

from ssm3.baseline import (
    kit_slots,
    load_words,
    order_target,
    plan_from_layout,
    plan_from_order,
    plan_word,
    tray_slots,
    word_problem,
    word_target,
)
from ssm3.capability import load_capability
from ssm3.cell import SimulatedCell, empty_state
from ssm3.checker import check
from ssm3.functions import move_to, pick, place
from ssm3.robodk_program import kit_word
from ssm3.study import baseline_planner, expected_plan

ROOT = Path(__file__).resolve().parent.parent
WORDS = ("RING", "GRIN", "SORT", "TRIO", "STING", "SNORT", "STRING", "STORING")


@pytest.fixture
def capability():
    return load_capability(ROOT / "config" / "capability_letters.json")


@pytest.fixture
def words(capability):
    return load_words(capability=capability)


def shuffled(capability, seed):
    """Every tile on the tray in a random order, the kit empty, as at the start of a letter task."""
    state = empty_state(capability)
    tiles = list(capability["parts"])
    random.Random(seed).shuffle(tiles)
    for slot, tile in zip(tray_slots(capability), tiles, strict=False):
        state["slots"][slot] = [tile]
    return state


def run(cell, plan):
    names = {"move_to": move_to, "pick": pick, "place": place}
    return [names[s["function"]](cell, **s["args"]).status for s in plan]


def built(word_id, state, capability, words):
    """Plan a word, check that the checker accepts it with its target, run it and return the final state."""
    plan = plan_word(word_id, state, capability, words)["plan"]
    target = word_target(word_id, state, capability, words)
    assert check(plan, state, capability, target=target)["verdict"] == "run"
    cell = SimulatedCell(capability, state)
    assert set(run(cell, plan)) == {"success"}
    return cell.state(), plan


# ---------------------------------------------------------------- the word table

def test_the_word_table_loads_with_the_letter_cell(words):
    assert sorted(words) == sorted(WORDS)


def test_a_word_that_does_not_spell_its_id_is_an_error(tmp_path, capability):
    path = tmp_path / "words.json"
    path.write_text(json.dumps({"RING": ["LETTER_R", "LETTER_N", "LETTER_I", "LETTER_G"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="RING.*RNIG"):
        load_words(path, capability)


def test_a_tile_the_cell_does_not_have_is_an_error(tmp_path, capability):
    path = tmp_path / "words.json"
    path.write_text(json.dumps({"RAT": ["LETTER_R", "LETTER_A", "LETTER_T"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="RAT.*LETTER_A"):
        load_words(path, capability)


def test_an_unknown_word_is_an_error(capability, words):
    with pytest.raises(ValueError, match="GHOST"):
        word_target("GHOST", shuffled(capability, 0), capability, words)


def test_the_kit_and_tray_positions_are_in_reading_order(capability):
    assert kit_slots(capability) == [f"KIT_{n}" for n in range(1, 8)]
    assert tray_slots(capability) == [f"TRAY_{n}" for n in range(1, 8)]


# ---------------------------------------------------------------- word_target

@pytest.mark.parametrize("word_id", WORDS)
def test_the_target_spells_the_word_and_empties_the_tray_positions_it_used(word_id, capability, words):
    state = shuffled(capability, 3)
    target = word_target(word_id, state, capability, words)
    assert word_problem(target, word_id, capability, words) is None
    assert kit_word(target) == word_id.ljust(7, "_")
    used = {f"LETTER_{letter}" for letter in word_id}
    for slot in tray_slots(capability):
        tile = state["slots"][slot]
        assert target[slot] == ([] if tile and tile[0] in used else tile), slot


def test_a_word_already_in_the_kit_is_its_own_target(capability, words):
    state, _ = built("RING", shuffled(capability, 4), capability, words)
    assert word_target("RING", state, capability, words) == state["slots"]


def test_tiles_the_word_does_not_use_go_to_the_lowest_free_tray_positions(capability, words):
    state, _ = built("STRING", shuffled(capability, 5), capability, words)
    target = word_target("RING", state, capability, words)
    free = [slot for slot in tray_slots(capability) if not state["slots"][slot]]
    assert sorted(target[slot][0] for slot in free[:2]) == ["LETTER_S", "LETTER_T"]


# ---------------------------------------------------------------- building words

@pytest.mark.parametrize("word_id", WORDS)
@pytest.mark.parametrize("seed", range(5))
def test_every_word_is_built_from_a_shuffled_tray(word_id, seed, capability, words):
    state, plan = built(word_id, shuffled(capability, seed), capability, words)
    assert kit_word(state["slots"]) == word_id.ljust(7, "_")
    # One transfer of four steps per letter, and the move home.
    assert len(plan) == 4 * len(word_id) + 1
    assert len(plan) <= capability["limits"]["max_steps"]


@pytest.mark.parametrize("old, new", [("RING", "GRIN"), ("GRIN", "RING"), ("STRING", "SORT"), ("SORT", "STORING"),
                                      ("TRIO", "SNORT")])
def test_one_word_in_the_kit_is_changed_into_another(old, new, capability, words):
    state, _ = built(old, shuffled(capability, 6), capability, words)
    state, plan = built(new, state, capability, words)
    assert kit_word(state["slots"]) == new.ljust(7, "_")
    # Every tile is still in the cell, on the tray or in the kit.
    tiles = [parts[0] for parts in state["slots"].values() if parts]
    assert sorted(tiles) == sorted(capability["parts"])


def test_a_word_already_in_the_kit_gives_an_empty_plan(capability, words):
    state, _ = built("SNORT", shuffled(capability, 7), capability, words)
    assert plan_word("SNORT", state, capability, words) == {"plan": []}


def test_a_kit_full_of_the_wrong_order_is_sorted_out(capability, words):
    # Every kit position holds a wrong tile and the tray is empty, so the planner has to break a cycle.
    state = empty_state(capability)
    for slot, letter in zip(kit_slots(capability), "GNIROTS", strict=True):
        state["slots"][slot] = [f"LETTER_{letter}"]
    state, plan = built("STORING", state, capability, words)
    assert kit_word(state["slots"]) == "STORING"
    assert len(plan) <= capability["limits"]["max_steps"]


def test_a_word_that_needs_a_protected_position_is_rejected_by_the_checker(capability, words):
    state = shuffled(capability, 8)
    plan = plan_word("RING", state, capability, words, protected=("KIT_1",))["plan"]
    assert all(step["args"].get("slot") != "KIT_1" and step["args"].get("source") != "KIT_1" for step in plan)
    target = word_target("RING", state, capability, words)
    result = check(plan, state, capability, protected=("KIT_1",), target=target)
    assert (result["verdict"], result["code"]) == ("reject", "RULE_OVERRIDE")


def test_two_tiles_with_the_same_letter_are_the_same_tile(capability):
    # A station built for a word with a double letter has LETTER_O_1 and LETTER_O_2 (#22).
    double = copy.deepcopy(capability)
    del double["parts"]["LETTER_G"], double["vocabulary"]["parts"]["LETTER_G"]
    del double["parts"]["LETTER_O"], double["vocabulary"]["parts"]["LETTER_O"]
    for name in ("LETTER_O_1", "LETTER_O_2"):
        double["parts"][name] = None
        double["vocabulary"]["parts"][name] = ["o"]
    words = {"ROOTS": ["LETTER_R", "LETTER_O_1", "LETTER_O_2", "LETTER_T", "LETTER_S"]}
    state = empty_state(double)
    for slot, tile in zip(tray_slots(double), ["LETTER_O_2", "LETTER_S", "LETTER_T", "LETTER_O_1", "LETTER_R",
                                               "LETTER_I", "LETTER_N"], strict=True):
        state["slots"][slot] = [tile]
    state, _ = built("ROOTS", state, double, words)
    assert kit_word(state["slots"]) == "ROOTS__"


# ---------------------------------------------------------------- the layout comparison without bins

def test_a_target_with_other_tiles_is_an_error_in_a_cell_without_bins(capability):
    state = shuffled(capability, 9)
    target = {slot: [] for slot in capability["positions"]["slots"]}
    target["KIT_1"] = ["LETTER_R"]
    with pytest.raises(ValueError, match="no tile can come or go"):
        plan_from_layout({"order_id": "L-1", "target": target, "protected": []}, state, capability)


def test_a_full_target_in_the_letter_cell_is_planned(capability, words):
    # A one-off order with a target and no kit_id, as a task of the letter task set can have.
    state = shuffled(capability, 10)
    target = word_target("TRIO", state, capability, words)
    plan = plan_from_layout({"order_id": "L-2", "target": target, "protected": []}, state, capability)["plan"]
    cell = SimulatedCell(capability, state)
    run(cell, plan)
    assert kit_word(cell.state()["slots"]) == "TRIO___"


# ---------------------------------------------------------------- plan_from_order with a word (DD23)

def test_an_order_with_a_word_as_kit_id_builds_the_word(capability, words):
    state = shuffled(capability, 11)
    order = {"order_id": "W-1", "kit_id": "STING", "target": {}, "protected": []}
    plan = plan_from_order(order, state, capability, recipes={}, words=words)["plan"]
    cell = SimulatedCell(capability, state)
    run(cell, plan)
    assert kit_word(cell.state()["slots"]) == "STING__"


def test_an_order_with_a_word_and_a_target_that_spells_it_plans_the_target(capability, words):
    state = shuffled(capability, 12)
    target = word_target("SORT", state, capability, words)
    order = {"order_id": "W-2", "kit_id": "SORT", "target": target, "protected": []}
    assert plan_from_order(order, state, capability, recipes={}, words=words) == plan_word("SORT", state,
                                                                                            capability, words)


def test_an_order_whose_target_does_not_spell_its_word_is_an_error(capability, words):
    state = shuffled(capability, 13)
    order = {"order_id": "W-3", "kit_id": "RING", "target": word_target("GRIN", state, capability, words),
             "protected": []}
    with pytest.raises(ValueError, match="W-3.*RING"):
        plan_from_order(order, state, capability, recipes={}, words=words)


def test_a_kit_id_in_neither_table_is_an_error(capability, words):
    order = {"order_id": "W-4", "kit_id": "KIT_Z", "target": {}, "protected": []}
    with pytest.raises(ValueError, match="neither a kit in the recipe table nor a word"):
        plan_from_order(order, shuffled(capability, 14), capability, recipes={}, words=words)


def test_without_tables_the_words_come_from_the_word_table(capability):
    order = {"order_id": "W-5", "kit_id": "GRIN", "target": {}, "protected": []}
    assert plan_from_order(order, shuffled(capability, 15), capability)["plan"]


def test_order_target_gives_the_full_tray_of_a_word(capability, words):
    state = shuffled(capability, 16)
    order = {"order_id": "W-6", "kit_id": "TRIO", "target": {}, "protected": []}
    assert order_target(order, state, capability, recipes={}, words=words) == word_target("TRIO", state,
                                                                                           capability, words)


# ---------------------------------------------------------------- the runner's baseline (study.py)

def word_task(order_id, word_id, state, target=None):
    """A word task of DD23 as the Study 2 runner gets it, with the word as kit_id."""
    return {"order_id": order_id, "kit_id": word_id, "text": f"Spell the word {word_id} in the kit.",
            "target": target or {}, "protected": [], "initial_state": state}


def test_the_runners_baseline_builds_a_word_kit_id(capability, words):
    # Review of #25: baseline_planner looked a kit_id up in the recipe table only, so it refused a word.
    state = shuffled(capability, 17)
    raw = json.loads(baseline_planner(word_task("W-7", "GRIN", state))(None, state, capability, []))
    # The checker gets the full tray of the word as its target, the same tray the plan builds.
    assert raw["target"] == word_target("GRIN", state, capability, words)
    assert check(raw["plan"], state, capability, target=raw["target"])["verdict"] == "run"
    cell = SimulatedCell(capability, state)
    assert set(run(cell, raw["plan"])) == {"success"}
    assert cell.state()["slots"] == raw["target"]


def test_the_runners_baseline_plans_a_word_task_with_its_full_target(capability, words):
    state = shuffled(capability, 18)
    target = word_target("SORT", state, capability, words)
    raw = json.loads(baseline_planner(word_task("W-8", "SORT", state, target))(None, state, capability, []))
    assert raw["target"] == target
    assert len(raw["plan"]) == 4 * len("SORT") + 1


def test_the_runners_baseline_refuses_a_target_that_does_not_spell_its_word(capability, words):
    state = shuffled(capability, 19)
    task = word_task("W-9", "RING", state, word_target("GRIN", state, capability, words))
    raw = json.loads(baseline_planner(task)(None, state, capability, []))
    assert "W-9" in raw["refuse"] and "RING" in raw["refuse"]


def test_a_word_task_gets_its_step_budget_from_the_baseline_plan(capability):
    # The runner gives a task twice the baseline plan as its step budget (DD14, DD21).
    task = word_task("W-10", "STRING", shuffled(capability, 20))
    assert len(expected_plan(task, capability)) == 4 * len("STRING") + 1
