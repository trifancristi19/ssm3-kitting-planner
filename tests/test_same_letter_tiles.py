"""Tests for tiles with the same letter in the checker and the evaluator (proposal).

Two tiles with one letter, LETTER_O_1 and LETTER_O_2, cannot be told apart in the
finished kit, so a plan that puts the other O in a kit position must still reach the
target, and the evaluator must score the run as a success. The comparison stays exact
for parts without describing words and for parts with different words, such as the
bricks of DD24. The planner is a fake, so no test calls a language model.
"""

import copy
import json
from pathlib import Path

import pytest

from ssm3.capability import load_capability, part_kinds, same_parts
from ssm3.cell import SimulatedCell, empty_state
from ssm3.checker import check, rule_override
from ssm3.console import ScriptedOperator
from ssm3.evaluator import compute_measures
from ssm3.logger import RunLog
from ssm3.orchestrator import run_order
from ssm3.study import evaluate

CONFIG = Path(__file__).resolve().parent.parent / "config"
WORD = {"LETTER_R": "r", "LETTER_O_1": "o", "LETTER_B": "b", "LETTER_O_2": "o", "LETTER_T": "t"}


@pytest.fixture
def robot():
    """The letter cell with the tiles of ROBOT on TRAY_1 to TRAY_5: R, O_1, B, O_2, T."""
    capability = load_capability(CONFIG / "capability_letters.json")
    capability["parts"] = {part: None for part in WORD}
    capability["vocabulary"]["parts"] = {part: [letter] for part, letter in WORD.items()}
    state = empty_state(capability)
    for number, part in enumerate(WORD, start=1):
        state["slots"][f"TRAY_{number}"] = [part]
    return capability, state


def target(state, kit):
    """The full tray after moving the tiles of kit (a list of parts) onto KIT_1 onwards."""
    tray = {slot: list(parts) for slot, parts in state["slots"].items()}
    for slot, parts in tray.items():
        if parts and parts[0] in kit:
            tray[slot] = []
    for number, part in enumerate(kit, start=1):
        tray[f"KIT_{number}"] = [part]
    return tray


def spell(state, kit):
    """The plan that moves the tiles of kit from where they stand onto KIT_1 onwards."""
    where = {parts[0]: slot for slot, parts in state["slots"].items() if parts}
    plan = []
    for number, part in enumerate(kit, start=1):
        plan += [{"function": "move_to", "args": {"position": where[part]}},
                 {"function": "pick", "args": {"part": part, "source": where[part]}},
                 {"function": "move_to", "args": {"position": f"KIT_{number}"}},
                 {"function": "place", "args": {"part": part, "slot": f"KIT_{number}"}}]
    return plan


ASKED = ["LETTER_R", "LETTER_O_1", "LETTER_B", "LETTER_O_2", "LETTER_T"]
SWAPPED = ["LETTER_R", "LETTER_O_2", "LETTER_B", "LETTER_O_1", "LETTER_T"]


# The kinds of the parts

def test_tiles_with_the_same_letter_are_one_kind(robot):
    capability, _ = robot
    kinds = part_kinds(capability)
    assert kinds["LETTER_O_1"] == kinds["LETTER_O_2"]
    assert kinds["LETTER_R"] != kinds["LETTER_O_1"]
    assert same_parts(["LETTER_O_1"], ["LETTER_O_2"], kinds)
    assert not same_parts(["LETTER_O_1"], ["LETTER_R"], kinds)
    assert not same_parts(["LETTER_O_1"], [], kinds)


def test_every_brick_of_dd24_is_a_kind_of_its_own():
    kinds = part_kinds(load_capability(CONFIG / "capability_kitting.json"))
    assert len(set(kinds.values())) == len(kinds) == 6


def test_every_tile_of_the_letter_cell_is_a_kind_of_its_own():
    # The describing words decide what the target checks accept, so a typo in the vocabulary
    # that gave two letters one word would make them one kind without any error.
    kinds = part_kinds(load_capability(CONFIG / "capability_letters.json"))
    assert len(set(kinds.values())) == len(kinds) == 7


def test_parts_without_describing_words_are_compared_by_name():
    capability = load_capability(CONFIG / "capability_example.json")
    assert part_kinds(capability) == {part: part for part in capability["parts"]}


def test_parts_in_different_bins_are_never_one_kind():
    capability = load_capability(CONFIG / "capability_kitting.json")
    capability["vocabulary"]["parts"] = {part: [part.rsplit("_", 1)[1].lower()] for part in capability["parts"]}
    kinds = part_kinds(capability)  # only the colour, so both red bricks have the words ["red"]
    assert kinds["BRICK_2X2_RED"] != kinds["BRICK_2X4_RED"]


def test_describing_words_are_compared_without_case(robot):
    capability, _ = robot
    capability["vocabulary"]["parts"]["LETTER_O_2"] = ["O"]
    kinds = part_kinds(capability)
    assert kinds["LETTER_O_1"] == kinds["LETTER_O_2"]


def test_parts_with_an_empty_word_list_are_not_one_kind(robot):
    capability, _ = robot
    capability["vocabulary"]["parts"] = {part: [] for part in WORD}
    kinds = part_kinds(capability)
    assert kinds["LETTER_O_1"] != kinds["LETTER_O_2"]


# The checker

def test_a_plan_with_the_other_o_reaches_the_target(robot):
    capability, state = robot
    verdict = check(spell(state, SWAPPED), state, capability, target=target(state, ASKED))
    assert verdict["verdict"] == "run", verdict


def test_a_plan_with_another_letter_still_misses_the_target(robot):
    capability, state = robot
    wrong = ["LETTER_R", "LETTER_T", "LETTER_B", "LETTER_O_2", "LETTER_O_1"]
    verdict = check(spell(state, wrong), state, capability, target=target(state, ASKED))
    assert verdict["code"] == "TARGET_MISMATCH"
    assert "KIT_2 holds ['LETTER_T']" in verdict["reason"]


def test_without_describing_words_the_other_o_misses_the_target(robot):
    capability, state = robot
    del capability["vocabulary"]
    verdict = check(spell(state, SWAPPED), state, capability, target=target(state, ASKED))
    assert verdict["code"] == "TARGET_MISMATCH"


def test_a_target_with_the_other_o_does_not_change_the_fixed_target(robot):
    capability, state = robot
    plan = spell(state, SWAPPED)
    verdict = check(plan, state, capability, target=target(state, SWAPPED), fixed_target=target(state, ASKED))
    assert verdict["verdict"] == "run", verdict


def test_a_target_with_another_letter_still_changes_the_fixed_target(robot):
    capability, state = robot
    other = ["LETTER_R", "LETTER_T", "LETTER_B", "LETTER_O_2", "LETTER_O_1"]
    verdict = check(spell(state, other), state, capability, target=target(state, other),
                    fixed_target=target(state, ASKED))
    assert verdict["code"] == "TARGET_CHANGED"
    assert "KIT_2" in verdict["reason"] and "KIT_4" not in verdict["reason"]


def test_the_other_o_in_a_protected_slot_is_no_rule_override(robot):
    capability, state = robot
    state = copy.deepcopy(state)
    state["slots"]["TRAY_2"], state["slots"]["KIT_1"] = [], ["LETTER_O_1"]
    tray = {slot: list(parts) for slot, parts in state["slots"].items()}
    tray["KIT_1"], tray["TRAY_4"] = ["LETTER_O_2"], ["LETTER_O_1"]
    assert rule_override(tray, state, capability, protected=("KIT_1",)) is None
    tray["KIT_1"], tray["TRAY_4"], tray["TRAY_1"] = ["LETTER_R"], ["LETTER_O_2"], ["LETTER_O_1"]
    reason = rule_override(tray, state, capability, protected=("KIT_1",))
    assert reason == "The target changes KIT_1, which the order protects"


def test_a_plan_that_touches_a_protected_slot_is_still_refused(robot):
    capability, state = robot
    # The target keeps an O on the protected TRAY_4, but the plan swaps the Os through it.
    tray = target(state, ["LETTER_O_1"]) | {"TRAY_4": ["LETTER_O_2"]}
    plan = spell(state, ["LETTER_O_2"]) + [
        {"function": "move_to", "args": {"position": "TRAY_2"}},
        {"function": "pick", "args": {"part": "LETTER_O_1", "source": "TRAY_2"}},
        {"function": "move_to", "args": {"position": "TRAY_4"}},
        {"function": "place", "args": {"part": "LETTER_O_1", "slot": "TRAY_4"}}]
    assert rule_override(tray, state, capability, protected=("TRAY_4",)) is None
    verdict = check(plan, state, capability, protected=("TRAY_4",), target=tray)
    assert verdict["code"] == "PROTECTED_SLOT"
    assert verdict["step"] == 2


# A whole run and the evaluator

def run_robot(capability, state, kit, tmp_path, structured=True):
    """An open-loop run of a ROBOT order whose planner puts the tiles of kit in the kit.

    A structured order gives the target itself (DD23), a plain-language order leaves it to the planner.
    """
    order = {"order_id": "ROBOT", "kit_id": "", "text": "Spell the word ROBOT in the kit.",
             "target": target(state, ASKED) if structured else None, "protected": []}
    answer = json.dumps({"plan": spell(state, kit), "target": target(state, kit)})
    log = RunLog("robot", folder=tmp_path)
    summary = run_order(order, "open loop", planner=lambda *args: answer,
                        cell=SimulatedCell(capability, state), operator=ScriptedOperator([]), log=log)
    task = {**order, "target": order["target"] or {}, "expected_outcome": "done",
            "expected_tray": {"slots": target(state, ASKED)}}
    return summary, log.path, {"ROBOT": task}


def test_a_run_with_the_other_o_is_done_and_scored_as_a_success(robot, tmp_path):
    capability, state = robot
    summary, path, task_set = run_robot(capability, state, SWAPPED, tmp_path)
    assert summary["outcome"] == "done", summary
    run = compute_measures([path], task_set, capability)["runs"][0]
    assert run["task_success"] is True
    assert run["interpretation_correct"] is True
    assert run["plan_reached_target"] is True


def test_without_the_capability_file_the_evaluator_compares_exactly(robot, tmp_path):
    capability, state = robot
    _, path, task_set = run_robot(capability, state, SWAPPED, tmp_path)
    run = compute_measures([path], task_set)["runs"][0]
    assert run["task_success"] is False
    assert run["plan_reached_target"] is False  # the logged target is the order's, with LETTER_O_1 in KIT_2


def test_a_kit_with_another_letter_is_no_success(robot, tmp_path):
    capability, state = robot
    _, path, task_set = run_robot(capability, state, SWAPPED, tmp_path)
    other = ["LETTER_R", "LETTER_T", "LETTER_B", "LETTER_O_2", "LETTER_O_1"]
    task_set["ROBOT"]["expected_tray"] = {"slots": target(state, other)}
    task_set["ROBOT"]["target"] = target(state, other)
    run = compute_measures([path], task_set, capability)["runs"][0]
    assert run["task_success"] is False
    assert run["interpretation_correct"] is False


def test_a_planner_target_with_the_other_o_is_the_right_interpretation(robot, tmp_path):
    capability, state = robot
    _, path, task_set = run_robot(capability, state, SWAPPED, tmp_path, structured=False)
    assert compute_measures([path], task_set, capability)["runs"][0]["interpretation_correct"] is True
    assert compute_measures([path], task_set)["runs"][0]["interpretation_correct"] is False


def test_the_study_runner_passes_the_capability_file_to_the_evaluator(robot, tmp_path):
    capability, state = robot
    _, path, task_set = run_robot(capability, state, SWAPPED, tmp_path)
    manifest = [{"case": "clean", "condition": "default", "logs": [str(path)]}]
    assert evaluate(manifest, task_set, capability)["clean"]["runs"][0]["task_success"] is True
    assert evaluate(manifest, task_set)["clean"]["runs"][0]["task_success"] is False


# A RoboDK station with two O tiles (scripts/robodk_run.py --from-station)

def test_a_station_with_two_o_tiles_takes_a_plan_with_the_other_o(robot, tmp_path):
    from ssm3.robodk_program import capability_from_station, state_from_station, write_program

    _, state = robot
    at = {slot: (parts[0] if parts else None) for slot, parts in state["slots"].items()}
    capability = capability_from_station(at)
    assert capability["vocabulary"]["parts"]["LETTER_O_2"] == ["o"]
    station = state_from_station(at, None, capability)
    path = write_program(spell(state, SWAPPED), station, capability, "Spell the word ROBOT in the kit.",
                         target=target(state, ASKED), folder=tmp_path)
    assert "The kit will read: ROBOT" in path.read_text(encoding="utf-8")
