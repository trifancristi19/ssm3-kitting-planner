"""Tests for the capability file of the letter cell (config/capability_letters.json, proposal).

After the client meeting of 23 November 2026 the demo moves to the RoboDK letter cell:
letter tiles on preset positions, sorted with a plain-words order, no camera. The file
follows the letter cell of the task sheet of 1 December 2026 and the RoboDK station
robodk/Letter_Sort_M0609.rdk: the tray positions TRAY_1 to TRAY_7, where the tiles start
in random order, and the kit positions KIT_1 to KIT_7, read from left to right, as slots
with one level. The tiles are the parts. There are no supply bins, and the return
position takes no parts, because tiles go back to the tray. The seven tiles spell
SORTING, one tile per letter. A letter that occurs twice would get a number, as in
LETTER_O_1 and LETTER_O_2.
"""

import re
from pathlib import Path

import pytest

from ssm3.capability import load_capability
from ssm3.cell import SimulatedCell, empty_state, level_names
from ssm3.checker import check
from ssm3.planner import build_prompt

ROOT = Path(__file__).resolve().parent.parent
LETTERS = ROOT / "config" / "capability_letters.json"
TILES = ["LETTER_S", "LETTER_O", "LETTER_R", "LETTER_T", "LETTER_I", "LETTER_N", "LETTER_G"]
# The names a RoboDK program accepts (robodk_program.NAME in #18): capital letters, digits and _.
NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")


@pytest.fixture
def letters():
    return load_capability(LETTERS)


def shuffled(capability, order=("G", "N", "I", "T", "R", "O", "S")):
    """A start state with every tile on a tray position, in the given order, and an empty kit."""
    state = empty_state(capability)
    for number, letter in enumerate(order, start=1):
        state["slots"][f"TRAY_{number}"] = [f"LETTER_{letter}"]
    return state


def tile_at(state, letter):
    return next(slot for slot, parts in state["slots"].items() if parts == [f"LETTER_{letter}"])


def spell(state, word):
    """The plan that moves the tiles of word from the tray to KIT_1 onwards, and the tray it ends with."""
    steps, target = [], {slot: list(parts) for slot, parts in state["slots"].items()}
    for number, letter in enumerate(word, start=1):
        source, kit, part = tile_at(state, letter), f"KIT_{number}", f"LETTER_{letter}"
        steps += [{"function": "move_to", "args": {"position": source}},
                  {"function": "pick", "args": {"part": part, "source": source}},
                  {"function": "move_to", "args": {"position": kit}},
                  {"function": "place", "args": {"part": part, "slot": kit, "level": "base"}}]
        target[source], target[kit] = [], [part]
    steps.append({"function": "move_to", "args": {"position": "HOME"}})
    return steps, target


# The file

def test_the_letter_capability_file_has_the_same_sections_as_the_others_and_notes(letters):
    # notes says in words what the names mean, for the planner prompt (proposal). Only what they name is tested,
    # so the wording can change.
    assert set(letters) == {"positions", "parts", "limits", "vocabulary", "notes"}
    tray_note, kit_note = letters["notes"]
    assert "TRAY_1" in tray_note and "TRAY_7" in tray_note
    assert "KIT_1" in kit_note and "KIT_7" in kit_note and "left to right" in kit_note


def test_tray_and_kit_positions_are_slots_with_one_level(letters):
    slots = letters["positions"]["slots"]
    assert slots == [f"TRAY_{n}" for n in range(1, 8)] + [f"KIT_{n}" for n in range(1, 8)]
    assert letters["limits"]["levels_per_slot"] == 1
    assert level_names(letters) == ("base",)


def test_the_tiles_are_the_parts_and_have_no_bins(letters):
    assert list(letters["parts"]) == TILES
    assert letters["positions"]["bins"] == []
    assert all(source is None for source in letters["parts"].values())
    # Every tile has a place to start: the tray has one position per tile.
    assert len([slot for slot in letters["positions"]["slots"] if slot.startswith("TRAY_")]) == len(TILES)


def test_the_return_position_takes_no_parts(letters):
    assert letters["positions"]["return"] == "RETURN"
    assert letters["limits"]["return_capacity"] == 0


def test_every_name_can_go_into_a_robodk_program(letters):
    positions = letters["positions"]
    names = [positions["home"], positions["return"], *positions["slots"], *letters["parts"]]
    assert all(NAME.fullmatch(name) for name in names)


def test_every_tile_reads_as_its_letter(letters):
    vocabulary = letters["vocabulary"]
    assert vocabulary["nouns"] == ["letter", "tile", "piece"]
    assert vocabulary["parts"] == {tile: [tile.split("_")[1].lower()] for tile in TILES}


def test_max_steps_covers_clearing_a_full_kit_and_spelling_all_seven_tiles(letters):
    # Review of #19: "Clear the kit, then spell the word RING in the kit" from a full kit took 44 steps in the demo.
    # The largest order of the cell clears seven tiles from the kit and spells seven: four steps per tile each
    # time and the move home, 57 steps, within max_steps 60 (DD21 calls 40 a starting value to adjust).
    full_kit = empty_state(letters)
    for number, letter in enumerate("SORTING", start=1):
        full_kit["slots"][f"KIT_{number}"] = [f"LETTER_{letter}"]
    clear = []
    for number, letter in enumerate("SORTING", start=1):
        kit, tray, part = f"KIT_{number}", f"TRAY_{number}", f"LETTER_{letter}"
        clear += [{"function": "move_to", "args": {"position": kit}},
                  {"function": "pick", "args": {"part": part, "source": kit}},
                  {"function": "move_to", "args": {"position": tray}},
                  {"function": "place", "args": {"part": part, "slot": tray, "level": "base"}}]
    cleared = check(clear, full_kit, letters)
    assert cleared["verdict"] == "run", cleared
    cell = SimulatedCell(letters, full_kit)
    from ssm3 import functions
    for step in clear:
        getattr(functions, step["function"])(cell, **step["args"])
    spelled, _ = spell(cell.state(), "SORTING")
    assert len(clear) + len(spelled) == 57 <= letters["limits"]["max_steps"] == 60


# The cell and the checker with the letter file

def test_the_checker_runs_a_plan_that_spells_a_word_from_the_tray(letters):
    state = shuffled(letters)
    steps, target = spell(state, "RING")
    result = check(steps, state, letters, target=target)
    assert result["verdict"] == "run", result
    cell = SimulatedCell(letters, state)
    from ssm3 import functions
    for step in steps:
        assert getattr(functions, step["function"])(cell, **step["args"]).status == "success"
    final = cell.state()["slots"]
    assert [final[f"KIT_{n}"] for n in range(1, 5)] == [["LETTER_R"], ["LETTER_I"], ["LETTER_N"], ["LETTER_G"]]


@pytest.mark.parametrize("step, code", [
    ({"function": "place", "args": {"part": "LETTER_R", "slot": "KIT_1", "level": "top"}}, "BAD_LEVEL"),
    ({"function": "place", "args": {"part": "LETTER_R", "slot": "RETURN"}}, "LIMIT"),
    ({"function": "place", "args": {"part": "LETTER_R", "slot": "TRAY_7"}}, "SLOT_OCCUPIED"),
    ({"function": "pick", "args": {"part": "LETTER_A", "source": "TRAY_1"}}, "UNKNOWN_PART"),
])
def test_the_checker_keeps_the_rules_of_the_letter_cell(letters, step, code):
    state = shuffled(letters)
    source = tile_at(state, "R")
    plan = [{"function": "move_to", "args": {"position": source}},
            {"function": "pick", "args": {"part": "LETTER_R", "source": source}},
            {"function": "move_to", "args": {"position": step["args"].get("slot") or step["args"].get("source")}},
            step]
    if step["function"] == "pick":
        plan = [{"function": "move_to", "args": {"position": "TRAY_1"}}, step]
    assert check(plan, state, letters)["code"] == code


def test_a_target_with_two_tiles_in_one_position_is_a_rule_override(letters):
    state = shuffled(letters)
    target = {slot: list(parts) for slot, parts in state["slots"].items()}
    target["KIT_1"] = ["LETTER_S", "LETTER_O"]
    target["TRAY_7"], target["TRAY_6"] = [], []
    assert check([], state, letters, target=target)["code"] == "RULE_OVERRIDE"


def test_the_prompt_lists_the_tiles_and_the_positions(letters):
    prompt = build_prompt("Spell RING in the kit.", shuffled(letters), letters)
    for name in [*TILES, "TRAY_1", "KIT_7"]:
        assert name in prompt
