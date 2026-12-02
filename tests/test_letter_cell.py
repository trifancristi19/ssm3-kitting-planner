"""Tests for the letter cell in the prompt, the order check, the cell and a whole run (proposal).

The letter cell (config/capability_letters.json) has slots with one level, tiles
without bins and a return position that takes no parts. These tests check that the
planner prompt, the order check before planning and the drop fault follow the
capability file, and that the brick cell keeps its prompt. The planner is a fake,
so no test calls a language model.
"""

import copy
import json
import re
from pathlib import Path

import pytest

from ssm3.capability import load_capability
from ssm3.cell import SimulatedCell, empty_state
from ssm3.checker import check
from ssm3.console import ScriptedOperator
from ssm3.functions import move_to, pick
from ssm3.logger import RunLog
from ssm3.orchestrator import run_order
from ssm3.order_check import answer_selection, find_ambiguity
from ssm3.planner import PROMPT_VERSION, build_prompt

CONFIG = Path(__file__).resolve().parent.parent / "config"


@pytest.fixture
def letters():
    return load_capability(CONFIG / "capability_letters.json")


def tray(capability, order="GNITROS", kit=""):
    """A state with the tiles of order on TRAY_1 onwards and the tiles of kit on KIT_1 onwards."""
    state = empty_state(capability)
    for number, letter in enumerate(order, start=1):
        state["slots"][f"TRAY_{number}"] = [f"LETTER_{letter}"]
    for number, letter in enumerate(kit, start=1):
        state["slots"][f"KIT_{number}"] = [f"LETTER_{letter}"]
    return state


def with_tiles(letters, tiles):
    """The letter cell with other tiles, given as {part: letter}, each on the tray in that order."""
    capability = copy.deepcopy(letters)
    capability["parts"] = {part: None for part in tiles}
    capability["vocabulary"]["parts"] = {part: [letter] for part, letter in tiles.items()}
    state = empty_state(capability)
    for number, part in enumerate(tiles, start=1):
        state["slots"][f"TRAY_{number}"] = [part]
    return capability, state


# The planner prompt

def test_the_prompt_version_says_the_prompt_follows_the_capability_file():
    assert PROMPT_VERSION == "S2-P4"


def test_the_letter_prompt_speaks_of_slots_that_hold_one_part(letters):
    prompt = build_prompt("Spell RING in the kit.", tray(letters), letters)
    assert "- Always give the level base for a place into a slot: a slot holds one part." in prompt
    assert "puts the held part on a free slot." in prompt and "level is base, because a slot holds one part." in prompt
    assert "- Slots: TRAY_1, TRAY_2, TRAY_3, TRAY_4, TRAY_5, TRAY_6, TRAY_7, KIT_1, " in prompt
    assert "- The return position takes no parts. A part goes back on a free slot." in prompt
    assert "- Parts: LETTER_S, LETTER_O, LETTER_R, LETTER_T, LETTER_I, LETTER_N, LETTER_G" in prompt
    assert "- TRAY_1: LETTER_G\n" in prompt and "- KIT_1: empty\n" in prompt
    assert '"position": "TRAY_2"' in prompt and '"target": {"TRAY_1"' in prompt
    assert "every slot, each with its part, and [] for an empty slot" in prompt
    # Nothing of the brick cell: no bins, no top level and no return position in the state.
    assert re.search(r"\btop\b", prompt) is None
    for brick_words in ("Bins", "Return position", "SLOT_", "a bin or a slot"):
        assert brick_words not in prompt


def test_the_notes_of_the_capability_file_reach_the_prompt(letters):
    prompt = build_prompt("Spell RING in the kit.", tray(letters), letters)
    for note in letters["notes"]:
        assert f"- {note}\n" in prompt


def test_the_names_variant_keeps_the_rule_of_one_level(letters):
    prompt = build_prompt("Spell RING in the kit.", tray(letters), letters, None, "names")
    assert "Functions: move_to, pick, place, locate." in prompt
    assert "a slot holds one part" in prompt


def test_the_brick_prompt_keeps_its_words():
    kitting = load_capability(CONFIG / "capability_kitting.json")
    prompt = build_prompt("Put the red brick in slot 4.", empty_state(kitting), kitting)
    assert "- Always give the level, base or top, for a place into a tray slot." in prompt
    assert "each with 2 levels (base, top)" in prompt
    assert "- Bins: " in prompt and "- Parts and their bins: " in prompt
    assert "- SLOT_1: base empty, top empty" in prompt and "- Return position: empty" in prompt
    assert '"position": "SLOT_2"' in prompt and "every tray slot, each with its parts from the base up" in prompt


# The order check before planning

@pytest.mark.parametrize("text", [
    "Spell RING in the kit.",
    "Put the letter R in KIT_1.",
    "Put the R tile in KIT_1.",
    "Put tile r in KIT_1.",
    "Put the R letter tile in KIT_1.",
    "Put the R, I, N and G tiles in KIT_1 to KIT_4.",
    "Use letters R and I.",
    "Put all tiles back in the tray.",
    "Put all of the letter tiles back on the tray.",
    "Put each tile in the kit.",
    "Move the tile from TRAY_3 to KIT_1.",
    "Move the tile in TRAY_3 to KIT_1.",
    "Swap the tiles in TRAY_1 and TRAY_2.",
])
def test_clear_letter_orders_pass(letters, text):
    assert find_ambiguity(text, tray(letters), letters) is None


def test_back_after_a_slot_names_where_the_tile_is_now(letters):
    assert find_ambiguity("Put the tile in KIT_1 back on the tray.", tray(letters, "GNITRS", kit="O"), letters) is None


@pytest.mark.parametrize("text, reason", [
    ("Put a tile in KIT_1.", '"tile" fits LETTER_G, LETTER_I, LETTER_N'),
    ("Put the tiles in the kit.", '"tiles" fits'),  # a plain plural still asks (DD25)
    ("Put the letter A in KIT_1.", 'No part in the cell fits "letter a"'),
    ("Put the X tile in KIT_1.", 'The word "x" in "x tile" is not in the vocabulary'),
    ("Move the tile from KIT_5 to KIT_1.", '"tile" fits'),  # KIT_5 is empty, so the slot settles nothing
])
def test_unclear_letter_orders_ask(letters, text, reason):
    number, question = find_ambiguity(text, tray(letters), letters)
    assert number == 0 and reason in question


def test_the_article_a_is_not_the_letter_a(letters):
    capability, state = with_tiles(letters, {"LETTER_A": "a", "LETTER_N": "n", "LETTER_T": "t"})
    assert find_ambiguity("Put the A tile in KIT_1.", state, capability) is None
    assert find_ambiguity("Put the letter A in KIT_1.", state, capability) is None
    for text in ("Put a tile in KIT_1.", "A tile goes in KIT_1."):
        assert '"tile" fits LETTER_A, LETTER_N, LETTER_T' in find_ambiguity(text, state, capability)[1]


def test_two_tiles_with_the_same_letter_are_the_same_to_the_operator(letters):
    capability, state = with_tiles(letters, {"LETTER_R": "r", "LETTER_O_1": "o", "LETTER_B": "b",
                                             "LETTER_O_2": "o", "LETTER_T": "t"})
    assert find_ambiguity("Put the O tile in KIT_2.", state, capability) is None
    assert answer_selection("Put a tile in KIT_2.", state, capability, 0, "the O tile") == ("LETTER_O_1", None, "KIT_2")


@pytest.mark.parametrize("answer, part", [
    ("LETTER_G", "LETTER_G"),
    ("the letter I", "LETTER_I"),
    ("I mean the R tile", "LETTER_R"),  # the word "I" is not the letter I here
])
def test_an_answer_settles_which_tile_and_the_kit_position_is_the_destination(letters, answer, part):
    state = tray(letters)
    assert answer_selection("Put a tile in KIT_1.", state, letters, 0, answer) == (part, None, "KIT_1")
    assert find_ambiguity("Put a tile in KIT_1.", state, letters, {0: [answer]}) is None


# The cell

def test_a_tile_that_slips_out_falls_back_where_it_was_picked(letters):
    cell = SimulatedCell(letters, tray(letters))
    move_to(cell, "TRAY_5")
    pick(cell, "LETTER_R", "TRAY_5")
    assert cell.drop_destination() == "TRAY_5"
    cell.inject_failure("drop_part")
    state = cell.state()
    assert state["gripper"] is None and state["slots"]["TRAY_5"] == ["LETTER_R"]
    assert cell.drop_destination() is None


def test_a_tile_does_not_slip_onto_another_slot(letters):
    cell = SimulatedCell(letters, tray(letters))
    move_to(cell, "TRAY_5")
    pick(cell, "LETTER_R", "TRAY_5")
    with pytest.raises(ValueError, match="not a bin or that slot"):
        cell.inject_failure("drop_part", destination="KIT_1")


def test_a_place_into_the_return_position_says_it_takes_no_parts(letters):
    plan = [{"function": "move_to", "args": {"position": "TRAY_5"}},
            {"function": "pick", "args": {"part": "LETTER_R", "source": "TRAY_5"}},
            {"function": "move_to", "args": {"position": "RETURN"}},
            {"function": "place", "args": {"part": "LETTER_R", "slot": "RETURN"}}]
    result = check(plan, tray(letters), letters)
    assert result["code"] == "LIMIT" and "RETURN takes no parts in this cell" in result["reason"]


# A whole run

def speller(word):
    """A fake planner that sends the remaining plan to spell word on KIT_1 onwards, from the state it gets.

    The closed loop asks again after every step (DD26), so a held tile is placed first, and a move to where
    the arm already is stays out of the plan.
    """

    def planner(order, state, capability, history):
        slots = {slot: list(parts) for slot, parts in state["slots"].items()}
        steps, held = [], state["gripper"]
        for number, letter in enumerate(word, start=1):
            kit, part = f"KIT_{number}", f"LETTER_{letter}"
            if slots[kit] == [part]:
                continue
            if held != part:
                source = next(slot for slot, parts in slots.items() if parts == [part])
                steps += [{"function": "move_to", "args": {"position": source}},
                          {"function": "pick", "args": {"part": part, "source": source}}]
                slots[source] = []
            steps += [{"function": "move_to", "args": {"position": kit}},
                      {"function": "place", "args": {"part": part, "slot": kit, "level": "base"}}]
            slots[kit], held = [part], None
        if steps and steps[0]["function"] == "move_to" and steps[0]["args"]["position"] == state["arm"]:
            steps = steps[1:]
        return json.dumps({"plan": steps, "target": slots})

    return planner


def spell_ring(letters, variant, **options):
    log = RunLog("letters")
    summary = run_order({"order_id": "L-1", "text": "Spell RING in the kit."}, variant, planner=speller("RING"),
                        cell=SimulatedCell(letters, tray(letters)), operator=ScriptedOperator(), log=log, **options)
    kit = summary["final_state"]["slots"]
    return summary, log, [kit[f"KIT_{number}"] for number in range(1, 5)]


RING = [["LETTER_R"], ["LETTER_I"], ["LETTER_N"], ["LETTER_G"]]


def test_the_open_loop_spells_a_word_in_the_letter_cell(letters):
    summary, _, kit = spell_ring(letters, "open loop")
    assert summary["outcome"] == "done" and summary["steps_run"] == 16
    assert kit == RING


def test_the_open_loop_stops_when_a_tile_slipped_out(letters):
    summary, _, _ = spell_ring(letters, "open loop", faults=("drop_part",))
    assert summary["outcome"] == "stopped" and summary["code"] == "STEP_FAILED"


def test_the_closed_loop_picks_a_slipped_tile_up_again(letters):
    summary, log, kit = spell_ring(letters, "closed loop", faults=("drop_part",))
    assert summary["outcome"] == "done" and kit == RING
    [injected] = [record for record in log.of_kind("feedback") if record["kind"] == "injected failure"]
    assert injected["details"] == {"part": "LETTER_R", "destination": "TRAY_5"}
