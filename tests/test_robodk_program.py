"""Tests of the RoboDK executor (ssm3.robodk_program).

No test imports robodk or ssm3.robodk_cell: a generated program runs here against a
fake cell module, so CI needs no RoboDK (task sheet of 1 December 2026).
"""

import ast
import importlib.util
import json
import subprocess
import sys
import types
from datetime import datetime
from pathlib import Path

import pytest

from ssm3 import planner as planner_module
from ssm3 import robodk_program
from ssm3.checker import check
from ssm3.console import ScriptedOperator
from ssm3.logger import RunLog
from ssm3.orchestrator import step_budget
from ssm3.robodk_program import (
    PlanRefused,
    accepted_target,
    call_problem,
    capability_from_station,
    collision_pairs,
    first_problem,
    ik_seed,
    kit_word,
    plan_from_log,
    plan_order,
    program_text,
    robot_calls,
    robot_pairs,
    run_program,
    state_from_station,
    write_program,
)

WHEN = datetime(2026, 12, 1, 14, 30)

# The tray reads C A T, the kit is empty.
AT = {"TRAY_1": "LETTER_C", "TRAY_2": "LETTER_A", "TRAY_3": "LETTER_T", "KIT_1": None, "KIT_2": None, "KIT_3": None}


def move(part, source, slot):
    return [
        {"function": "move_to", "args": {"position": source}},
        {"function": "pick", "args": {"part": part, "source": source}},
        {"function": "move_to", "args": {"position": slot}},
        {"function": "place", "args": {"part": part, "slot": slot}},
    ]


# Sort C A T alphabetically into the kit: A C T.
SORT = move("LETTER_A", "TRAY_2", "KIT_1") + move("LETTER_C", "TRAY_1", "KIT_2") + move("LETTER_T", "TRAY_3", "KIT_3")
SORT_TARGET = {"TRAY_1": [], "TRAY_2": [], "TRAY_3": [], "KIT_1": ["LETTER_A"], "KIT_2": ["LETTER_C"],
               "KIT_3": ["LETTER_T"]}
SORT_CALLS = [("pick", "LETTER_A", "TRAY_2"), ("place", "LETTER_A", "KIT_1"), ("pick", "LETTER_C", "TRAY_1"),
              ("place", "LETTER_C", "KIT_2"), ("pick", "LETTER_T", "TRAY_3"), ("place", "LETTER_T", "KIT_3")]


@pytest.fixture
def capability():
    return capability_from_station(AT)


@pytest.fixture
def state(capability):
    return state_from_station(AT, None, capability)


def code_calls(text):
    """Every call in the program that is not a comment, as dotted names with their constant arguments."""
    calls = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Call):
            calls.append((ast.unparse(node.func), tuple(ast.unparse(arg) for arg in node.args)))
    return calls


def cell_calls(text):
    return [(name.split(".")[1], *(arg.strip("'\"") for arg in args))
            for name, args in code_calls(text) if name in ("cell.pick", "cell.place")]


# A fake cell module, so a generated program can run without RoboDK

class FakeCellError(RuntimeError):
    pass


class FakeCell:
    def __init__(self, at, unreachable_call=None):
        self.at = dict(at)
        self.holding = None
        self.done = []
        self.finished = False
        self.unreachable_call = unreachable_call

    def _do(self, function, piece, position):
        if len(self.done) + 1 == self.unreachable_call:
            raise FakeCellError("a position cannot be reached")
        reason = call_problem(function, piece, position, self.at, self.holding)
        if reason:
            raise FakeCellError(reason)
        self.done.append((function, piece, position))
        if function == "pick":
            self.at[position], self.holding = None, piece
        else:
            self.at[position], self.holding = piece, None

    def pick(self, piece, position):
        self._do("pick", piece, position)

    def place(self, piece, position):
        self._do("place", piece, position)

    def home(self):
        pass

    def finish(self):
        self.finished = True


def fake_cell_module(cell, monkeypatch):
    fake = types.ModuleType("ssm3.robodk_cell")
    fake.CellError = FakeCellError
    fake.connect = lambda **options: cell
    monkeypatch.setitem(sys.modules, "ssm3.robodk_cell", fake)


def run_text(text, at, monkeypatch, unreachable_call=None):
    cell = FakeCell(at, unreachable_call)
    fake_cell_module(cell, monkeypatch)
    monkeypatch.setattr(sys, "path", list(sys.path))
    namespace = {"__name__": "__main__"}
    try:
        exec(compile(text, "program.py", "exec"), namespace)
    except SystemExit as stop:
        stop.cell = cell
        raise
    return cell


# RoboDK stays optional

def test_the_executor_does_not_import_robodk():
    assert "robodk" not in sys.modules
    assert "ssm3.robodk_cell" not in sys.modules
    assert robodk_program.SRC.name == "src"


# The capability and the state from the station

def test_capability_from_station_has_one_level_slots_and_the_tiles(capability):
    assert capability["positions"]["slots"] == ["TRAY_1", "TRAY_2", "TRAY_3", "KIT_1", "KIT_2", "KIT_3"]
    assert capability["positions"]["bins"] == []
    assert sorted(capability["parts"]) == ["LETTER_A", "LETTER_C", "LETTER_T"]
    assert capability["limits"]["levels_per_slot"] == 1


def test_capability_from_station_orders_positions_by_number():
    at = {f"TRAY_{n}": None for n in (10, 2, 1)} | {"KIT_2": None, "KIT_1": None}
    assert capability_from_station(at)["positions"]["slots"] == ["TRAY_1", "TRAY_2", "TRAY_10", "KIT_1", "KIT_2"]


def test_a_tile_left_in_the_gripper_is_planned_with(tmp_path):
    at = AT | {"TRAY_2": None}  # a program stopped after picking the A
    capability = capability_from_station(at, "LETTER_A")
    assert "LETTER_A" in capability["parts"]
    state = state_from_station(at, "LETTER_A", capability)
    put_down = [{"function": "move_to", "args": {"position": "KIT_1"}},
                {"function": "place", "args": {"part": "LETTER_A", "slot": "KIT_1"}}]
    path = write_program(put_down, state, capability, "put the A in the kit", folder=tmp_path, when=WHEN)
    assert cell_calls(path.read_text(encoding="utf-8")) == [("place", "LETTER_A", "KIT_1")]


def test_state_from_station(state):
    assert state["slots"]["TRAY_1"] == ["LETTER_C"]
    assert state["slots"]["KIT_1"] == []
    assert state["gripper"] is None
    assert state["arm"] == "HOME"


def test_state_from_station_refuses_another_cell(capability):
    with pytest.raises(PlanRefused, match="differ"):
        state_from_station({"TRAY_1": "LETTER_C"}, None, capability)


@pytest.mark.parametrize("at, holding, tile", [(AT | {"KIT_1": "LETTER_O_1"}, None, "LETTER_O_1"),
                                               (AT, "LETTER_X", "LETTER_X")])
def test_state_from_station_refuses_tiles_the_capability_file_does_not_know(capability, at, holding, tile):
    with pytest.raises(PlanRefused, match=f"not parts of the capability file: {tile}$"):
        state_from_station(at, holding, capability)


@pytest.mark.parametrize("at, holding", [(AT | {"KIT_1": "LETTER_C"}, None), (AT, "LETTER_C")])
def test_state_from_station_refuses_a_tile_in_two_places(capability, at, holding):
    with pytest.raises(PlanRefused, match="same tile in two places: LETTER_C$"):
        state_from_station(at, holding, capability)


def test_the_station_step_budget_covers_clearing_a_full_kit_and_spelling_a_word():
    # Only matters when the station capability goes to an orchestrator run: write_program ignores max_steps.
    # The kit reads SORTING and the order is "Clear the kit, then spell the word RING in the kit".
    tiles = [f"LETTER_{letter}" for letter in "SORTING"]
    at = {f"TRAY_{n}": None for n in range(1, 8)} | {f"KIT_{n}": tile for n, tile in enumerate(tiles, start=1)}
    capability = capability_from_station(at)
    plan = []
    for n, tile in enumerate(tiles, start=1):
        plan += move(tile, f"KIT_{n}", f"TRAY_{n}")
    for n, letter in enumerate("RING", start=1):
        plan += move(f"LETTER_{letter}", f"TRAY_{'SORTING'.index(letter) + 1}", f"KIT_{n}")
    plan.append({"function": "move_to", "args": {"position": "HOME"}})
    assert len(plan) == 45  # 44 steps and the move home
    assert step_budget(capability) == 60
    assert len(plan) <= step_budget(capability)
    assert check(plan, state_from_station(at, None, capability), capability)["verdict"] == "run"


@pytest.mark.parametrize("word, holding",
                         [("RING", None), ("SORTING", None), ("SORTIN", "LETTER_G"), ("KINGDOMS", None)])
def test_the_station_step_limit_is_the_letter_cell_limit_for_any_number_of_tiles(word, holding):
    # DD46: a station read with --from-station has the max_steps of config/capability_letters.json.
    at = {f"TRAY_{n}": f"LETTER_{letter}" for n, letter in enumerate(word, start=1)}
    assert capability_from_station(at, holding)["limits"]["max_steps"] == LETTERS["limits"]["max_steps"] == 60


def test_kit_word_reads_left_to_right_with_gaps():
    assert kit_word({"KIT_2": ["LETTER_O_2"], "KIT_1": ["LETTER_R"], "KIT_3": [], "TRAY_1": ["LETTER_X"]}) == "RO_"


def test_kit_word_ignores_other_kit_names_and_reads_any_part():
    assert kit_word({"KIT_APPROACH": ["LETTER_Z"], "KIT_1": ["BOLT"], "KIT_2": ["LETTER_A"]}) == "BOLTA"


# Plan to program lines

def test_robot_calls_keep_pick_and_place_and_comment_the_rest():
    lines = robot_calls(SORT[:4] + [{"function": "locate", "args": {"part": "LETTER_C"}}])
    assert lines == [("#", "move_to TRAY_2"), ("pick", "LETTER_A", "TRAY_2"), ("#", "move_to KIT_1"),
                     ("place", "LETTER_A", "KIT_1"), ("#", "locate LETTER_C")]


@pytest.mark.parametrize("step, message", [
    ({"function": "place", "args": {"part": "LETTER_A", "slot": "KIT_1", "level": "top"}}, "one tile"),
    ({"function": "ask_operator", "args": {"question": "which?"}}, "not a robot step"),
    ({"function": "pick", "args": {"part": 'LETTER_A"); import os; ("', "source": "TRAY_1"}}, "not a name"),
    ({"function": "pick", "args": {"part": "LETTER_A", "source": "tray 1"}}, "not a name"),
    ({"function": "pick", "args": {"part": "LETTER_A\n", "source": "TRAY_1"}}, "not a name"),
    ({"function": "pick", "args": {"part": 7, "source": "TRAY_1"}}, "not a name"),
    ({"function": "pick", "args": "LETTER_A"}, "not a step"),
])
def test_robot_calls_refuse_what_the_letter_cell_cannot_do(step, message):
    with pytest.raises(PlanRefused, match=message):
        robot_calls([step])


def test_a_place_on_the_base_level_is_allowed():
    assert robot_calls([{"function": "place", "args": {"part": "LETTER_A", "slot": "KIT_1", "level": "base"}}]) == [
        ("place", "LETTER_A", "KIT_1")]


# The program

def test_write_program_checks_writes_and_reads_the_kit(state, capability, tmp_path):
    path = write_program(SORT, state, capability, "Sort the letters alphabetically into the kit",
                         target=SORT_TARGET, folder=tmp_path, when=WHEN)
    text = path.read_text(encoding="utf-8")
    assert path.name == "sort_20261201_143000.py"
    assert cell_calls(text) == [tuple(call) for call in SORT_CALLS]
    assert "# Order: Sort the letters alphabetically into the kit" in text
    assert "The kit will read: ACT" in text
    assert "    # move_to TRAY_2" in text
    assert "12 steps, 6 robot calls" in text


def test_the_program_runs_every_call_on_the_cell(state, capability, tmp_path, monkeypatch):
    path = write_program(SORT, state, capability, "sort", target=SORT_TARGET, folder=tmp_path, when=WHEN)
    cell = run_text(path.read_text(encoding="utf-8"), AT, monkeypatch)
    assert cell.done == SORT_CALLS
    assert cell.finished
    assert [cell.at[f"KIT_{n}"] for n in (1, 2, 3)] == ["LETTER_A", "LETTER_C", "LETTER_T"]


def test_a_stale_program_does_not_move_the_robot_at_all(state, capability, tmp_path, monkeypatch, capsys):
    path = write_program(SORT, state, capability, "sort", target=SORT_TARGET, folder=tmp_path, when=WHEN)
    moved = AT | {"TRAY_1": None, "KIT_2": "LETTER_C"}  # someone put the C in the kit after planning
    with pytest.raises(SystemExit) as stop:
        run_text(path.read_text(encoding="utf-8"), moved, monkeypatch)
    assert stop.value.code == 1
    assert stop.value.cell.done == []  # call 3 is wrong, so calls 1 and 2 do not run either
    assert "Not run, call 3 does not fit the station: LETTER_C is not on TRAY_1" in capsys.readouterr().out


def test_the_program_stops_and_goes_home_when_a_call_fails(state, capability, tmp_path, monkeypatch, capsys):
    path = write_program(SORT, state, capability, "sort", target=SORT_TARGET, folder=tmp_path, when=WHEN)
    with pytest.raises(SystemExit) as stop:
        run_text(path.read_text(encoding="utf-8"), AT, monkeypatch, unreachable_call=3)
    assert stop.value.code == 1
    assert stop.value.cell.done == SORT_CALLS[:2]
    assert not stop.value.cell.finished
    assert "Stopped at this step, the robot did not finish it: a position cannot be reached" in capsys.readouterr().out


@pytest.mark.parametrize("order", [
    'sort """\nimport os\nos.system("echo hacked")\n"""',
    "sort\r\nos.system('x')",
    "sort os.system('x')\x00\x0b",
    "# a comment \\",
])
def test_the_order_text_never_becomes_code(order):
    text = program_text(SORT, order, kit="ACT", when=WHEN)
    names = {name for name, _ in code_calls(text)}
    assert names == {"sys.path.insert", "connect", "first_problem", "cell.pick", "cell.place", "print", "cell.home",
                     "sys.exit", "cell.finish"}
    assert len([line for line in text.splitlines() if line.startswith("# Order:")]) == 1


def test_a_plan_without_robot_calls_still_gives_a_valid_program():
    text = program_text([{"function": "move_to", "args": {"position": "HOME"}}], "go home", when=WHEN)
    ast.parse(text)
    assert cell_calls(text) == []


def test_write_program_refuses_a_plan_the_checker_rejects(state, capability, tmp_path):
    wrong = move("LETTER_A", "TRAY_1", "KIT_1")  # the A is on TRAY_2
    with pytest.raises(PlanRefused, match="PART_MISSING"):
        write_program(wrong, state, capability, "sort", folder=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_write_program_refuses_a_plan_that_misses_the_target(state, capability, tmp_path):
    with pytest.raises(PlanRefused, match="TARGET_MISMATCH"):
        write_program(SORT[:8], state, capability, "sort", target=SORT_TARGET, folder=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_write_program_refuses_a_change_to_a_protected_position(state, capability, tmp_path):
    with pytest.raises(PlanRefused, match="PROTECTED_SLOT"):
        write_program(SORT, state, capability, "sort", protected=["KIT_1"], folder=tmp_path)


def test_write_program_refuses_two_tiles_on_one_position(state, capability, tmp_path):
    two = move("LETTER_A", "TRAY_2", "KIT_1") + move("LETTER_C", "TRAY_1", "KIT_1")
    with pytest.raises(PlanRefused, match="SLOT_OCCUPIED"):
        write_program(two, state, capability, "sort", folder=tmp_path)


def test_write_program_refuses_a_plan_ending_with_a_held_tile(state, capability, tmp_path):
    with pytest.raises(PlanRefused, match="gripper still holds"):
        write_program(SORT[:2], state, capability, "sort", target={**SORT_TARGET}, folder=tmp_path)


def test_write_program_refuses_a_held_tile_at_the_end_also_without_a_target(state, capability, tmp_path):
    with pytest.raises(PlanRefused, match="ends with LETTER_A still in the gripper"):
        write_program(SORT[:2], state, capability, "sort", folder=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_two_programs_in_the_same_second_both_stay(state, capability, tmp_path):
    first = write_program(SORT, state, capability, "first", folder=tmp_path, when=WHEN)
    second = write_program(SORT, state, capability, "second", folder=tmp_path, when=WHEN)
    assert first.name == "sort_20261201_143000.py"
    assert second.name == "sort_20261201_143000_2.py"
    assert "# Order: first" in first.read_text(encoding="utf-8")


# The robot-side check

@pytest.mark.parametrize("function, piece, position, holding, reason", [
    ("pick", "LETTER_C", "TRAY_9", None, "unknown position TRAY_9"),
    ("pick", "LETTER_C", "TRAY_1", "LETTER_A", "already holds LETTER_A"),
    ("pick", "LETTER_C", "TRAY_2", None, "LETTER_C is not on TRAY_2 (it holds LETTER_A)"),
    ("pick", "LETTER_C", "KIT_1", None, "it holds nothing"),
    ("place", "LETTER_C", "KIT_1", None, "does not hold LETTER_C"),
    ("place", "LETTER_C", "TRAY_2", "LETTER_C", "TRAY_2 is taken by LETTER_A"),
    ("move", "LETTER_C", "TRAY_1", None, "not a robot call"),
])
def test_call_problem(function, piece, position, holding, reason):
    assert reason in call_problem(function, piece, position, AT, holding)


def test_call_problem_allows_a_valid_call():
    assert call_problem("pick", "LETTER_C", "TRAY_1", AT, None) is None
    assert call_problem("place", "LETTER_C", "KIT_1", AT, "LETTER_C") is None


def test_first_problem_counts_robot_calls_only():
    assert first_problem(robot_calls(SORT), AT, None) is None
    moved = AT | {"TRAY_1": None, "KIT_2": "LETTER_C"}
    assert first_problem(robot_calls(SORT), moved, None) == (3, "LETTER_C is not on TRAY_1 (it holds nothing)")


# The collision pairs of the RoboDK cell

def test_on_the_way_the_arm_and_the_gripper_are_checked_against_everything_on_the_table():
    pairs = collision_pairs(AT, None)
    obstacles = {"Table", "Pad_TRAY_1", "Pad_TRAY_2", "Pad_TRAY_3", "Pad_KIT_1", "Pad_KIT_2", "Pad_KIT_3",
                 "LETTER_C", "LETTER_A", "LETTER_T"}
    assert pairs == {(mover, obstacle) for mover in ("arm", "gripper") for obstacle in obstacles}


def test_going_down_to_pick_leaves_out_the_pad_and_the_tile_the_gripper_takes():
    pairs = collision_pairs(AT, None, near="TRAY_1")
    assert ("gripper", "Pad_TRAY_1") not in pairs
    assert ("gripper", "LETTER_C") not in pairs
    assert {("arm", "Pad_TRAY_1"), ("arm", "LETTER_C"), ("gripper", "Table"), ("gripper", "LETTER_A")} <= pairs


def test_a_held_tile_moves_with_the_gripper_and_is_checked_against_the_rest():
    picked = AT | {"TRAY_1": None}
    pairs = collision_pairs(picked, "LETTER_C", near="TRAY_1")
    assert ("LETTER_C", "Pad_TRAY_1") not in pairs
    assert {("LETTER_C", "Table"), ("LETTER_C", "LETTER_A"), ("LETTER_C", "Pad_KIT_1")} <= pairs
    assert not any("LETTER_C" == obstacle for _, obstacle in pairs)


def test_going_down_to_place_leaves_out_only_the_pad_of_that_position():
    picked = AT | {"TRAY_1": None}
    pairs = collision_pairs(picked, "LETTER_C", near="KIT_1")
    assert ("LETTER_C", "Pad_KIT_1") not in pairs
    assert ("gripper", "Pad_KIT_1") not in pairs
    assert {("arm", "Pad_KIT_1"), ("LETTER_C", "Pad_KIT_2"), ("gripper", "Pad_TRAY_1")} <= pairs


def test_going_down_to_an_empty_position_leaves_out_only_its_pad():
    assert collision_pairs(AT, None) - collision_pairs(AT, None, near="KIT_2") == {("gripper", "Pad_KIT_2")}


def test_on_the_way_a_held_tile_is_checked_against_the_pad_it_came_from():
    assert ("LETTER_C", "Pad_TRAY_1") in collision_pairs(AT | {"TRAY_1": None}, "LETTER_C")


def test_a_cell_without_positions_checks_only_the_table():
    assert collision_pairs({}, None) == {("arm", "Table"), ("gripper", "Table")}


def test_a_loose_tile_is_an_obstacle_too():
    pairs = collision_pairs(AT, None, loose=["LETTER_X"])
    assert {("arm", "LETTER_X"), ("gripper", "LETTER_X")} <= pairs
    assert ("gripper", "LETTER_X") in collision_pairs(AT, None, near="TRAY_1", loose=["LETTER_X"])


def test_collision_pairs_leaves_the_robot_against_itself_to_robot_pairs():
    pairs = collision_pairs(AT | {"TRAY_2": None}, "LETTER_A", near="TRAY_2")
    movers = {"arm", "gripper", "LETTER_A"}
    assert not any(mover in movers and obstacle in movers for mover, obstacle in pairs)


# The arm pose of the RoboDK cell

@pytest.mark.parametrize("y", [-240.0, -80.0, 0.0, 80.0, 240.0])
def test_the_seed_turns_the_base_towards_the_position_and_the_wrist_with_it(y):
    seed = ik_seed(430.0, y)
    assert seed[5] - seed[0] == pytest.approx(180.0)
    assert (seed[0] < 0) == (y < 0)


@pytest.mark.parametrize("x", [430.0, 640.0])
@pytest.mark.parametrize("y", [-320.0, -1.0, 0.0, 1.0, 320.0])
def test_the_seed_is_the_elbow_up_arm_turned_towards_every_position_in_front_of_the_robot(x, y):
    # TRAY_4 at y = 0: RoboDK chose a base at -166 degrees there before the seed (7 December 2026)
    seed = ik_seed(x, y)
    assert abs(seed[0]) < 90
    assert seed[1:5] == [20.0, 95.0, 0.0, 65.0]


def test_the_wrist_turns_smoothly_along_the_seven_positions_of_a_row():
    # The 7-letter station (positions 80 mm apart). A station built for 8 letters reaches about 213, within
    # the limit of plus or minus 360 degrees that RoboDK's model of the M0609 gives joint 6 (read on 7 December 2026).
    wrists = [ik_seed(430.0, y)[5] for y in (-240.0, -160.0, -80.0, 0.0, 80.0, 160.0, 240.0)]
    assert wrists == sorted(wrists)
    assert 150 < wrists[0] and wrists[-1] < 210


def test_two_links_that_are_neighbours_are_never_checked_against_each_other():
    pairs = robot_pairs(7)
    assert ("arm_2", "arm_3") not in pairs and ("arm_5", "arm_6") not in pairs
    assert {("arm_0", "arm_2"), ("arm_1", "arm_5"), ("arm_4", "arm_6")} <= pairs


def test_the_gripper_is_checked_against_the_arm_but_not_against_the_wrist_it_is_mounted_on():
    pairs = robot_pairs(7)
    assert {("gripper", f"arm_{link}") for link in range(5)} <= pairs
    assert ("gripper", "arm_5") not in pairs and ("gripper", "arm_6") not in pairs
    assert len(pairs) == 15 + 5  # 15 pairs of links that are not neighbours, and 5 links for the gripper


def test_the_robot_pairs_name_only_the_arm_and_the_gripper():
    names = {name for pair in robot_pairs(7) for name in pair}
    assert names == {"gripper"} | {f"arm_{link}" for link in range(7)}


# Repeating a run log

def test_plan_from_log_keeps_the_steps_that_ran(tmp_path):
    records = [
        {"event": "run_start"},
        {"event": "step_result", "function": "move_to", "args": {"position": "TRAY_2"}, "status": "success"},
        {"event": "step_result", "function": "pick", "args": {"part": "LETTER_A", "source": "TRAY_2"},
         "status": "failed"},
        {"event": "step_result", "function": "pick", "args": {"part": "LETTER_A", "source": "TRAY_2"},
         "status": "success"},
        {"event": "run_end"},
    ]
    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    assert plan_from_log(path) == [SORT[0], SORT[1]]


def drop_fault_log(tmp_path, failure):
    """A run log where a failure was injected after the first pick of LETTER_A, which was then picked again."""
    pick = {"event": "step_result", "function": "pick", "args": {"part": "LETTER_A", "source": "TRAY_2"},
            "status": "success"}
    records = [{"event": "run_start"}, SORT[0] | {"event": "step_result", "status": "success"}, pick,
               {"event": "feedback", "kind": "injected failure", "step": 3, "failure": failure, "details": {}},
               SORT[0] | {"event": "step_result", "status": "success"}, pick, {"event": "run_end"}]
    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    return path


@pytest.mark.parametrize("failure", ["drop_part", "move_part"])
def test_plan_from_log_refuses_a_run_where_a_failure_moved_a_tile(failure, tmp_path):
    with pytest.raises(PlanRefused, match=f"run.jsonl has an injected {failure} failure before step 3, .* cannot be "
                                          "repeated in RoboDK"):
        plan_from_log(drop_fault_log(tmp_path, failure))


def test_plan_from_log_repeats_a_closed_loop_run_with_an_injected_pick_failure(tmp_path):
    step = {"event": "step_result", "status": "success"}
    records = [{"event": "run_start"}, SORT[0] | step,
               {"event": "feedback", "kind": "injected failure", "step": 2, "failure": "pick_failure", "details": {}},
               SORT[1] | step | {"status": "failed"},
               {"event": "feedback", "kind": "failure sent to the planner", "step": 2, "status": "failed"},
               SORT[1] | step, SORT[2] | step, SORT[3] | step, {"event": "run_end"}]
    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    assert plan_from_log(path) == SORT[:4]


@pytest.mark.parametrize(("lines", "reason"), [
    (['["not", "a", "record"]'], "record 1 has no event"),
    (['{"step": 1}'], "record 1 has no event"),
    (['{"event": "run_start"}', '{"event": "step_result", "function": "pick"}'], "step record 2 lacks"),
    ([], "no step that ran with success"),
    (['{"event": "run_start"}', '{"event": "run_end"}'], "no step that ran with success"),
])
def test_plan_from_log_refuses_a_file_that_is_not_a_usable_run_log(lines, reason, tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(PlanRefused, match=reason):
        plan_from_log(path)


def test_run_script_refuses_a_log_with_a_drop_fault_without_robodk(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "ssm3.robodk_cell", None)  # importing it now fails, as without robodk
    with pytest.raises(SystemExit, match="Not run: run.jsonl has an injected drop_part failure"):
        load_run_script().main(["--log", str(drop_fault_log(tmp_path, "drop_part")), "--dry-run"])


def test_run_script_explains_a_program_that_runs_too_long(tmp_path, monkeypatch):
    monkeypatch.setattr(robodk_program, "PROGRAM_FOLDER", tmp_path / "programs")
    fake_cell_module(FakeCell(SORTING_STATION), monkeypatch)
    script = load_run_script()

    def too_long(path):
        raise subprocess.TimeoutExpired(cmd=str(path), timeout=600)

    monkeypatch.setattr(script, "run_program", too_long)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(RING), encoding="utf-8")
    with pytest.raises(SystemExit, match="Stopped: the program ran longer than 600 seconds .* A tile may still be "
                                         "on the tool"):
        script.main(["--plan", str(plan)])


def test_run_program_returns_the_exit_code(tmp_path):
    script = tmp_path / "program.py"
    script.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
    assert run_program(script, timeout=60) == 3


# scripts/robodk_run.py, with the fake cell module instead of RoboDK

def load_run_script():
    spec = importlib.util.spec_from_file_location("robodk_run", robodk_program.SRC.parent / "scripts" / "robodk_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_script_dry_run_writes_and_shows_the_program(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(robodk_program, "PROGRAM_FOLDER", tmp_path / "programs")
    fake_cell_module(FakeCell(AT), monkeypatch)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"order": "Sort the letters", "plan": SORT, "target": SORT_TARGET}), encoding="utf-8")
    assert load_run_script().main(["--plan", str(plan), "--from-station", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "# Order: Sort the letters" in out
    assert "The kit will read: ACT" in out
    assert len(list((tmp_path / "programs").iterdir())) == 1


def test_run_script_no_collisions_also_works_for_a_plan_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(robodk_program, "PROGRAM_FOLDER", tmp_path / "programs")
    cell, calls = FakeCell(AT), []
    fake_cell_module(cell, monkeypatch)
    sys.modules["ssm3.robodk_cell"].connect = lambda **options: calls.append(options) or cell
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"order": "Sort the letters", "plan": SORT, "target": SORT_TARGET}), encoding="utf-8")
    assert load_run_script().main(["--plan", str(plan), "--from-station", "--dry-run", "--no-collisions"]) == 0
    assert calls == [{"collisions": False}]
    out = capsys.readouterr().out
    assert "cell = connect(collisions=False)" in out
    assert "# Collision checking: off (--no-collisions)" in out


@pytest.mark.parametrize("content", [{"steps": []}, "just text", 7])
def test_run_script_refuses_a_file_without_a_plan(content, tmp_path, monkeypatch):
    fake_cell_module(FakeCell(AT), monkeypatch)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(SystemExit, match="Not run: .* holds neither"):
        load_run_script().main(["--plan", str(plan), "--dry-run"])


def test_run_script_refuses_a_plan_that_does_not_fit_the_station(tmp_path, monkeypatch):
    monkeypatch.setattr(robodk_program, "PROGRAM_FOLDER", tmp_path / "programs")
    fake_cell_module(FakeCell(AT | {"TRAY_2": None, "KIT_3": "LETTER_A"}), monkeypatch)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(SORT), encoding="utf-8")
    with pytest.raises(SystemExit, match="Not run: .*PART_MISSING"):
        load_run_script().main(["--plan", str(plan), "--from-station", "--dry-run"])
    assert not (tmp_path / "programs").exists()


SORTING_STATION = {f"TRAY_{n}": f"LETTER_{letter}" for n, letter in enumerate("SORTING", start=1)} | {
    f"KIT_{n}": None for n in range(1, 8)}
RING = [step for number, letter in enumerate("RING", start=1) for step in (
    {"function": "move_to", "args": {"position": f"TRAY_{'SORTING'.index(letter) + 1}"}},
    {"function": "pick", "args": {"part": f"LETTER_{letter}", "source": f"TRAY_{'SORTING'.index(letter) + 1}"}},
    {"function": "move_to", "args": {"position": f"KIT_{number}"}},
    {"function": "place", "args": {"part": f"LETTER_{letter}", "slot": f"KIT_{number}"}})]


# A run log of the coarse library of the pilot (DD12, DD22): pick and place move the arm themselves, so no move_to.

def coarse_ring_log(tmp_path, library="coarse"):
    """A closed-loop run log of RING on the SORTING station with the coarse plan. library None names no library."""
    log = RunLog("coarse-ring", folder=tmp_path)
    log.event("run_start", order_id="L-01", instruction="Spell the word RING in the kit.", variant="closed loop",
              **({"library": library} if library else {}))
    for number, step in enumerate((step for step in RING if step["function"] != "move_to"), start=1):
        log.event("step_result", step=number, function=step["function"], args=step["args"], status="success",
                  message="", state={})
    return log.path


def test_library_from_log_reads_run_start_and_defaults_to_fine(tmp_path):
    assert robodk_program.library_from_log(coarse_ring_log(tmp_path)) == "coarse"
    assert robodk_program.library_from_log(coarse_ring_log(tmp_path / "old", library=None)) == "fine"
    with pytest.raises(PlanRefused, match="names the library 'medium'"):
        robodk_program.library_from_log(coarse_ring_log(tmp_path / "bad", library="medium"))


def test_a_cube_run_log_or_plan_is_refused_by_the_letter_cell(tmp_path, monkeypatch):
    # Review of 15 December 2026: "cubes" is in functions.LIBRARIES, so a cube log passed library_from_log and then
    # crashed. The letter cell only runs the fine and coarse libraries.
    assert robodk_program.LETTER_CELL_LIBRARIES == ("fine", "coarse")
    cube_log = coarse_ring_log(tmp_path, library="cubes")
    with pytest.raises(PlanRefused, match="names the library 'cubes', which is not one of \\('fine', 'coarse'\\)"):
        robodk_program.library_from_log(cube_log)
    capability = capability_from_station(SORTING_STATION, None)
    state = state_from_station(SORTING_STATION, None, capability)
    with pytest.raises(PlanRefused, match="the letter cell runs plans of the libraries"):
        write_program([], state, capability, "RING", folder=tmp_path / "programs", library="cubes")
    assert not (tmp_path / "programs").exists()
    # The run script refuses the log before it connects to RoboDK.
    fake = types.ModuleType("ssm3.robodk_cell")
    fake.CellError = FakeCellError
    fake.connect = lambda **options: pytest.fail("RoboDK was opened for a cube log")
    monkeypatch.setitem(sys.modules, "ssm3.robodk_cell", fake)
    with pytest.raises(SystemExit, match="Not run: .*names the library 'cubes'"):
        load_run_script().main(["--log", str(cube_log), "--dry-run"])


def test_write_program_checks_a_coarse_plan_with_the_coarse_library(tmp_path):
    capability = capability_from_station(SORTING_STATION, None)
    state = state_from_station(SORTING_STATION, None, capability)
    plan = [step for step in RING if step["function"] != "move_to"]
    with pytest.raises(PlanRefused, match="ARM_NOT_THERE"):
        write_program(plan, state, capability, "RING", folder=tmp_path)
    path = write_program(plan, state, capability, "RING", folder=tmp_path, library="coarse")
    assert "The kit will read: RING" in path.read_text(encoding="utf-8")
    assert robodk_program.final_state(plan, state, capability, "coarse")["slots"]["KIT_1"] == ["LETTER_R"]


def test_run_script_repeats_a_coarse_run_log(tmp_path, monkeypatch, capsys):
    # Review of #34: robodk_run.py --log checked a coarse log with the fine library and refused it at step 1.
    monkeypatch.setattr(robodk_program, "PROGRAM_FOLDER", tmp_path / "programs")
    fake_cell_module(FakeCell(SORTING_STATION), monkeypatch)
    assert load_run_script().main(["--log", str(coarse_ring_log(tmp_path)), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert '("pick", "LETTER_R", "TRAY_3")' in out and "The kit will read: RING" in out
    assert "move_to" not in out
    assert len(list((tmp_path / "programs").iterdir())) == 1


def test_run_script_refuses_a_coarse_plan_in_a_log_that_names_no_library(tmp_path, monkeypatch):
    monkeypatch.setattr(robodk_program, "PROGRAM_FOLDER", tmp_path / "programs")
    fake_cell_module(FakeCell(SORTING_STATION), monkeypatch)
    with pytest.raises(SystemExit, match="Not run: .*ARM_NOT_THERE"):
        load_run_script().main(["--log", str(coarse_ring_log(tmp_path, library=None)), "--dry-run"])


def test_run_script_checks_against_the_letter_capability_file_by_default(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(robodk_program, "PROGRAM_FOLDER", tmp_path / "programs")
    fake_cell_module(FakeCell(SORTING_STATION), monkeypatch)
    script = load_run_script()
    assert script.CAPABILITY == robodk_program.SRC.parent / "config" / "capability_letters.json"
    seen = []
    real_load = script.load_capability
    monkeypatch.setattr(script, "load_capability", lambda path: seen.append(Path(path)) or real_load(path))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(RING), encoding="utf-8")
    assert script.main(["--plan", str(plan), "--dry-run"]) == 0
    assert seen == [script.CAPABILITY]
    assert "The kit will read: RING" in capsys.readouterr().out


def test_run_script_refuses_a_station_the_letter_capability_file_does_not_describe(tmp_path, monkeypatch):
    monkeypatch.setattr(robodk_program, "PROGRAM_FOLDER", tmp_path / "programs")
    fake_cell_module(FakeCell(AT), monkeypatch)  # TRAY_1 to TRAY_3 and KIT_1 to KIT_3 with A, C and T
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(SORT), encoding="utf-8")
    with pytest.raises(SystemExit, match="Not run: the station and the capability file differ.*add --from-station"):
        load_run_script().main(["--plan", str(plan), "--dry-run"])
    assert not (tmp_path / "programs").exists()


def test_run_script_uses_the_capability_file_it_is_given(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(robodk_program, "PROGRAM_FOLDER", tmp_path / "programs")
    fake_cell_module(FakeCell(AT), monkeypatch)
    capability = tmp_path / "capability.json"
    capability.write_text(json.dumps(capability_from_station(AT)), encoding="utf-8")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(SORT), encoding="utf-8")
    assert load_run_script().main(["--plan", str(plan), "--capability", str(capability), "--dry-run"]) == 0
    assert "The kit will read: ACT" in capsys.readouterr().out


@pytest.mark.parametrize("content", [None, "{not json", "{}", '{"positions": []}', "[]"])
def test_run_script_refuses_a_bad_capability_file_without_robodk(content, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "ssm3.robodk_cell", None)  # importing it now fails, as without robodk
    capability = tmp_path / "capability.json"
    if content is not None:
        capability.write_text(content, encoding="utf-8")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(SORT), encoding="utf-8")
    with pytest.raises(SystemExit, match="Not run: "):
        load_run_script().main(["--plan", str(plan), "--capability", str(capability), "--dry-run"])


def test_run_script_takes_only_one_capability_source(tmp_path, monkeypatch, capsys):
    fake_cell_module(FakeCell(AT), monkeypatch)
    with pytest.raises(SystemExit) as stop:
        load_run_script().main(["--plan", "plan.json", "--capability", "x.json", "--from-station"])
    assert stop.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


# Orders in plain words: plan_order and scripts/robodk_run.py --order, with a fake planner

LETTERS = json.loads((robodk_program.SRC.parent / "config" / "capability_letters.json").read_text(encoding="utf-8"))
RING_TARGET = {slot: [] for slot in SORTING_STATION} | {"TRAY_1": ["LETTER_S"], "TRAY_2": ["LETTER_O"],
                                                         "TRAY_4": ["LETTER_T"]} | {
    f"KIT_{n}": [f"LETTER_{letter}"] for n, letter in enumerate("RING", start=1)}
RING_ANSWER = json.dumps({"plan": RING, "target": RING_TARGET})
ORDER = "Spell the word RING in the kit."


def answers(*raw):
    """A fake planner that gives these raw answers in turn and records every call."""
    calls = []

    def planner(text, state, capability, history):
        calls.append({"text": text, "state": state, "history": list(history or [])})
        return raw[min(len(calls), len(raw)) - 1]

    planner.calls = calls
    return planner


def test_ring_target_reads_the_kit_as_ring():
    assert kit_word(RING_TARGET) == "RING___"
    assert RING_TARGET["TRAY_3"] == [] and RING_TARGET["TRAY_7"] == []


def test_plan_order_plans_on_the_station_state_and_returns_the_steps_that_ran():
    planner = answers(RING_ANSWER)
    log = RunLog("order")
    summary, plan, target, state = plan_order(ORDER, SORTING_STATION, None, LETTERS, planner=planner,
                                              operator=ScriptedOperator(), log=log, order_id="R-1")
    assert summary["outcome"] == "done"
    assert plan == RING
    assert target == RING_TARGET
    assert state == state_from_station(SORTING_STATION, None, LETTERS)
    assert planner.calls[0]["state"] == state  # the planner saw the station, not a demo tray
    start = log.of_kind("run_start")[0]
    assert start["initial_state"] == state and start["order_id"] == "R-1"


def test_plan_order_gives_no_plan_when_the_planner_refuses():
    summary, plan, target, _ = plan_order(ORDER, SORTING_STATION, None, LETTERS,
                                          planner=answers(json.dumps({"refuse": "No such word."})),
                                          operator=ScriptedOperator(), log=RunLog("order"))
    assert summary["outcome"] == "refused"
    assert plan is None and target is None


def test_plan_order_passes_a_question_to_the_operator():
    planner = answers(json.dumps({"ask": "Which word?"}), RING_ANSWER)
    operator = ScriptedOperator(["RING"])
    log = RunLog("order")
    summary, plan, _, _ = plan_order("Spell a word.", SORTING_STATION, None, LETTERS, planner=planner,
                                     operator=operator, log=log)
    assert operator.questions == ["Which word?"]
    assert summary["outcome"] == "done" and plan == RING
    assert log.of_kind("intervention")[0]["answer"] == "RING"


def test_plan_order_in_the_closed_loop_returns_every_step_that_ran():
    # The closed loop runs the first step of each plan, so the planner is asked again after every step.
    rest = [json.dumps({"plan": RING[n:], "target": RING_TARGET}) for n in range(len(RING))]
    planner = answers(*rest, json.dumps({"plan": [], "target": RING_TARGET}))
    summary, plan, target, _ = plan_order(ORDER, SORTING_STATION, None, LETTERS, planner=planner,
                                          operator=ScriptedOperator(), log=RunLog("order"), variant="closed loop")
    assert summary["outcome"] == "done"
    assert plan == RING and target == RING_TARGET


def test_plan_order_returns_an_empty_plan_when_nothing_has_to_move():
    target = {slot: [tile] if tile else [] for slot, tile in SORTING_STATION.items()}
    summary, plan, _, _ = plan_order("Leave the tiles as they are.", SORTING_STATION, None, LETTERS,
                                     planner=answers(json.dumps({"plan": [], "target": target})),
                                     operator=ScriptedOperator(), log=RunLog("order"))
    assert summary["outcome"] == "done" and plan == []


def test_plan_order_only_reads_the_records_of_its_own_run():
    log = RunLog("both")
    plan_order(ORDER, SORTING_STATION, None, LETTERS, planner=answers(RING_ANSWER), operator=ScriptedOperator(),
               log=log)
    target = {slot: [tile] if tile else [] for slot, tile in SORTING_STATION.items()}
    summary, plan, second_target, _ = plan_order(
        "Leave the tiles as they are.", SORTING_STATION, None, LETTERS,
        planner=answers(json.dumps({"plan": [], "target": target})), operator=ScriptedOperator(), log=log)
    assert summary["outcome"] == "done"
    assert plan == [] and second_target == target


def test_plan_order_refuses_a_station_the_capability_file_does_not_describe():
    with pytest.raises(PlanRefused, match="the station and the capability file differ"):
        plan_order(ORDER, AT, None, LETTERS, planner=answers(RING_ANSWER), operator=ScriptedOperator(),
                   log=RunLog("order"))


def test_accepted_target_takes_the_last_plan_the_checker_accepted():
    records = [{"event": "check_result", "verdict": "reject", "target": {"KIT_1": ["X"]}},
               {"event": "check_result", "verdict": "run", "target": {"KIT_1": ["A"]}},
               {"event": "step_result"}]
    assert accepted_target(records) == {"KIT_1": ["A"]}
    assert accepted_target([{"event": "run_start"}]) is None


class OrderCell(FakeCell):
    """The fake cell with what the order path also reads: the kit word."""

    def kit_word(self):
        return kit_word({position: [tile] if tile else [] for position, tile in self.at.items()})


@pytest.fixture
def order_script(tmp_path, monkeypatch):
    """scripts/robodk_run.py with a fake station, a fake planner and folders in tmp_path."""
    monkeypatch.setattr(robodk_program, "PROGRAM_FOLDER", tmp_path / "programs")
    cell = OrderCell(SORTING_STATION)
    connects = []
    fake = types.ModuleType("ssm3.robodk_cell")
    fake.CellError = FakeCellError
    fake.connect = lambda **options: connects.append(options) or cell
    monkeypatch.setitem(sys.modules, "ssm3.robodk_cell", fake)
    script = load_run_script()
    monkeypatch.setattr(script, "LOG_FOLDER", tmp_path / "logs")
    monkeypatch.setattr(script, "DELAY", 0)
    monkeypatch.setattr(script.planner_module, "check_access", lambda settings: None)
    planner = answers(RING_ANSWER)
    monkeypatch.setattr(script.planner_module, "llm_planner", lambda settings: planner)
    ran = []
    monkeypatch.setattr(script, "run_program", lambda path: ran.append(path) or 0)
    script.fake = types.SimpleNamespace(cell=cell, connects=connects, planner=planner, ran=ran, tmp=tmp_path)
    return script


def typed(monkeypatch, *lines):
    """Make input() give these lines, then end the input."""
    lines = list(lines)

    def fake_input(prompt=""):
        if not lines:
            raise EOFError
        return lines.pop(0)

    monkeypatch.setattr("builtins.input", fake_input)


def test_run_script_plans_an_order_and_runs_its_program(order_script, capsys):
    assert order_script.main(["--order", ORDER]) == 0
    out = capsys.readouterr().out
    assert "kit reads now: _______" in out
    assert "Planned and checked: 16 steps in 1 planner call(s)." in out
    assert f"# Order: {ORDER}" in out and "The kit will read: RING" in out
    programs = list((order_script.fake.tmp / "programs").iterdir())
    assert order_script.fake.ran == programs and len(programs) == 1
    logs = list((order_script.fake.tmp / "logs").iterdir())
    assert len(logs) == 1 and logs[0].name.startswith("robodk-")
    assert order_script.fake.planner.calls[0]["text"] == ORDER


def test_run_script_checks_collisions_by_default(order_script, capsys):
    assert order_script.main(["--order", ORDER, "--dry-run"]) == 0
    assert order_script.fake.connects and all(options == {"collisions": True} for options in order_script.fake.connects)
    out = capsys.readouterr().out
    assert "cell = connect()" in out and "Collision checking: off" not in out


def test_run_script_no_collisions_switches_the_check_off_for_the_run_and_its_program(order_script, capsys):
    assert order_script.main(["--order", ORDER, "--dry-run", "--no-collisions"]) == 0
    assert all(options == {"collisions": False} for options in order_script.fake.connects)
    out = capsys.readouterr().out
    assert "cell = connect(collisions=False)" in out
    assert "# Collision checking: off (--no-collisions)" in out


def test_run_script_logs_the_model_and_the_executor(order_script):
    order_script.main(["--order", ORDER, "--dry-run"])
    log = next((order_script.fake.tmp / "logs").iterdir())
    start = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert start["executor"] == "simulated cell, then RoboDK program" and start["planner"] == "llm"
    assert start["prompt_version"] == planner_module.PROMPT_VERSION
    assert start["variant"] == "open loop"


def test_run_script_dry_run_order_does_not_run_the_program(order_script, capsys):
    assert order_script.main(["--order", ORDER, "--dry-run"]) == 0
    assert order_script.fake.ran == []
    assert "The kit will read: RING" in capsys.readouterr().out


@pytest.mark.parametrize(("reply", "runs"), [("y", 1), ("yes", 1), ("n", 0), ("", 0)])
def test_run_script_confirm_asks_before_the_robot_moves(reply, runs, order_script, monkeypatch, capsys):
    typed(monkeypatch, reply)
    assert order_script.main(["--order", ORDER, "--confirm"]) == 0
    assert len(order_script.fake.ran) == runs
    if not runs:
        assert "Not run, the robot did not move." in capsys.readouterr().out


def test_run_script_writes_no_program_for_a_refused_order(order_script, monkeypatch, capsys):
    monkeypatch.setattr(order_script.planner_module, "llm_planner",
                        lambda settings: answers(json.dumps({"refuse": "There is no Q tile."})))
    assert order_script.main(["--order", "Spell QUIZ."]) == 1
    assert "stopped: There is no Q tile." in capsys.readouterr().out
    assert not (order_script.fake.tmp / "programs").exists()
    assert order_script.fake.ran == []


def test_run_script_answers_a_question_from_the_terminal(order_script, monkeypatch):
    planner = answers(json.dumps({"ask": "Which word?"}), RING_ANSWER)
    monkeypatch.setattr(order_script.planner_module, "llm_planner", lambda settings: planner)
    typed(monkeypatch, "RING")
    assert order_script.main(["--order", "Spell a word.", "--dry-run"]) == 0
    assert "RING" in json.dumps(planner.calls[1]["history"])


def test_run_script_gives_the_fixed_reply_when_the_input_ends(order_script, monkeypatch):
    planner = answers(json.dumps({"ask": "Which word?"}), RING_ANSWER)
    monkeypatch.setattr(order_script.planner_module, "llm_planner", lambda settings: planner)
    typed(monkeypatch)  # no line to read
    assert order_script.main(["--order", "Spell a word.", "--dry-run"]) == 0
    log = next((order_script.fake.tmp / "logs").iterdir())
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r["answer"] for r in records if r["event"] == "intervention"] == ["no further information"]


def test_run_script_types_orders_one_after_another_and_reads_the_station_again(order_script, monkeypatch):
    typed(monkeypatch, ORDER, ORDER, "")
    assert order_script.main(["--dry-run"]) == 0
    assert len(order_script.fake.planner.calls) == 2
    assert len(order_script.fake.connects) == 2  # read again before the second order
    assert len(list((order_script.fake.tmp / "programs").iterdir())) == 2


def test_run_script_keeps_the_collision_check_off_when_it_reads_the_station_again(order_script, monkeypatch):
    typed(monkeypatch, ORDER, ORDER, "")
    assert order_script.main(["--dry-run", "--no-collisions"]) == 0
    assert order_script.fake.connects == [{"collisions": False}, {"collisions": False}]


def test_run_script_stops_typing_orders_when_the_input_ends(order_script, monkeypatch):
    typed(monkeypatch)
    assert order_script.main([]) == 0
    assert order_script.fake.planner.calls == []


def test_run_script_reports_a_failed_model_call(order_script, monkeypatch, capsys):
    def refused(text, state, capability, history):
        raise planner_module.ModelAccessError("the key was refused")

    monkeypatch.setattr(order_script.planner_module, "llm_planner", lambda settings: refused)
    assert order_script.main(["--order", ORDER]) == 1
    assert "Not run: the model call failed, ModelAccessError: the key was refused" in capsys.readouterr().out
    assert order_script.fake.ran == []


RAW_LIMIT = 'Error code: 429 - {"error": {"message": "Rate limit reached for model"}}'


def limited_once(retry_after=None):
    """A fake planner that hits a provider limit on its first call and plans RING after that."""
    calls = []

    def planner(text, state, capability, history):
        calls.append(text)
        if len(calls) == 1:
            raise planner_module.ProviderLimit(RAW_LIMIT, retry_after=retry_after)
        return RING_ANSWER

    return planner


def test_run_script_shows_a_short_line_after_a_provider_limit_and_takes_the_next_order(order_script, monkeypatch,
                                                                                        capsys):
    planner = limited_once()
    monkeypatch.setattr(order_script.planner_module, "llm_planner", lambda settings: planner)
    typed(monkeypatch, ORDER, ORDER, "")
    assert order_script.main([]) == 0
    out = capsys.readouterr().out
    assert ("Not run: Groq did not answer (a limit, a server error or no connection), the details are in the run "
            "log. Wait a minute and type the order again. The robot did not move.") in out
    assert "429" not in out
    assert len(order_script.fake.ran) == 1  # the second order ran
    first_log = sorted((order_script.fake.tmp / "logs").iterdir())[0]
    assert "429" in first_log.read_text(encoding="utf-8")  # the details stay in the run log


def test_run_script_names_the_wait_groq_asked_for(order_script, monkeypatch, capsys):
    monkeypatch.setattr(order_script.planner_module, "llm_planner", lambda settings: limited_once(retry_after=45))
    assert order_script.main(["--order", ORDER]) == 1
    assert "Wait 45 seconds and type the order again." in capsys.readouterr().out
    assert order_script.fake.ran == []


def test_run_script_keeps_the_ollama_hint_for_a_local_model(order_script, monkeypatch, capsys):
    def unreachable(text, state, capability, history):
        raise planner_module.ProviderLimit("could not reach ollama: refused. Is Ollama running, and is the model "
                                           "pulled? Run: ollama pull x")

    monkeypatch.setattr(order_script.planner_module, "llm_planner", lambda settings: unreachable)
    assert order_script.main(["--order", ORDER, "--local"]) == 1
    out = capsys.readouterr().out
    assert "Not run: the model call failed, ProviderLimit: could not reach ollama" in out and "ollama pull x" in out
    assert "did not answer" not in out


def test_run_script_refuses_an_order_without_a_key_before_robodk(monkeypatch):
    monkeypatch.setitem(sys.modules, "ssm3.robodk_cell", None)  # importing it now fails, as without robodk
    script = load_run_script()

    def no_key(settings):
        raise planner_module.ModelAccessError("GROQ_API_KEY is not set.")

    monkeypatch.setattr(script.planner_module, "check_access", no_key)
    with pytest.raises(SystemExit, match="Not run: GROQ_API_KEY is not set."):
        script.main(["--order", ORDER])


def test_run_script_refuses_a_station_for_another_word_with_a_hint(order_script, monkeypatch, capsys):
    order_script.fake.cell.at = dict(AT)
    assert order_script.main(["--order", ORDER, "--dry-run"]) == 1
    assert "add --from-station" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [["--shuffle"], ["--variant", "closed"], ["--local"], ["--model", "m"]])
def test_run_script_keeps_order_options_away_from_a_plan_file(extra, capsys):
    with pytest.raises(SystemExit) as stop:
        load_run_script().main(["--plan", "plan.json", *extra])
    assert stop.value.code == 2
    assert "only work for orders in plain words" in capsys.readouterr().err
def test_run_script_runs_an_order_in_the_closed_loop(order_script, monkeypatch, capsys):
    rest = [json.dumps({"plan": RING[n:], "target": RING_TARGET}) for n in range(len(RING))]
    planner = answers(*rest, json.dumps({"plan": [], "target": RING_TARGET}))
    monkeypatch.setattr(order_script.planner_module, "llm_planner", lambda settings: planner)
    assert order_script.main(["--order", ORDER, "--variant", "closed", "--dry-run"]) == 0
    assert "The kit will read: RING" in capsys.readouterr().out
    assert len(planner.calls) == len(RING) + 1
    log = next((order_script.fake.tmp / "logs").iterdir())
    assert json.loads(log.read_text(encoding="utf-8").splitlines()[0])["variant"] == "closed loop"


def test_run_script_plans_an_order_for_a_station_built_for_another_word(order_script, monkeypatch, capsys):
    order_script.fake.cell.at = dict(AT)  # C A T on the tray
    monkeypatch.setattr(order_script.planner_module, "llm_planner",
                        lambda settings: answers(json.dumps({"plan": SORT, "target": SORT_TARGET})))
    assert order_script.main(["--order", "Sort the letters.", "--from-station", "--dry-run"]) == 0
    assert "The kit will read: ACT" in capsys.readouterr().out


def test_run_script_runs_nothing_when_the_order_needs_no_move(order_script, monkeypatch, capsys):
    target = {slot: [tile] if tile else [] for slot, tile in SORTING_STATION.items()}
    monkeypatch.setattr(order_script.planner_module, "llm_planner",
                        lambda settings: answers(json.dumps({"plan": [], "target": target})))
    assert order_script.main(["--order", "Leave the tiles as they are."]) == 0
    assert "Nothing to run: the order needed no move of the robot." in capsys.readouterr().out
    assert order_script.fake.ran == [] and not (order_script.fake.tmp / "programs").exists()


def test_run_script_prints_no_run_log_when_nothing_was_logged(order_script, capsys):
    order_script.fake.cell.at = dict(AT)
    order_script.main(["--order", ORDER, "--dry-run"])
    assert "Run log:" not in capsys.readouterr().out
    assert list((order_script.fake.tmp / "logs").glob("*.jsonl")) == []


def test_run_script_keeps_typing_orders_after_a_program_could_not_be_written(order_script, monkeypatch, capsys):
    def no_disk(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(order_script, "write_program", no_disk)
    typed(monkeypatch, ORDER, "")
    assert order_script.main([]) == 0
    assert "Not run: the program could not be written, disk full" in capsys.readouterr().out


def test_run_script_refuses_an_order_with_a_bad_capability_file_before_the_key(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "ssm3.robodk_cell", None)
    script = load_run_script()
    monkeypatch.setattr(script.planner_module, "check_access", lambda settings: pytest.fail("key checked"))
    with pytest.raises(SystemExit, match="Not run: "):
        script.main(["--order", ORDER, "--capability", str(tmp_path / "missing.json")])


@pytest.mark.parametrize("argv", [["--order", ""], ["--order", "   "], ["--plan", "plan.json", "--model", ""]])
def test_run_script_refuses_empty_order_options(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        load_run_script().main(argv)
    assert stop.value.code == 2
