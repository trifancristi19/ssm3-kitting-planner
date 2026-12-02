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

from ssm3 import robodk_program
from ssm3.checker import check
from ssm3.orchestrator import step_budget
from ssm3.robodk_program import (
    PlanRefused,
    call_problem,
    capability_from_station,
    first_problem,
    kit_word,
    plan_from_log,
    program_text,
    robot_calls,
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
    fake.connect = lambda: cell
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
    assert step_budget(capability) == 2 * 4 * len(tiles) + 1 == 57
    assert len(plan) <= step_budget(capability)
    assert check(plan, state_from_station(at, None, capability), capability)["verdict"] == "run"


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
    assert "Stopped, the robot did not do this step: a position cannot be reached" in capsys.readouterr().out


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
