"""Tests for scripts/cube_robodk_run.py without RoboDK (review of 15 December 2026).

The pure parts of the script: the plan file, the STRING demo, the cube state built from the station, the turns from
the scanned letters and the check of the whole plan before the robot moves (DD3, FR5). A fake cell with the calls of
robodk_cubes.Cell records every call, so a test can show that nothing of a rejected plan moves. No test imports robodk.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from ssm3.capability import load_capability
from ssm3.cubes import load_cube_letters

ROOT = Path(__file__).resolve().parent.parent


def load_script():
    spec = importlib.util.spec_from_file_location("cube_robodk_run", ROOT / "scripts" / "cube_robodk_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = load_script()


@pytest.fixture
def capability():
    return load_capability(ROOT / "config" / "capability_cubes.json")


class FakeCubeCell:
    """The calls of robodk_cubes.Cell that the script uses, on a dict of positions. CUBE_n stands on TRAY_n with face
    0 to the front, the show rack and REGRIP are empty. misread maps a cube to the letters the camera reads. cubes is
    the number of cubes in the layout (used_pockets), and pockets the number of TRAY_ targets in the station, which
    is the same in a station built from the layout and more in an older one."""

    def __init__(self, misread=None, cubes=12, pockets=None):
        self.letters = load_cube_letters()
        self.used_pockets = cubes
        self.at = {f"TRAY_{n}": f"CUBE_{n:02d}" if n <= cubes else None for n in range(1, (pockets or cubes) + 1)}
        self.at.update({f"SHOW_{n}": None for n in range(1, 7)}, REGRIP=None)
        self.front = {f"CUBE_{n:02d}": 0 for n in range(1, cubes + 1)}
        self.holding = None
        self.misread = misread or {}
        self.calls = []

    def front_letter(self, cube):
        return self.letters[cube][self.front[cube]]

    def scan_cube(self, position):
        cube = self.at[position]
        self.calls.append(("scan", position))
        if cube in self.misread:
            return list(self.misread[cube])
        return [self.letters[cube][(self.front[cube] + k) % 4] for k in range(4)]

    def pick(self, cube, position):
        assert self.at[position] == cube and self.holding is None
        self.calls.append(("pick", cube, position))
        self.at[position], self.holding = None, cube

    def place(self, cube, position, turns=0):
        assert self.holding == cube and not self.at[position]
        self.calls.append(("place", cube, position, turns))
        self.front[cube] = (self.front[cube] + turns) % 4
        self.at[position], self.holding = cube, None

    def home(self):
        self.calls.append(("home",))

    def moves(self):
        """The pick and place calls, the moves of a plan."""
        return [call for call in self.calls if call[0] in ("pick", "place")]

    def show_word(self):
        return "".join(self.front_letter(self.at[f"SHOW_{n}"]) if self.at[f"SHOW_{n}"] else "_" for n in range(1, 7))


def options(*argv):
    return script.parse_args(list(argv))


def write_plan(tmp_path, plan):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path


def test_loading_the_script_does_not_import_robodk(monkeypatch):
    monkeypatch.setitem(sys.modules, "robodk", None)  # any import of robodk now raises ImportError
    monkeypatch.delitem(sys.modules, "ssm3.robodk_cubes", raising=False)
    load_script()


# The plan file

def test_read_plan_accepts_a_list_of_pick_and_place_steps(tmp_path):
    plan = [{"function": "pick", "args": {"cube": "CUBE_05", "source": "TRAY_5"}},
            {"function": "place", "args": {"cube": "CUBE_05", "slot": "SHOW_1", "letter": "S"}}]
    assert script.read_plan(write_plan(tmp_path, plan)) == plan


@pytest.mark.parametrize("plan, message", [
    ({"plan": []}, "a plan is a JSON list of steps"),
    ([{"function": "move_to", "args": {"position": "TRAY_5"}}], "step 1 is not a pick or place step with args"),
    ([{"function": "pick", "args": ["CUBE_05", "TRAY_5"]}], "step 1 is not a pick or place step with args"),
    ([{"function": "pick", "args": {"cube": "cube_05", "source": "TRAY_5"}}], "step 1 has no valid cube"),
    ([{"function": "place", "args": {"cube": "CUBE_05", "slot": "SHOW_1; import os"}}], "step 1 has no valid slot"),
    ([{"function": "place", "args": {"cube": "CUBE_05", "slot": "SHOW_1", "letter": "s"}}],
     "step 1 has the letter 's', not one capital letter"),
])
def test_read_plan_refuses_a_bad_plan_file(tmp_path, plan, message):
    with pytest.raises(script.PlanError, match=message.replace("(", "\\(")):
        script.read_plan(write_plan(tmp_path, plan))


def test_read_plan_refuses_a_file_that_is_not_json(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text("[{", encoding="utf-8")
    with pytest.raises(script.PlanError, match="cannot read"):
        script.read_plan(path)
    with pytest.raises(script.PlanError, match="cannot read"):
        script.read_plan(tmp_path / "missing.json")


# The demo, the state and the turns

def test_the_demo_plan_picks_each_cube_where_it_stands():
    cell = FakeCubeCell()
    plan = script.demo_plan(cell.at)
    assert len(plan) == 12
    assert plan[0] == {"function": "pick", "args": {"cube": "CUBE_05", "source": "TRAY_5"}}
    assert plan[11] == {"function": "place", "args": {"cube": "CUBE_02", "slot": "SHOW_6", "letter": "G"}}
    cell.at["TRAY_5"], cell.at["SHOW_1"] = None, "CUBE_05"
    assert script.demo_plan(cell.at)[0]["args"]["source"] == "SHOW_1"
    cell.at["SHOW_1"] = None
    with pytest.raises(script.PlanError, match="CUBE_05 is not in the tray or the rack"):
        script.demo_plan(cell.at)


def test_the_cube_state_comes_from_the_station_and_the_scan(capability):
    cell = FakeCubeCell()
    cell.at["REGRIP"] = "CUBE_12"
    cell.at["TRAY_12"] = None
    state = script.cube_state(cell, {"CUBE_05": ["Q", "R", "S", "T"]}, capability)
    assert set(state["slots"]) == set(capability["positions"]["slots"])
    assert state["slots"]["TRAY_5"] == ["CUBE_05"] and state["slots"]["TRAY_12"] == []
    assert "REGRIP" not in state["slots"]
    assert state["front"]["CUBE_10"] == "E" and state["letters"] == {"CUBE_05": ["Q", "R", "S", "T"]}
    assert state["gripper"] is None and state["arm"] == "HOME"


def test_turns_for_uses_the_scanned_letters_and_the_front_letter():
    letters = {"CUBE_05": ["Q", "R", "S", "T"], "CUBE_10": ["N", "R", "E", "A"]}
    fronts = {"CUBE_05": "Q", "CUBE_10": "N"}
    assert script.turns_for("CUBE_05", "S", letters, fronts) == 2
    assert script.turns_for("CUBE_10", "A", letters, fronts) == 3
    assert script.turns_for("CUBE_05", None, letters, fronts) == 0
    assert script.turns_for("CUBE_01", None, {}, {}) == 0
    with pytest.raises(script.PlanError, match="NOT_SCANNED: CUBE_01 has not been scanned"):
        script.turns_for("CUBE_01", "A", letters, fronts)
    with pytest.raises(script.PlanError, match="LETTER_NOT_ON_CUBE: A is not on CUBE_05"):
        script.turns_for("CUBE_05", "A", letters, fronts)
    with pytest.raises(script.PlanError, match="the front letter of CUBE_05 is not among its scanned letters"):
        script.turns_for("CUBE_05", "S", letters, {"CUBE_05": "Z"})


# The check before any move

def test_the_string_demo_is_scanned_checked_and_run(capability, capsys):
    cell = FakeCubeCell()
    assert script.run_cell(cell, options(), capability=capability) == 0
    assert [call[0] for call in cell.calls[:12]] == ["scan"] * 12 and cell.calls[12] == ("home",)
    assert cell.moves()[:2] == [("pick", "CUBE_05", "TRAY_5"), ("place", "CUBE_05", "SHOW_1", 2)]
    assert cell.show_word() == "STRING" and cell.calls[-1] == ("home",)
    assert "Check: All 12 steps can run and the show rack ends at the target" in capsys.readouterr().out


def test_a_plan_file_that_ends_holding_a_cube_moves_nothing(tmp_path, capability, capsys):
    step = {"function": "pick", "args": {"cube": "CUBE_05", "source": "TRAY_5"}}
    plan = script.read_plan(write_plan(tmp_path, [step]))
    cell = FakeCubeCell()
    assert script.run_cell(cell, options(), plan, capability) == 1
    assert cell.moves() == [] and cell.holding is None
    assert "the plan ends with CUBE_05 still in the gripper" in capsys.readouterr().out


def test_a_plan_file_with_a_place_into_a_full_slot_moves_nothing(tmp_path, capability, capsys):
    plan = script.read_plan(write_plan(tmp_path, [
        {"function": "pick", "args": {"cube": "CUBE_05", "source": "TRAY_5"}},
        {"function": "place", "args": {"cube": "CUBE_05", "slot": "SHOW_1", "letter": "S"}},
        {"function": "pick", "args": {"cube": "CUBE_08", "source": "TRAY_8"}},
        {"function": "place", "args": {"cube": "CUBE_08", "slot": "SHOW_1", "letter": "T"}}]))
    cell = FakeCubeCell()
    assert script.run_cell(cell, options(), plan, capability) == 1
    assert cell.moves() == [] and cell.calls[-1] == ("home",)   # only the scan moved, and it ended at home
    out = capsys.readouterr().out
    assert "Not run, nothing of the plan moved: the checker answered reject at step 4, SLOT_OCCUPIED: SHOW_1 holds " \
           "CUBE_05" in out


def test_without_the_scan_a_place_with_a_letter_is_not_scanned_and_nothing_moves(capability, capsys):
    plan = [{"function": "pick", "args": {"cube": "CUBE_05", "source": "TRAY_5"}},
            {"function": "place", "args": {"cube": "CUBE_05", "slot": "SHOW_1", "letter": "S"}}]
    cell = FakeCubeCell()
    assert script.run_cell(cell, options("--no-scan"), plan, capability) == 1
    assert cell.calls == []
    assert "at step 2, NOT_SCANNED: CUBE_05 has not been scanned" in capsys.readouterr().out
    # The demo without the scan is refused for the same reason, before any step.
    assert script.run_cell(cell, options("--no-scan"), capability=capability) == 1
    assert cell.calls == []
    assert "RULE_OVERRIDE: The cubes cannot make STRING: the tray has not been scanned" in capsys.readouterr().out


def test_without_the_scan_a_plan_without_letters_is_still_checked(capability):
    plan = [{"function": "pick", "args": {"cube": "CUBE_05", "source": "TRAY_5"}},
            {"function": "place", "args": {"cube": "CUBE_05", "slot": "TRAY_6"}}]
    cell = FakeCubeCell()
    assert script.run_cell(cell, options("--no-scan"), plan, capability) == 1 and cell.calls == []
    plan[1]["args"]["slot"] = "TRAY_5"
    assert script.run_cell(cell, options("--no-scan"), plan, capability) == 0
    assert cell.moves() == [("pick", "CUBE_05", "TRAY_5"), ("place", "CUBE_05", "TRAY_5", 0)]


def test_a_scan_that_differs_from_the_cube_data_runs_no_plan(capability, capsys):
    cell = FakeCubeCell(misread={"CUBE_01": "AZCD"})
    assert script.run_cell(cell, options(), capability=capability) == 1
    assert cell.moves() == []
    out = capsys.readouterr().out
    assert "TRAY_1: CUBE_01 reads AZCD   DIFFERS from the cube data ABCD" in out
    assert "The scan differs from the cube data, so no plan runs." in out


def test_only_the_scan_runs_with_no_demo(capability):
    cell = FakeCubeCell()
    assert script.run_cell(cell, options("--no-demo"), capability=capability) == 0
    assert cell.moves() == [] and cell.calls[-1] == ("home",)


def test_parse_args_gives_the_options_run_cell_reads():
    args = options("--no-scan", "--plan", "p.json")
    assert isinstance(args, argparse.Namespace) and args.no_scan and args.plan == "p.json" and not args.no_demo


# A layout with fewer cubes than the capability file (Daryl's positions: 11, TRAY_12 unused)

def into_tray_12(tmp_path):
    return script.read_plan(write_plan(tmp_path, [
        {"function": "pick", "args": {"cube": "CUBE_01", "source": "TRAY_1"}},
        {"function": "place", "args": {"cube": "CUBE_01", "slot": "TRAY_12"}}]))


def test_the_capability_is_narrowed_to_the_pockets_and_cubes_of_the_layout(capability):
    narrowed = script.cell_capability(capability, FakeCubeCell(cubes=11, pockets=12))
    assert "TRAY_11" in narrowed["positions"]["slots"] and "TRAY_12" not in narrowed["positions"]["slots"]
    assert "SHOW_6" in narrowed["positions"]["slots"]
    assert "CUBE_11" in narrowed["parts"] and "CUBE_12" not in narrowed["parts"]
    assert "CUBE_12" not in narrowed["vocabulary"]["parts"]
    assert "TRAY_12" in capability["positions"]["slots"] and "CUBE_12" in capability["parts"]   # the file is kept


def test_a_place_into_an_unused_pocket_is_refused_before_anything_moves(tmp_path, capability, capsys):
    cell = FakeCubeCell(cubes=11)                 # a station built with 11 cubes has no TRAY_12 target
    assert script.run_cell(cell, options("--no-scan"), into_tray_12(tmp_path), capability) == 1
    assert cell.moves() == []
    assert "Not run, nothing of the plan moved" in capsys.readouterr().out


def test_an_unused_pocket_is_refused_also_when_an_older_station_has_its_target(tmp_path, capability, capsys):
    cell = FakeCubeCell(cubes=11, pockets=12)     # a station built before the layout had 11 cubes
    assert script.run_cell(cell, options("--no-scan"), into_tray_12(tmp_path), capability) == 1
    assert cell.moves() == []
    assert "Not run, nothing of the plan moved" in capsys.readouterr().out


def test_a_cube_that_is_not_in_the_station_is_refused(tmp_path, capability, capsys):
    plan = script.read_plan(write_plan(tmp_path, [
        {"function": "pick", "args": {"cube": "CUBE_12", "source": "TRAY_11"}},
        {"function": "place", "args": {"cube": "CUBE_12", "slot": "SHOW_1"}}]))
    cell = FakeCubeCell(cubes=11)
    assert script.run_cell(cell, options("--no-scan"), plan, capability) == 1
    assert cell.moves() == []
    # Without the narrowing the checker would answer PART_MISSING (CUBE_12 is not at TRAY_11) instead
    assert "UNKNOWN_PART: CUBE_12 is not a known cube" in capsys.readouterr().out


def test_the_string_demo_runs_with_eleven_cubes(capability):
    cell = FakeCubeCell(cubes=11)
    assert script.run_cell(cell, options(), capability=capability) == 0
    assert cell.show_word() == "STRING" and len([c for c in cell.calls if c[0] == "scan"]) == 11
