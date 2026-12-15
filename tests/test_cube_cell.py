"""Tests for the cube cell (design proposal of 15 December 2026, src/ssm3/cubes.py).

The cube data, the scan with the simulated camera, the matching of letters to cubes, the cube library, its checker,
its prompt and its runs in the closed loop. No test imports robodk or calls a language model: the planners are the
baseline or fake planners with fixed answers. The fine and coarse prompts of the letter cell are compared with stored
copies, so the cube library cannot change them.
"""

import importlib.util
import json
from pathlib import Path

import pytest

from ssm3 import cubes, functions
from ssm3 import planner as planner_module
from ssm3.capability import load_capability
from ssm3.checker import check
from ssm3.console import ScriptedOperator
from ssm3.logger import RunLog
from ssm3.orchestrator import run_order
from ssm3.order_check import find_ambiguity
from ssm3.orders import load_tasks

ROOT = Path(__file__).resolve().parent.parent

# The table of the design note of 15 December 2026, letters in face order -y, -x, +y, +x.
DESIGN_TABLE = {
    "CUBE_01": "ABCD", "CUBE_02": "EFGH", "CUBE_03": "IJKL", "CUBE_04": "MNOP", "CUBE_05": "QRST", "CUBE_06": "UVWX",
    "CUBE_07": "YZAE", "CUBE_08": "INST", "CUBE_09": "ORDL", "CUBE_10": "EANR", "CUBE_11": "STIO", "CUBE_12": "DERN",
}

# STRING as the design note makes it: S on CUBE_05, T on CUBE_08, R on CUBE_09, I on CUBE_11, N on CUBE_10 and
# G on CUBE_02. With CUBE_n in TRAY_n, this is the full plan from the start tray.
STRING_CUBES = ["CUBE_05", "CUBE_08", "CUBE_09", "CUBE_11", "CUBE_10", "CUBE_02"]


def string_plan():
    plan = []
    for index, (letter, cube) in enumerate(zip("STRING", STRING_CUBES, strict=True), start=1):
        plan += [{"function": "pick", "args": {"cube": cube, "source": f"TRAY_{int(cube[5:])}"}},
                 {"function": "place", "args": {"cube": cube, "slot": f"SHOW_{index}", "letter": letter}}]
    return plan


@pytest.fixture
def capability():
    return load_capability(ROOT / "config" / "capability_cubes.json")


@pytest.fixture
def letters():
    return cubes.load_cube_letters()


@pytest.fixture
def scanned(capability):
    """A cube cell with CUBE_n in TRAY_n, after the scan."""
    cell = cubes.CubeCell(capability, cubes.initial_state(capability))
    cubes.scan(cell, cubes.SimulatedCamera())
    return cell


def string_target(capability):
    return cubes.word_target("STRING", capability)


# The cube data and the capability file

def test_the_cube_data_has_twelve_cubes_in_the_face_order_of_the_design_note(letters):
    assert {cube: "".join(faces) for cube, faces in letters.items()} == DESIGN_TABLE
    data = json.loads((ROOT / "config" / "cubes_letters.json").read_text(encoding="utf-8"))
    assert data["face_order"] == ["-y", "-x", "+y", "+x"] == list(cubes.FACES)
    assert "the 3D models of the other project group, used with their permission" in data["source"]


def test_a_cube_file_with_a_repeated_letter_is_refused(tmp_path):
    path = tmp_path / "cubes.json"
    path.write_text(json.dumps({"face_order": list(cubes.FACES), "cubes": {"CUBE_01": ["A", "A", "B", "C"]}}),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="CUBE_01 has a letter twice"):
        cubes.load_cube_letters(path)


def test_the_capability_file_names_the_positions_the_station_uses(capability):
    positions = capability["positions"]
    assert positions["home"] == "HOME" and positions["camera"] == "CAMERA" and positions["bins"] == []
    assert cubes.tray_slots(capability) == [f"TRAY_{number}" for number in range(1, 13)]
    assert cubes.show_slots(capability) == [f"SHOW_{number}" for number in range(1, 7)]
    assert list(capability["parts"]) == list(DESIGN_TABLE)
    assert capability["limits"]["levels_per_slot"] == 1 and capability["limits"]["parts_in_gripper"] == 1


def test_the_start_state_puts_cube_n_in_tray_n_with_its_first_letter_in_front(capability):
    state = cubes.initial_state(capability)
    assert all(state["slots"][f"TRAY_{int(cube[5:])}"] == [cube] for cube in DESIGN_TABLE)
    assert all(state["slots"][slot] == [] for slot in cubes.show_slots(capability))
    assert state["front"] == {cube: faces[0] for cube, faces in DESIGN_TABLE.items()}
    assert state["letters"] == {} and state["gripper"] is None and state["arm"] == "HOME"


def test_a_shuffled_tray_repeats_with_its_seed(capability):
    first = cubes.initial_state(capability, shuffle=True, seed=7)
    assert first == cubes.initial_state(capability, shuffle=True, seed=7)
    assert first != cubes.initial_state(capability)
    placed = sorted(parts[0] for parts in first["slots"].values() if parts)
    assert placed == sorted(DESIGN_TABLE)
    assert all(first["front"][cube] in DESIGN_TABLE[cube] for cube in DESIGN_TABLE)


# Matching letters to cubes

def test_apple_cannot_be_made_because_p_is_only_on_cube_04(letters):
    assert cubes.word_matching("APPLE", letters) is None
    assert cubes.why_impossible("APPLE", letters).startswith("APPLE needs 2 P, but only CUBE_04 has P")


def test_string_can_be_made_with_a_different_cube_for_every_letter(letters):
    assignment = cubes.word_matching("STRING", letters)
    assert assignment is not None and len(set(assignment)) == 6
    assert all(letter in letters[cube] for letter, cube in zip("STRING", assignment, strict=True))


def test_repeated_letters_need_different_cubes(letters):
    # N is on CUBE_04, CUBE_08, CUBE_10 and CUBE_12, so four N fit and five do not.
    four = cubes.word_matching("NNNN", letters)
    assert four is not None and sorted(four) == ["CUBE_04", "CUBE_08", "CUBE_10", "CUBE_12"]
    assert cubes.word_matching("NNNNN", letters) is None
    assert cubes.word_matching("Q", letters) == ["CUBE_05"] and cubes.word_matching("QR", {"CUBE_05": "QRST"}) is None
    assert cubes.why_impossible("QQ", letters).startswith("QQ needs 2 Q, but only CUBE_05 has Q")


def test_a_letter_no_cube_has_is_named(letters):
    assert cubes.why_impossible("QUIZ", {cube: letters[cube] for cube in ("CUBE_05", "CUBE_06", "CUBE_03")}) == \
        "no scanned cube has the letter Z"


# The scan

def test_the_scan_reads_every_cube_in_face_order_and_puts_it_back(capability, scanned):
    state = scanned.state()
    assert state["letters"] == {cube: list(faces) for cube, faces in DESIGN_TABLE.items()}
    assert state["front"] == {cube: faces[0] for cube, faces in DESIGN_TABLE.items()}
    assert all(state["slots"][f"TRAY_{int(cube[5:])}"] == [cube] for cube in DESIGN_TABLE)
    assert state["gripper"] is None and state["arm"] == "HOME"


def test_the_scan_returns_the_inventory_of_every_pocket(capability):
    cell = cubes.CubeCell(capability, cubes.initial_state(capability, shuffle=True, seed=3))
    inventory = cubes.scan(cell, cubes.SimulatedCamera())
    state = cell.state()
    assert list(inventory) == cubes.tray_slots(capability)
    for slot, found in inventory.items():
        cube = found["cube"]
        assert state["slots"][slot] == [cube]
        # The letters start with the front letter and follow the face order round the cube.
        faces = DESIGN_TABLE[cube]
        start = faces.index(found["letters"][0])
        assert "".join(found["letters"]) == (faces + faces)[start:start + 4]
        assert found["letters"][0] == state["front"][cube] and state["letters"][cube] == found["letters"]


def test_before_the_scan_no_letter_is_known(capability):
    state = cubes.initial_state(capability)
    rows = cubes.inventory_rows(state, capability)
    assert rows[0] == {"slot": "TRAY_1", "cube": "CUBE_01", "letters": None, "front": None}


class CountingCamera(cubes.Camera):
    """Another camera behind the same interface, as the vision model of the other group would be."""

    def __init__(self):
        self.reads = 0

    def read_front(self, cube, state):
        self.reads += 1
        return state["front"][cube]


def test_another_camera_can_replace_the_simulated_one(capability):
    cell = cubes.CubeCell(capability, cubes.initial_state(capability))
    camera = CountingCamera()
    cubes.scan(cell, camera)
    assert camera.reads == 12 * 5 and cell.state()["letters"]["CUBE_09"] == ["O", "R", "D", "L"]
    with pytest.raises(NotImplementedError):
        cubes.Camera().read_front("CUBE_01", cell.state())


def test_a_camera_that_reads_two_letters_for_one_face_stops_the_scan(capability):
    class Misreading(CountingCamera):
        def read_front(self, cube, state):
            letter = super().read_front(cube, state)
            return "Z" if self.reads == 5 else letter

    with pytest.raises(cubes.ScanError, match="After four quarter turns the camera read Z on CUBE_01, not A"):
        cubes.scan(cubes.CubeCell(capability, cubes.initial_state(capability)), Misreading())


class ReadingCamera(cubes.Camera):
    """A camera that reads fixed letters for the first cube it sees and the true front letter after that."""

    def __init__(self, readings):
        self.readings = list(readings)

    def read_front(self, cube, state):
        return self.readings.pop(0) if self.readings else state["front"][cube]


def test_a_camera_that_reads_one_letter_for_two_faces_stops_the_scan(capability):
    cell = cubes.CubeCell(capability, cubes.initial_state(capability))
    with pytest.raises(cubes.ScanError, match="The camera read A A C D on CUBE_01, but the four faces of a cube have "
                                              "four different letters"):
        cubes.scan(cell, ReadingCamera("AACDA"))


@pytest.mark.parametrize("odd", ["a", "AB", "", None, "1"])
def test_a_reading_that_is_not_one_capital_letter_stops_the_scan(capability, odd):
    cell = cubes.CubeCell(capability, cubes.initial_state(capability))
    with pytest.raises(cubes.ScanError, match="which is not one capital letter"):
        cubes.scan(cell, ReadingCamera(["A", odd, "C", "D", "A"]))


def test_a_wrong_but_different_letter_passes_the_scan_and_fails_the_place_as_a_step(capability):
    # The rule of the scan cannot catch A Z C D A on CUBE_01: four different capitals, and the fifth equals the first.
    # The checker accepts a plan with Z, because Z is a scanned letter, and the simulated cell fails the place.
    cell = cubes.CubeCell(capability, cubes.initial_state(capability))
    cubes.scan(cell, ReadingCamera("AZCDA"))
    assert cell.state()["letters"]["CUBE_01"] == ["A", "Z", "C", "D"]
    plan = [{"function": "pick", "args": {"cube": "CUBE_01", "source": "TRAY_1"}},
            {"function": "place", "args": {"cube": "CUBE_01", "slot": "SHOW_1", "letter": "Z"}}]
    assert check(plan, cell.state(), capability, target=cubes.word_target("Z", capability),
                 library="cubes")["verdict"] == "run"
    assert cubes.pick(cell, "CUBE_01", "TRAY_1").status == "success"
    placed = cubes.place(cell, "CUBE_01", "SHOW_1", "Z")
    assert placed.status == "failed" and placed.state["gripper"] == "CUBE_01" and placed.state["arm"] == "SHOW_1"
    assert placed.message == ("CUBE_01 has no face with Z, although the scan read it, so it cannot be turned to show "
                              "Z and is still in the gripper")
    assert placed.state["front"]["CUBE_01"] == "A" and placed.state["slots"]["SHOW_1"] == []


def test_the_simulated_camera_reads_only_a_cube_held_at_the_camera(capability):
    with pytest.raises(cubes.ScanError, match="only read CUBE_01 while the gripper holds it at CAMERA"):
        cubes.SimulatedCamera().read_front("CUBE_01", cubes.initial_state(capability))


# The functions pick and place

def test_place_turns_the_cube_so_the_letter_faces_the_operator(scanned):
    assert cubes.pick(scanned, "CUBE_05", "TRAY_5").status == "success"
    assert scanned.state()["arm"] == "TRAY_5" and scanned.state()["gripper"] == "CUBE_05"
    result = cubes.place(scanned, "CUBE_05", "SHOW_1", "S")
    assert result.status == "success"
    assert result.message == "CUBE_05 is placed in SHOW_1 with S to the front, after 2 quarter turns"
    assert result.state["front"]["CUBE_05"] == "S" and result.state["slots"]["SHOW_1"] == ["CUBE_05"]
    assert result.state["arm"] == "SHOW_1" and result.state["gripper"] is None


def test_a_quarter_turn_brings_the_next_letter_of_the_face_order_to_the_front(scanned):
    cubes.pick(scanned, "CUBE_10", "TRAY_10")
    seen = []
    for _ in range(4):
        scanned.turn(1)
        seen.append(scanned.front("CUBE_10"))
    assert seen == ["A", "N", "R", "E"]
    # One more turn shows A, and from A the letter E is three quarter turns round (N, R, E).
    scanned.turn(1)
    assert scanned.front("CUBE_10") == "A" and scanned.turn_to("E") == 3


def test_a_place_in_the_tray_without_a_letter_keeps_the_front(scanned):
    cubes.pick(scanned, "CUBE_01", "TRAY_1")
    result = cubes.place(scanned, "CUBE_01", "TRAY_1")
    assert result.status == "success" and result.message == "CUBE_01 is placed in TRAY_1 with A to the front"


@pytest.mark.parametrize("steps, code", [
    ([("place", {"cube": "CUBE_05", "slot": "SHOW_1", "letter": "S"})], "PART_MISSING"),
    ([("pick", {"cube": "CUBE_05", "source": "TRAY_5"}), ("place", {"cube": "CUBE_05", "slot": "SHOW_1"})],
     "NO_LETTER"),
    ([("pick", {"cube": "CUBE_05", "source": "TRAY_5"}),
      ("place", {"cube": "CUBE_05", "slot": "SHOW_1", "letter": "A"})], "LETTER_NOT_ON_CUBE"),
    ([("pick", {"cube": "CUBE_05", "source": "TRAY_5"}),
      ("place", {"cube": "CUBE_05", "slot": "TRAY_1", "letter": "S"})], "SLOT_OCCUPIED"),
    ([("pick", {"cube": "CUBE_05", "source": "CAMERA"})], "BAD_POSITION"),
    ([("pick", {"cube": "CUBE_05", "source": "TRAY_6"})], "PART_MISSING"),
    ([("pick", {"cube": "CUBE_05", "source": "TRAY_5"}), ("pick", {"cube": "CUBE_06", "source": "TRAY_6"})],
     "GRIPPER_FULL"),
])
def test_a_blocked_function_names_its_problem_and_changes_nothing(scanned, steps, code):
    *before, (name, args) = steps
    for earlier, earlier_args in before:
        assert cubes.run_step(scanned, earlier, earlier_args).status == "success"
    state = scanned.state()
    assert cubes.step_problem(scanned, name, args).code == code
    result = cubes.run_step(scanned, name, args)
    assert result.status in ("blocked", "not found") and result.state == state


def test_a_letter_for_a_cube_that_was_not_scanned_is_blocked(capability):
    cell = cubes.CubeCell(capability, cubes.initial_state(capability))
    cubes.pick(cell, "CUBE_05", "TRAY_5")
    assert cubes.place_problem(cell, "CUBE_05", "SHOW_1", "S").code == "NOT_SCANNED"


def test_an_injected_pick_failure_leaves_the_arm_at_the_source(scanned):
    scanned.inject_failure("pick_failure")
    result = cubes.pick(scanned, "CUBE_05", "TRAY_5")
    assert result.status == "failed" and result.state["gripper"] is None and result.state["arm"] == "TRAY_5"


def test_the_shared_function_library_sends_the_cubes_library_to_cubes(scanned):
    assert functions.PLAN_FUNCTIONS_OF["cubes"] == ("pick", "place") and "cubes" in functions.LIBRARIES
    args = {"cube": "CUBE_05", "source": "TRAY_5"}
    assert functions.step_problem(scanned, "pick", args, "cubes") is None
    assert functions.run_step(scanned, "pick", args, "cubes").message == "The gripper holds CUBE_05 from TRAY_5"


# The checker

def test_the_string_plan_passes_the_checker(capability, scanned):
    state = scanned.state()
    verdict = check(string_plan(), state, capability, target=string_target(capability), library="cubes")
    assert verdict == {"verdict": "run", "step": None, "code": None,
                       "reason": "All 12 steps can run and the show rack ends at the target"}
    assert scanned.state() == state


def with_step(plan, number, step):
    return plan[:number - 1] + [step] + plan[number:]


@pytest.mark.parametrize("plan, step, code, reason", [
    (with_step(string_plan(), 1, {"function": "pick", "args": {"cube": "CUBE_13", "source": "TRAY_5"}}), 1,
     "UNKNOWN_PART", "CUBE_13 is not a known cube"),
    (with_step(string_plan(), 2, {"function": "place", "args": {"cube": "CUBE_05", "slot": "SHOW_1", "letter": "A"}}),
     2, "LETTER_NOT_ON_CUBE", "A is not on CUBE_05, its letters are Q R S T"),
    (with_step(string_plan(), 2, {"function": "place", "args": {"cube": "CUBE_05", "slot": "TRAY_1"}}), 2,
     "SLOT_OCCUPIED", "TRAY_1 holds CUBE_01"),
    (string_plan()[1:], 1, "PART_MISSING", "The gripper is empty, so it does not hold CUBE_05"),
    ([{"function": "move_to", "args": {"position": "TRAY_5"}}], 1, "UNKNOWN_FUNCTION",
     "move_to is not in the cube library: pick and place move the arm themselves"),
    ([{"function": "pick", "args": {"part": "CUBE_05", "source": "TRAY_5"}}], 1, "FORMAT", "pick takes cube, source"),
    ([{"function": "place", "args": {"cube": "CUBE_05", "slot": "SHOW_1", "letter": "s"}}], 1, "FORMAT",
     "letter is one capital letter, such as S"),
    ([{"function": "pick", "args": {"cube": "CUBE_05", "source": "SHOW_9"}}], 1, "UNKNOWN_POSITION",
     "SHOW_9 is not a named position"),
])
def test_the_checker_rejects_a_bad_step(capability, scanned, plan, step, code, reason):
    verdict = check(plan, scanned.state(), capability, target=string_target(capability), library="cubes")
    assert (verdict["verdict"], verdict["step"], verdict["code"], verdict["reason"]) == ("reject", step, code, reason)


def pick_step(cube, source):
    return {"function": "pick", "args": {"cube": cube, "source": source}}


def place_step(cube, slot, letter=None):
    return {"function": "place", "args": {"cube": cube, "slot": slot, **({"letter": letter} if letter else {})}}


def test_a_cube_may_be_picked_back_from_the_show_rack_and_placed_again(capability, scanned):
    # Review of 15 December 2026: CUBE_USED_TWICE rejected this valid plan, which turns CUBE_05 from Q to S.
    plan = [pick_step("CUBE_05", "TRAY_5"), place_step("CUBE_05", "SHOW_1", "Q"), pick_step("CUBE_05", "SHOW_1"),
            place_step("CUBE_05", "SHOW_1", "S")]
    verdict = check(plan, scanned.state(), capability, target=cubes.word_target("S", capability), library="cubes")
    assert verdict["verdict"] == "run"


def test_the_end_check_catches_a_cube_that_would_show_two_letters(capability, scanned):
    plan = string_plan()[:2] + [pick_step("CUBE_05", "SHOW_1"), place_step("CUBE_05", "SHOW_2", "T")]
    verdict = check(plan, scanned.state(), capability, target=cubes.word_target("ST", capability), library="cubes")
    assert (verdict["step"], verdict["code"]) == (None, "TARGET_MISMATCH")
    assert verdict["reason"] == "After the plan SHOW_1 shows nothing but the target is S"


def test_the_checker_checks_the_steps_alone_without_a_target(capability, scanned):
    verdict = check(string_plan()[:4], scanned.state(), capability, library="cubes")
    assert verdict == {"verdict": "run", "step": None, "code": None, "reason": "All 4 steps can run"}


@pytest.mark.parametrize("plan, step, code", [
    ({"function": "pick"}, None, "FORMAT"),
    ([{"function": "pick", "args": ["CUBE_05", "TRAY_5"]}], 1, "FORMAT"),
    ([{"function": ["pick"], "args": {"cube": "CUBE_05", "source": "TRAY_5"}}], 1, "UNKNOWN_FUNCTION"),
    ([{"function": 7, "args": {}}], 1, "UNKNOWN_FUNCTION"),
    (["pick CUBE_05"], 1, "FORMAT"),
    ([{"function": "pick", "args": {"cube": "CUBE_05", "source": "TRAY_5"}, "why": "S"}], 1, "FORMAT"),
    ([{"function": "pick", "args": {"cube": ["CUBE_05"], "source": "TRAY_5"}}], 1, "UNKNOWN_PART"),
])
def test_the_checker_rejects_a_malformed_plan_without_raising(capability, scanned, plan, step, code):
    verdict = check(plan, scanned.state(), capability, target=string_target(capability), library="cubes")
    assert (verdict["verdict"], verdict["step"], verdict["code"]) == ("reject", step, code)


def test_the_checker_rejects_a_step_into_a_protected_slot(capability, scanned):
    # Without a target, so the step check is reached (a target that changes SHOW_2 gets RULE_OVERRIDE first).
    verdict = check(string_plan(), scanned.state(), capability, protected=("SHOW_2",), library="cubes")
    assert (verdict["step"], verdict["code"], verdict["reason"]) == (4, "PROTECTED_SLOT",
                                                                    "SHOW_2 is protected by the order")
    picked = check([pick_step("CUBE_05", "TRAY_5")], scanned.state(), capability, protected=("TRAY_5",),
                   library="cubes")
    assert (picked["step"], picked["code"]) == (1, "PROTECTED_SLOT")


def test_the_checker_rejects_a_target_that_changes_a_protected_slot(capability, scanned):
    verdict = check([], scanned.state(), capability, protected=("SHOW_1",), target=string_target(capability),
                    library="cubes")
    assert verdict["code"] == "RULE_OVERRIDE"
    assert verdict["reason"] == "The target changes SHOW_1, which the order protects"
    # A protected slot that keeps what it shows is fine: SHOW_6 is empty and stays empty for STR.
    kept = check(string_plan()[:6], scanned.state(), capability, protected=("SHOW_6",),
                 target=cubes.word_target("STR", capability), library="cubes")
    assert kept["verdict"] == "run"


ONE_LETTER = 'The target of SHOW_1 must be [] or one capital letter, such as ["S"]'


@pytest.mark.parametrize("change, reason", [
    (lambda target: {slot: letters for slot, letters in target.items() if slot != "SHOW_6"},
     "The target must name every show slot exactly once, it misses SHOW_6"),
    (lambda target: {**target, "TRAY_1": []},
     "The target must name every show slot exactly once, TRAY_1 is not a show slot"),
    (lambda target: {**target, "SHOW_1": ["S", "T"]}, ONE_LETTER),
    (lambda target: {**target, "SHOW_1": ["s"]}, ONE_LETTER),
    (lambda target: list(target), "The target is not an object that maps show slots to lists of letters"),
    (lambda target: {**target, "SHOW_1": "S"}, "The target is not an object that maps show slots to lists of letters"),
])
def test_target_problem_names_what_is_wrong_with_a_target(capability, scanned, change, reason):
    target = change(string_target(capability))
    assert cubes.target_problem(target, capability) == reason
    verdict = check(string_plan(), scanned.state(), capability, target=target, library="cubes")
    assert (verdict["step"], verdict["code"], verdict["reason"]) == (None, "FORMAT", reason)


def test_the_checker_never_raises_for_a_letter_in_the_scanned_letters(capability, scanned):
    # The scan read Z for one face of CUBE_05, which the cube does not have. The checker only uses what the cell knows,
    # so it accepts the plan and never turns the cube with the true data.
    state = scanned.state()
    state["letters"]["CUBE_05"] = ["Q", "Z", "S", "T"]
    plan = [pick_step("CUBE_05", "TRAY_5"), place_step("CUBE_05", "SHOW_1", "Z")]
    verdict = check(plan, state, capability, target=cubes.word_target("Z", capability), library="cubes")
    assert verdict["verdict"] == "run"
    # A front letter that is not among the scanned letters does not make the check raise either.
    state["front"]["CUBE_05"] = "R"
    assert check(plan, state, capability, target=cubes.word_target("Z", capability), library="cubes")["verdict"] == \
        "run"


def test_the_checker_rejects_a_bad_plan_on_a_state_without_front_letters(capability):
    state = cubes.initial_state(capability)
    del state["front"]
    verdict = check([pick_step("CUBE_05", "TRAY_5"), place_step("CUBE_05", "SHOW_1", "S")], state, capability,
                    library="cubes")
    assert verdict["code"] == "NOT_SCANNED"


def test_the_cube_library_with_a_plain_simulated_cell_fails_clearly(capability):
    from ssm3.cell import SimulatedCell

    plain = SimulatedCell(capability, cubes.initial_state(capability))
    with pytest.raises(TypeError, match="the cube library needs a cubes.CubeCell, not a SimulatedCell"):
        functions.run_step(plain, "pick", {"cube": "CUBE_05", "source": "TRAY_5"}, "cubes")
    with pytest.raises(ValueError, match="the cube library needs a cubes.CubeCell, not a SimulatedCell"):
        run_order({"order_id": "CUBE-1", "text": "Make the word TIN."}, "closed loop",
                  planner=cubes.baseline_planner("TIN"), cell=plain, operator=ScriptedOperator(), log=RunLog("x"),
                  library="cubes")


def test_the_checker_rejects_a_plan_that_does_not_end_with_the_word(capability, scanned):
    plan = string_plan()
    plan[5]["args"]["letter"], plan[7]["args"]["letter"] = "D", "S"  # CUBE_09 shows D and CUBE_11 shows S
    verdict = check(plan, scanned.state(), capability, target=string_target(capability), library="cubes")
    assert verdict["code"] == "TARGET_MISMATCH"
    assert verdict["reason"] == ("After the plan SHOW_3 shows D but the target is R, SHOW_4 shows S but the target "
                                 "is I")
    short = check(string_plan()[:-1], scanned.state(), capability, target=string_target(capability), library="cubes")
    assert short["reason"] == "After the plan the gripper still holds CUBE_02, SHOW_6 shows nothing but the target is G"


def test_the_checker_rejects_a_target_the_cubes_cannot_make_or_with_a_gap(capability, scanned):
    apple = check([], scanned.state(), capability, target=cubes.word_target("APPLE", capability), library="cubes")
    assert apple["code"] == "RULE_OVERRIDE" and apple["reason"].startswith("The cubes cannot make APPLE: APPLE needs")
    gap = {**string_target(capability), "SHOW_1": []}
    assert check([], scanned.state(), capability, target=gap, library="cubes")["reason"] == \
        "The word must start on SHOW_1 and leave no empty slot inside it"
    changed = check([], scanned.state(), capability, target=string_target(capability),
                    fixed_target=cubes.word_target("STRONG", capability), library="cubes")
    assert changed["code"] == "TARGET_CHANGED"
    unscanned = cubes.initial_state(capability)
    verdict = check([], unscanned, capability, target=string_target(capability), library="cubes")
    assert verdict["reason"] == "The cubes cannot make STRING: the tray has not been scanned, so no letters are known"


# The prompt of the cube library

def test_the_cube_prompt_has_the_rules_the_functions_the_inventory_and_the_answer_format(capability, scanned):
    prompt = planner_module.build_prompt("Make the word STRING.", scanned.state(), capability, library="cubes")
    assert prompt.startswith("You plan the actions of a robot arm in a cube cell.")
    assert "every letter of a word needs its own cube" in prompt
    assert "- pick(cube, source): moves the arm to the source and takes the cube from a tray pocket or a show slot." \
        in prompt
    assert "- place(cube, slot, letter): moves the arm to the slot, turns the held cube so that letter faces the " \
           "operator and puts it in the slot." in prompt
    assert "- TRAY_10: CUBE_10, letters E A N R, front E" in prompt and "- SHOW_6: empty" in prompt
    assert "- Gripper: empty. Arm at HOME." in prompt
    assert '"Make the word STRING."' in prompt
    assert ('{"function": "pick", "args": {"cube": "CUBE_ID", "source": "TRAY_2"}}, {"function": "place", "args": '
            '{"cube": "CUBE_ID", "slot": "SHOW_1", "letter": "LETTER"}}') in prompt
    assert '{"ask": "your question to the operator"}' in prompt and '{"refuse": "short reason"}' in prompt
    assert "move_to" not in prompt and "locate" not in prompt and "level" not in prompt
    assert cubes.CUBE_PROMPT_VERSION == "CUBE-P1" and planner_module.PROMPT_VERSION == "S2-P4"


def test_the_cube_prompt_before_the_scan_and_with_names_only_and_history(capability):
    state = cubes.initial_state(capability)
    prompt = planner_module.build_prompt("Make the word STRING.", state, capability, library="cubes")
    assert "- TRAY_1: CUBE_01, not scanned, so its letters are not known" in prompt
    names = planner_module.build_prompt("x", state, capability, function_detail="names", library="cubes")
    assert "Functions: pick, place." in names
    history = [{"type": "step", "step": 1, "function": "pick", "args": {"cube": "CUBE_05", "source": "TRAY_5"},
                "status": "success", "message": "The gripper holds CUBE_05 from TRAY_5"}]
    replanned = planner_module.build_prompt("x", state, capability, history, library="cubes")
    assert "- Step 1 pick(cube=CUBE_05, source=TRAY_5): success, The gripper holds CUBE_05 from TRAY_5" in replanned


def test_the_llm_planner_builds_the_cube_prompt(monkeypatch, capability, scanned):
    sent = []
    monkeypatch.setattr(planner_module, "call_model", lambda prompt, settings=None: sent.append(prompt) or "{}")
    planner_module.llm_planner(library="cubes")("Make the word STRING.", scanned.state(), capability, [])
    assert sent == [planner_module.build_prompt("Make the word STRING.", scanned.state(), capability,
                                                library="cubes")]


# The fine and coarse prompts stay as they were. The S2-P4 snapshots are tested in test_coarse_library.py, and the
# coarse prompts were stored from develop 811760b before the cube library was added.

@pytest.mark.parametrize("name, capability_file, task_file, order_id, detail, history", [
    ("letters_L-01_coarse_full", "capability_letters.json", "task_set_letters_dev.json", "L-01", "full", None),
    ("letters_L-01_coarse_names", "capability_letters.json", "task_set_letters_dev.json", "L-01", "names", None),
    ("letters_L-01_coarse_history", "capability_letters.json", "task_set_letters_dev.json", "L-01", "full", [
        {"type": "answer", "question": "Which letter?", "answer": "R"},
        {"type": "reject", "step": 2, "code": "UNKNOWN_FUNCTION",
         "reason": "move_to is not in the library: pick and place move the arm themselves"},
        {"type": "step", "step": 1, "function": "pick", "args": {"part": "LETTER_R", "source": "TRAY_4"},
         "status": "success", "message": "The gripper holds LETTER_R from TRAY_4"}]),
    ("bricks_EX-PLAN-01_coarse_full", "capability_kitting.json", "example_tasks.json", "EX-PLAN-01", "full", None),
])
def test_the_coarse_prompt_is_unchanged(name, capability_file, task_file, order_id, detail, history):
    capability = load_capability(ROOT / "config" / capability_file)
    task = load_tasks(ROOT / "config" / task_file, capability)[order_id]
    stored = (ROOT / "tests" / "prompts_coarse" / f"{name}.txt").read_text(encoding="utf-8")
    built = planner_module.build_prompt(task["text"], task["initial_state"], capability, history, detail,
                                        library="coarse")
    assert built == stored


# The order check

@pytest.mark.parametrize("text", ["Make the word STRING.", "make the word STRING", "Make the word APPLE.",
                                  "Make the word STRING with the cubes.", "Use any cube for the word TIN."])
def test_the_order_check_never_asks_which_cube_is_meant(capability, scanned, text):
    assert find_ambiguity(text, scanned.state(), capability) is None


# Runs in the closed loop

def fake_string_model(capability):
    """A fake model that sends the rest of the STRING plan of the design note from where the run stands."""
    plan = string_plan()

    def answer(text, state, capability_, history):
        done = sum(1 for event in history if event["type"] == "step")
        return json.dumps({"plan": plan[done:], "target": string_target(capability)})

    return answer


def run(capability, cell, planner, variant="closed loop", **options):
    log = RunLog("cube-test")
    operator = ScriptedOperator()
    summary = run_order({"order_id": "CUBE-1", "text": "Make the word STRING."}, variant, planner=planner,
                        cell=cell, operator=operator, log=log, library="cubes", **options)
    return summary, log, operator


def test_the_closed_loop_makes_string_with_a_fake_model(capability, scanned):
    summary, log, operator = run(capability, scanned, fake_string_model(capability))
    assert (summary["outcome"], summary["steps_run"], summary["planner_calls"]) == ("done", 12, 13)
    assert cubes.shown_word(summary["final_state"], capability) == "STRING"
    assert summary["final_state"]["slots"]["SHOW_1"] == ["CUBE_05"] and summary["final_state"]["gripper"] is None
    start = log.of_kind("run_start")[0]
    assert start["library"] == "cubes" and start["step_budget"] == 40
    assert operator.questions == [] and summary["interventions"] == 0


def test_the_baseline_refuses_apple_and_the_loop_stops_without_a_step(capability, scanned):
    log = RunLog("cube-apple")
    summary = run_order({"order_id": "CUBE-2", "text": "Make the word APPLE."}, "closed loop",
                        planner=cubes.baseline_planner("APPLE"), cell=scanned, operator=ScriptedOperator(), log=log,
                        library="cubes")
    assert summary["outcome"] == "refused" and summary["steps_run"] == 0
    assert summary["reason"] == ("The cubes cannot make APPLE: APPLE needs 2 P, but only CUBE_04 has P, and a cube "
                                 "shows one letter at a time")


def test_the_baseline_refuses_a_word_longer_than_the_show_rack_and_before_a_scan(capability, scanned):
    assert json.loads(cubes.baseline_planner("STRINGS")("x", scanned.state(), capability, [])) == {
        "refuse": "STRINGS has 7 letters, the show rack has 6 slots"}
    unscanned = json.loads(cubes.baseline_planner("TIN")("x", cubes.initial_state(capability), capability, []))
    assert unscanned == {"refuse": "The cubes cannot make TIN: the tray has not been scanned, so no letters are known"}


@pytest.mark.parametrize("word", ["STRING", "ORDERS", "TIN", "NNNN", "DEAR"])
def test_the_baseline_makes_a_word_on_a_shuffled_tray_in_the_closed_loop(capability, word):
    cell = cubes.CubeCell(capability, cubes.initial_state(capability, shuffle=True, seed=11))
    cubes.scan(cell, cubes.SimulatedCamera())
    summary, _, _ = run(capability, cell, cubes.baseline_planner(word))
    assert summary["outcome"] == "done" and summary["steps_run"] == 2 * len(word)
    assert cubes.shown_word(summary["final_state"], capability) == word + "_" * (6 - len(word))


def test_the_baseline_plans_from_a_rack_that_already_holds_cubes(capability, scanned):
    # TONE stands in the rack, with CUBE_02 held, and the operator now asks for NOTE.
    for cube, slot, letter in (("CUBE_11", "SHOW_1", "T"), ("CUBE_04", "SHOW_2", "O"), ("CUBE_10", "SHOW_3", "N"),
                               ("CUBE_12", "SHOW_4", "E")):
        cubes.pick(scanned, cube, f"TRAY_{int(cube[5:])}")
        cubes.place(scanned, cube, slot, letter)
    cubes.pick(scanned, "CUBE_02", "TRAY_2")
    summary, _, _ = run(capability, scanned, cubes.baseline_planner("NOTE"))
    assert summary["outcome"] == "done" and summary["final_state"]["gripper"] is None
    assert cubes.shown_word(summary["final_state"], capability) == "NOTE__"


def test_the_open_loop_runs_the_checked_string_plan_at_once(capability, scanned):
    summary, _, _ = run(capability, scanned, fake_string_model(capability), variant="open loop")
    assert (summary["outcome"], summary["steps_run"], summary["planner_calls"]) == ("done", 12, 1)


def test_a_slip_in_the_cube_library_goes_off_before_a_place_and_the_loop_recovers(capability, scanned):
    summary, log, _ = run(capability, scanned, cubes.baseline_planner("TIN"), faults=("drop_part",))
    injected = [event for event in log.of_kind("feedback") if event["kind"] == "injected failure"]
    assert injected[0]["failure"] == "drop_part" and injected[0]["step"] == 2
    assert summary["outcome"] == "done" and cubes.shown_word(summary["final_state"], capability) == "TIN___"


# The script

def load_script():
    spec = importlib.util.spec_from_file_location("cube_run", ROOT / "scripts" / "cube_run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_scans_and_makes_string_with_the_baseline(capability):
    lines = []
    assert load_script().main(["--no-log"], operator=ScriptedOperator(), write=lines.append) == 0
    assert "  TRAY_5: CUBE_05, letters Q R S T" in lines
    assert "Show rack, read from SHOW_1: STRING" in lines and lines[-2] == "Steps: 12, planner calls: 13"


def test_the_script_warns_before_it_would_use_groq_tokens(monkeypatch):
    script = load_script()
    monkeypatch.setattr(script.planner_module, "check_access", lambda settings: None)
    lines = []
    planner, info = script.make_planner(script.parse_args(["--planner", "groq"]), lines.append)
    assert lines == [script.GROQ_WARNING] and "Study 2 pilot" in lines[0]
    assert info["prompt_version"] == "CUBE-P1" and info["provider"] == "groq"
