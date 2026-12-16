"""Run the cube cell in RoboDK: scan the tray, then make a word in the show rack (proposal of 15 December 2026).

With RoboDK open, this opens robodk/Cube_Word_M0609.rdk (python -m ssm3.robodk_cubes --build --force
rebuilds it after a change of config/cube_layout.json, from Daryl's station Letter_Sort_M0609.rdk of the
cube cell, which is not in git: get it from the SSM3 team and copy it to
robodk/Cube_Cell_Daryl_source.rdk), scans every cube in the tray with the simulated camera and then runs
the demo plan for the word STRING: S from CUBE_05, T from CUBE_08, R from CUBE_09, I from CUBE_11, N
from CUBE_10 and G from CUBE_02, into SHOW_1 to SHOW_6. With --plan it runs a plan file instead, a JSON
list of steps of the cube library of ssm3.cubes:
    {"function": "pick", "args": {"cube": "CUBE_05", "source": "TRAY_5"}}
    {"function": "place", "args": {"cube": "CUBE_05", "slot": "SHOW_1", "letter": "S"}}
place turns the cube so that letter faces the operator (no letter keeps the front letter).

Before the robot makes any move of the plan, the whole plan is checked outside the model (DD3, FR5) with
ssm3.cubes.check, on the cube state built from the station (which cube stands where and which letter
faces the operator) and the letters of the scan, against config/capability_cubes.json narrowed to the
cell in RoboDK (cell_capability: only the tray pockets the layout uses and the cubes in the station, so
with Daryl's positions TRAY_12 and CUBE_12 are unknown to the check). The demo is also checked against
the target STRING in the show rack. On a reject or an ask nothing of the plan moves. Without the scan no
letter of a cube is known, so a place with a letter is refused (NOT_SCANNED). The turns of a place are
worked out from the scanned letters. The robot side then checks every call once more against the station
before the robot moves. No language model and no API key take part. The models are the 3D models of the
other project group, used with their permission.

    python scripts/cube_robodk_run.py --reset                  reset the cubes, scan, then STRING
    python scripts/cube_robodk_run.py --plan plan.json         scan, then check and run a plan file

robodk is imported only in main, so the tests can use the rest of this file without RoboDK.
"""

import argparse
import copy
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ssm3 import cubes  # noqa: E402
from ssm3.capability import load_capability  # noqa: E402
from ssm3.cube_layout import unused_pocket  # noqa: E402

CAPABILITY = REPO / "config" / "capability_cubes.json"
NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
DEMO_WORD = "STRING"
STRING_DEMO = [("S", "CUBE_05"), ("T", "CUBE_08"), ("R", "CUBE_09"), ("I", "CUBE_11"), ("N", "CUBE_10"),
               ("G", "CUBE_02")]


class PlanError(ValueError):
    """A plan that cannot run. Nothing of it moves."""


def demo_plan(at):
    """The STRING demo as cube-library steps, picking each cube from where it stands now."""
    where = {cube: position for position, cube in at.items() if cube}
    plan = []
    for number, (letter, cube) in enumerate(STRING_DEMO, start=1):
        if cube not in where:
            raise PlanError(f"{cube} is not in the tray or the rack, reset the cubes with --reset")
        plan.append({"function": "pick", "args": {"cube": cube, "source": where[cube]}})
        plan.append({"function": "place", "args": {"cube": cube, "slot": f"SHOW_{number}", "letter": letter}})
    return plan


def read_plan(path):
    """A plan file: a JSON list of pick and place steps with names of the cell. Raises PlanError for a bad file."""
    try:
        plan = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PlanError(f"cannot read {path}: {error}") from None
    if not isinstance(plan, list):
        raise PlanError("a plan is a JSON list of steps")
    for number, step in enumerate(plan, start=1):
        if not isinstance(step, dict) or step.get("function") not in ("pick", "place") \
                or not isinstance(step.get("args"), dict):
            raise PlanError(f"step {number} is not a pick or place step with args")
        args = step["args"]
        keys = ("cube", "source") if step["function"] == "pick" else ("cube", "slot")
        for key in keys:
            if not isinstance(args.get(key), str) or not NAME.fullmatch(args[key]):
                raise PlanError(f"step {number} has no valid {key}")
        letter = args.get("letter")
        if letter is not None and not (isinstance(letter, str) and len(letter) == 1 and "A" <= letter <= "Z"):
            raise PlanError(f"step {number} has the letter {letter!r}, not one capital letter")
    return plan


def cell_capability(capability, cell):
    """The capability file narrowed to the cell in RoboDK, so the check refuses what the cell cannot do.

    The slots keep only the positions the station has and, of the tray, only TRAY_1 to TRAY_n with n the number
    of cubes in config/cube_layout.json (cell.used_pockets). The parts keep only the cubes in the station. The
    simulation of scripts/cube_run.py keeps the whole file with 12 cubes.
    """
    narrowed = copy.deepcopy(capability)

    def used(slot):
        return slot in cell.at and not unused_pocket(slot, cell.used_pockets)

    narrowed["positions"]["slots"] = [slot for slot in capability["positions"]["slots"] if used(slot)]
    narrowed["parts"] = {cube: value for cube, value in capability["parts"].items() if cube in cell.front}
    words = (narrowed.get("vocabulary") or {}).get("parts")
    if isinstance(words, dict):
        narrowed["vocabulary"]["parts"] = {cube: value for cube, value in words.items() if cube in narrowed["parts"]}
    return narrowed


def cube_state(cell, scanned, capability):
    """The cube state of ssm3.cubes for the station: the slots from where the cubes stand, the gripper, the letter
    that faces the operator for every cube and the scanned letters (only the cubes the scan read).

    Only the slots of the capability file are taken, so a cube on REGRIP is in no slot. The arm counts as home,
    because the scan ends there and the plan functions move the arm themselves.
    """
    slots = {slot: [] for slot in capability["positions"]["slots"]}
    for position, cube in cell.at.items():
        if position in slots and cube:
            slots[position] = [cube]
    return {"bins": {}, "slots": slots, "return": [], "gripper": cell.holding,
            "arm": capability["positions"]["home"], "front": {cube: cell.front_letter(cube) for cube in cell.front},
            "letters": {cube: list(letters) for cube, letters in scanned.items()}}


def check_plan(plan, state, capability, target=None):
    """Check the whole plan with ssm3.cubes.check. Raises PlanError unless the checker answers run.

    A plan must also end with an empty gripper, also without a target, as a robot program of the letter cell does
    (robodk_program.write_program). The plan is replayed on a ReplayCell for that.
    """
    verdict = cubes.check(plan, state, capability, target=target)
    if verdict["verdict"] != "run":
        step = f" at step {verdict['step']}" if verdict.get("step") else ""
        raise PlanError(f"the checker answered {verdict['verdict']}{step}, {verdict['code']}: {verdict['reason']}")
    replay = cubes.ReplayCell(capability, state)
    for step in plan:
        cubes.run_step(replay, step["function"], step["args"])
    held = replay.state()["gripper"]
    if held is not None:
        raise PlanError(f"the plan ends with {held} still in the gripper")
    return verdict


def turns_for(cube, letter, letters, fronts):
    """Quarter turns that bring letter to the front of cube, from the scanned letters and the front letter now.

    letters maps a cube to its scanned letters and fronts a cube to the letter that faces the operator. 0 without a
    letter. A cube that was not scanned, or a letter that is not among its scanned letters, raises PlanError.
    """
    if letter is None:
        return 0
    scanned = letters.get(cube)
    if not scanned:
        raise PlanError(f"NOT_SCANNED: {cube} has not been scanned, so its letters are not known")
    if letter not in scanned:
        raise PlanError(f"LETTER_NOT_ON_CUBE: {letter} is not on {cube} (its scanned letters are {''.join(scanned)})")
    if fronts.get(cube) not in scanned:
        raise PlanError(f"the front letter of {cube} is not among its scanned letters, scan it again")
    return (scanned.index(letter) - scanned.index(fronts[cube])) % len(scanned)


def run_plan(cell, plan, state):
    """Run a checked plan on the robot side. The turns come from the scanned letters in state."""
    fronts = dict(state["front"])
    for step in plan:
        args = step["args"]
        if step["function"] == "pick":
            cell.pick(args["cube"], args["source"])
        else:
            letter = args.get("letter")
            cell.place(args["cube"], args["slot"], turns_for(args["cube"], letter, state["letters"], fronts))
            if letter is not None:
                fronts[args["cube"]] = letter


def scan_all(cell):
    """Scan every cube in the tray and check what the camera read against the cube data.

    Returns the scanned letters of every cube, in the order quarter turns bring them to the front from the front
    letter (as ssm3.cubes.scan records them), and the number of cubes whose readings differ from the cube data.
    """
    trays = sorted((p for p in cell.at if p.startswith("TRAY_")), key=lambda p: int(p.split("_")[1]))
    scanned, problems = {}, 0
    for position in trays:
        cube = cell.at[position]
        if not cube:
            continue
        seen = cell.scan_cube(position)
        front = cell.front[cube]
        expected = [cell.letters[cube][(front + k) % 4] for k in range(4)]
        note = "" if seen == expected else f"   DIFFERS from the cube data {''.join(expected)}"
        problems += bool(note)
        scanned[cube] = list(seen)
        print(f"    {position}: {cube} reads {''.join(seen)}{note}")
    return scanned, problems


def run_cell(cell, args, plan=None, capability=None):
    """Scan unless --no-scan, check the whole plan, then run it. Returns the exit code.

    cell is a robodk_cubes.Cell, or in the tests a fake with the same calls. The plan is the --plan file, else the
    STRING demo. Nothing of the plan moves unless ssm3.cubes.check answers run (PlanError otherwise).
    """
    capability = cell_capability(capability or load_capability(CAPABILITY), cell)
    scanned = {}
    if not args.no_scan:
        print("Scan:")
        scanned, problems = scan_all(cell)
        cell.home()
        if problems:
            print("The scan differs from the cube data, so no plan runs.")
            return 1
    if args.no_demo:
        return 0
    try:
        target = None
        if plan is None:
            plan, target = demo_plan(cell.at), cubes.word_target(DEMO_WORD, capability)
        state = cube_state(cell, scanned, capability)
        verdict = check_plan(plan, state, capability, target)
    except PlanError as error:
        print("Not run, nothing of the plan moved:", error)
        return 1
    print("Check:", verdict["reason"])
    print("Plan:")
    run_plan(cell, plan, state)
    cell.home()
    return 0


def screenshot(rdk, path):
    """Save the 3D view of RoboDK to path (RoboDK's own snapshot of its main view)."""
    try:
        ok = rdk.Cam2D_Snapshot(str(path), None)
    except Exception as error:  # noqa: BLE001 - a screenshot is a nice-to-have
        print("No screenshot:", error)
        return
    print("Screenshot:", path if ok else "RoboDK did not save it")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Scan the cube tray in RoboDK and make a word in the show rack.")
    parser.add_argument("--reset", action="store_true", help="first put CUBE_n back on TRAY_n, first letter in front")
    parser.add_argument("--no-scan", action="store_true",
                        help="skip the scan, so no letter is known and a place with a letter is refused")
    parser.add_argument("--plan", help="a JSON plan of pick and place steps to run instead of the STRING demo")
    parser.add_argument("--no-demo", action="store_true", help="only scan, run no plan")
    parser.add_argument("--no-collisions", action="store_true", help="run without RoboDK's collision check")
    parser.add_argument("--sim-speed", type=float, help="RoboDK's simulation speed, for example 5 for a faster run")
    parser.add_argument("--screenshot", help="save a picture of the 3D view to this file at the end")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        plan = read_plan(args.plan) if args.plan else None
    except PlanError as error:
        print("Not run, nothing moved:", error)
        return 1
    from robodk import robolink  # noqa: PLC0415 - only after the plan file is read
    from ssm3 import robodk_cubes  # noqa: PLC0415
    rdk = robolink.Robolink()
    robodk_cubes.open_station(rdk)
    if args.sim_speed:
        rdk.setSimulationSpeed(args.sim_speed)
    if args.reset:
        robodk_cubes.reset(rdk)
    cell = robodk_cubes.Cell(rdk, collisions=not args.no_collisions)
    try:
        return run_cell(cell, args, plan)
    except (robodk_cubes.CellError, PlanError) as error:
        print("Stopped:", error)
        cell.home()
        return 1
    finally:
        print("Show rack reads:", cell.show_word(), f"({cell.regrips} regrips)")
        if args.screenshot:
            screenshot(rdk, args.screenshot)


if __name__ == "__main__":
    sys.exit(main())
