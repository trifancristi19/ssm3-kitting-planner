"""RoboDK executor: a checked plan becomes a Python program for the letter cell (DD27).

After the client meeting of 23 November 2026, Mrs Johnson and Mr van der Kolk asked
for generated Python programs that run in RoboDK with preset positions. This module
is the bridge. It takes a plan in the form of the planner response (Chapter 6),
checks it again with the checker (Chapter 8, DD5), and writes it as a plain list of
`cell.pick` and `cell.place` calls. RoboDK runs that program with the Doosan M0609
and the OnRobot 2FG7 (ssm3.robodk_cell). The language model only chooses the steps,
as everywhere in this system (DD2). Fixed code writes the program, and nothing the
model or the operator typed can become code: every name must match NAME and the
order text only goes into comment lines.

The robot side checks every call once more against the station before the robot
moves (call_problem below, used by ssm3.robodk_cell.Cell). So a plan is checked
twice: on the state it was planned for, here, and on the real station, call by call.

move_to and locate are not robot calls in the letter cell: pick and place move the
arm themselves, and the positions are preset, so nothing needs to be located (no
camera, as asked on 23 November 2026). They stay in the program as comment lines,
so the program still shows every step of the plan. A letter position holds one
tile, so place only accepts the base level. A plan of the coarse library of the pilot
(DD12, DD22) has no move_to, so it is checked and replayed with that library
(proposal, OD19). A run log names its library in run_start (library_from_log).

plan_order lets an order in plain words reach the station: the order goes through the
same loop as every other run (planner, checker and simulated cell, Chapter 9), started
in the state the station holds, and the steps that ran become the program.

This module never imports robodk and never calls a model itself (plan_order gets the
planner from its caller), so the tests and CI can use all of it. DD27 makes the letter
cell in RoboDK the main use case and running checked plans in RoboDK a Must (FR14).
Choices the Design Document does not settle are marked as a proposal.
"""

import math
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from ssm3 import functions
from ssm3.cell import SimulatedCell
from ssm3.checker import check
from ssm3.logger import read_log
from ssm3.orchestrator import run_order

# Part and position names that may go into a program. Anything else is refused, so a
# name can never close a string and add code to the program.
NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")

ROBOT_CALLS = ("pick", "place")
COMMENT_STEPS = ("move_to", "locate")

# The function libraries whose plans the letter cell can run. The cube library of the cube cell (cubes.py) is also in
# functions.LIBRARIES, but its plans run with scripts/cube_robodk_run.py, so it is refused here (proposal).
LETTER_CELL_LIBRARIES = ("fine", "coarse")

# The step limit of a capability read with --from-station, the same as config/capability_letters.json (DD46).
STATION_MAX_STEPS = 60

# The folder with the ssm3 package, so a generated program can import ssm3.robodk_cell.
SRC = Path(__file__).resolve().parent.parent

# Generated programs go here by default (in .gitignore).
PROGRAM_FOLDER = SRC.parent / "robodk" / "programs"


class PlanRefused(ValueError):
    """A plan that cannot become a program. Nothing is written and the robot does not move."""


# Names and steps

def _name(value, what):
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise PlanRefused(f"{what} {value!r} is not a name of the cell (capital letters, digits and _ only)")
    return value


def robot_calls(plan):
    """Turn a plan into its program lines, as (function, part, position) or ("#", comment).

    pick(part, source) becomes cell.pick(part, source) and place(part, slot) becomes
    cell.place(part, slot). move_to and locate become comments. Raises PlanRefused for
    any other function, a bad name or a place on a level above the base.
    """
    if not isinstance(plan, list):
        raise PlanRefused("the plan is not a list of steps")
    lines = []
    for number, step in enumerate(plan, start=1):
        if not isinstance(step, dict) or not isinstance(step.get("args"), dict):
            raise PlanRefused(f"step {number} is not a step with function and args")
        name, args = step.get("function"), step["args"]
        if name == "pick":
            lines.append(("pick", _name(args.get("part"), "part"), _name(args.get("source"), "position")))
        elif name == "place":
            if args.get("level") not in (None, "base"):
                raise PlanRefused(f"step {number} places on the {args['level']}, but a letter position holds one tile")
            lines.append(("place", _name(args.get("part"), "part"), _name(args.get("slot"), "position")))
        elif name == "move_to":
            lines.append(("#", f"move_to {_name(args.get('position'), 'position')}"))
        elif name == "locate":
            lines.append(("#", f"locate {_name(args.get('part'), 'part')}"))
        else:
            raise PlanRefused(f"step {number} uses {name!r}, which is not a robot step")
    return lines


def plan_from_log(path):
    """The steps that ran with success in a run log, in order, as a plan.

    This works for both variants: the open loop runs one plan, and the closed loop runs
    the first step of each plan (Chapter 9), so the steps that ran are the plan RoboDK
    should repeat. A failed step is left out, because it did not change the cell, so a run
    with an injected pick failure repeats well. A drop_part or move_part failure moved a
    tile outside the plan, which the steps cannot repeat, so such a log is refused, and so
    is a log that is not a run log or has no step that ran.
    """
    name = Path(path).name
    records = read_log(path)
    for line, record in enumerate(records, start=1):
        if not isinstance(record, dict) or "event" not in record:
            raise PlanRefused(f"{name} is not a run log: record {line} has no event")
        if record["event"] == "step_result" and not {"function", "args", "status"} <= record.keys():
            raise PlanRefused(f"{name} is not a run log: step record {line} lacks function, args or status")
        if record["event"] == "feedback" and record.get("kind") == "injected failure" \
                and record.get("failure") != "pick_failure":
            raise PlanRefused(f"{name} has an injected {record.get('failure') or 'unnamed'} failure before step "
                              f"{record.get('step')}, which moved a tile outside the plan, so the run cannot be "
                              "repeated in RoboDK")
    plan = [{"function": record["function"], "args": record["args"]}
            for record in records
            if record["event"] == "step_result" and record["status"] == "success"]
    if not plan:
        raise PlanRefused(f"{name} has no step that ran with success, so there is nothing to repeat")
    return plan


def library_from_log(path):
    """The function library of a run log: the library its run_start names, else "fine" (proposal, OD19).

    Only a run with another library than the default names it, so an older log is a fine-library log. A log of
    another library, such as a run of the cube cell, raises PlanRefused (LETTER_CELL_LIBRARIES).
    """
    name = Path(path).name
    starts = [record for record in read_log(path) if isinstance(record, dict) and record.get("event") == "run_start"]
    library = starts[0].get("library", "fine") if starts else "fine"
    if library not in LETTER_CELL_LIBRARIES:
        raise PlanRefused(f"{name} names the library {library!r}, which is not one of {LETTER_CELL_LIBRARIES} "
                          "that the letter cell runs")
    return library


# State

def kit_word(slots):
    """The word the kit positions read from KIT_1 to the last, with _ for an empty position (proposal).

    slots maps a position to its list of tiles, as in the cell state. A tile LETTER_O_2
    reads as O, and a part name without _ reads as itself. Only KIT_ followed by a
    number counts as a kit position.
    """
    kits = sorted((name for name in slots if name.startswith("KIT_") and name[4:].isdigit()),
                  key=lambda name: int(name[4:]))
    return "".join(_letter(slots[name][0]) if slots[name] else "_" for name in kits)


def _letter(tile):
    parts = tile.split("_")
    return parts[1] if len(parts) > 1 else tile


def _position_key(name):
    row, _, number = name.rpartition("_")
    return (row != "TRAY", int(number) if number.isdigit() else 0, name)


def capability_from_station(at, holding=None):
    """A capability file read from a station that config/capability_letters.json does not describe.

    scripts/robodk_run.py checks plans against config/capability_letters.json, and uses
    this only with --from-station, for a station built for another word (ssm3.robodk_cell
    --build). It follows the same proposal of the task sheet of 1 December 2026: the TRAY_
    and KIT_ positions are slots with one level, the tiles are parts, there are no supply
    bins, and the return position takes no parts (return_capacity 0), because the tray
    itself is where tiles go back to. Parts map to no bin. The vocabulary gives every tile
    its letter, as config/capability_letters.json does, so the checker counts two tiles
    with one letter, such as LETTER_O_1 and LETTER_O_2, as the same part when it compares
    the kit with the target (capability.part_kinds, proposal). The order check of DD25
    reads the same words, so an order typed for such a station (robodk_run.py --order
    --from-station) is checked for its letters too.

    max_steps is 60, the same as config/capability_letters.json (DD33), so the demo and
    the study have the same limit (DD46). "Clear the kit, then spell the word RING in the
    kit" from a full kit of seven tiles takes 44 steps, 45 with the move home. On a station
    of eight tiles (the most ssm3.robodk_cell --build allows), an order that moves every
    tile twice takes 65 steps and stops safely at the limit, with nothing moved. Only the
    step budget of the orchestrator reads max_steps. write_program and the checker do not,
    so the number only matters when this capability is given to an orchestrator run.
    """
    tiles = sorted([tile for tile in at.values() if tile] + ([holding] if holding else []))
    return {
        "positions": {"home": "HOME", "bins": [], "slots": sorted(at, key=_position_key), "return": "RETURN"},
        "parts": {tile: None for tile in tiles},
        "limits": {"levels_per_slot": 1, "parts_in_gripper": 1, "return_capacity": 0,
                   "max_steps": STATION_MAX_STEPS},
        "vocabulary": {"nouns": ["letter", "tile", "piece"],
                       "parts": {tile: [_letter(tile).lower()] for tile in tiles if "_" in tile and _letter(tile)}},
    }


def state_from_station(at, holding, capability):
    """Build the cell state of Chapter 6 from what the RoboDK station holds.

    at maps every TRAY_ and KIT_ position of the station to its tile or None, and
    holding is the tile in the gripper or None (ssm3.robodk_cell.Cell). The positions of
    the station and the slots of the capability file must be the same, and every tile of
    the station must be a part of the capability file, and in one place only, otherwise
    the plan would be made for another cell. The whole station is refused then, also when
    the plan would not touch the tile. The arm starts at home.
    """
    slots = capability["positions"]["slots"]
    if set(at) != set(slots):
        missing = sorted(set(slots) - set(at))
        extra = sorted(set(at) - set(slots))
        raise PlanRefused(f"the station and the capability file differ: not in the station {missing}, "
                          f"not in the capability file {extra}")
    tiles = [tile for tile in at.values() if tile] + ([holding] if holding else [])
    unknown = sorted(tile for tile in tiles if tile not in capability["parts"])
    if unknown:
        raise PlanRefused(f"the station holds tiles that are not parts of the capability file: {', '.join(unknown)}")
    twice = sorted({tile for tile in tiles if tiles.count(tile) > 1})
    if twice:
        raise PlanRefused(f"the station holds the same tile in two places: {', '.join(twice)}")
    return {
        "bins": {name: [] for name in capability["positions"]["bins"]},
        "slots": {name: [at[name]] if at[name] else [] for name in slots},
        "return": [],
        "gripper": holding,
        "arm": capability["positions"]["home"],
    }


def final_state(plan, state, capability, library="fine"):
    """The cell state after the plan, from the simulated cell. Only for a plan the checker accepted in this library."""
    cell = SimulatedCell(capability, state)
    for step in plan:
        if step["function"] != "locate":
            functions.run_step(cell, step["function"], step["args"], library)
    return cell.state()


def accepted_target(records):
    """The target of the last plan the checker accepted in a run log, or None (DD26)."""
    targets = [record.get("target") for record in records
               if record["event"] == "check_result" and record.get("verdict") == "run"]
    return targets[-1] if targets else None


def plan_order(text, at, holding, capability, *, planner, operator, log, variant="open loop", protected=(),
               order_id=None, info=None):
    """Plan an order in plain words on a copy of the station. Nothing moves in RoboDK.

    The order runs through run_order like every other run (Chapter 9): the planner, the
    checker and the simulated cell, which starts in the state the station holds (at and
    holding as for state_from_station). A question goes to the operator. Returns
    (summary, plan, target, state): the run summary, the steps that ran with success in
    the simulated cell, the target of the last accepted plan (or None) and the station
    state the plan is for. plan is None when the run did not end "done", and an empty
    list when the order needed no move. Only the records this call adds to log count, so
    a log may hold earlier runs. The closed loop runs the first step of each plan,
    so the steps that ran are the plan for the robot in both variants, as in plan_from_log.
    write_program checks that plan again before the robot moves (DD5).
    """
    state = state_from_station(at, holding, capability)
    order = {"order_id": order_id, "text": text}
    start = len(log.records)
    summary = run_order(order, variant, planner=planner, cell=SimulatedCell(capability, state), operator=operator,
                        log=log, protected=protected, info={"initial_state": state, **(info or {})})
    if summary["outcome"] != "done":
        return summary, None, None, state
    records = log.records[start:]
    plan = [{"function": record["function"], "args": record["args"]}
            for record in records if record["event"] == "step_result" and record["status"] == "success"]
    return summary, plan, accepted_target(records), state


def call_problem(function, piece, position, at, holding):
    """The reason a robot call cannot run on the station now, or None (the robot-side check).

    at maps each position to its tile or None, and holding is the tile in the gripper.
    The same checks as the letter demo's Cell: a known position, an empty gripper for a
    pick, the tile on the position it is picked from, the tile in the gripper for a place
    and a free position to place on.
    """
    if position not in at:
        return f"unknown position {position}"
    if function == "pick":
        if holding:
            return f"the gripper already holds {holding}"
        if at[position] != piece:
            return f"{piece} is not on {position} (it holds {at[position] or 'nothing'})"
        return None
    if function == "place":
        if holding != piece:
            return f"the gripper does not hold {piece}"
        if at[position]:
            return f"{position} is taken by {at[position]}"
        return None
    return f"{function} is not a robot call"


def collision_pairs(at, holding, near=None, loose=()):
    """The pairs RoboDK checks for a collision during the next move of the letter cell (DD51).

    The moving parts are "arm" (the links of the M0609 that move), "gripper" (the 2FG7 and its
    tool) and the tile in the gripper. The obstacles are the "Table", the pad of every position
    (Pad_<position>), every tile on a position and every loose tile (one that stands on no
    position, such as a tile moved by hand). A pair is (moving part, obstacle). The robot
    against itself is robot_pairs.

    Contacts that belong to the work are not pairs: a tile on its pad, a pad on the table and the
    held tile in the gripper. near is the position the gripper goes straight down to or up from.
    There the gripper and the held tile touch the pad and the tile of that position, so those
    pairs are left out during that move. The arm is still checked there.
    """
    movers = ["arm", "gripper"] + ([holding] if holding else [])
    tiles = {tile for tile in at.values() if tile} | set(loose)
    obstacles = ["Table"] + [f"Pad_{position}" for position in sorted(at)] + sorted(tiles - {holding})
    touched = {f"Pad_{near}", at.get(near)} if near else set()
    return {(mover, obstacle) for mover in movers for obstacle in obstacles
            if mover == "arm" or obstacle not in touched}


def robot_pairs(links):
    """The pairs of the robot itself that RoboDK checks for a collision (DD51).

    links is the number of links of the M0609, its base (link 0) included. Two links that are not
    neighbours are checked against each other, so an odd arm pose that folds the arm onto itself
    stops the robot. The gripper is checked against every link except the last two, the wrist and
    the flange it is mounted on, which it touches by design. The names are arm_<link> and "gripper".
    """
    pairs = {(f"arm_{a}", f"arm_{b}") for a in range(links) for b in range(a + 2, links)}
    return pairs | {("gripper", f"arm_{link}") for link in range(links - 2)}


def ik_seed(x, y):
    """The arm pose in degrees from which the RoboDK cell solves the move to a position at x, y mm
    from the robot base (DD51): the base turned towards the position, the elbow up as in the tray row,
    and the last joint at 180 degrees plus that turn, which gripping straight down needs.

    Given only the tool pose, RoboDK chose an arm turned the other way for TRAY_4 on 7 December
    2026 (base at -166 degrees), and the arm swung through the table. The home pose has the last
    joint at 0, so the solution nearest home is that wrong arm for every position on the right of
    the middle for the operator. With this seed all 14 positions of the 7-letter station got the
    same elbow-up arm (checked in RoboDK), with joint 6 between 150.1 and 208.4 degrees. RoboDK's
    model of the M0609 allows plus or minus 360 degrees for joint 6, so a station built for 8 letters,
    where the seed gives about 213 degrees at the outer tray positions, fits too.
    """
    turn = math.degrees(math.atan2(y, x))
    return [turn, 20.0, 95.0, 0.0, 65.0, 180.0 + turn]


def first_problem(lines, at, holding):
    """Try the robot calls on a copy of the station. Returns (call number, reason) of the first that fails, or None."""
    at = dict(at)
    number = 0
    for line in lines:
        if line[0] == "#":
            continue
        number += 1
        function, piece, position = line
        reason = call_problem(function, piece, position, at, holding)
        if reason:
            return number, reason
        if function == "pick":
            at[position], holding = None, piece
        else:
            at[position], holding = piece, None
    return None


# The program

def _comment(text):
    """One comment line: whitespace collapsed and only printable characters, so it cannot end the comment."""
    return "".join(ch for ch in " ".join(str(text).split()) if ch.isprintable())


def program_text(plan, order, kit=None, when=None, src=SRC, collisions=True):
    """The Python program for a plan, as text. The plan must be checked first (write_program does that).

    order is the operator's order in plain words, kit the word the kit will read, when
    the time of writing and src the folder with the ssm3 package. With collisions False the
    program runs without RoboDK's collision check (scripts/robodk_run.py --no-collisions).
    """
    lines = robot_calls(plan)
    when = when or datetime.now()
    calls = sum(1 for line in lines if line[0] != "#")
    listed = [f'    ("{line[0]}", "{line[1]}", "{line[2]}"),' for line in lines if line[0] != "#"]
    body = []
    for line in lines:
        if line[0] == "#":
            body.append(f"    # {line[1]}")
        else:
            body.append(f'    cell.{line[0]}("{line[1]}", "{line[2]}")')
    if not calls:
        body.append("    pass  # the plan has no robot calls")
    header = [
        f"# Order: {_comment(order)}",
        f"# Written: {when:%d %B %Y %H:%M}",
        f"# Checked plan: {len(plan)} steps, {calls} robot calls."
        + (f" The kit will read: {_comment(kit)}" if kit is not None else ""),
    ] + ([] if collisions else ["# Collision checking: off (--no-collisions)"])
    return "\n".join([
        '"""Robot program for the RoboDK letter cell, written by ssm3.robodk_program.',
        "",
        "Fixed code wrote this file from a plan that the checker accepted. The language model",
        "only chose the steps, it never wrote code. Before the robot moves, all calls are tried",
        "on the station as it is now, and the cell checks every call again before it runs.",
        "Run it with RoboDK open: python <this file>",
        '"""',
        *header,
        "import sys",
        "",
        f"sys.path.insert(0, {str(src)!r})",
        "from ssm3.robodk_cell import CellError, connect  # noqa: E402",
        "from ssm3.robodk_program import first_problem  # noqa: E402",
        "",
        "CALLS = [",
        *listed,
        "]",
        "",
        "cell = connect()" if collisions else "cell = connect(collisions=False)",
        "problem = first_problem(CALLS, cell.at, cell.holding)",
        "if problem:",
        '    print(f"Not run, call {problem[0]} does not fit the station: {problem[1]}")',
        "    sys.exit(1)",
        "try:",
        *body,
        "except CellError as error:",
        '    print("Stopped at this step, the robot did not finish it:", error)',
        "    cell.home()",
        "    sys.exit(1)",
        "cell.finish()",
        "",
    ])


def write_program(plan, state, capability, order, *, protected=(), target=None, folder=None, when=None,
                  collisions=True, library="fine"):
    """Check the plan again, then write it as a program. Returns the path of the program.

    The checker runs here on the state the plan is for, whatever the caller checked
    before (DD5). Raises PlanRefused when the checker does not answer "run", the plan
    has a step the letter cell cannot do or the plan ends with a tile in the gripper (a
    robot program never ends holding a tile, also without a target, proposal). Nothing
    is written then. A program never overwrites an earlier one. collisions: see program_text.
    library is the function library the plan was made for, "fine" or "coarse" (proposal, OD19). Any other
    library, such as "cubes", raises PlanRefused before the plan is checked (LETTER_CELL_LIBRARIES).
    """
    if library not in LETTER_CELL_LIBRARIES:
        raise PlanRefused(f"the letter cell runs plans of the libraries {LETTER_CELL_LIBRARIES}, not {library!r}")
    verdict = check(plan, state, capability, protected, target=target, library=library)
    if verdict["verdict"] != "run":
        step = f" at step {verdict['step']}" if verdict.get("step") else ""
        raise PlanRefused(f"the checker answered {verdict['verdict']}{step}, {verdict['code']}: {verdict['reason']}")
    robot_calls(plan)  # a step the letter cell cannot do fails before anything is written
    final = final_state(plan, state, capability, library)
    if final["gripper"] is not None:
        raise PlanRefused(f"the plan ends with {final['gripper']} still in the gripper")
    kit = kit_word(final["slots"]) if any(name.startswith("KIT_") for name in final["slots"]) else None
    when = when or datetime.now()
    text = program_text(plan, order, kit=kit, when=when, collisions=collisions)
    folder = Path(folder) if folder else PROGRAM_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    for count in range(1, 1000):
        suffix = "" if count == 1 else f"_{count}"
        path = folder / f"sort_{when:%Y%m%d_%H%M%S}{suffix}.py"
        try:
            with path.open("x", encoding="utf-8") as file:
                file.write(text)
            return path
        except FileExistsError:
            continue
    raise PlanRefused(f"too many programs with the name sort_{when:%Y%m%d_%H%M%S} in {folder}")


def run_program(path, timeout=600, python=None):
    """Run a written program in its own Python process and return its exit code (0 when the robot finished).

    RoboDK must be open and the robodk package installed for that Python.
    """
    return subprocess.run([python or sys.executable, str(path)], timeout=timeout, check=False).returncode
