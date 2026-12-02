"""Run a checked plan in RoboDK: python scripts/robodk_run.py --plan plan.json (or --log run.jsonl)

Reads which tile stands where from the open RoboDK station (robodk/Letter_Sort_M0609.rdk),
checks the plan on that state with the checker, writes it as a Python program in
robodk/programs/, shows the program and runs it. The program checks every call again
before the robot moves. Nothing here calls a language model.

The plan is checked against config/capability_letters.json, the capability file of the
letter cell (proposal), unless --capability names another file. A station built for
another word (cd src; python -m ssm3.robodk_cell --build --source path/to/station.rdk
--word KITS) holds tiles that file does not know, so --from-station then reads the
capability from the station instead.

A plan file is either a list of steps or a planner answer with "plan" (and optionally
"target" and "order"), in the form of Chapter 6. A run log gives the steps that ran with
success, so a run of the simulated cell can be repeated in RoboDK. A log with an injected
drop_part or move_part failure is refused, because that failure moved a tile outside the
plan. A refused file needs no RoboDK.

You need RoboDK and the robodk package (pip install -r requirements-robodk.txt). Open RoboDK
first: when the robodk package has to start RoboDK itself, this script only ends once RoboDK
is closed. This file only puts src on the path, so it runs from a fresh clone without
installing the package.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ssm3.capability import load_capability  # noqa: E402
from ssm3.robodk_program import (  # noqa: E402
    PlanRefused,
    capability_from_station,
    plan_from_log,
    run_program,
    state_from_station,
    write_program,
)

CAPABILITY = REPO / "config" / "capability_letters.json"


def read_plan(args):
    """The plan, the target (or None) and the order text from --plan or --log. Raises PlanRefused for a bad file."""
    if args.log:
        return plan_from_log(args.log), None, args.order or f"repeat of {Path(args.log).name}"
    data = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, None, args.order or Path(args.plan).name
    if not isinstance(data, dict) or "plan" not in data:
        raise PlanRefused(f"{args.plan} holds neither a list of steps nor a planner answer with \"plan\"")
    return data["plan"], data.get("target"), args.order or data.get("order") or Path(args.plan).name


def read_capability(path):
    """The capability file at path. Raises PlanRefused when it is not a capability file of the cell."""
    capability = load_capability(path)
    positions = capability.get("positions") if isinstance(capability, dict) else None
    slots = positions.get("slots") if isinstance(positions, dict) else None
    if not isinstance(slots, list) or not isinstance(capability.get("parts"), dict) or "limits" not in capability:
        raise PlanRefused(f"{path} is not a capability file with positions, slots, parts and limits")
    return capability


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check a plan, write it as a RoboDK program and run it.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", help="a JSON file with a plan or a planner answer")
    source.add_argument("--log", help="a run log, whose successful steps are repeated")
    capability = parser.add_mutually_exclusive_group()
    capability.add_argument("--capability", default=str(CAPABILITY),
                            help="the capability file of the cell (default: config/capability_letters.json)")
    capability.add_argument("--from-station", action="store_true",
                            help="read the capability from the station, for a station built for another word")
    parser.add_argument("--order", help="the order in plain words, for the program header")
    parser.add_argument("--protected", nargs="*", default=[], help="positions the plan may not change")
    parser.add_argument("--dry-run", action="store_true", help="write and show the program, but do not run it")
    args = parser.parse_args(argv)

    try:
        plan, target, order = read_plan(args)
        capability = None if args.from_station else read_capability(args.capability)
    except (PlanRefused, OSError, ValueError) as error:
        sys.exit(f"Not run: {error}")

    # Imports robodk, so only here and only after the files are read: a refused file needs no RoboDK.
    from ssm3.robodk_cell import CellError, connect

    try:
        cell = connect()
    except CellError as error:
        sys.exit(f"RoboDK: {error}")
    if capability is None:
        capability = capability_from_station(cell.at, cell.holding)
    try:
        state = state_from_station(cell.at, cell.holding, capability)
        path = write_program(plan, state, capability, order, protected=args.protected, target=target)
    except PlanRefused as error:
        hint = "" if args.from_station else " (for a station built for another word, add --from-station)"
        sys.exit(f"Not run: {error}{hint}")
    print(path.read_text(encoding="utf-8"))
    print("Written to", path, flush=True)
    if args.dry_run:
        return 0
    try:
        return run_program(path)
    except subprocess.TimeoutExpired as error:
        sys.exit(f"Stopped: the program ran longer than {error.timeout:g} seconds and was ended. A tile may still "
                 "be on the tool. The next run reads it as held, so check the station before running again.")


if __name__ == "__main__":
    sys.exit(main())
