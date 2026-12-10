"""Run an order or a checked plan in RoboDK: python scripts/robodk_run.py --order "Spell RING in the kit."

Reads which tile stands where from the open RoboDK station (robodk/Letter_Sort_M0609.rdk),
plans and checks the order on that state, writes the plan as a Python program in
robodk/programs/, shows the program and runs it. The program checks every call again
before the robot moves.

An order in plain words (--order, or typed one after another when neither --order,
--plan nor --log is given) goes to the planner, the real model on Groq or a local model
with --local, through the same loop as every other run (Chapter 9): the checker and the
simulated cell, started in the state the station holds. A question of the planner or the
checker is asked in this terminal. Only when the run ends "done" do the steps that ran
become the program, and the checker checks them once more. The open loop is the default,
because it calls the model once per order when nothing goes wrong, and every order uses the
Groq free-tier limit.
The run log goes to demo_logs/. After a program has run, the next order starts from the
station as it is then.

--plan and --log run without a model. A plan file is either a list of steps or a planner
answer with "plan" (and optionally "target" and "order"), in the form of Chapter 6. A run
log gives the steps that ran with success, so a run of the simulated cell can be repeated
in RoboDK. A log with an injected drop_part or move_part failure is refused, because that
failure moved a tile outside the plan. A log of the coarse library of the pilot (DD22) is
checked with that library, which its run_start names (proposal, OD19). A plan file is
always checked with the fine library. A refused file needs no RoboDK.

RoboDK checks every move for a collision (ssm3.robodk_cell). --no-collisions switches that
off for the run and its program, for example for a station whose table or pads have other
names, which the collision check refuses.

Everything is checked against config/capability_letters.json, the capability file of the
letter cell (DD27, Chapter 6), unless --capability names another file. A station built for
another word (cd src; python -m ssm3.robodk_cell --build --source path/to/station.rdk
--word KITS) holds tiles that file does not know, so --from-station then reads the
capability from the station instead.

You need RoboDK and the robodk package (pip install -r requirements-robodk.txt). Open RoboDK
first: when the robodk package has to start RoboDK itself, this script only ends once RoboDK
is closed. This file only puts src on the path, so it runs from a fresh clone without
installing the package.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ssm3 import planner as planner_module  # noqa: E402
from ssm3.capability import load_capability  # noqa: E402
from ssm3.console import NO_FURTHER_INFORMATION, TerminalOperator  # noqa: E402
from ssm3.demo import paced  # noqa: E402
from ssm3.logger import RunLog  # noqa: E402
from ssm3.robodk_program import (  # noqa: E402
    PlanRefused,
    capability_from_station,
    library_from_log,
    plan_from_log,
    plan_order,
    run_program,
    state_from_station,
    write_program,
)

CAPABILITY = REPO / "config" / "capability_letters.json"
LOG_FOLDER = REPO / "demo_logs"
VARIANTS = {"open": "open loop", "closed": "closed loop"}
DELAY = 2.5  # seconds between two model calls, also across typed orders, as in the chat demo (proposal)
ORDER_ONLY = ("variant", "local", "model", "shuffle")


def read_plan(args):
    """The plan, the target (or None), the order text and the function library from --plan or --log.

    A log gives the library its run_start names, a plan file the fine library (proposal, OD19). Raises PlanRefused
    for a bad file.
    """
    if args.log:
        return (plan_from_log(args.log), None, args.order or f"repeat of {Path(args.log).name}",
                library_from_log(args.log))
    data = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, None, args.order or Path(args.plan).name, "fine"
    if not isinstance(data, dict) or "plan" not in data:
        raise PlanRefused(f"{args.plan} holds neither a list of steps nor a planner answer with \"plan\"")
    return data["plan"], data.get("target"), args.order or data.get("order") or Path(args.plan).name, "fine"


def read_capability(path):
    """The capability file at path. Raises PlanRefused when it is not a capability file of the cell."""
    capability = load_capability(path)
    positions = capability.get("positions") if isinstance(capability, dict) else None
    slots = positions.get("slots") if isinstance(positions, dict) else None
    if not isinstance(slots, list) or not isinstance(capability.get("parts"), dict) or "limits" not in capability:
        raise PlanRefused(f"{path} is not a capability file with positions, slots, parts and limits")
    return capability


def read_line(prompt):
    """A line typed in the terminal, or None when the input has ended."""
    try:
        return input(prompt).strip()
    except EOFError:
        return None


def read_answer(prompt):
    """The operator's answer to a question. When the input has ended, the fixed reply of DD15."""
    answer = read_line(prompt)
    return NO_FURTHER_INFORMATION if answer is None else answer


def show_and_run(path, args):
    """Show the program, then run it unless --dry-run, or --confirm and the operator says no. Returns the exit code."""
    print(path.read_text(encoding="utf-8"))
    print("Written to", path, flush=True)
    if args.dry_run:
        return 0
    if args.confirm and (read_line("Run this program in RoboDK? (y/n) ") or "").lower() not in ("y", "yes"):
        print("Not run, the robot did not move.")
        return 0
    try:
        return run_program(path)
    except subprocess.TimeoutExpired as error:
        sys.exit(f"Stopped: the program ran longer than {error.timeout:g} seconds and was ended. A tile may still "
                 "be on the tool. The next run reads it as held, so check the station before running again.")


def run_plan(args, capability):
    """--plan or --log: check the plan on the station, write the program, show and run it."""
    try:
        plan, target, order, library = read_plan(args)
    except (PlanRefused, OSError, ValueError) as error:
        sys.exit(f"Not run: {error}")
    # Imports robodk, so only here and only after the files are read: a refused file needs no RoboDK.
    from ssm3.robodk_cell import CellError, connect

    try:
        cell = connect(collisions=not args.no_collisions)
    except CellError as error:
        sys.exit(f"RoboDK: {error}")
    if capability is None:
        capability = capability_from_station(cell.at, cell.holding)
    try:
        state = state_from_station(cell.at, cell.holding, capability)
        path = write_program(plan, state, capability, order, protected=args.protected, target=target,
                             collisions=not args.no_collisions, library=library)
    except PlanRefused as error:
        hint = "" if args.from_station else " (for a station built for another word, add --from-station)"
        sys.exit(f"Not run: {error}{hint}")
    return show_and_run(path, args)


def run_one_order(text, number, cell, capability, planner, settings, args):
    """Plan one order in plain words on the station, then write, show and run its program. Returns the exit code."""
    if capability is None:
        capability = capability_from_station(cell.at, cell.holding)
    log = RunLog(f"robodk-{datetime.now():%Y%m%d-%H%M%S}-{number}", folder=LOG_FOLDER)
    # The steps of this log run in the simulated cell. The program for RoboDK comes after the run.
    info = {"planner": "llm", "model": settings["model"], "provider": settings["provider"],
            "prompt_version": planner_module.PROMPT_VERSION, "executor": "simulated cell, then RoboDK program"}
    try:
        summary, plan, target, state = plan_order(
            text, cell.at, cell.holding, capability, planner=planner, operator=TerminalOperator(read=read_answer),
            log=log, variant=VARIANTS[args.variant or "open"], protected=args.protected, order_id=f"R-{number}",
            info=info)
        if plan is None:
            return 1  # the operator was told why the order stopped
        if not plan:
            print("Nothing to run: the order needed no move of the robot.")
            return 0
        print(f"Planned and checked: {len(plan)} steps in {summary['planner_calls']} planner call(s).")
        path = write_program(plan, state, capability, text, protected=args.protected, target=target,
                             collisions=not args.no_collisions)
    except PlanRefused as error:
        hint = "" if args.from_station else " (for a station built for another word, add --from-station)"
        print(f"Not run: {error}{hint}")
        return 1
    except planner_module.ProviderLimit as error:
        if settings["provider"] != "groq":
            # A local model has no limit: this is Ollama not running, and the message says what to do.
            print(f"Not run: the model call failed, ProviderLimit: {error}")
            return 1
        # A limit, a server error or no connection. The raw answer is in the run log (provider_limit), and the
        # terminal shows a short line, because it is read during the client demo (proposal).
        wait = f"{error.retry_after:g} seconds" if error.retry_after else "a minute"
        print(f"Not run: Groq did not answer (a limit, a server error or no connection), the details are in the "
              f"run log. Wait {wait} and type the order again. The robot did not move.")
        return 1
    except planner_module.ModelError as error:
        print(f"Not run: the model call failed, {type(error).__name__}: {error}")
        return 1
    except OSError as error:
        print(f"Not run: the program could not be written, {error}")
        return 1
    finally:
        if log.records:
            print("Run log:", log.path)
    return show_and_run(path, args)


def run_orders(args, capability):
    """--order, or orders typed one after another: plan each with the model, then run it in RoboDK."""
    settings = planner_module.settings_for(args.local, args.model)
    try:
        planner_module.check_access(settings)
    except planner_module.ModelAccessError as error:
        sys.exit(f"Not run: {error}")
    from ssm3 import robodk_cell as station  # imports robodk, so only once the files and the key are there

    try:
        cell = station.connect(collisions=not args.no_collisions)
        if args.shuffle:
            station.shuffle(cell.rdk)
            cell = station.connect(collisions=not args.no_collisions)
    except station.CellError as error:
        sys.exit(f"RoboDK: {error}")
    print(f"Model: {settings['model']} on {planner_module.provider_name(settings)} | kit reads now: "
          f"{cell.kit_word()}")
    planner = paced(planner_module.llm_planner(settings), DELAY, print, time.sleep)
    if args.order is not None:
        return run_one_order(args.order, 1, cell, capability, planner, settings, args)
    number = 0
    while True:
        text = read_line("\nOrder (empty line to stop): ")
        if not text:
            return 0
        number += 1
        if number > 1:
            try:
                cell = station.connect(collisions=not args.no_collisions)  # the program changed the station
            except station.CellError as error:
                print(f"RoboDK: {error}")
                continue
        run_one_order(text, number, cell, capability, planner, settings, args)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plan an order or check a plan, write it as a RoboDK program "
                                                 "and run it.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--plan", help="a JSON file with a plan or a planner answer (no model)")
    source.add_argument("--log", help="a run log, whose successful steps are repeated (no model)")
    capability = parser.add_mutually_exclusive_group()
    capability.add_argument("--capability", default=str(CAPABILITY),
                            help="the capability file of the cell (default: config/capability_letters.json)")
    capability.add_argument("--from-station", action="store_true",
                            help="read the capability from the station, for a station built for another word")
    parser.add_argument("--order", help="the order in plain words, planned by the model. With --plan or --log only "
                                        "the program header. Leave out all three to type orders one after another")
    parser.add_argument("--variant", choices=sorted(VARIANTS), help="for orders: the open loop (default, one model "
                                                                    "call when nothing goes wrong) or the closed loop")
    parser.add_argument("--local", action="store_true", help="for orders: the local model through Ollama")
    parser.add_argument("--model", help="for orders: another model ID")
    parser.add_argument("--shuffle", action="store_true", help="for orders: first put the tiles back in the tray in "
                                                               "a random order")
    parser.add_argument("--protected", nargs="*", default=[], help="positions the plan may not change")
    parser.add_argument("--dry-run", action="store_true", help="write and show the program, but do not run it")
    parser.add_argument("--confirm", action="store_true", help="ask before the program runs in RoboDK")
    parser.add_argument("--no-collisions", action="store_true",
                        help="switch RoboDK's collision check off, for example for a station whose parts have "
                             "other names")
    args = parser.parse_args(argv)
    if args.order is not None and not args.order.strip():
        parser.error("--order needs the order in words")
    if args.plan or args.log:
        given = [f"--{name}" for name in ORDER_ONLY if getattr(args, name) not in (None, False)]
        if given:
            parser.error(f"{', '.join(given)} only work for orders in plain words, not with --plan or --log")

    try:
        capability = None if args.from_station else read_capability(args.capability)
    except (PlanRefused, OSError, ValueError) as error:
        sys.exit(f"Not run: {error}")
    if args.plan or args.log:
        return run_plan(args, capability)
    return run_orders(args, capability)


if __name__ == "__main__":
    sys.exit(main())
