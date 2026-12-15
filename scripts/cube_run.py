"""Scan the cube tray and make one word in the simulated cube cell: python scripts/cube_run.py --word STRING

The cube cell is a proposal of 15 December 2026 (src/ssm3/cubes.py). The script builds the
start state (CUBE_n in TRAY_n, or a shuffled tray with --shuffle and --seed), scans the
tray with the simulated camera, which takes no language model, and then runs one order
through the same loop as every other run (Chapter 9), with the cube library, its checker
and the simulated cell. The closed loop is the default.

The default planner is the baseline of the cube cell, which makes no model call: it plans
the word given with --word and refuses a word the cubes cannot make. --planner groq or
--planner ollama sends the order text (--order, else "Make the word ... in the show
rack.") to a language model with the cube prompt (CUBE-P1, proposal). Groq tokens are
shared with the Study 2 pilot, so the script prints a warning before it uses them. A
question of the planner or the checker is asked in this terminal.

The run log goes to demo_logs/ as cube-<time>.jsonl, unless --no-log is given. Nothing
here needs RoboDK. This file only puts src on the path, so it runs from a fresh clone
without installing the package.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ssm3 import cubes  # noqa: E402
from ssm3 import planner as planner_module  # noqa: E402
from ssm3.capability import load_capability  # noqa: E402
from ssm3.console import TerminalOperator  # noqa: E402
from ssm3.logger import RunLog  # noqa: E402
from ssm3.orchestrator import run_order  # noqa: E402

CAPABILITY = REPO / "config" / "capability_cubes.json"
LOG_FOLDER = REPO / "demo_logs"
VARIANTS = {"open": "open loop", "closed": "closed loop"}
GROQ_WARNING = ("Warning: Groq tokens are shared with the Study 2 pilot while it runs. "
                "This run uses them, so keep cube runs on Groq few until the pilot is done.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Scan the cube tray with the simulated camera and make one word "
                                                 "in the simulated cube cell.")
    parser.add_argument("--word", default="STRING", help="the word the baseline plans (default STRING)")
    parser.add_argument("--order", help="the order text for a language model (default: Make the word <word> in the "
                                        "show rack.)")
    parser.add_argument("--planner", choices=("baseline", "groq", "ollama"), default="baseline",
                        help="baseline makes no model call (default). groq uses tokens shared with the Study 2 pilot")
    parser.add_argument("--model", help="another model ID for groq or ollama")
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="closed", help="closed loop (default) or open")
    parser.add_argument("--shuffle", action="store_true", help="put the cubes in a random order with random fronts")
    parser.add_argument("--seed", type=int, default=None, help="the seed of --shuffle, so a tray can be repeated")
    parser.add_argument("--capability", default=str(CAPABILITY), help="the capability file of the cube cell")
    parser.add_argument("--no-log", action="store_true", help="keep the run log in memory only")
    return parser.parse_args(argv)


def make_planner(args, write):
    """The planner and the facts for run_start: the baseline, or a language model with the cube prompt."""
    if args.planner == "baseline":
        if args.order:
            write("Note: the baseline plans --word and does not read --order.")
        return cubes.baseline_planner(args.word), {"planner": "baseline"}
    if args.planner == "groq":
        write(GROQ_WARNING)
    settings = planner_module.settings_for(local=args.planner == "ollama", model=args.model)
    planner_module.check_access(settings)
    info = {"planner": args.planner, "model": settings["model"], "provider": settings["provider"],
            "prompt_version": cubes.CUBE_PROMPT_VERSION}
    return planner_module.llm_planner(settings, library="cubes"), info


def main(argv=None, operator=None, write=print, log_folder=LOG_FOLDER):
    args = parse_args(argv)
    try:
        planner, info = make_planner(args, write)
    except planner_module.ModelAccessError as error:
        write(f"Cannot use the model: {error}")
        return 2
    capability = load_capability(args.capability)
    cell = cubes.CubeCell(capability, cubes.initial_state(capability, shuffle=args.shuffle, seed=args.seed))
    try:
        inventory = cubes.scan(cell, cubes.SimulatedCamera(position=capability["positions"]["camera"]))
    except cubes.ScanError as error:
        write(f"The scan failed, so no order runs: {error}")
        return 1
    write("Scan of the storage tray:")
    for slot, found in inventory.items():
        write(f"  {slot}: {found['cube']}, letters {' '.join(found['letters'])}")
    word = args.word.upper()
    text = args.order or f"Make the word {word} in the show rack."
    log = RunLog(f"cube-{datetime.now():%Y%m%d-%H%M%S}", None if args.no_log else log_folder)
    summary = run_order({"order_id": f"CUBE-{word}", "text": text}, VARIANTS[args.variant], planner=planner,
                        cell=cell, operator=operator or TerminalOperator(), log=log,
                        info={**info, "inventory": inventory}, library="cubes")
    write(f"Outcome: {summary['outcome']}, {summary['reason']}")
    write(f"Steps: {summary['steps_run']}, planner calls: {summary['planner_calls']}")
    write(f"Show rack, read from SHOW_1: {cubes.shown_word(summary['final_state'], capability)}")
    if log.path is not None:
        write(f"Run log: {log.path}")
    return 0 if summary["outcome"] in ("done", "refused") else 1


if __name__ == "__main__":
    sys.exit(main())
