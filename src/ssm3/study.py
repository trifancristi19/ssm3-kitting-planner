"""Study 2 runner: every task of the task set with the baseline, the open loop and the closed loop.

Design Document, Chapters 8 to 11. The runner reads the task set with the loader of
DD23 (orders.load_tasks) and runs every task with every approach and every condition
a number of times, each run from the task's own start state, through the same cell,
checker, orchestrator loop and run log. It writes one log per run and a manifest of
all runs, and ends with the tables of the evaluator, so every number can be traced
back to its run (FR12).

- The language model gets only the plain-language view of the order: the order ID,
  the text and the protected slots, never the target or the expected tray
  (orders.planner_order, DD23, risk R10). The operator answers of the task are
  played by the scripted operator (DD15).
- The baseline gets the structured order (orders.baseline_order) and plans with the
  layout comparison of baseline.py, without a model (Chapter 11). It skips the
  ambiguity question (DD25), so its order text is left empty. A target that breaks a
  rule of the cell (DD25) or that the layout comparison cannot build is refused by
  the baseline itself (proposal). The recipe table of DD24 is used once it exists.
- The conditions are the pilot conditions of DD22 for the language model: "default"
  and "names", the prompt that lists only the function names. The coarser library is
  not built yet. The baseline runs once per repetition, whatever the condition.
- The step budget of a task is twice the baseline plan for a task the baseline can
  build, else max_steps of the capability file (DD14, DD21, proposal).
- A run that hits a provider limit is repeated at most three times from a fresh cell,
  each attempt with its own log, and is marked not run after that (DD21). When the
  key is missing, the language model runs are skipped with the reason, and the
  baseline still runs.

Every model call uses the free-tier limit of the key's owner, so the command line
prints how many runs and at most how many model calls a study needs, and starts the
language model runs only with --yes. The tests never call a model: they give the
runner a fake planner.

    .venv\\Scripts\\python scripts\\run_study.py --no-llm --reps 1
    .venv\\Scripts\\python scripts\\run_study.py --reps 5 --yes
"""

import argparse
import itertools
import json
import time
from datetime import datetime
from pathlib import Path

from ssm3 import planner as planner_module
from ssm3.baseline import plan_from_layout
from ssm3.capability import load_capability
from ssm3.cell import SimulatedCell
from ssm3.checker import rule_override, tray_shape_problem
from ssm3.console import ScriptedOperator
from ssm3.evaluator import compute_measures, format_table
from ssm3.logger import RunLog
from ssm3.orchestrator import ProviderLimit, run_order, run_with_provider_repeats, step_budget
from ssm3.orders import baseline_order, evaluator_task, load_tasks, planner_order

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASKS = ROOT / "config" / "example_tasks.json"
DEFAULT_CAPABILITY = ROOT / "config" / "capability_kitting.json"
DEFAULT_LOG_DIR = ROOT / "study_logs"

BASELINE, OPEN, CLOSED = "baseline", "open loop", "closed loop"
APPROACHES = (BASELINE, OPEN, CLOSED)
LLM_APPROACHES = (OPEN, CLOSED)
# The pilot conditions of DD22 for the language model, as the function_detail of the prompt builder.
CONDITIONS = {"default": "full", "names": "names"}
# Five repetitions per task and condition (Chapter 8, proposal).
REPETITIONS = 5
# Seconds between two model calls, as in the model tests.
DELAY = 2.5


# Planners

def baseline_planner(task):
    """The non-LLM planner on the structured order of the task (Chapter 11, DD4)."""
    order = baseline_order(task)

    def plan(text, state, capability, history):
        target = order["target"]
        problem = tray_shape_problem(target, capability) or rule_override(target, state, capability,
                                                                          order["protected"])
        if problem:
            return json.dumps({"refuse": problem})
        try:
            steps = plan_from_layout(order, state, capability)["plan"]
        except ValueError as error:
            return json.dumps({"refuse": str(error)})
        return json.dumps({"plan": steps, "target": target})

    return plan


def llm_planner_factory(settings, delay=DELAY, sleep=time.sleep):
    """Return make(task, approach, condition) for the real model, with a pause between two model calls."""
    calls = {"n": 0}

    def make(task, approach, condition):
        inner = planner_module.llm_planner(settings, function_detail=CONDITIONS[condition])

        def plan(*args):
            if calls["n"] and delay:
                sleep(delay)
            calls["n"] += 1
            return inner(*args)

        return plan

    return make


def expected_plan(task, capability):
    """The baseline plan of a task from its start state, or None when the baseline would refuse it."""
    raw = json.loads(baseline_planner(task)(None, task["initial_state"], capability, []))
    return raw.get("plan")


# Runs

def run_name(task_id, approach, condition, rep, attempt=1):
    name = f"{task_id}-{approach.replace(' ', '-')}-{condition}-r{rep}"
    return name if attempt == 1 else f"{name}-attempt-{attempt}"


def run_one(task, approach, condition, rep, *, capability, log_dir, planner, info):
    """Run one task once with one approach, repeated after a provider limit (DD21). Returns the manifest entry."""
    attempts = itertools.count(1)
    budget_plan = expected_plan(task, capability)
    logs = []

    def attempt():
        number = next(attempts)
        log = RunLog(run_name(task["order_id"], approach, condition, rep, number), folder=log_dir)
        logs.append(log)
        if approach == BASELINE:
            # The structured order, with an empty text, because the baseline skips the ambiguity check (DD25).
            order = {**baseline_order(task), "text": ""}
        else:
            order = planner_order(task)
        return run_order(order, approach, planner=planner, cell=SimulatedCell(capability, task["initial_state"]),
                         operator=ScriptedOperator(task.get("operator_answers", [])), log=log,
                         protected=task["protected"], expected_plan=budget_plan,
                         info={**info, "condition": condition, "repetition": rep, "attempt": number})

    result = run_with_provider_repeats(attempt)
    summary = result["result"] or {}
    return {"order_id": task["order_id"], "approach": approach, "condition": condition, "repetition": rep,
            "status": result["status"], "attempts": result["attempts"], "outcome": summary.get("outcome"),
            "reason": summary.get("reason"), "steps_run": summary.get("steps_run"),
            "planner_calls": summary.get("planner_calls"), "logs": [str(log.path) for log in logs]}


def plan_runs(tasks, approaches, conditions, reps):
    """The runs of a study, in order: every task, then every approach, condition and repetition."""
    runs = []
    for task_id in tasks:
        for approach in approaches:
            for condition in (["default"] if approach == BASELINE else conditions):
                for rep in range(1, reps + 1):
                    runs.append((task_id, approach, condition, rep))
    return runs


def model_call_bound(tasks, runs, capability):
    """At most how many model calls the runs need, without provider repeats.

    The open loop calls the model at most once per step of its budget plus the operator questions, and the
    closed loop once per step of its budget plus one. Both stop at the step budget (DD14, DD21).
    """
    total = 0
    for task_id, approach, _, _ in runs:
        if approach == BASELINE:
            continue
        budget = step_budget(capability, expected_plan(tasks[task_id], capability))
        total += budget + 1
    return total


def run_study(tasks, capability, *, approaches=APPROACHES, conditions=("default",), reps=REPETITIONS,
              log_dir=DEFAULT_LOG_DIR, make_planner=None, info=None, out=print):
    """Run the study and return the manifest, one entry per run.

    make_planner(task, approach, condition) returns the planner of a language model run. Without it, only the
    baseline runs. A ModelAccessError (no key) skips the remaining language model runs with the reason.
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    if make_planner is None:
        approaches = [approach for approach in approaches if approach == BASELINE]
    manifest, skipped = [], None
    for task_id, approach, condition, rep in plan_runs(tasks, approaches, conditions, reps):
        task = tasks[task_id]
        if approach != BASELINE and skipped:
            manifest.append({"order_id": task_id, "approach": approach, "condition": condition, "repetition": rep,
                             "status": "skipped", "reason": skipped, "logs": []})
            continue
        planner = baseline_planner(task) if approach == BASELINE else make_planner(task, approach, condition)
        run_info = {"approach": approach, **({"planner": "baseline"} if approach == BASELINE else (info or {}))}
        try:
            entry = run_one(task, approach, condition, rep, capability=capability, log_dir=log_dir,
                            planner=planner, info=run_info)
        except planner_module.ModelAccessError as error:
            skipped = f"the language model cannot be used: {error}"
            out(f"Skipping the language model runs, {skipped}")
            manifest.append({"order_id": task_id, "approach": approach, "condition": condition, "repetition": rep,
                             "status": "skipped", "reason": skipped, "logs": []})
            continue
        manifest.append(entry)
        out(f"{task_id:<12} {approach:<12} {condition:<8} rep {rep}: {entry['status']}, "
            f"{entry['outcome'] or '-'}" + (f" ({entry['attempts']} attempts)" if entry["attempts"] > 1 else ""))
    # manifest.json, not .jsonl, so "*.jsonl" in the folder matches only run logs (for scripts/evaluate.py).
    path = log_dir / "manifest.json"
    earlier = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    path.write_text(json.dumps(earlier + manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return manifest


def evaluate(manifest, tasks):
    """The measures of the evaluator for the runs of this study (every log, also the attempts after a limit)."""
    logs = [path for entry in manifest for path in entry["logs"]]
    if not logs:
        return None
    return compute_measures(logs, {task_id: evaluator_task(task) for task_id, task in tasks.items()})


# Command line

def main(argv=None, out=print, sleep=time.sleep):
    parser = argparse.ArgumentParser(description="Run every task with the baseline, open loop and closed loop")
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS), help="task file in the format of DD23")
    parser.add_argument("--capability", default=str(DEFAULT_CAPABILITY), help="capability file")
    parser.add_argument("--approaches", nargs="+", choices=("baseline", "open", "closed"),
                        default=["baseline", "open", "closed"], help="which approaches to run")
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=["default"],
                        help="pilot conditions of DD22 for the language model")
    parser.add_argument("--reps", type=int, default=REPETITIONS, help=f"repetitions per run ({REPETITIONS})")
    parser.add_argument("--only", nargs="+", metavar="ORDER_ID", help="run only these tasks")
    parser.add_argument("--log-dir", help="folder for the run logs (study_logs/<date-time> by default)")
    parser.add_argument("--no-llm", action="store_true", help="run the baseline only, no model call")
    parser.add_argument("--local", action="store_true", help="use a local model through Ollama instead of Groq")
    parser.add_argument("--model", help="model ID, by default the one in planner.DEFAULT_SETTINGS")
    parser.add_argument("--delay", type=float, help=f"seconds between model calls ({DELAY} on Groq, 0 local)")
    parser.add_argument("--yes", action="store_true", help="start the language model runs without asking")
    args = parser.parse_args(argv)
    if args.reps < 1:
        raise SystemExit("--reps must be at least 1")

    capability = load_capability(args.capability)
    tasks = load_tasks(args.tasks, capability)
    if args.only:
        unknown = [task_id for task_id in args.only if task_id not in tasks]
        if unknown:
            raise SystemExit(f"Not in the task set: {', '.join(unknown)}")
        tasks = {task_id: tasks[task_id] for task_id in args.only}
    names = {"baseline": BASELINE, "open": OPEN, "closed": CLOSED}
    approaches = [names[name] for name in args.approaches]
    if args.no_llm:
        approaches = [BASELINE]
    runs = plan_runs(tasks, approaches, args.conditions, args.reps)
    calls = model_call_bound(tasks, runs, capability)
    out(f"{len(tasks)} tasks, {len(runs)} runs, at most {calls} model calls (without provider repeats).")

    make_planner, info = None, None
    if any(approach in LLM_APPROACHES for approach in approaches):
        settings = planner_module.settings_for(args.local, args.model)
        if not args.yes:
            out(f"The language model runs use the free-tier limit of {planner_module.provider_name(settings)}. "
                "Run again with --yes to start them, or with --no-llm for the baseline only.")
            return []
        delay = args.delay if args.delay is not None else (0 if args.local else DELAY)
        make_planner = llm_planner_factory(settings, delay, sleep)
        info = {"planner": "llm", "model": settings["model"], "provider": settings["provider"],
                "prompt_version": planner_module.PROMPT_VERSION,
                "settings": {key: value for key, value in settings.items() if key != "base_url"}}

    log_dir = Path(args.log_dir) if args.log_dir else DEFAULT_LOG_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    manifest = run_study(tasks, capability, approaches=approaches, conditions=args.conditions, reps=args.reps,
                         log_dir=log_dir, make_planner=make_planner, info=info, out=out)
    out(f"Run logs and manifest.json are in {log_dir.resolve()}")
    result = evaluate(manifest, tasks)
    if result:
        out(format_table(result))
    return manifest


__all__ = ["APPROACHES", "CONDITIONS", "ProviderLimit", "REPETITIONS", "baseline_planner", "evaluate",
           "expected_plan", "llm_planner_factory", "main", "model_call_bound", "plan_runs", "run_one",
           "run_study"]
