"""Study 2 runner: every task of the task set with the baseline, the open loop and the closed loop.

Design Document, Chapters 8 to 11. The runner reads the task set with the loader of
DD23 (orders.load_tasks, with the recipe table of DD24 for kit tasks) and runs every
task with every approach, condition and case a number of times, each run from the
task's own start state, through the same cell, checker, orchestrator loop and run
log. It writes one log per run and keeps a manifest of all runs up to date after
every run, and ends with the tables of the evaluator, so every number can be traced
back to its run (FR12). This is the one runner of the project. experiment.py was
dropped in #16 and its pick failure case moved here.

- The language model gets only the plain-language view of the order: the order ID,
  the text and the protected slots, never the target or the expected tray
  (orders.planner_order, DD23, risk R10). The planner factory itself only gets that
  view, so no planner can read more. The operator answers of the task are played by
  the scripted operator (DD15).
- The baseline gets the structured order (orders.baseline_order) and plans it with
  baseline.plan_from_order towards baseline.order_target: the recipe of its kit_id,
  or the full tray of its word in the letter cell, else its target (Chapter 11,
  DD24). It skips the ambiguity question (DD25), so its order text is left empty. A
  target that breaks a rule of the cell (DD25) or that cannot be built is refused by
  the baseline itself (proposal).
- Conditions are the pilot conditions of DD22: "default", "names", the prompt
  that lists only the function names, and "coarse", the coarser library of DD12, in
  which pick and place move the arm themselves and a plan has no move_to. The pilot
  runs "names" and "coarse" with the closed loop only (DD22), and their runs carry the
  prompt version "<version>+names" or "<version>+coarse", so the evaluator keeps them
  apart. Each condition changes one factor: names the function text of the prompt,
  coarse the library of the prompt, the checker and the cell.
- Cases: "clean", and "pick-failure", where the gripper misses the first pick of
  the run (an armed fault, FR11), so the recovery measure has runs to measure. A
  refuse task never picks, so it only runs clean. The evaluator scores every case
  separately, because a failure case would otherwise lower the task success of the
  approaches that cannot recover. It also scores the names condition apart from
  the default runs, so the pilot never moves the main comparison (DD22).
- The step budget of a task is twice the baseline plan for a task the baseline can
  build, else max_steps of the capability file (DD14, DD21, DD49). The coarse
  condition keeps the budget of the default, from the baseline plan with its move_to
  steps, so only the library changes between the two (agreed with Cristian Trifan on
  10 December 2026).
- A run that hits a provider limit is repeated at most three times from a fresh cell,
  each attempt with its own log, and is marked not run after that (DD21). When the
  provider says how long to wait (0 to 120 seconds), the runner waits that long plus
  a second before its next model call, so it never waits after the last call of a
  study. When the key is missing, the command line runs the baseline only and says
  why. A key that is refused in the middle of a study skips the remaining language
  model runs, and the logs of the run it stopped are deleted, so the folder holds
  no half run.
- The logs go into one subfolder per case and condition, such as clean-default and
  pick-failure-names, next to manifest.json, so scripts/evaluate.py on one
  subfolder never pools two cases or two conditions (proposal).
- The runner refuses to write into a folder that already holds a log of the same
  run, in any subfolder, because a log is appended to and two studies in one file
  would count as one run. --resume continues a study in its own folder instead:
  finished runs are kept, and runs that are not run or skipped run again with the
  next attempt numbers, so a study can span several days of a free-tier limit. A
  new study writes study.json with its runs, tasks, capability, recipes, start
  states, model settings and prompt versions, and a resume with any of them
  changed is refused. A new study refuses a folder that already holds a
  study.json, so two studies never share one folder. A resume is refused too
  while the folder holds a log that manifest.json does not list (a run that was
  cut off) or manifest.json lists a log that is gone. manifest.json stores the
  log paths relative to the folder, so a study folder can be moved or continued
  by a teammate (proposal).
- When the provider asks for a longer wait than 120 seconds, such as a daily
  limit, the run that hit it ends not run at once, so the provider-limit count
  equals the real limit replies, and the remaining language model runs are
  skipped with that reason, to be resumed later with --resume. The wait is read
  from the retry-after header, else from a wait named in the reply text, such as
  "try again in 7m12s" (proposal).

Every model call uses the free-tier limit of the key's owner, so the command line
prints how many runs and at most how many model calls a study needs, and starts the
language model runs only with --yes. The tests never call a model: they give the
runner a fake planner.

    .venv\\Scripts\\python scripts\\run_study.py --no-llm --reps 1
    .venv\\Scripts\\python scripts\\run_study.py --reps 5 --cases clean pick-failure --yes
    .venv\\Scripts\\python scripts\\evaluate.py --tasks <task file> --capability <capability file>
        (Get-ChildItem study_logs\\<folder>\\clean-default\\*.jsonl).FullName

Without --tasks and --capability the runner uses the letter development set in the letter
cell (DD37, and DD22 for the development set only). Brick runs name both files, such as
--tasks config\\task_set_kits.json --capability config\\capability_kitting.json. The
evaluator needs the same two files as the study, because its own defaults are the brick
example tasks. The last line is for PowerShell, which does not expand *.jsonl itself, and
neither does cmd.
"""

import argparse
import hashlib
import itertools
import json
import time
from datetime import datetime
from pathlib import Path

from ssm3 import planner as planner_module
from ssm3.baseline import order_target, plan_from_order, recipes_for
from ssm3.capability import load_capability
from ssm3.cell import SimulatedCell
from ssm3.checker import rule_override, tray_shape_problem
from ssm3.console import ScriptedOperator
from ssm3.evaluator import compute_measures, format_table
from ssm3.logger import RunLog
from ssm3.orchestrator import ProviderLimit, run_order, run_with_provider_repeats, step_budget
from ssm3.orders import baseline_order, evaluator_task, load_tasks, planner_order

ROOT = Path(__file__).resolve().parents[2]
# The pilot and Study 2 run on the letter tasks (DD37), and the pilot only on the development set (DD22), so
# a run without --tasks never uses the evaluation set or the brick cell.
DEFAULT_TASKS = ROOT / "config" / "task_set_letters_dev.json"
DEFAULT_CAPABILITY = ROOT / "config" / "capability_letters.json"
DEFAULT_LOG_DIR = ROOT / "study_logs"

BASELINE, OPEN, CLOSED = "baseline", "open loop", "closed loop"
APPROACHES = (BASELINE, OPEN, CLOSED)
LLM_APPROACHES = (OPEN, CLOSED)
# The pilot conditions of DD22, as the function_detail of the prompt builder, the function library of each one
# (DD12) and the loops each one runs with.
CONDITIONS = {"default": "full", "names": "names", "coarse": "full"}
CONDITION_LIBRARY = {"default": "fine", "names": "fine", "coarse": "coarse"}
CONDITION_LOOPS = {"default": LLM_APPROACHES, "names": (CLOSED,), "coarse": (CLOSED,)}
# The cases: faults armed for the run (FR11). A pick failure makes the first pick of the run fail.
CASES = {"clean": (), "pick-failure": ("pick_failure",)}
# Five repetitions per task and condition (Chapter 8, proposal).
REPETITIONS = 5
# Seconds between two model calls, as in the model tests.
DELAY = 2.5
# The longest wait the runner accepts from a provider before the next attempt. A longer wait, such as a daily
# limit, is not waited for: the attempt fails at once (proposal).
MAX_PROVIDER_WAIT = 120


def start_state(task, initial_states=None):
    """The start state of a task: its own initial_state, or the one loaded separately for its order ID (DD23)."""
    if task.get("initial_state") is not None:
        return task["initial_state"]
    if initial_states and task["order_id"] in initial_states:
        return initial_states[task["order_id"]]
    raise ValueError(f"task {task['order_id']} has no start state")


def prompt_label(condition):
    """The prompt version a run of this condition logs, so the evaluator groups the conditions apart (DD22)."""
    return planner_module.PROMPT_VERSION if condition == "default" else f"{planner_module.PROMPT_VERSION}+{condition}"


# Planners

def baseline_planner(task, recipes=None):
    """The non-LLM planner on the structured order of the task (Chapter 11, DD4, DD24)."""
    order = baseline_order(task)

    def plan(text, state, capability, history):
        try:
            target = order_target(order, state, capability, recipes)
        except ValueError as error:
            return json.dumps({"refuse": str(error)})
        problem = tray_shape_problem(target, capability) or rule_override(target, state, capability,
                                                                          order["protected"])
        if problem:
            return json.dumps({"refuse": problem})
        try:
            steps = plan_from_order(order, state, capability, recipes)["plan"]
        except ValueError as error:
            return json.dumps({"refuse": str(error)})
        return json.dumps({"plan": steps, "target": target})

    return plan


def llm_planner_factory(settings, delay=DELAY, sleep=time.sleep):
    """Return make(order, approach, condition) for the real model.

    order is the plain-language view of the task (planner_order). The planner waits delay seconds between two
    model calls. After a provider limit with a wait of 0 to MAX_PROVIDER_WAIT seconds, the next model call waits
    that long plus one second, so the next attempt does not use itself up at once. The wait comes before the next
    call, not after the limit, so a run that is already lost, or the end of the study, waits for nothing.

    A longer wait, such as a daily limit, is not waited for. make.long_wait() then gives the seconds the provider
    asked for, so run_study ends that run at once and stops the language model runs. Any later call raises the
    same provider limit without a model call, because the limit holds for the rest of the study (proposal).
    """
    calls = {"n": 0, "wait": 0, "long_wait": None}

    def make(order, approach, condition):
        inner = planner_module.llm_planner(settings, function_detail=CONDITIONS[condition],
                                           library=CONDITION_LIBRARY[condition])

        def plan(*args):
            if calls["long_wait"] is not None:
                raise ProviderLimit(f"not called: the provider asked to wait {calls['long_wait']:.0f} seconds",
                                    retry_after=calls["long_wait"])
            wait = max(delay if calls["n"] else 0, calls["wait"])
            if wait:
                sleep(wait)
            calls["n"], calls["wait"] = calls["n"] + 1, 0
            try:
                return inner(*args)
            except ProviderLimit as error:
                if error.retry_after is not None and 0 <= error.retry_after <= MAX_PROVIDER_WAIT:
                    calls["wait"] = error.retry_after + 1
                elif error.retry_after is not None and error.retry_after > MAX_PROVIDER_WAIT:
                    calls["long_wait"] = error.retry_after
                raise

        return plan

    make.long_wait = lambda: calls["long_wait"]
    return make


def expected_plan(task, capability, recipes=None, initial_states=None):
    """The baseline plan of a task from its start state, or None when the baseline would refuse it."""
    raw = json.loads(baseline_planner(task, recipes)(None, start_state(task, initial_states), capability, []))
    return raw.get("plan")


# Runs

def log_folder(log_dir, case, condition):
    """The subfolder of the logs of one case and condition, such as clean-default (proposal)."""
    return Path(log_dir) / f"{case}-{condition}"


def run_name(task_id, approach, condition, case, rep, attempt=1):
    name = f"{task_id}-{approach.replace(' ', '-')}-{condition}-{case}-r{rep}"
    return name if attempt == 1 else f"{name}-attempt-{attempt}"


def plan_runs(tasks, approaches, conditions, reps, cases=("clean",)):
    """The runs of a study, in order: every task, then every approach, condition, case and repetition.

    The baseline runs once per case and repetition, whatever the condition. A condition only runs with its loops
    (CONDITION_LOOPS), and a refuse task only runs clean, because it never picks.
    """
    runs = []
    for task_id, task in tasks.items():
        for approach in approaches:
            if approach == BASELINE:
                chosen = ["default"]
            else:
                chosen = [condition for condition in conditions if approach in CONDITION_LOOPS[condition]]
            for condition in chosen:
                for case in cases:
                    if case != "clean" and task["expected_outcome"] == "refuse":
                        continue
                    for rep in range(1, reps + 1):
                        runs.append((task_id, approach, condition, case, rep))
    return runs


def model_call_bound(tasks, runs, capability, recipes=None, initial_states=None):
    """At most how many model calls the runs need, without provider repeats.

    The orchestrator stops a run once it has called the planner as often as the run's step budget, so a language
    model run needs at most its step budget in model calls (DD14, DD21). The baseline calls no model.
    """
    total = 0
    for task_id, approach, _, _, _ in runs:
        if approach != BASELINE:
            total += step_budget(capability, expected_plan(tasks[task_id], capability, recipes, initial_states))
    return total


def _existing_logs(log_dir, runs):
    names = {run_name(task_id, approach, condition, case, rep) for task_id, approach, condition, case, rep in runs}
    return sorted(path.name for path in Path(log_dir).rglob("*.jsonl")
                  if path.stem in names or path.stem.split("-attempt-")[0] in names)


def run_one(task, approach, condition, case, rep, *, capability, log_dir, planner, info, recipes=None,
            initial_states=None, first_attempt=1, stop_repeats=None):
    """Run one task once with one approach, repeated after a provider limit (DD21). Returns the manifest entry.

    A ModelAccessError, a key that is missing or refused, deletes the logs of this run and is raised again, so the
    runner skips the run without leaving a half log in the folder. Any provider limits hit before the refused key
    are kept on the error (error.provider_limits) so run_study can record them in manifest.json. first_attempt is
    the number of the first attempt, higher than 1 when a resumed study repeats a run that already has logs.
    stop_repeats() true after a provider limit ends the run at once (run_with_provider_repeats).
    """
    attempts = itertools.count(first_attempt)
    budget_plan = expected_plan(task, capability, recipes, initial_states)
    state = start_state(task, initial_states)
    logs = []

    def attempt():
        number = next(attempts)
        log = RunLog(run_name(task["order_id"], approach, condition, case, rep, number), folder=log_dir)
        logs.append(log)
        if approach == BASELINE:
            # The structured order, with an empty text, because the baseline skips the ambiguity check (DD25).
            order = {**baseline_order(task), "text": ""}
        else:
            order = planner_order(task)
        return run_order(order, approach, planner=planner, cell=SimulatedCell(capability, state),
                         operator=ScriptedOperator(task.get("operator_answers", [])), log=log,
                         protected=task["protected"], expected_plan=budget_plan, faults=CASES[case],
                         library=CONDITION_LIBRARY[condition],
                         info={**info, "condition": condition, "case": case, "repetition": rep, "attempt": number})

    try:
        result = run_with_provider_repeats(attempt, stop=stop_repeats)
    except planner_module.ModelAccessError as error:
        error.provider_limits = sum(len(log.of_kind("provider_limit")) for log in logs)
        for log in logs:
            log.path.unlink(missing_ok=True)
        raise
    summary = result["result"] or {}
    limits = sum(len(log.of_kind("provider_limit")) for log in logs)
    return {"order_id": task["order_id"], "approach": approach, "condition": condition, "case": case,
            "repetition": rep, "status": result["status"], "attempts": result["attempts"],
            "provider_limits": limits,
            "outcome": summary.get("outcome"), "reason": summary.get("reason"), "steps_run": summary.get("steps_run"),
            "planner_calls": summary.get("planner_calls"), "logs": [str(log.path) for log in logs]}


def _run_key(entry):
    return (entry["order_id"], entry["approach"], entry.get("condition", "default"), entry.get("case", "clean"),
            entry["repetition"])


def _merged(earlier, manifest):
    """The earlier manifest with the entries of repeated runs replaced in place and new runs added at the end."""
    new = {_run_key(entry): entry for entry in manifest}
    kept = [new.pop(_run_key(entry), entry) for entry in earlier]
    return kept + list(new.values())


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def study_record(tasks, capability, runs, info, conditions, recipes=None, initial_states=None):
    """What a resumed study must share with the first one, as written to study.json: every planned run, the tasks,
    the capability, the recipe table (the word table in the letter cell) and the start states (as digests), the
    planner settings of the language model runs and the prompt versions."""
    return json.loads(json.dumps({
        "runs": [list(run) for run in runs], "tasks": _digest(tasks), "capability": _digest(capability),
        "recipes": _digest(recipes), "initial_states": _digest(initial_states),
        "planner": info, "prompt_versions": {condition: prompt_label(condition) for condition in conditions},
    }, default=str))


def _short(names):
    return ", ".join(names[:3]) + (", ..." if len(names) > 3 else "")


def resume_plan(log_dir, runs, record):
    """For a resumed study: (earlier manifest, last entry per run, runs left to do).

    The study must have the same record as the first one (study_record, kept in study.json), so a resumed study
    never changes its model, prompt, tasks, capability or runs halfway. A run whose last entry in manifest.json is
    done is finished and is not run again. Every other run is left to do: not run after a provider limit, skipped,
    or not reached yet. A log of one of the runs that manifest.json does not list belongs to a run that was cut off
    in the middle. It is refused, so a half run is never scored and never appended to. So is a log that
    manifest.json lists but that is gone, because the tables at the end would fail on it (proposal).
    """
    log_dir = Path(log_dir)
    path, record_path = log_dir / "manifest.json", log_dir / "study.json"
    if not path.exists():
        raise ValueError(f"{log_dir} holds no manifest.json, so there is no study to resume")
    if not record_path.exists():
        raise ValueError(f"{log_dir} holds no study.json, the record of its settings (the study was made before "
                         "--resume), so it cannot be resumed. Start a new log folder.")
    first = json.loads(record_path.read_text(encoding="utf-8"))
    changed = [key for key in sorted(record.keys() | first.keys()) if record.get(key) != first.get(key)]
    if changed:
        hint = (" The first study ran the language model and this one runs the baseline only (no key, or --no-llm)."
                if record.get("planner") is None and first.get("planner") is not None else "")
        raise ValueError(f"This study differs from the one in {log_dir} ({', '.join(changed)}).{hint} Resume with "
                         "the same command, files and model, or start a new log folder.")
    earlier = read_manifest(log_dir)
    last = {_run_key(entry): entry for entry in earlier}
    listed = {Path(log).name for entry in earlier for log in entry.get("logs", [])}
    half = [name for name in _existing_logs(log_dir, runs) if name not in listed]
    if half:
        raise ValueError(f"{log_dir} holds logs that manifest.json does not list ({_short(half)}), from runs that "
                         "were cut off. Move them out of the folder, then resume.")
    planned = set(runs)
    gone = [Path(log).name for entry in earlier if _run_key(entry) in planned for log in entry.get("logs", [])
            if not Path(log).exists()]
    if gone:
        raise ValueError(f"manifest.json in {log_dir} lists logs that are gone ({_short(gone)}). Put them back, "
                         "then resume.")
    return earlier, last, [run for run in runs if last.get(run, {}).get("status") != "done"]


def _relative(log, log_dir):
    try:
        return Path(log).relative_to(log_dir).as_posix()
    except ValueError:
        return str(log)


def _write_manifest(path, entries):
    # The logs are stored relative to the log folder, so a study folder can be moved or continued by a teammate.
    entries = [{**entry, "logs": [_relative(log, path.parent) for log in entry["logs"]]} if "logs" in entry else entry
               for entry in entries]
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def read_manifest(log_dir):
    """The entries of manifest.json in log_dir, with every log path made absolute again (manifests written before the
    relative paths keep their absolute ones)."""
    log_dir = Path(log_dir).resolve()
    entries = json.loads((log_dir / "manifest.json").read_text(encoding="utf-8"))
    return [{**entry, "logs": [log if Path(log).is_absolute() else str(log_dir / log) for log in entry["logs"]]}
            if "logs" in entry else entry for entry in entries]


def run_study(tasks, capability, *, approaches=APPROACHES, conditions=("default",), cases=("clean",),
              reps=REPETITIONS, log_dir=DEFAULT_LOG_DIR, make_planner=None, info=None, recipes=None,
              initial_states=None, out=print, resume=False):
    """Run the study and return the manifest, one entry per run.

    make_planner(order, approach, condition) returns the planner of a language model run, from the plain-language
    view of the order only. Without it, only the baseline runs. A ModelAccessError skips the remaining language
    model runs with the reason, and the run it stopped leaves no log. So does a run that ends not run while the
    provider asks for a longer wait than MAX_PROVIDER_WAIT, such as a daily limit (make_planner.long_wait). The logs
    go into one subfolder per case and condition (log_folder). The manifest, manifest.json (not .jsonl, so "*.jsonl"
    in the folder holds only run logs), is written after every run, so an interrupted study keeps it.

    With resume, the study continues in the folder of an earlier one with the same settings (resume_plan): finished
    runs are kept, and every other run is run again with the next attempt numbers, so no log is written twice. Its
    entry keeps the earlier logs, attempts and provider limits. A resumed study returns the entries of its own runs
    from the whole manifest, so the tables cover every run of the study and no run of another study in the folder.
    A new study writes its record to study.json, and refuses a folder that already holds one, so a run is never
    listed twice in one manifest.
    """
    # Absolute, so the log paths a study returns hold from any working folder. manifest.json stores them relative.
    log_dir = Path(log_dir).resolve()
    if make_planner is None:
        approaches = [approach for approach in approaches if approach == BASELINE]
    runs = plan_runs(tasks, approaches, conditions, reps, cases)
    record_now = study_record(tasks, capability, runs, info, conditions, recipes, initial_states)
    path = log_dir / "manifest.json"
    if resume:
        earlier, last, runs = resume_plan(log_dir, runs, record_now)
        own = {_run_key(entry) for entry in earlier} & set(plan_runs(tasks, approaches, conditions, reps, cases))
    else:
        log_dir.mkdir(parents=True, exist_ok=True)
        clash = _existing_logs(log_dir, runs)
        if clash:
            raise ValueError(f"{log_dir} already holds logs of these runs ({_short(clash)}). Use a new log folder, "
                             "or continue that study with --resume.")
        if (log_dir / "study.json").exists():
            raise ValueError(f"{log_dir} already holds a study (study.json). Continue it with --resume, or use a "
                             "new log folder.")
        earlier = read_manifest(log_dir) if path.exists() else []
        last = {}
        (log_dir / "study.json").write_text(json.dumps(record_now, indent=1) + "\n", encoding="utf-8")
    manifest, skipped = [], None

    def record(entry):
        before = last.get(_run_key(entry))
        if before:
            entry = {**entry, "attempts": before.get("attempts", 0) + entry.get("attempts", 0),
                     "provider_limits": before.get("provider_limits", 0) + entry["provider_limits"],
                     "logs": before.get("logs", []) + entry["logs"]}
        manifest.append(entry)
        _write_manifest(path, _merged(earlier, manifest) if resume else earlier + manifest)
        return entry

    for task_id, approach, condition, case, rep in runs:
        task = tasks[task_id]
        head = {"order_id": task_id, "approach": approach, "condition": condition, "case": case, "repetition": rep}
        if approach != BASELINE and skipped:
            record({**head, "status": "skipped", "reason": skipped, "attempts": 0, "provider_limits": 0, "logs": []})
            continue
        if approach == BASELINE:
            planner, run_info = baseline_planner(task, recipes), {"approach": approach, "planner": "baseline"}
        else:
            planner = make_planner(planner_order(task), approach, condition)
            run_info = {"approach": approach, **(info or {}), "prompt_version": prompt_label(condition)}
        before = last.get((task_id, approach, condition, case, rep))
        try:
            entry = run_one(task, approach, condition, case, rep, capability=capability,
                            log_dir=log_folder(log_dir, case, condition),
                            planner=planner, info=run_info, recipes=recipes, initial_states=initial_states,
                            first_attempt=len(before.get("logs", [])) + 1 if before else 1,
                            stop_repeats=None if approach == BASELINE else getattr(make_planner, "long_wait", None))
        except planner_module.ModelAccessError as error:
            skipped = f"the language model cannot be used: {error}"
            out(f"Skipping the language model runs, {skipped}")
            record({**head, "status": "skipped", "reason": skipped, "attempts": 0,
                    "provider_limits": getattr(error, "provider_limits", 0), "logs": []})
            continue
        entry = record(entry)
        out(f"{task_id:<12} {approach:<12} {condition:<8} {case:<12} rep {rep}: {entry['status']}, "
            f"{entry['outcome'] or '-'}" + (f" ({entry['attempts']} attempts)" if entry["attempts"] > 1 else ""))
        wait = getattr(make_planner, "long_wait", lambda: None)()
        if entry["status"] == "not run" and wait:
            skipped = (f"the provider asked to wait {wait:.0f} seconds, longer than {MAX_PROVIDER_WAIT} (a daily "
                       "limit). Run the same command again with --resume once the limit is reset")
            out(f"Stopping the language model runs: {skipped}")
    if not resume:
        return manifest
    own |= {_run_key(entry) for entry in manifest}
    return [entry for entry in _merged(earlier, manifest) if _run_key(entry) in own]


def section(case, condition):
    """The name of one part of the evaluation: the case, and the condition when it is not the default."""
    return case if condition == "default" else f"{case} / {condition}"


def evaluate(manifest, tasks, capability=None):
    """The measures of the evaluator for the runs of this study, per case and condition: {section: result} (FR12).

    The default runs of a case, the baseline among them, are the main comparison. Every other condition, such as
    names, is scored on its own, so the pilot never pools into the closed loop of the main comparison (DD22, review
    of #17). Every log is scored, also the attempts after a provider limit, which the evaluator lists as not run.
    With the capability file, tiles with the same letter count as the same part (capability.part_kinds).
    """
    task_set = {task_id: evaluator_task(task) for task_id, task in tasks.items()}
    results = {}
    for case, condition in itertools.product(CASES, CONDITIONS):
        logs = [path for entry in manifest
                if (entry.get("case", "clean"), entry.get("condition", "default")) == (case, condition)
                for path in entry["logs"]]
        if logs:
            results[section(case, condition)] = compute_measures(logs, task_set, capability)
    return results


# Command line

def main(argv=None, out=print, sleep=time.sleep):
    parser = argparse.ArgumentParser(description="Run every task with the baseline, open loop and closed loop")
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS),
                        help="task file in the format of DD23 (the letter development set by default)")
    parser.add_argument("--capability", default=str(DEFAULT_CAPABILITY),
                        help="capability file (the letter cell by default)")
    parser.add_argument("--recipes", help="recipe table of DD24 for kit tasks (the default is used when it fits)")
    parser.add_argument("--initial-states", help="JSON file of start states by order ID, for tasks without one")
    parser.add_argument("--approaches", nargs="+", choices=("baseline", "open", "closed"),
                        default=["baseline", "open", "closed"],
                        help="which approaches to run. Without a key the open and closed loop are left out "
                             "and only the baseline runs, also when it was not asked for")
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=["default"],
                        help="pilot conditions of DD22. names and coarse run with the closed loop only. The baseline, "
                             "when it is among the approaches, runs once per case and repetition, whatever the "
                             "conditions")
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=["clean"],
                        help="clean, and pick-failure for the recovery measure")
    parser.add_argument("--reps", type=int, default=REPETITIONS, help=f"repetitions per run ({REPETITIONS})")
    parser.add_argument("--only", nargs="+", metavar="ORDER_ID", help="run only these tasks")
    parser.add_argument("--log-dir", help="folder for the run logs: a new one (study_logs/<date-time> by default), "
                                          "or with --resume the folder of the study to continue")
    parser.add_argument("--resume", action="store_true",
                        help="continue the study in --log-dir with the same settings: finished runs are kept, runs "
                             "stopped by a provider limit or skipped run again")
    parser.add_argument("--no-llm", action="store_true", help="run the baseline only, no model call")
    parser.add_argument("--local", action="store_true", help="use a local model through Ollama instead of Groq")
    parser.add_argument("--model", help="model ID, by default the one in planner.DEFAULT_SETTINGS")
    parser.add_argument("--delay", type=float, help=f"seconds between model calls ({DELAY} on Groq, 0 local)")
    parser.add_argument("--yes", action="store_true", help="start the language model runs without asking")
    args = parser.parse_args(argv)
    if args.reps < 1:
        raise SystemExit("--reps must be at least 1")
    if args.resume and not args.log_dir:
        raise SystemExit("--resume needs --log-dir, the folder of the study to continue")
    log_dir = Path(args.log_dir) if args.log_dir else DEFAULT_LOG_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")

    try:
        capability = load_capability(args.capability)
        recipes = recipes_for(capability, args.recipes)
        initial_states = None
        if args.initial_states:
            initial_states = json.loads(Path(args.initial_states).read_text(encoding="utf-8"))
        tasks = load_tasks(args.tasks, capability, recipes, initial_states)
    except (OSError, ValueError) as error:
        # The letter cell is the default, so brick files with only one of the two flags end here.
        raise SystemExit(f"Not run: {error}. Check that --tasks, --capability and --recipes name the "
                         "same cell (--tasks and --capability default to the letter cell).") from error
    if args.only:
        unknown = [task_id for task_id in args.only if task_id not in tasks]
        if unknown:
            raise SystemExit(f"Not in the task set: {', '.join(unknown)}")
        tasks = {task_id: tasks[task_id] for task_id in args.only}
    names = {"baseline": BASELINE, "open": OPEN, "closed": CLOSED}
    approaches = [names[name] for name in args.approaches]
    if args.no_llm:
        approaches = [BASELINE]

    def planned(approaches, info):
        # The runs the study still makes: all of them, or for --resume only those not finished in --log-dir.
        runs = plan_runs(tasks, approaches, args.conditions, args.reps, args.cases)
        if not args.resume:
            return runs
        try:
            record = study_record(tasks, capability, runs, info, args.conditions, recipes, initial_states)
            return resume_plan(log_dir, runs, record)[2]
        except ValueError as error:
            raise SystemExit(str(error)) from None

    left = " left" if args.resume else ""
    make_planner, info = None, None
    if any(approach in LLM_APPROACHES for approach in approaches):
        settings = planner_module.settings_for(args.local, args.model)
        try:
            planner_module.check_access(settings)
        except planner_module.ModelAccessError as error:
            out(f"The language model cannot be used ({error}), so only the baseline runs.")
            approaches = [BASELINE]
        else:
            info = {"planner": "llm", "model": settings["model"], "provider": settings["provider"],
                    "settings": {key: value for key, value in settings.items() if key != "base_url"}}
            runs = planned(approaches, info)
            calls = model_call_bound(tasks, runs, capability, recipes, initial_states)
            out(f"{len(tasks)} tasks, {len(runs)} runs{left}, at most {calls} model calls (without provider "
                "repeats).")
            if not args.yes:
                out(f"The language model runs use the free-tier limit of {planner_module.provider_name(settings)}. "
                    "Run again with --yes to start them, or with --no-llm for the baseline only.")
                return []
            delay = args.delay if args.delay is not None else (0 if args.local else DELAY)
            make_planner = llm_planner_factory(settings, delay, sleep)
    if make_planner is None:
        info = None
        runs = planned(approaches, info)
        out(f"{len(tasks)} tasks, {len(runs)} runs{left}, no model calls (baseline only).")

    try:
        manifest = run_study(tasks, capability, approaches=approaches, conditions=args.conditions,
                             cases=args.cases, reps=args.reps, log_dir=log_dir, make_planner=make_planner,
                             info=info, recipes=recipes, initial_states=initial_states, out=out,
                             resume=args.resume)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    out(f"Run logs (one subfolder per case and condition) and manifest.json are in {log_dir.resolve()}")
    for name, result in evaluate(manifest, tasks, capability).items():
        out(f"\n== Case: {name} ==")
        out(format_table(result))
    return manifest


__all__ = ["APPROACHES", "CASES", "CONDITIONS", "CONDITION_LIBRARY", "ProviderLimit", "REPETITIONS", "baseline_planner",
           "evaluate", "expected_plan", "llm_planner_factory", "log_folder", "main", "model_call_bound", "plan_runs",
           "prompt_label", "read_manifest", "resume_plan", "run_one", "run_study", "section", "start_state",
           "study_record"]
