"""Tests for the coarse function library of the pilot (DD12, DD22).

In the coarse library pick and place move the arm themselves, so a plan has no move_to and ARM_NOT_THERE falls
away. Every other check stays. The fine library stays the default, and its tests elsewhere are unchanged.
No test calls a language model.
"""

import json
from pathlib import Path

import pytest

from ssm3 import functions, study
from ssm3 import planner as planner_module
from ssm3.capability import load_capability
from ssm3.cell import SimulatedCell
from ssm3.checker import check
from ssm3.console import ScriptedOperator
from ssm3.logger import RunLog, read_log
from ssm3.orchestrator import run_order
from ssm3.orders import load_tasks, planner_order
from ssm3.robodk_program import robot_calls

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def letters():
    return load_capability(ROOT / "config" / "capability_letters.json")


@pytest.fixture
def bricks():
    return load_capability(ROOT / "config" / "capability_kitting.json")


@pytest.fixture
def letter_tasks(letters):
    return load_tasks(ROOT / "config" / "task_set_letters_dev.json", letters)


def coarse(plan):
    """The plan of the coarse library: the same plan without its move_to steps, so also without the move home."""
    return [step for step in plan if step["function"] != "move_to"]


def ring(letter_tasks, letters):
    """L-01, spell RING, with its start state and the fine and coarse baseline plans."""
    task = letter_tasks["L-01"]
    fine = study.expected_plan(task, letters)
    return task, fine, coarse(fine)


def cell_of(task, letters):
    return SimulatedCell(letters, study.start_state(task))


def replan(task, state, capability, library):
    """What a good model sends: the full remaining plan from the current state, as the baseline would plan it.

    A held tile first goes to its place in the target, because the baseline only plans from an empty gripper. A
    move_to to where the arm already is, is left out. The coarse library gets the plan without move_to.
    """
    arm, first = state["arm"], []
    if state["gripper"] is not None:
        slot = next(slot for slot, parts in task["target"].items() if state["gripper"] in parts)
        first = [{"function": "move_to", "args": {"position": slot}},
                 {"function": "place", "args": {"part": state["gripper"], "slot": slot, "level": "base"}}]
        cell = SimulatedCell(capability, state)
        for step in first:
            functions.run_step(cell, step["function"], step["args"])
        state = cell.state()
    plan = first + json.loads(study.baseline_planner(task)(None, state, capability, []))["plan"]
    if plan and plan[0] == {"function": "move_to", "args": {"position": arm}}:
        plan = plan[1:]
    return coarse(plan) if library == "coarse" else plan


# The functions

def test_a_coarse_pick_and_place_move_the_arm_themselves(letter_tasks, letters):
    task = letter_tasks["L-01"]
    cell = cell_of(task, letters)
    assert cell.state()["arm"] == "HOME"
    picked = functions.pick(cell, "LETTER_R", "TRAY_4", library="coarse")
    assert picked.status == "success" and picked.state["arm"] == "TRAY_4" and picked.state["gripper"] == "LETTER_R"
    placed = functions.place(cell, "LETTER_R", "KIT_1", "base", library="coarse")
    assert placed.status == "success" and placed.state["arm"] == "KIT_1"
    assert placed.state["slots"]["KIT_1"] == ["LETTER_R"] and placed.state["gripper"] is None


def test_the_fine_library_still_needs_the_arm_at_the_position(letter_tasks, letters):
    cell = cell_of(letter_tasks["L-01"], letters)
    before = cell.state()
    result = functions.pick(cell, "LETTER_R", "TRAY_4")
    assert result.status == "blocked" and "not at TRAY_4" in result.message
    assert cell.state() == before


def test_a_blocked_coarse_call_changes_nothing_not_even_the_arm(letter_tasks, letters):
    cell = cell_of(letter_tasks["L-01"], letters)
    functions.pick(cell, "LETTER_R", "TRAY_4", library="coarse")
    before = cell.state()
    full = functions.pick(cell, "LETTER_S", "TRAY_1", library="coarse")
    assert full.status == "blocked" and "already holds" in full.message
    occupied = functions.place(cell, "LETTER_R", "TRAY_1", "base", library="coarse")
    assert occupied.status == "blocked"
    assert cell.state() == before and cell.state()["arm"] == "TRAY_4"


def test_a_failed_coarse_pick_leaves_the_arm_at_the_source_and_the_tile_in_place(letter_tasks, letters):
    cell = cell_of(letter_tasks["L-01"], letters)
    cell.inject_failure("pick_failure")
    result = functions.pick(cell, "LETTER_R", "TRAY_4", library="coarse")
    assert result.status == "failed"
    assert result.state["arm"] == "TRAY_4" and result.state["gripper"] is None
    assert result.state["slots"]["TRAY_4"] == ["LETTER_R"]


def test_run_step_refuses_a_function_that_is_not_in_a_plan(letter_tasks, letters):
    with pytest.raises(ValueError, match="not a function of a plan"):
        functions.run_step(cell_of(letter_tasks["L-01"], letters), "ask_operator", {"question": "?"})


# The checker

def test_a_coarse_plan_reaches_the_target_and_the_same_plan_fails_in_the_fine_library(letter_tasks, letters):
    task, fine, plan = ring(letter_tasks, letters)
    state = study.start_state(task)
    assert (len(fine), len(plan)) == (17, 8)
    assert check(plan, state, letters, target=task["target"], library="coarse")["verdict"] == "run"
    assert check(fine, state, letters, target=task["target"])["verdict"] == "run"
    wrong = check(plan, state, letters, target=task["target"])
    assert (wrong["verdict"], wrong["step"], wrong["code"]) == ("reject", 1, "ARM_NOT_THERE")


def test_a_coarse_plan_with_move_to_gets_unknown_function_and_says_why(letter_tasks, letters):
    task, fine, _ = ring(letter_tasks, letters)
    verdict = check(fine, study.start_state(task), letters, target=task["target"], library="coarse")
    assert (verdict["verdict"], verdict["step"], verdict["code"]) == ("reject", 1, "UNKNOWN_FUNCTION")
    assert "pick and place move the arm themselves" in verdict["reason"]


@pytest.mark.parametrize("plan, protected, code", [
    ([{"function": "pick", "args": {"part": "LETTER_R", "source": "TRAY_4"}},
      {"function": "place", "args": {"part": "LETTER_R", "slot": "TRAY_1", "level": "base"}}], (), "SLOT_OCCUPIED"),
    ([{"function": "pick", "args": {"part": "LETTER_R", "source": "TRAY_4"}},
      {"function": "pick", "args": {"part": "LETTER_S", "source": "TRAY_1"}}], (), "GRIPPER_FULL"),
    ([{"function": "pick", "args": {"part": "LETTER_R", "source": "TRAY_1"}}], (), "PART_MISSING"),
    ([{"function": "pick", "args": {"part": "LETTER_R", "source": "TRAY_9"}}], (), "UNKNOWN_POSITION"),
    ([{"function": "pick", "args": {"part": "LETTER_Z", "source": "TRAY_1"}}], (), "UNKNOWN_PART"),
    ([{"function": "pick", "args": {"part": "LETTER_R", "source": "TRAY_4"}},
      {"function": "place", "args": {"part": "LETTER_R", "slot": "KIT_1", "level": "base"}}], ("KIT_1",),
     "PROTECTED_SLOT"),
    ([{"function": "pick", "args": {"part": "LETTER_R", "source": "TRAY_4"}},
      {"function": "place", "args": {"part": "LETTER_R", "slot": "KIT_1", "level": "top"}}], (), "BAD_LEVEL"),
    ([{"function": "place", "args": {"part": "LETTER_R", "slot": "KIT_1", "level": "base"}}], (), "PART_MISSING"),
])
def test_every_other_check_stays_in_the_coarse_library(letter_tasks, letters, plan, protected, code):
    verdict = check(plan, study.start_state(letter_tasks["L-01"]), letters, protected, library="coarse")
    assert (verdict["verdict"], verdict["code"]) == ("reject", code)


def test_the_checker_refuses_an_unknown_library(letter_tasks, letters):
    with pytest.raises(ValueError, match="unknown library"):
        check([], study.start_state(letter_tasks["L-01"]), letters, library="medium")


# The prompt

def test_the_coarse_prompt_lists_no_move_to_and_shows_a_pick_as_its_example(letter_tasks, letters):
    task = letter_tasks["L-01"]
    prompt = planner_module.build_prompt(task["text"], study.start_state(task), letters, library="coarse")
    assert "move_to" not in prompt
    assert "- pick(part, source): moves the arm to the source and takes a part from a slot." in prompt
    assert "- place(part, slot, level): moves the arm to the slot and puts the held part on a free slot." in prompt
    assert '{"function": "pick", "args": {"part": "PART_ID", "source": "TRAY_2"}}' in prompt
    assert "the arm at the source" not in prompt and "the arm at the slot" not in prompt


# The prompt of S2-P4 as develop built it before the coarse library (commit 9fd49bc), stored in tests/prompts_S2-P4.
# Review of #34: comparing the branch with itself could not catch a later change of the default prompt.
SNAPSHOT_HISTORY = [
    {"type": "answer", "question": "Which letter?", "answer": "R"},
    {"type": "reject", "step": 2, "code": "ARM_NOT_THERE", "reason": "The arm is at HOME, not at TRAY_4"},
    {"type": "step", "step": 1, "function": "move_to", "args": {"position": "TRAY_4"}, "status": "success",
     "message": "The arm is at TRAY_4"},
]


@pytest.mark.parametrize("name, cell, task_file, order_id, history, detail", [
    ("letters_L-01_full", "letters", "task_set_letters_dev.json", "L-01", None, "full"),
    ("letters_L-01_names", "letters", "task_set_letters_dev.json", "L-01", None, "names"),
    ("letters_L-01_history", "letters", "task_set_letters_dev.json", "L-01", SNAPSHOT_HISTORY, "full"),
    ("bricks_EX-PLAN-01_full", "bricks", "example_tasks.json", "EX-PLAN-01", None, "full"),
    ("bricks_EX-PLAN-01_names", "bricks", "example_tasks.json", "EX-PLAN-01", None, "names"),
])
def test_the_default_prompt_is_still_the_stored_s2_p4_prompt(request, name, cell, task_file, order_id, history,
                                                             detail):
    capability = request.getfixturevalue(cell)
    task = load_tasks(ROOT / "config" / task_file, capability)[order_id]
    stored = (ROOT / "tests" / "prompts_S2-P4" / f"{name}.txt").read_text(encoding="utf-8")
    assert planner_module.PROMPT_VERSION == "S2-P4"
    for library in ({}, {"library": "fine"}):
        built = planner_module.build_prompt(task["text"], task["initial_state"], capability, history, detail,
                                            **library)
        assert built == stored


def test_the_coarse_prompt_of_the_brick_cell_and_with_names_only(bricks):
    state = {"bins": {}, "slots": {slot: [] for slot in bricks["positions"]["slots"]}, "return": [],
             "gripper": None, "arm": "HOME"}
    state["bins"] = {name: [] for name in bricks["positions"]["bins"]}
    prompt = planner_module.build_prompt("Fill the tray.", state, bricks, library="coarse")
    assert "move_to" not in prompt and "moves the arm to the source and takes a part from a bin" in prompt
    names = planner_module.build_prompt("Fill the tray.", state, bricks, function_detail="names", library="coarse")
    assert "Functions: pick, place, locate." in names and "move_to" not in names


def test_the_prompt_builder_refuses_an_unknown_library(letter_tasks, letters):
    with pytest.raises(ValueError, match="library"):
        planner_module.build_prompt("x", study.start_state(letter_tasks["L-01"]), letters, library="medium")


# The orchestrator

def coarse_model(task):
    """A fake closed-loop planner for the coarse library that plans again from the current state after every step."""

    def plan(text, state, capability, history):
        return json.dumps({"plan": replan(task, state, capability, "coarse"), "target": task["target"]})

    return plan


def run_ring(letter_tasks, letters, **options):
    task, fine, plan = ring(letter_tasks, letters)
    log = RunLog("coarse-ring")
    summary = run_order(planner_order(task), "closed loop", planner=coarse_model(task),
                        cell=cell_of(task, letters), operator=ScriptedOperator(), log=log, expected_plan=fine,
                        library="coarse", **options)
    return summary, log


def test_the_closed_loop_finishes_ring_with_the_coarse_library_in_eight_steps(letter_tasks, letters):
    summary, log = run_ring(letter_tasks, letters)
    assert (summary["outcome"], summary["steps_run"], summary["planner_calls"]) == ("done", 8, 9)
    assert summary["final_state"]["slots"] == letter_tasks["L-01"]["target"]
    start = log.of_kind("run_start")[0]
    assert start["library"] == "coarse" and start["step_budget"] == 34


def test_a_fine_run_logs_no_library(letter_tasks, letters):
    task, fine, _ = ring(letter_tasks, letters)
    log = RunLog("fine-ring")
    run_order({**planner_order(task), "target": task["target"]}, "baseline",
              planner=lambda *args: json.dumps({"plan": fine}), cell=cell_of(task, letters),
              operator=ScriptedOperator(), log=log, expected_plan=fine)
    assert "library" not in log.of_kind("run_start")[0]


def test_the_drop_fault_goes_off_before_a_place_in_the_coarse_library(letter_tasks, letters):
    summary, log = run_ring(letter_tasks, letters, faults=("drop_part",))
    injected = [record for record in log.of_kind("feedback") if record["kind"] == "injected failure"]
    assert [(record["step"], record["failure"]) for record in injected] == [(2, "drop_part")]
    assert injected[0]["state"]["slots"]["TRAY_4"] == ["LETTER_R"]
    second = log.of_kind("step_result")[1]
    assert (second["function"], second["status"]) == ("place", "blocked")
    assert summary["outcome"] == "done" and summary["final_state"]["slots"] == letter_tasks["L-01"]["target"]


def test_the_orchestrator_refuses_an_unknown_library(letter_tasks, letters):
    task = letter_tasks["L-01"]
    with pytest.raises(ValueError, match="unknown library"):
        run_order(planner_order(task), "closed loop", planner=None, cell=cell_of(task, letters),
                  operator=ScriptedOperator(), log=RunLog("x"), library="medium")


# The study runner

class CoarseFakeModel:
    """Plans like a good model in the condition it is made for: the baseline plan, without move_to for coarse."""

    def __init__(self, tasks, capability):
        self.tasks, self.capability = tasks, capability

    def make(self, order, approach, condition):
        task = self.tasks[order["order_id"]]

        def plan(text, state, capability, history):
            steps = replan(task, state, capability, study.CONDITION_LIBRARY[condition])
            return json.dumps({"plan": steps, "target": task["target"]})

        return plan


def test_the_coarse_condition_runs_with_the_closed_loop_only_and_logs_its_own_prompt_version(letter_tasks, letters,
                                                                                             tmp_path):
    tasks = {"L-01": letter_tasks["L-01"]}
    manifest = study.run_study(tasks, letters, conditions=("default", "coarse"), cases=("clean", "pick-failure"),
                               reps=1, log_dir=tmp_path, make_planner=CoarseFakeModel(tasks, letters).make,
                               info={"planner": "fake", "model": "fake"}, out=lambda line: None)
    assert [(e["approach"], e["condition"], e["case"]) for e in manifest] == [
        ("baseline", "default", "clean"), ("baseline", "default", "pick-failure"),
        ("open loop", "default", "clean"), ("open loop", "default", "pick-failure"),
        ("closed loop", "default", "clean"), ("closed loop", "default", "pick-failure"),
        ("closed loop", "coarse", "clean"), ("closed loop", "coarse", "pick-failure")]
    runs = {(e["approach"], e["condition"], e["case"]): e for e in manifest}
    # The baseline and the open loop do not replan, so they stop at the failed pick (DD16). Every other run finishes.
    assert runs.pop(("baseline", "default", "pick-failure"))["outcome"] == "stopped"
    assert runs.pop(("open loop", "default", "pick-failure"))["outcome"] == "stopped"
    assert all(e["outcome"] == "done" for e in runs.values())
    clean, failure = runs[("closed loop", "coarse", "clean")], runs[("closed loop", "coarse", "pick-failure")]
    assert (clean["steps_run"], failure["steps_run"]) == (8, 9)
    assert Path(clean["logs"][0]).parent == tmp_path / "clean-coarse"
    start = read_log(clean["logs"][0])[0]
    assert (start["condition"], start["library"]) == ("coarse", "coarse")
    assert start["prompt_version"] == f"{planner_module.PROMPT_VERSION}+coarse"
    # The coarse condition keeps the budget of the default (agreed 10 December 2026), so only the library changes.
    default_start = read_log(runs[("closed loop", "default", "clean")]["logs"][0])[0]
    assert start["step_budget"] == default_start["step_budget"] == 34
    results = study.evaluate(manifest, tasks, letters)
    assert set(results) == {"clean", "pick-failure", "clean / coarse", "pick-failure / coarse"}
    assert set(results["clean / coarse"]["summary"]) == {"closed loop"}


def test_the_planner_factory_builds_the_coarse_prompt_for_the_coarse_condition(letter_tasks, letters, monkeypatch):
    prompts = []
    monkeypatch.setattr(planner_module, "call_model", lambda prompt, settings=None: prompts.append(prompt) or "{}")
    make = study.llm_planner_factory({}, delay=0)
    task = letter_tasks["L-01"]
    for condition in ("default", "coarse"):
        make(planner_order(task), "closed loop", condition)(task["text"], study.start_state(task), letters, [])
    default, coarse_prompt = prompts
    assert "move_to" in default and "move_to" not in coarse_prompt


def test_the_coarse_condition_has_the_same_model_call_bound_as_the_default(letter_tasks, letters):
    # Review of #34: the coarse condition keeps the step budget of the default, so also its bound on model calls.
    bounds = {condition: study.model_call_bound(letter_tasks, study.plan_runs(letter_tasks, (study.CLOSED,),
                                                                                (condition,), 1), letters)
              for condition in ("default", "coarse")}
    # Twice the baseline plan of the nine tasks it can build (149 steps), and max_steps 60 for the three refuse tasks.
    assert bounds == {"default": 2 * 149 + 3 * 60, "coarse": 2 * 149 + 3 * 60}


def test_a_coarse_study_resumes_and_refuses_a_resume_with_other_conditions(letter_tasks, letters, tmp_path):
    # Review of #34: a pilot with the coarse condition spans several days of the free-tier limit (PR 33).
    tasks = {"L-01": letter_tasks["L-01"]}
    limited = {"on": True}

    def make(order, approach, condition):
        good = CoarseFakeModel(tasks, letters).make(order, approach, condition)

        def plan(*args):
            if limited["on"] and condition == "coarse":
                raise planner_module.ProviderLimit("429")
            return good(*args)

        return plan

    def study_run(conditions=("default", "coarse"), resume=False):
        return study.run_study(tasks, letters, approaches=(study.CLOSED,), conditions=conditions, reps=1,
                               log_dir=tmp_path, make_planner=make, info={"planner": "fake", "model": "fake"},
                               out=lambda line: None, resume=resume)

    first = study_run()
    assert [(e["condition"], e["status"]) for e in first] == [("default", "done"), ("coarse", "not run")]
    record = json.loads((tmp_path / "study.json").read_text(encoding="utf-8"))
    assert record["prompt_versions"]["coarse"] == f"{planner_module.PROMPT_VERSION}+coarse"
    with pytest.raises(ValueError, match="prompt_versions"):
        study_run(conditions=("default",), resume=True)
    limited["on"] = False
    default, coarse_run = study_run(resume=True)
    assert default == first[0]
    assert (coarse_run["status"], coarse_run["outcome"], coarse_run["steps_run"]) == ("done", "done", 8)
    assert read_log(coarse_run["logs"][-1])[0]["library"] == "coarse"


# RoboDK

def test_a_coarse_plan_becomes_the_same_robodk_program_without_the_comment_lines(letter_tasks, letters):
    _, fine, plan = ring(letter_tasks, letters)
    assert robot_calls(plan) == [line for line in robot_calls(fine) if line[0] != "#"]
