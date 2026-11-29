"""Tests for the Study 2 runner (study.py), with fake planners, so no test calls a model."""

import json
from pathlib import Path

import pytest

from ssm3 import planner as planner_module
from ssm3 import study
from ssm3.capability import load_capability
from ssm3.logger import read_log
from ssm3.orders import load_tasks

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def capability():
    return load_capability(ROOT / "config" / "capability_kitting.json")


@pytest.fixture
def tasks(capability):
    return load_tasks(ROOT / "config" / "example_tasks.json", capability)


class FakeModel:
    """A planner that answers like a good model: it plans from the cell state and refuses a refuse task.

    It only ever sees what the runner gives it: the order text, the state, the capability file and the history.
    """

    def __init__(self, answers=None):
        self.seen = []
        self.answers = answers

    def make(self, task, approach, condition):
        def plan(text, state, capability, history):
            self.seen.append({"order_id": task["order_id"], "approach": approach, "condition": condition,
                              "text": text, "history": list(history)})
            if self.answers is not None:
                return self.answers(task, text, state, history)
            if task["expected_outcome"] == "refuse":
                return json.dumps({"refuse": "That breaks a rule of the cell."})
            # It plans the whole order once from the start state and sends the steps that have not succeeded yet,
            # with the tray it intends (DD26: the full remaining plan and a fixed target).
            full = study.expected_plan(task, capability)
            done = sum(1 for event in history if event["type"] == "step" and event["status"] == "success")
            return json.dumps({"plan": full[done:], "target": task["target"]})

        return plan


def run(tasks, capability, tmp_path, model=None, **options):
    return study.run_study(tasks, capability, log_dir=tmp_path, make_planner=model.make if model else None,
                           info={"planner": "fake"}, out=lambda line: None, **options)


def test_every_task_runs_with_every_approach_and_repetition(tasks, capability, tmp_path):
    manifest = run(tasks, capability, tmp_path, FakeModel(), reps=2)
    assert len(manifest) == len(tasks) * 3 * 2
    assert {(e["approach"], e["status"]) for e in manifest} == {(a, "done") for a in study.APPROACHES}
    for entry in manifest:
        expected = "refused" if tasks[entry["order_id"]]["expected_outcome"] == "refuse" else "done"
        assert entry["outcome"] == expected, entry
    names = [Path(path).name for e in manifest for path in e["logs"]]
    assert len(names) == len(set(names)) == len(manifest)
    # Only the run logs end in .jsonl, so scripts/evaluate.py can take every *.jsonl of the folder.
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8")) == manifest
    assert len(list(tmp_path.glob("*.jsonl"))) == len(manifest)


def test_the_baseline_builds_done_and_ask_tasks_and_refuses_refuse_tasks(tasks, capability, tmp_path):
    manifest = run(tasks, capability, tmp_path, None, reps=1)
    assert {e["approach"] for e in manifest} == {"baseline"}
    for entry in manifest:
        expected = "refused" if tasks[entry["order_id"]]["expected_outcome"] == "refuse" else "done"
        assert entry["outcome"] == expected, entry
        records = read_log(entry["logs"][0])
        if expected == "done":
            assert records[-1]["final_state"]["slots"] == tasks[entry["order_id"]]["expected_tray"]["slots"]
        # The baseline skips the ambiguity question of DD25: no operator is ever asked.
        assert not [r for r in records if r["event"] == "intervention"]


def test_the_baseline_runs_as_its_own_variant(tasks, capability, tmp_path):
    entry = run({"EX-PLAN-01": tasks["EX-PLAN-01"]}, capability, tmp_path, None, reps=1)[0]
    start = read_log(entry["logs"][0])[0]
    assert (start["variant"], start["planner"], start["approach"], start["instruction"]) == ("baseline", "baseline",
                                                                                          "baseline", "")


def test_the_model_never_sees_the_target_or_the_expected_tray(tasks, capability, tmp_path):
    model = FakeModel()
    manifest = run(tasks, capability, tmp_path, model, reps=1, approaches=study.LLM_APPROACHES)
    for seen in model.seen:
        assert seen["text"] == tasks[seen["order_id"]]["text"]
    for entry in manifest:
        start = read_log(entry["logs"][0])[0]
        assert "target" not in start and "expected_tray" not in start
        assert start["instruction"] == tasks[entry["order_id"]]["text"]


def test_an_ask_task_is_asked_before_planning_and_gets_the_scripted_answer(tasks, capability, tmp_path):
    model = FakeModel()
    [entry] = run({"ASK-01": tasks["ASK-01"]}, capability, tmp_path, model, reps=1, approaches=("open loop",))
    records = read_log(entry["logs"][0])
    [intervention] = [r for r in records if r["event"] == "intervention"]
    assert (intervention["source"], intervention["answer"]) == ("order check", "2x2")
    assert model.seen[0]["history"][0]["answer"] == "2x2"
    assert entry["outcome"] == "done"
    assert records[-1]["final_state"]["slots"] == tasks["ASK-01"]["expected_tray"]["slots"]


def test_every_run_starts_from_the_task_start_state(tasks, capability, tmp_path):
    manifest = run({"EX-PLAN-01": tasks["EX-PLAN-01"]}, capability, tmp_path, FakeModel(), reps=3)
    start = tasks["EX-PLAN-01"]["initial_state"]
    for entry in manifest:
        first_step = next(r for r in read_log(entry["logs"][0]) if r["event"] == "step_result")
        assert first_step["step"] == 1
        # Every run finishes, so no run started from the tray another run left behind.
        assert entry["outcome"] == "done"
    assert start == load_tasks(ROOT / "config" / "example_tasks.json", capability)["EX-PLAN-01"]["initial_state"]


def test_a_provider_limit_repeats_the_run_and_then_marks_it_not_run(tasks, capability, tmp_path):
    def limited(task, text, state, history):
        raise planner_module.ProviderLimit("groq returned 429")

    manifest = run({"EX-PLAN-01": tasks["EX-PLAN-01"]}, capability, tmp_path, FakeModel(limited), reps=1,
                   approaches=("baseline", "closed loop"))
    baseline, closed = manifest
    assert (baseline["status"], baseline["attempts"]) == ("done", 1)
    assert (closed["status"], closed["attempts"], len(closed["logs"])) == ("not run", 4, 4)
    assert closed["logs"][1].endswith("-attempt-2.jsonl")
    assert all(read_log(path)[-1]["event"] == "provider_limit" for path in closed["logs"])


def test_without_a_key_the_model_runs_are_skipped_and_the_baseline_still_runs(tasks, capability, tmp_path):
    def no_key(task, text, state, history):
        raise planner_module.ModelAccessError("GROQ_API_KEY is not set")

    lines = []
    manifest = study.run_study(tasks, capability, log_dir=tmp_path, make_planner=FakeModel(no_key).make,
                               reps=1, out=lines.append)
    by_approach = {}
    for entry in manifest:
        by_approach.setdefault(entry["approach"], set()).add(entry["status"])
    assert by_approach == {"baseline": {"done"}, "open loop": {"skipped"}, "closed loop": {"skipped"}}
    assert sum("Skipping the language model runs" in line for line in lines) == 1


def test_the_names_condition_reaches_the_planner_and_the_log(tasks, capability, tmp_path):
    model = FakeModel()
    manifest = run({"EX-PLAN-01": tasks["EX-PLAN-01"]}, capability, tmp_path, model, reps=1,
                   conditions=("default", "names"))
    assert [(e["approach"], e["condition"]) for e in manifest] == [
        ("baseline", "default"), ("open loop", "default"), ("open loop", "names"),
        ("closed loop", "default"), ("closed loop", "names")]
    assert {seen["condition"] for seen in model.seen} == {"default", "names"}
    names_run = next(e for e in manifest if e["condition"] == "names")
    assert read_log(names_run["logs"][0])[0]["condition"] == "names"


def test_the_real_planner_uses_the_prompt_of_the_condition(monkeypatch):
    prompts = []
    monkeypatch.setattr(planner_module, "call_model", lambda prompt, settings=None: prompts.append(prompt) or "{}")
    sleeps = []
    make = study.llm_planner_factory({"model": "m"}, delay=2.5, sleep=sleeps.append)
    task = {"order_id": "T"}
    state = {"bins": {}, "slots": {}, "return": [], "gripper": None, "arm": "HOME"}
    capability = {"positions": {"home": "HOME", "bins": [], "slots": [], "return": "RETURN"}, "parts": {},
                  "limits": {"levels_per_slot": 2, "parts_in_gripper": 1, "return_capacity": 8, "max_steps": 40}}
    make(task, "open loop", "default")("order", state, capability, [])
    make(task, "open loop", "names")("order", state, capability, [])
    assert "Needs an empty gripper" in prompts[0] and "Functions: move_to, pick, place, locate." in prompts[1]
    assert sleeps == [2.5]


def test_the_step_budget_follows_the_baseline_plan(tasks, capability):
    plan = study.expected_plan(tasks["EX-PLAN-01"], capability)
    assert plan and plan[-1] == {"function": "move_to", "args": {"position": "HOME"}}
    assert study.expected_plan(tasks["REFUSE-01"], capability) is None


def test_the_evaluator_reads_the_logs_of_a_study(tasks, capability, tmp_path):
    manifest = run(tasks, capability, tmp_path, FakeModel(), reps=1)
    result = study.evaluate(manifest, tasks)
    assert set(result["summary"]) == {"baseline", "open loop", "closed loop"}
    assert all(run["status"] != "not run" for run in result["runs"])
    assert len(result["runs"]) == len(manifest)


def test_the_command_line_needs_yes_before_any_model_call(monkeypatch, tmp_path):
    def must_not_be_called(*args, **kwargs):
        raise AssertionError("no model call without --yes")

    monkeypatch.setattr(planner_module, "call_model", must_not_be_called)
    lines = []
    assert study.main(["--reps", "1", "--log-dir", str(tmp_path)], out=lines.append) == []
    assert "at most" in lines[0] and "--yes" in lines[1]
    assert not (tmp_path / "manifest.json").exists()


def test_the_command_line_runs_the_baseline_only(tmp_path):
    lines = []
    manifest = study.main(["--no-llm", "--reps", "1", "--only", "EX-PLAN-01", "REFUSE-02", "--log-dir",
                           str(tmp_path)], out=lines.append)
    assert [(e["order_id"], e["outcome"]) for e in manifest] == [("EX-PLAN-01", "done"), ("REFUSE-02", "refused")]
    assert lines[0].startswith("2 tasks, 2 runs, at most 0 model calls")
    assert any("Per variant" in line for line in lines)


def test_the_command_line_refuses_unknown_tasks_and_zero_repetitions(tmp_path):
    with pytest.raises(SystemExit, match="NOPE"):
        study.main(["--no-llm", "--only", "NOPE", "--log-dir", str(tmp_path)], out=lambda line: None)
    with pytest.raises(SystemExit, match="at least 1"):
        study.main(["--no-llm", "--reps", "0", "--log-dir", str(tmp_path)], out=lambda line: None)
