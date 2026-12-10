"""Tests for the Study 2 runner (study.py), with fake planners, so no test calls a model."""

import json
from pathlib import Path

import pytest

from ssm3 import planner as planner_module
from ssm3 import study
from ssm3.baseline import load_recipes
from ssm3.capability import load_capability
from ssm3.logger import read_log
from ssm3.orders import load_tasks

ROOT = Path(__file__).resolve().parent.parent
# The command line runs the letter development set by default (DD37), so the brick tests name their files.
BRICKS = ["--tasks", str(ROOT / "config" / "example_tasks.json"),
          "--capability", str(ROOT / "config" / "capability_kitting.json")]


@pytest.fixture
def capability():
    return load_capability(ROOT / "config" / "capability_kitting.json")


@pytest.fixture
def tasks(capability):
    return load_tasks(ROOT / "config" / "example_tasks.json", capability)


@pytest.fixture
def recipes(capability):
    return load_recipes(ROOT / "config" / "recipe_table.json", capability)


class FakeModel:
    """A planner that answers like a good model.

    The runner only gives the factory the plain-language view of the order (planner_order), so the fake looks the
    task up by its order ID, which a real model cannot do. It plans the whole order once from the start state and
    sends the steps that have not succeeded yet, with a fixed target (DD26), and it refuses a refuse task.
    """

    def __init__(self, tasks, capability, answers=None, recipes=None):
        self.tasks, self.capability, self.answers, self.recipes = tasks, capability, answers, recipes
        self.seen, self.orders = [], []

    def make(self, order, approach, condition):
        self.orders.append(order)
        task = self.tasks[order["order_id"]]

        def plan(text, state, capability, history):
            self.seen.append({"order_id": task["order_id"], "approach": approach, "condition": condition,
                              "text": text, "history": list(history)})
            if self.answers is not None:
                return self.answers(task, text, state, history)
            if task["expected_outcome"] == "refuse":
                return json.dumps({"refuse": "That breaks a rule of the cell."})
            full = study.expected_plan(task, self.capability, self.recipes)
            done = sum(1 for event in history if event["type"] == "step" and event["status"] == "success")
            return json.dumps({"plan": full[done:], "target": task["target"]})

        return plan


def run(tasks, capability, tmp_path, model=None, **options):
    return study.run_study(tasks, capability, log_dir=tmp_path, make_planner=model.make if model else None,
                           info={"planner": "fake", "model": "fake"}, out=lambda line: None, **options)


# The runs of a study

def test_every_task_runs_with_every_approach_and_repetition(tasks, capability, tmp_path):
    manifest = run(tasks, capability, tmp_path, FakeModel(tasks, capability), reps=2)
    assert len(manifest) == len(tasks) * 3 * 2
    assert {(e["approach"], e["status"]) for e in manifest} == {(a, "done") for a in study.APPROACHES}
    for entry in manifest:
        expected = "refused" if tasks[entry["order_id"]]["expected_outcome"] == "refuse" else "done"
        assert entry["outcome"] == expected, entry
    names = [Path(path).name for e in manifest for path in e["logs"]]
    assert len(names) == len(set(names)) == len(manifest)
    # Only the run logs end in .jsonl, so scripts/evaluate.py can take every *.jsonl of a subfolder.
    assert study.read_manifest(tmp_path) == manifest
    assert len(list(tmp_path.rglob("*.jsonl"))) == len(manifest)


def test_the_logs_go_into_one_subfolder_per_case_and_condition(tasks, capability, tmp_path):
    # Review of #17: scripts/evaluate.py on the whole folder pooled the cases.
    manifest = run({"EX-PLAN-01": tasks["EX-PLAN-01"]}, capability, tmp_path, FakeModel(tasks, capability), reps=1,
                   conditions=("default", "names"), cases=("clean", "pick-failure"))
    folders = {Path(path).parent.name for entry in manifest for path in entry["logs"]}
    assert folders == {"clean-default", "clean-names", "pick-failure-default", "pick-failure-names"}
    for entry in manifest:
        assert all(Path(path).parent == tmp_path / f"{entry['case']}-{entry['condition']}" for path in entry["logs"])
    assert list(tmp_path.glob("*.jsonl")) == [] and (tmp_path / "manifest.json").exists()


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
    model = FakeModel(tasks, capability)
    manifest = run(tasks, capability, tmp_path, model, reps=1, approaches=study.LLM_APPROACHES)
    # The planner factory itself only gets the plain-language view (R10 by construction).
    assert all(set(order) == {"order_id", "text", "protected"} for order in model.orders)
    for seen in model.seen:
        assert seen["text"] == tasks[seen["order_id"]]["text"]
    for entry in manifest:
        start = read_log(entry["logs"][0])[0]
        assert "target" not in start and "expected_tray" not in start
        assert start["instruction"] == tasks[entry["order_id"]]["text"]


def test_an_ask_task_is_asked_before_planning_and_gets_the_scripted_answer(tasks, capability, tmp_path):
    model = FakeModel(tasks, capability)
    [entry] = run({"ASK-01": tasks["ASK-01"]}, capability, tmp_path, model, reps=1, approaches=("open loop",))
    records = read_log(entry["logs"][0])
    [intervention] = [r for r in records if r["event"] == "intervention"]
    assert (intervention["source"], intervention["answer"]) == ("order check", "2x2")
    assert model.seen[0]["history"][0]["answer"] == "2x2"
    assert entry["outcome"] == "done"
    assert records[-1]["final_state"]["slots"] == tasks["ASK-01"]["expected_tray"]["slots"]


def test_every_run_starts_from_the_task_start_state(tasks, capability, tmp_path):
    manifest = run({"EX-PLAN-01": tasks["EX-PLAN-01"]}, capability, tmp_path, FakeModel(tasks, capability), reps=3)
    for entry in manifest:
        first_step = next(r for r in read_log(entry["logs"][0]) if r["event"] == "step_result")
        assert first_step["step"] == 1
        # Every run finishes, so no run started from the tray another run left behind.
        assert entry["outcome"] == "done"


def test_start_states_can_come_from_a_separate_file(tasks, capability, tmp_path):
    task = {key: value for key, value in tasks["EX-PLAN-01"].items() if key != "initial_state"}
    states = {"EX-PLAN-01": tasks["EX-PLAN-01"]["initial_state"]}
    [entry] = run({"EX-PLAN-01": task}, capability, tmp_path, None, reps=1, initial_states=states)
    assert entry["outcome"] == "done"
    with pytest.raises(ValueError, match="no start state"):
        study.start_state(task)


# Kit tasks (DD24)

def test_kit_tasks_are_planned_with_the_recipe_table(capability, recipes, tmp_path):
    kits = load_tasks(ROOT / "config" / "task_set_kits.json", capability, recipes)
    model = FakeModel(kits, capability, recipes=recipes)
    manifest = run(kits, capability, tmp_path, model, reps=1, recipes=recipes)
    assert {(e["approach"], e["outcome"]) for e in manifest} == {(a, "done") for a in study.APPROACHES}
    for entry in manifest:
        final = read_log(entry["logs"][0])[-1]["final_state"]["slots"]
        assert final == kits[entry["order_id"]]["expected_tray"]["slots"], entry["order_id"]


# Conditions and cases (DD22, FR11)

def test_the_names_condition_runs_with_the_closed_loop_only_and_logs_its_own_prompt_version(tasks, capability,
                                                                                            tmp_path):
    model = FakeModel(tasks, capability)
    manifest = run({"EX-PLAN-01": tasks["EX-PLAN-01"]}, capability, tmp_path, model, reps=1,
                   conditions=("default", "names"))
    assert [(e["approach"], e["condition"]) for e in manifest] == [
        ("baseline", "default"), ("open loop", "default"), ("closed loop", "default"), ("closed loop", "names")]
    names_run = next(e for e in manifest if e["condition"] == "names")
    start = read_log(names_run["logs"][0])[0]
    assert (start["condition"], start["prompt_version"]) == ("names", f"{planner_module.PROMPT_VERSION}+names")


def test_the_evaluator_keeps_the_two_conditions_apart(tasks, capability, tmp_path):
    # Review of #17: the names runs pooled first into the condition table, then into the closed loop of the summary.
    manifest = run({"EX-PLAN-01": tasks["EX-PLAN-01"]}, capability, tmp_path, FakeModel(tasks, capability),
                   reps=2, conditions=("default", "names"))
    results = study.evaluate(manifest, tasks)
    assert set(results) == {"clean", "clean / names"}
    summary = results["clean"]["summary"]
    assert summary["closed loop"]["runs"] == summary["open loop"]["runs"] == summary["baseline"]["runs"] == 2
    assert not any(label.endswith("+names") for label in results["clean"]["conditions"])
    assert set(results["clean / names"]["summary"]) == {"closed loop"}
    [label] = results["clean / names"]["conditions"]
    assert label.endswith("+names")


def test_the_pick_failure_case_makes_the_first_pick_fail_and_the_closed_loop_recover(tasks, capability, tmp_path):
    manifest = run({key: tasks[key] for key in ("EX-PLAN-01", "REFUSE-01")}, capability, tmp_path,
                   FakeModel(tasks, capability), reps=1, cases=("clean", "pick-failure"))
    cases = {(e["order_id"], e["approach"], e["case"]): e for e in manifest}
    # A refuse task never picks, so it only runs clean.
    assert ("REFUSE-01", "closed loop", "pick-failure") not in cases
    failed = cases[("EX-PLAN-01", "closed loop", "pick-failure")]
    records = read_log(failed["logs"][0])
    assert any(r["event"] == "feedback" and r.get("failure") == "pick_failure" for r in records)
    assert failed["outcome"] == "done"
    assert cases[("EX-PLAN-01", "open loop", "pick-failure")]["outcome"] == "stopped"
    results = study.evaluate(manifest, tasks)
    assert set(results) == {"clean", "pick-failure"}
    assert all(run["had_failure"] for run in results["pick-failure"]["runs"])


# Provider limits, keys and folders (DD21)

def test_a_provider_limit_repeats_the_run_and_then_marks_it_not_run(tasks, capability, tmp_path):
    def limited(task, text, state, history):
        raise planner_module.ProviderLimit("groq returned 429")

    manifest = run({"EX-PLAN-01": tasks["EX-PLAN-01"]}, capability, tmp_path,
                   FakeModel(tasks, capability, limited), reps=1, approaches=("baseline", "closed loop"))
    baseline, closed = manifest
    assert (baseline["status"], baseline["attempts"]) == ("done", 1)
    assert (closed["status"], closed["attempts"], len(closed["logs"])) == ("not run", 4, 4)
    assert closed["logs"][1].endswith("-attempt-2.jsonl")
    assert all(read_log(path)[-1]["event"] == "provider_limit" for path in closed["logs"])


def test_the_real_planner_waits_as_long_as_the_provider_asks(monkeypatch):
    # Review of #17: without the wait, a per-minute limit used up all four attempts in seconds.
    waits = iter([30, None, 3600])

    def limited(prompt, settings=None):
        raise planner_module.ProviderLimit("429", retry_after=next(waits))

    monkeypatch.setattr(planner_module, "call_model", limited)
    sleeps = []
    plan = study.llm_planner_factory({"model": "m"}, delay=0, sleep=sleeps.append)({"order_id": "T"}, "open loop",
                                                                                  "default")
    state = {"bins": {}, "slots": {}, "return": [], "gripper": None, "arm": "HOME"}
    capability = {"positions": {"home": "HOME", "bins": [], "slots": [], "return": "RETURN"}, "parts": {},
                  "limits": {"levels_per_slot": 2, "parts_in_gripper": 1, "return_capacity": 8, "max_steps": 40}}
    for _ in range(3):
        with pytest.raises(planner_module.ProviderLimit):
            plan("order", state, capability, [])
    # 30 seconds asked: wait 31. No wait given: no wait. An hour (a daily limit): not waited for.
    assert sleeps == [31]


def test_the_provider_wait_comes_before_the_next_call_and_only_when_it_makes_sense(monkeypatch):
    # Review of #17: no wait after the last attempt of a run, and a negative wait never reaches sleep.
    answers = iter([planner_module.ProviderLimit("429", retry_after=wait) for wait in (-5, 0, 10)])

    def limited(prompt, settings=None):
        raise next(answers)

    monkeypatch.setattr(planner_module, "call_model", limited)
    sleeps = []
    plan = study.llm_planner_factory({"model": "m"}, delay=2, sleep=sleeps.append)({"order_id": "T"}, "open loop",
                                                                                  "default")
    state = {"bins": {}, "slots": {}, "return": [], "gripper": None, "arm": "HOME"}
    capability = {"positions": {"home": "HOME", "bins": [], "slots": [], "return": "RETURN"}, "parts": {},
                  "limits": {"levels_per_slot": 2, "parts_in_gripper": 1, "return_capacity": 8, "max_steps": 40}}
    for _ in range(3):
        with pytest.raises(planner_module.ProviderLimit):
            plan("order", state, capability, [])
    # First call: no wait. After -5: only the delay. After 0: one second is less than the delay, so the delay.
    # The 10 seconds after the last call are not waited, because no call follows.
    assert sleeps == [2, 2]


def test_a_negative_provider_wait_is_never_waited_also_without_a_delay(monkeypatch):
    # Review of #21: -0.5 plus the extra second would be a wait of half a second. With delay 0 only the guard
    # keeps it away from sleep (a wait below -1 already ends below 0).
    answers = iter([planner_module.ProviderLimit("429", retry_after=wait) for wait in (-0.5, None)])

    def limited(prompt, settings=None):
        raise next(answers)

    monkeypatch.setattr(planner_module, "call_model", limited)
    sleeps = []
    plan = study.llm_planner_factory({"model": "m"}, delay=0, sleep=sleeps.append)({"order_id": "T"}, "open loop",
                                                                                  "default")
    state = {"bins": {}, "slots": {}, "return": [], "gripper": None, "arm": "HOME"}
    capability = {"positions": {"home": "HOME", "bins": [], "slots": [], "return": "RETURN"}, "parts": {},
                  "limits": {"levels_per_slot": 2, "parts_in_gripper": 1, "return_capacity": 8, "max_steps": 40}}
    for _ in range(2):
        with pytest.raises(planner_module.ProviderLimit):
            plan("order", state, capability, [])
    assert sleeps == []


def test_without_a_key_the_model_runs_are_skipped_and_the_baseline_still_runs(tasks, capability, tmp_path):
    def no_key(task, text, state, history):
        raise planner_module.ModelAccessError("GROQ_API_KEY is not set")

    lines = []
    manifest = study.run_study(tasks, capability, log_dir=tmp_path, make_planner=FakeModel(tasks, capability,
                                                                                          no_key).make,
                               reps=1, out=lines.append)
    by_approach = {}
    for entry in manifest:
        by_approach.setdefault(entry["approach"], set()).add(entry["status"])
    assert by_approach == {"baseline": {"done"}, "open loop": {"skipped"}, "closed loop": {"skipped"}}
    assert sum("Skipping the language model runs" in line for line in lines) == 1
    # Review of #17: the run the refused key stopped leaves no half log, so the folder holds only baseline logs.
    logs = sorted(path.name for path in tmp_path.rglob("*.jsonl"))
    assert logs == sorted(Path(path).name for entry in manifest for path in entry["logs"])
    assert logs and all("-baseline-" in name for name in logs)


def test_a_not_run_failure_case_stays_not_run_next_to_a_finished_clean_run(tasks, capability, tmp_path):
    # Review of #21: the clean run and the pick-failure run share task, approach and repetition. Scored per case,
    # the pick-failure run stays "not run" and is not turned into "repeated" by the finished clean run.
    model, made = FakeModel(tasks, capability), []

    def make(order, approach, condition):
        made.append(order["order_id"])
        if len(made) == 1:
            return model.make(order, approach, condition)

        def limited(*args):
            raise planner_module.ProviderLimit("429")

        return limited

    manifest = study.run_study({"EX-PLAN-01": tasks["EX-PLAN-01"]}, capability, log_dir=tmp_path, make_planner=make,
                               approaches=("closed loop",), cases=("clean", "pick-failure"), reps=1,
                               out=lambda line: None)
    assert [(entry["case"], entry["status"]) for entry in manifest] == [("clean", "done"), ("pick-failure", "not run")]
    results = study.evaluate(manifest, tasks)
    assert {run["status"] for run in results["clean"]["runs"]} == {"done"}
    statuses = [run["status"] for run in results["pick-failure"]["runs"]]
    assert statuses[-1] == "not run" and set(statuses) <= {"repeated", "not run"}


def test_a_key_refused_after_a_provider_limit_deletes_every_attempt_of_that_run(tasks, capability, tmp_path):
    answers = iter([planner_module.ProviderLimit("429"), planner_module.ProviderLimit("429"),
                    planner_module.ModelAccessError("401 invalid key")])

    def limited_then_refused(task, text, state, history):
        raise next(answers)

    manifest = run({"EX-PLAN-01": tasks["EX-PLAN-01"]}, capability, tmp_path,
                   FakeModel(tasks, capability, limited_then_refused), reps=1,
                   approaches=("open loop", "closed loop"))
    assert [(entry["status"], entry["provider_limits"], entry["logs"]) for entry in manifest] == [
        ("skipped", 2, []),
        ("skipped", 0, []),
    ]
    written = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert [entry["provider_limits"] for entry in written] == [2, 0]
    assert list(tmp_path.rglob("*.jsonl")) == []


def test_a_folder_with_logs_of_the_same_runs_is_refused(tasks, capability, tmp_path):
    # Review of #17: a log is appended to, so a second study in the same folder would merge two runs into one.
    one = {"EX-PLAN-01": tasks["EX-PLAN-01"]}
    run(one, capability, tmp_path, None, reps=1)
    before = sorted(path.name for path in tmp_path.iterdir())
    with pytest.raises(ValueError, match="already holds logs"):
        run(one, capability, tmp_path, None, reps=1)
    assert sorted(path.name for path in tmp_path.iterdir()) == before


def test_a_folder_with_logs_in_the_old_flat_layout_is_refused_too(tasks, capability, tmp_path):
    # Before the subfolders the logs lay in the folder itself. The check still finds them.
    (tmp_path / "EX-PLAN-01-baseline-default-clean-r1.jsonl").write_text("{}" + chr(10), encoding="utf-8")
    with pytest.raises(ValueError, match="already holds logs"):
        run({"EX-PLAN-01": tasks["EX-PLAN-01"]}, capability, tmp_path, None, reps=1)


def test_resume_runs_again_only_what_did_not_finish_and_keeps_every_log(tasks, capability, tmp_path):
    # A pilot under a free-tier daily limit spans several days: day one ends with runs not run, day two resumes.
    one = {"EX-PLAN-01": tasks["EX-PLAN-01"]}

    def limited(task, text, state, history):
        raise planner_module.ProviderLimit("429")

    both = ("baseline", "closed loop")
    run(one, capability, tmp_path, FakeModel(tasks, capability, limited), reps=1, approaches=both)
    first = study.read_manifest(tmp_path)
    model = FakeModel(tasks, capability)
    manifest = run(one, capability, tmp_path, model, reps=1, approaches=both, resume=True)
    baseline, closed = manifest
    assert baseline == first[0]
    assert {seen["approach"] for seen in model.seen} == {"closed loop"}
    assert (closed["status"], closed["outcome"]) == ("done", "done")
    assert (closed["attempts"], closed["provider_limits"]) == (5, 4)
    assert closed["logs"][:4] == first[1]["logs"] and closed["logs"][4].endswith("-attempt-5.jsonl")
    assert study.read_manifest(tmp_path) == manifest
    assert len(list(tmp_path.rglob("*.jsonl"))) == 1 + 5
    results = study.evaluate(manifest, one)["clean"]
    assert [run["status"] for run in results["runs"] if run["variant"] == "closed loop"] == ["repeated"] * 4 + ["done"]
    assert (results["summary"]["closed loop"]["not_run"], results["summary"]["closed loop"]["provider_limits_total"]) \
        == (0, 4)


def test_two_days_of_limits_continue_the_attempt_numbers_and_stay_not_run(tasks, capability, tmp_path):
    one = {"EX-PLAN-01": tasks["EX-PLAN-01"]}

    def limited(task, text, state, history):
        raise planner_module.ProviderLimit("429")

    run(one, capability, tmp_path, FakeModel(tasks, capability, limited), reps=1, approaches=("closed loop",))
    (closed,) = run(one, capability, tmp_path, FakeModel(tasks, capability, limited), reps=1,
                    approaches=("closed loop",), resume=True)
    assert (closed["status"], closed["attempts"], closed["provider_limits"]) == ("not run", 8, 8)
    assert [Path(log).name.split("-attempt-")[-1] for log in closed["logs"][1:]] == [f"{n}.jsonl" for n in range(2, 9)]
    results = study.evaluate([closed], one)["clean"]
    assert [run["status"] for run in results["runs"]] == ["repeated"] * 7 + ["not run"]


def test_resume_after_a_refused_key_carries_the_provider_limits(tasks, capability, tmp_path):
    one = {"EX-PLAN-01": tasks["EX-PLAN-01"]}
    answers = iter([planner_module.ProviderLimit("429"), planner_module.ProviderLimit("429"),
                    planner_module.ModelAccessError("401 invalid key")])

    def limited_then_refused(task, text, state, history):
        raise next(answers)

    day_one = run(one, capability, tmp_path, FakeModel(tasks, capability, limited_then_refused), reps=1,
                  approaches=("closed loop",))
    assert [(e["status"], e["attempts"], e["provider_limits"], e["logs"]) for e in day_one] == [("skipped", 0, 2, [])]
    (closed,) = run(one, capability, tmp_path, FakeModel(tasks, capability), reps=1, approaches=("closed loop",),
                    resume=True)
    assert (closed["status"], closed["attempts"], closed["provider_limits"], len(closed["logs"])) == ("done", 1, 2, 1)
    assert "-attempt-" not in closed["logs"][0]


def test_resume_of_a_finished_study_runs_nothing(tasks, capability, tmp_path):
    one = {"EX-PLAN-01": tasks["EX-PLAN-01"]}
    first = run(one, capability, tmp_path, FakeModel(tasks, capability), reps=1)
    model = FakeModel(tasks, capability)
    assert run(one, capability, tmp_path, model, reps=1, resume=True) == first
    assert model.seen == []


def test_resume_refuses_a_folder_it_cannot_continue_safely(tasks, capability, tmp_path):
    one = {"EX-PLAN-01": tasks["EX-PLAN-01"]}

    def limited(task, text, state, history):
        raise planner_module.ProviderLimit("429")

    def resume():
        run(one, capability, tmp_path, FakeModel(tasks, capability), reps=1, resume=True)

    with pytest.raises(ValueError, match="no manifest.json"):
        resume()
    # resume never creates the folder it refuses.
    assert not (tmp_path / "clean-default").exists()
    run(one, capability, tmp_path, FakeModel(tasks, capability, limited), reps=1)
    with pytest.raises(ValueError, match="with --resume"):
        run(one, capability, tmp_path, FakeModel(tasks, capability), reps=1)
    # A log the manifest does not list: the study was stopped in the middle of that run.
    cut_off = tmp_path / "clean-default" / "EX-PLAN-01-closed-loop-default-clean-r1-attempt-5.jsonl"
    cut_off.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cut off"):
        resume()
    cut_off.unlink()
    record = tmp_path / "study.json"
    kept = record.read_text(encoding="utf-8")
    record.unlink()
    with pytest.raises(ValueError, match="no study.json"):
        resume()
    record.write_text(kept, encoding="utf-8")
    # A log the manifest lists but that is gone would break the tables at the end of the day.
    listed = study.read_manifest(tmp_path)[1]["logs"][1]
    Path(listed).unlink()
    with pytest.raises(ValueError, match="gone"):
        resume()


def test_resume_refuses_another_model_prompt_task_set_or_number_of_runs(tasks, capability, tmp_path, monkeypatch):
    one = {"EX-PLAN-01": tasks["EX-PLAN-01"]}
    info = {"planner": "llm", "model": "A", "provider": "groq"}

    def study_run(tasks=one, info=info, reps=1, resume=True, **options):
        return study.run_study(tasks, capability, log_dir=tmp_path, make_planner=FakeModel(tasks, capability).make,
                               info=info, reps=reps, out=lambda line: None, resume=resume, **options)

    study_run(resume=False)
    with pytest.raises(ValueError, match=r"differs .*\(planner\)"):
        study_run(info={**info, "model": "B"})
    with pytest.raises(ValueError, match=r"\(runs\)"):
        study_run(reps=2)
    with pytest.raises(ValueError, match=r"\(runs, tasks\)"):
        study_run(tasks={**one, "ASK-01": tasks["ASK-01"]})
    with pytest.raises(ValueError, match=r"\(tasks\)"):
        study_run(tasks={"EX-PLAN-01": {**one["EX-PLAN-01"], "text": "Another order text."}})
    monkeypatch.setattr(study, "prompt_label", lambda condition: "S9-P9")
    with pytest.raises(ValueError, match=r"\(prompt_versions\)"):
        study_run()
    monkeypatch.undo()
    with pytest.raises(ValueError, match=r"\(recipes\)"):
        study_run(recipes={"KIT": {}})
    with pytest.raises(ValueError, match=r"\(initial_states\)"):
        study_run(initial_states={"EX-PLAN-01": {}})
    with pytest.raises(ValueError, match="baseline only"):
        study.run_study(one, capability, log_dir=tmp_path, out=lambda line: None, reps=1, resume=True)
    assert len(study_run()) == 3


def test_a_new_study_refuses_a_folder_that_already_holds_one(tasks, capability, tmp_path):
    # Second review: a study whose model runs were all skipped left no log, so a second new study passed the clash
    # check and listed the same run twice in manifest.json, and its logs were scored twice.
    one = {"EX-PLAN-01": tasks["EX-PLAN-01"]}

    def no_key(task, text, state, history):
        raise planner_module.ModelAccessError("401 invalid key")

    run(one, capability, tmp_path, FakeModel(tasks, capability, no_key), reps=1, approaches=("closed loop",))
    with pytest.raises(ValueError, match=r"already holds a study \(study.json\)"):
        run(one, capability, tmp_path, FakeModel(tasks, capability), reps=1, approaches=("closed loop",))
    (closed,) = run(one, capability, tmp_path, FakeModel(tasks, capability), reps=1, approaches=("closed loop",),
                    resume=True)
    assert len(json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))) == 1
    assert (closed["status"], len(closed["logs"])) == ("done", 1)


def test_a_resumed_study_returns_only_its_own_runs(tasks, capability, tmp_path):
    # A folder from before study.json can hold runs of another study in its manifest. They stay on disk but are
    # never scored with the resumed study.
    run({"ASK-01": tasks["ASK-01"]}, capability, tmp_path, None, reps=1)
    (tmp_path / "study.json").unlink()
    one = {"EX-PLAN-01": tasks["EX-PLAN-01"]}
    first = run(one, capability, tmp_path, None, reps=1)
    assert run(one, capability, tmp_path, None, reps=1, resume=True) == first
    assert [e["order_id"] for e in json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))] == [
        "ASK-01", "EX-PLAN-01"]


def test_a_study_started_with_a_relative_folder_resumes_from_another_folder(tasks, capability, tmp_path,
                                                                           monkeypatch):
    one = {"EX-PLAN-01": tasks["EX-PLAN-01"]}
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path)
    first = study.run_study(one, capability, log_dir=Path("logs"), out=lambda line: None, reps=1)
    assert all(Path(log).is_absolute() for entry in first for log in entry["logs"])
    monkeypatch.chdir(tmp_path / "sub")
    assert study.run_study(one, capability, log_dir=Path("../logs"), out=lambda line: None, reps=1,
                           resume=True) == first


def test_a_daily_limit_stops_the_language_model_runs_and_a_resume_finishes_them(tasks, capability, tmp_path,
                                                                               monkeypatch):
    calls = []

    def daily_limit(prompt, settings=None):
        calls.append(prompt)
        raise planner_module.ProviderLimit("429", retry_after=3600)

    monkeypatch.setattr(planner_module, "call_model", daily_limit)
    lines = []
    two = {key: tasks[key] for key in ("EX-PLAN-01", "ASK-01")}
    manifest = study.run_study(two, capability, log_dir=tmp_path, out=lines.append, reps=1,
                               make_planner=study.llm_planner_factory({"model": "m"}, delay=0, sleep=lambda s: None))
    statuses = [(entry["order_id"], entry["approach"], entry["status"]) for entry in manifest]
    assert statuses == [("EX-PLAN-01", "baseline", "done"), ("EX-PLAN-01", "open loop", "not run"),
                        ("EX-PLAN-01", "closed loop", "skipped"), ("ASK-01", "baseline", "done"),
                        ("ASK-01", "open loop", "skipped"), ("ASK-01", "closed loop", "skipped")]
    assert "--resume" in manifest[2]["reason"] and "3600 seconds" in manifest[2]["reason"]
    assert sum("Stopping the language model runs" in line for line in lines) == 1
    # Review of #33: one model call, and the run that hit the limit ends at once, so the provider-limit count
    # equals the real limit replies.
    assert len(calls) == 1 and manifest[1]["attempts"] == manifest[1]["provider_limits"] == 1

    model = FakeModel(tasks, capability)
    resumed = study.run_study(two, capability, log_dir=tmp_path, out=lambda line: None, reps=1,
                              make_planner=model.make, resume=True)
    assert [entry["status"] for entry in resumed] == ["done"] * 6
    assert [resumed[i] for i in (0, 3)] == [manifest[i] for i in (0, 3)]
    assert {seen["approach"] for seen in model.seen} == {"open loop", "closed loop"}
    assert (resumed[1]["attempts"], resumed[2]["attempts"]) == (2, 1)
    assert resumed[1]["logs"][1].endswith("-attempt-2.jsonl")


def test_after_a_daily_limit_the_planner_calls_the_model_no_more(monkeypatch):
    calls = []

    def model(prompt, settings=None):
        calls.append(prompt)
        raise planner_module.ProviderLimit("429", retry_after=3600)

    monkeypatch.setattr(planner_module, "call_model", model)
    sleeps = []
    make = study.llm_planner_factory({"model": "m"}, delay=2, sleep=sleeps.append)
    state = {"bins": {}, "slots": {}, "return": [], "gripper": None, "arm": "HOME"}
    capability = {"positions": {"home": "HOME", "bins": [], "slots": [], "return": "RETURN"}, "parts": {},
                  "limits": {"levels_per_slot": 2, "parts_in_gripper": 1, "return_capacity": 8, "max_steps": 40}}
    assert make.long_wait() is None
    for order_id in ("T", "U"):
        with pytest.raises(planner_module.ProviderLimit) as raised:
            make({"order_id": order_id}, "open loop", "default")("order", state, capability, [])
        assert raised.value.retry_after == 3600
    assert (len(calls), sleeps, make.long_wait()) == (1, [], 3600)


def test_read_manifest_keeps_the_absolute_paths_of_an_older_manifest(tmp_path):
    old = str(tmp_path / "elsewhere" / "clean-default" / "b.jsonl")
    (tmp_path / "manifest.json").write_text(json.dumps([
        {"order_id": "T", "logs": ["clean-default/a.jsonl", old]},
        {"order_id": "U", "status": "skipped"},
    ]), encoding="utf-8")
    assert study.read_manifest(tmp_path) == [
        {"order_id": "T", "logs": [str(tmp_path.resolve() / "clean-default" / "a.jsonl"), old]},
        {"order_id": "U", "status": "skipped"},
    ]


def test_a_moved_study_folder_can_still_be_resumed(tasks, capability, tmp_path):
    # Review of #33: absolute log paths in manifest.json made a moved folder look as if its logs were gone.
    one = {"EX-PLAN-01": tasks["EX-PLAN-01"]}

    def limited(task, text, state, history):
        raise planner_module.ProviderLimit("429")

    run(one, capability, tmp_path / "here", FakeModel(tasks, capability, limited), reps=1)
    written = json.loads((tmp_path / "here" / "manifest.json").read_text(encoding="utf-8"))
    assert all(not Path(log).is_absolute() and log.startswith("clean-default/")
               for entry in written for log in entry["logs"])
    (tmp_path / "here").rename(tmp_path / "there")
    manifest = run(one, capability, tmp_path / "there", FakeModel(tasks, capability), reps=1, resume=True)
    assert [entry["status"] for entry in manifest] == ["done"] * 3
    assert all(Path(log).parent.parent == tmp_path / "there" and Path(log).exists()
               for entry in manifest for log in entry["logs"])
    assert len(study.evaluate(manifest, one)["clean"]["runs"]) == 1 + 5 + 5


def test_the_command_line_resumes_a_study_in_its_folder(tmp_path, monkeypatch):
    lines = []
    first = study.main([*BRICKS, "--no-llm", "--reps", "1", "--log-dir", str(tmp_path)], out=lambda line: None)
    again = study.main([*BRICKS, "--no-llm", "--reps", "1", "--log-dir", str(tmp_path), "--resume"], out=lines.append)
    assert again == first
    assert lines[0].endswith("0 runs left, no model calls (baseline only).")
    with pytest.raises(SystemExit, match="--resume needs --log-dir"):
        study.main([*BRICKS, "--no-llm", "--resume"], out=lambda line: None)
    with pytest.raises(SystemExit, match="no manifest.json"):
        study.main([*BRICKS, "--no-llm", "--resume", "--log-dir", str(tmp_path / "empty")], out=lambda line: None)
    assert not (tmp_path / "empty").exists()


def test_the_command_line_counts_the_model_runs_left_and_refuses_another_model(tmp_path, monkeypatch):
    def daily_limit(prompt, settings=None):
        raise planner_module.ProviderLimit("429", retry_after=3600)

    monkeypatch.setattr(planner_module, "check_access", lambda settings: None)
    monkeypatch.setattr(planner_module, "call_model", daily_limit)
    command = [*BRICKS, "--only", "EX-PLAN-01", "--approaches", "baseline", "closed", "--reps", "1",
               "--log-dir", str(tmp_path)]
    study.main([*command, "--yes"], out=lambda line: None, sleep=lambda seconds: None)
    lines = []
    assert study.main([*command, "--resume"], out=lines.append) == []
    assert lines[0].startswith("1 tasks, 1 runs left, at most ")
    with pytest.raises(SystemExit, match="differs"):
        study.main([*command, "--resume", "--model", "another-model"], out=lambda line: None)


def test_the_manifest_is_written_after_every_run(tasks, capability, tmp_path):
    # Review of #17: an interrupted study keeps the manifest of the runs it made.
    calls = {"n": 0}

    def breaks_on_the_second_task(task, text, state, history):
        calls["n"] += 1
        if task["order_id"] == "ASK-01":
            raise RuntimeError("interrupted")
        return FakeModel(tasks, capability).make({"order_id": task["order_id"]}, "open loop", "default")(
            text, state, capability, history)

    order = {key: tasks[key] for key in ("EX-PLAN-01", "ASK-01")}
    with pytest.raises(RuntimeError):
        run(order, capability, tmp_path, FakeModel(tasks, capability, breaks_on_the_second_task), reps=1,
            approaches=("open loop",))
    written = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert [(e["order_id"], e["outcome"]) for e in written] == [("EX-PLAN-01", "done")]


# Budget and the command line

def test_the_step_budget_follows_the_baseline_plan(tasks, capability):
    plan = study.expected_plan(tasks["EX-PLAN-01"], capability)
    assert plan and plan[-1] == {"function": "move_to", "args": {"position": "HOME"}}
    assert study.expected_plan(tasks["REFUSE-01"], capability) is None


def test_the_model_call_bound_is_the_step_budget_of_every_model_run(tasks, capability):
    runs = study.plan_runs({"EX-PLAN-01": tasks["EX-PLAN-01"]}, study.APPROACHES, ["default"], 2)
    budget = 2 * len(study.expected_plan(tasks["EX-PLAN-01"], capability))
    assert study.model_call_bound(tasks, runs, capability) == 4 * budget


def test_the_command_line_needs_yes_before_any_model_call(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_value")

    def must_not_be_called(*args, **kwargs):
        raise AssertionError("no model call without --yes")

    monkeypatch.setattr(planner_module, "call_model", must_not_be_called)
    lines = []
    assert study.main(["--reps", "1", "--log-dir", str(tmp_path)], out=lines.append) == []
    assert "at most" in lines[0] and "--yes" in lines[1]
    assert not (tmp_path / "manifest.json").exists()


def test_without_a_key_the_command_line_runs_the_baseline_only_and_leaves_no_model_logs(monkeypatch, tmp_path):
    # Review of #17: the key is checked before any model run, so no half-written model log is left behind.
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(planner_module, "ENV_FILE", tmp_path / "no.env")
    lines = []
    manifest = study.main([*BRICKS, "--reps", "1", "--yes", "--only", "EX-PLAN-01", "--log-dir",
                           str(tmp_path / "logs")],
                          out=lines.append)
    assert "only the baseline runs" in lines[0]
    assert [e["approach"] for e in manifest] == ["baseline"]
    assert len(list((tmp_path / "logs").rglob("*.jsonl"))) == 1


def test_the_command_line_runs_the_baseline_only(tmp_path):
    lines = []
    manifest = study.main([*BRICKS, "--no-llm", "--reps", "1", "--only", "EX-PLAN-01", "REFUSE-02", "--log-dir",
                           str(tmp_path)], out=lines.append)
    assert [(e["order_id"], e["outcome"]) for e in manifest] == [("EX-PLAN-01", "done"), ("REFUSE-02", "refused")]
    assert lines[0].startswith("2 tasks, 2 runs, no model calls")
    assert any("Case: clean" in line for line in lines)


def test_the_command_line_runs_the_kit_tasks_with_the_recipe_table(tmp_path):
    manifest = study.main(["--no-llm", "--reps", "1", "--tasks", str(ROOT / "config" / "task_set_kits.json"),
                           "--capability", str(ROOT / "config" / "capability_kitting.json"),
                           "--log-dir", str(tmp_path)], out=lambda line: None)
    assert len(manifest) == 9 and {e["outcome"] for e in manifest} == {"done"}


def test_the_command_line_refuses_unknown_tasks_zero_repetitions_and_a_used_folder(tmp_path):
    with pytest.raises(SystemExit, match="NOPE"):
        study.main([*BRICKS, "--no-llm", "--only", "NOPE", "--log-dir", str(tmp_path)], out=lambda line: None)
    with pytest.raises(SystemExit, match="at least 1"):
        study.main([*BRICKS, "--no-llm", "--reps", "0", "--log-dir", str(tmp_path)], out=lambda line: None)
    study.main([*BRICKS, "--no-llm", "--reps", "1", "--only", "EX-PLAN-01", "--log-dir", str(tmp_path)],
               out=lambda line: None)
    with pytest.raises(SystemExit, match="new log folder"):
        study.main([*BRICKS, "--no-llm", "--reps", "1", "--only", "EX-PLAN-01", "--log-dir", str(tmp_path)],
                   out=lambda line: None)


@pytest.mark.parametrize("options", [
    ["--tasks", str(ROOT / "config" / "task_set_kits.json")],
    ["--tasks", str(ROOT / "config" / "task_set_kits.json"), "--recipes", str(ROOT / "config" / "recipe_table.json")],
    ["--capability", str(ROOT / "config" / "capability_kitting.json")],
    ["--tasks", "no_such_file.json"],
], ids=["tasks only", "tasks and recipes", "capability only", "missing file"])
def test_files_of_different_cells_say_what_to_check_instead_of_a_traceback(options, tmp_path):
    with pytest.raises(SystemExit, match="Not run: .*Check that --tasks, --capability and --recipes name the same"):
        study.main([*options, "--no-llm", "--reps", "1", "--log-dir", str(tmp_path)], out=lambda line: None)


def test_the_command_line_runs_the_letter_development_set_by_default(tmp_path):
    # DD37 and DD22: without --tasks the runner uses the letter development set, never the evaluation set.
    capability = load_capability(ROOT / "config" / "capability_letters.json")
    development = load_tasks(ROOT / "config" / "task_set_letters_dev.json", capability)
    evaluation = load_tasks(ROOT / "config" / "task_set_letters_eval.json", capability)
    manifest = study.main(["--no-llm", "--reps", "1", "--log-dir", str(tmp_path)], out=lambda line: None)
    assert [entry["order_id"] for entry in manifest] == list(development)
    assert not {entry["order_id"] for entry in manifest} & set(evaluation)
    expected = {"done": "done", "ask": "done", "refuse": "refused"}
    assert [entry["outcome"] for entry in manifest] == [expected[task["expected_outcome"]]
                                                        for task in development.values()]

# Letter tasks (DD22, DD23 and DD25)

def test_letter_task_sets_run_with_every_approach(tmp_path):
    capability = load_capability(
        ROOT / "config" / "capability_letters.json"
    )

    development = load_tasks(
        ROOT / "config" / "task_set_letters_dev.json",
        capability,
    )

    evaluation = load_tasks(
        ROOT / "config" / "task_set_letters_eval.json",
        capability,
    )

    # DD41: 12 development tasks (with the two mirror tasks) and 5 evaluation tasks.
    assert not development.keys() & evaluation.keys()

    tasks = development | evaluation
    assert (len(development), len(evaluation)) == (12, 5)

    model = FakeModel(tasks, capability)

    manifest = run(
        tasks,
        capability,
        tmp_path,
        model,
        reps=1,
        approaches=study.APPROACHES,
        conditions=("default",),
        cases=("clean",),
    )

    assert len(manifest) == 17 * 3

    assert {
        (entry["order_id"], entry["approach"])
        for entry in manifest
    } == {
        (order_id, approach)
        for order_id in tasks
        for approach in study.APPROACHES
    }

    for entry in manifest:
        task = tasks[entry["order_id"]]
        outcome = task["expected_outcome"]

        expected = "refused" if outcome == "refuse" else "done"

        assert entry["status"] == "done", entry
        assert entry["outcome"] == expected, entry

        records = read_log(entry["logs"][0])
        final = records[-1]["final_state"]

        assert final["slots"] == task["expected_tray"]["slots"], entry
        assert final["return"] == task["expected_tray"]["return"], entry

        interventions = [
            record for record in records
            if record["event"] == "intervention"
        ]

        if outcome == "ask" and entry["approach"] != "baseline":
            assert len(interventions) == 1, entry
            assert interventions[0]["source"] == "order check"
            assert interventions[0]["answer"] == task["operator_answers"][0]
        else:
            assert not interventions, entry

        if outcome == "refuse":
            assert final["slots"] == task["initial_state"]["slots"], entry
