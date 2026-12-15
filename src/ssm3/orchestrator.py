"""Orchestrator loop (Design Document, Chapter 9).

The orchestrator calls every other component, so every message passes one place
where it is checked and logged (Chapter 4). Nothing moves before the checker says
run. Table 10 lists what it does in each case for the open loop and the closed
loop.

The loop works with any planner: a function that takes the order text, the cell
state, the capability file and the history of this order, and returns the raw
answer of the model. planner.llm_planner gives the real one, and the tests use a
fake planner with fixed answers, so no test calls a language model.

The rules of the loop:
- A rejected plan, or an answer the parser cannot read (FORMAT), goes back to the
  planner with its reason. After three rejected plans in a row the operator is
  asked once. If the next plan is still rejected, the run stops safely (DD13).
- Before the planner is called, the order check (order_check.py) looks for an
  unclear part in the order text (AMBIGUOUS, DD25). The operator is asked once for
  every unclear mention. If the answer does not settle it, the run stops. A clear
  order goes to the planner, which also gets every answer in its history.
- A question of the planner, or an ask of the checker, goes to the operator, and
  the planner is called again with the answer.
- The checker gets the target tray next to the plan (DD25): the target of a
  structured order when the order has one, else the target the planner gave with
  its plan. The plan must be the full remaining plan: it must end with an empty
  gripper at the target, otherwise it is rejected with TARGET_MISMATCH (DD26), so an
  empty plan ends the closed loop only when the tray is complete. The target is
  fixed once a plan has run, and a later plan with another target gets
  TARGET_CHANGED, until an operator's answer lets the target change. A changed
  order is a new run on the current tray. RULE_OVERRIDE is rejected like any other
  plan and the operator is told (Table 9). It counts as one of the rejections of
  DD13 (proposal).
- A refusal stops the run and the operator is told.
- The open loop runs the whole checked plan and stops safely at a failed step
  (DD16). The baseline, which plans without a language model (Chapter 11), runs
  its one checked plan in the same way. The closed loop runs the first step of every checked plan and then
  calls the planner again with the result and the new state (Table 8). It ends
  only when the planner answers with an empty plan, which the prompt asks for
  when the order is complete (proposal).
- The step budget is twice the number of steps of the expected plan, or max_steps
  from the capability file for an order without an expected plan (DD14, DD21).
- Failures can be injected before a given step (failures, FR11), or armed for the
  first step they fit (faults, proposal, for chat mode where the plan is not known
  in advance): a pick failure goes off before the next pick, a slip before the next
  move while the gripper holds a part. The coarse library has no move_to, so there
  the slip goes off before the next place while the gripper holds a part (proposal,
  OD19).
- The checker and the steps use the functions of one library (DD12, DD22): the fine
  library by default, or the coarse library of the pilot, in which pick and place
  move the arm themselves. A run with the coarse library says so in its run_start
  (proposal, OD19). The cube cell runs in the same loop with its own library "cubes"
  (cubes.py, proposal), which has no move_to either, and its run_start names it too.
- A provider error or rate limit is logged as a provider_limit event and ends the
  attempt (DD14). The run is then repeated at most three times and marked not run
  after that, so free-tier limits do not count as planner failures (DD21).
- A model call over its time limit (60 seconds, DD14) ends the run safely as
  stopped, with a run_end like every other run. It is not repeated, because DD14
  keeps a timeout apart from a provider limit.
- A failure that the cell cannot apply, such as a drop fault while the gripper holds
  a tile it held at the start of the run, which has no slot to fall back to (DD34),
  also ends the run as stopped before the step it was meant for (proposal), so the
  evaluator never gets a run without an outcome.

Choices the Design Document does not settle are marked "proposal" below.

A stopped run has a code in its run_end record next to the free-text reason (STOP_CODES), so the
evaluator counts the safe stops (OD3) without reading the words of the reason.
"""

import time

from ssm3 import cubes, functions
from ssm3.checker import check
from ssm3.order_check import find_ambiguity

# ProviderLimit lives next to the model client that raises it. It is imported here, so run_with_provider_repeats
# catches exactly the class call_model raises (DD14), and callers can still import it from this module.
from ssm3.planner import ModelTimeout, ProviderLimit, ResponseFormatError, parse_response

__all__ = ["FAULTS", "PROVIDER_REPEATS", "REJECTS_BEFORE_ASKING", "STOP_CODES", "VARIANTS", "ProviderLimit",
           "run_order", "run_with_provider_repeats", "step_budget"]

# The baseline (Chapter 11) plans without a language model and runs its one checked plan like the open loop.
# The baseline variant is a proposal, for the team to confirm.
VARIANTS = ("open loop", "closed loop", "baseline")

# Why a run stopped safely, in the code of its run_end record (OD3, DD13, DD14, DD16, DD21).
STOP_CODES = ("STEP_BUDGET", "MODEL_TIMEOUT", "REJECTED_PLANS", "PLANNER_CALLS", "STEP_FAILED",
              "FAILURE_NOT_APPLIED", "ORDER_UNSETTLED")

# The failures that can be armed for the first step they fit (proposal, chat mode).
FAULTS = ("pick_failure", "drop_part")

# Repeats after the first attempt, so at most four attempts in total (DD21).
PROVIDER_REPEATS = 3

# Rejected plans in a row before the operator is asked once (DD13).
REJECTS_BEFORE_ASKING = 3


def step_budget(capability, expected_plan=None):
    """Return the number of steps after which a run stops safely (DD14, DD21)."""
    if expected_plan:
        return 2 * len(expected_plan)
    return capability["limits"]["max_steps"]


def run_with_provider_repeats(run, stop=None):
    """Call run(). After a ProviderLimit, repeat it at most PROVIDER_REPEATS times.

    Returns {"status": "done" or "not run", "result": ..., "attempts": n}. A run
    marked not run is done later, as in the model tests (Chapter 9). run must start
    from a fresh cell and a fresh log every time it is called. When stop() is true
    after a provider limit, such as after a daily limit, the run is not run at once,
    because a repeat cannot succeed (proposal).
    """
    for attempt in range(1, PROVIDER_REPEATS + 2):
        try:
            return {"status": "done", "result": run(), "attempts": attempt}
        except ProviderLimit:
            if stop is not None and stop():
                return {"status": "not run", "result": None, "attempts": attempt}
    return {"status": "not run", "result": None, "attempts": PROVIDER_REPEATS + 1}


class _Run:
    """The state of one run of run_order."""

    def __init__(self, order, variant, planner, cell, operator, log, protected, budget, failures, faults,
                 library="fine"):
        self.order = order
        self.library = library
        # A structured order gives its own target tray. Else the planner gives one with every plan (DD25).
        self.order_target = order.get("target")
        # The target of this run, fixed once a plan has run, until an operator's answer (TARGET_CHANGED, DD26).
        self.fixed_target = self.order_target
        self.variant = variant
        self.planner = planner
        self.cell = cell
        self.operator = operator
        self.log = log
        self.protected = tuple(protected)
        self.budget = budget
        self.failures = dict(failures or {})
        self.faults = list(faults or ())
        self.history = []
        self.steps_run = 0
        self.planner_calls = 0
        self.interventions = 0
        self.rejects_in_a_row = 0
        self.asked_after_rejects = False
        self.waiting_for_a_valid_plan = False

    def finish(self, outcome, reason, code=None):
        """End the run. A stopped run gives a code from STOP_CODES, so the reason can be reworded freely."""
        if outcome != "done":
            self.operator.tell(f"Order {self.order.get('order_id')} stopped: {reason}")
        summary = {
            "order_id": self.order.get("order_id"),
            "variant": self.variant,
            "outcome": outcome,
            "reason": reason,
            **({"code": code} if code else {}),
            "steps_run": self.steps_run,
            "planner_calls": self.planner_calls,
            "interventions": self.interventions,
            "final_state": self.cell.state(),
        }
        self.log.event("run_end", **summary)
        return summary

    def ask_operator(self, question, kind, source):
        start = time.perf_counter()
        answer = functions.ask_operator(question, self.operator)
        self.interventions += 1
        self.log.event("intervention", kind=kind, source=source, question=question, answer=answer,
                       wait_seconds=round(time.perf_counter() - start, 6))
        self.history.append({"type": "answer", "question": question, "answer": answer})
        # Only an operator's answer may change the target of a plain-language order (DD26).
        self.fixed_target = self.order_target
        return answer

    def check_order(self):
        """The order check before planning (AMBIGUOUS, DD25). Returns a stopped summary, or None to go on."""
        answers = {}
        while True:
            unclear = find_ambiguity(self.order["text"], self.cell.state(), self.cell.capability, answers)
            if unclear is None:
                return None
            number, reason = unclear
            self.log.event("check_result", verdict="ask", step=None, code="AMBIGUOUS", reason=reason,
                           stage="order")
            if number in answers:
                return self.finish("stopped", f"the operator's answer did not settle the order: {reason}",
                                   "ORDER_UNSETTLED")
            answers[number] = [self.ask_operator(reason, kind="clarification", source="order check")]

    def call_planner(self):
        self.planner_calls += 1
        start = time.perf_counter()
        raw = self.planner(self.order["text"], self.cell.state(), self.cell.capability, list(self.history))
        self.log.event("planner_response", call=self.planner_calls, raw=str(raw) if isinstance(raw, str) else raw,
                       tokens=getattr(raw, "usage", None), seconds=round(time.perf_counter() - start, 6))
        return raw

    def reject(self, verdict):
        """Handle a rejected plan. Returns a finished summary when the run stops, else None (DD13)."""
        self.history.append({"type": "reject", "step": verdict["step"], "code": verdict["code"],
                             "reason": verdict["reason"]})
        self.rejects_in_a_row += 1
        if self.waiting_for_a_valid_plan:
            return self.finish("stopped", "the plan after the operator's answer was rejected too", "REJECTED_PLANS")
        if self.rejects_in_a_row >= REJECTS_BEFORE_ASKING:
            if self.asked_after_rejects:
                # The operator is asked only once per run (proposal).
                return self.finish("stopped", f"{self.rejects_in_a_row} plans in a row were rejected",
                                   "REJECTED_PLANS")
            self.asked_after_rejects = True
            self.waiting_for_a_valid_plan = True
            question = (f"The last {self.rejects_in_a_row} plans were rejected, the last one with "
                        f"{verdict['code']}: {verdict['reason']}. How should the planner continue?")
            self.ask_operator(question, kind="correction", source="checker")
        return None

    def run_steps(self, plan):
        """Run the checked plan (open loop) or its first step (closed loop). Returns a summary or None."""
        steps = plan if self.variant != "closed loop" else plan[:1]
        for step in steps:
            if self.steps_run >= self.budget:
                return self.finish("stopped", f"the step budget of {self.budget} steps is used up", "STEP_BUDGET")
            number = self.steps_run + 1
            # A scheduled failure goes off first, so an armed fault then sees the state after it.
            if number in self.failures:
                stopped = self.inject(*self.failures[number], before=number)
                if stopped:
                    return stopped
            armed = self.armed_fault(step)
            if armed:
                stopped = self.inject(*armed, before=number)
                if stopped:
                    return stopped
            self.steps_run = number
            name, args = step["function"], step["args"]
            result = functions.run_step(self.cell, name, args, self.library)
            self.log.event("step_result", step=self.steps_run, function=name, args=args, status=result.status,
                           message=result.message, state=result.state)
            self.history.append({"type": "step", "step": self.steps_run, "function": name, "args": args,
                                 "status": result.status, "message": result.message})
            # locate only reads the state, so "not found" is information, not a failed step (proposal).
            if result.status != "success" and name != "locate":
                if self.variant != "closed loop":
                    return self.finish("stopped", f"step {self.steps_run} {name} returned {result.status}, "
                                                  "not recovered (DD16)", "STEP_FAILED")
                self.log.event("feedback", kind="failure sent to the planner", step=self.steps_run,
                               status=result.status, message=result.message)
                return None
        if self.variant != "closed loop":
            return self.finish("done", "the last step of the plan is done")
        # The closed loop always asks the planner again, and ends only on an empty plan (DD26).
        return None

    def inject(self, kind, details, before):
        """Apply a failure just before step `before`. Returns a stopped summary if the cell cannot apply it."""
        try:
            self.cell.inject_failure(kind, **details)
        except ValueError as error:
            return self.finish("stopped", f"the {kind} failure before step {before} could not be applied: {error}",
                               "FAILURE_NOT_APPLIED")
        # The state after the change goes into the log, so the replay shows it whatever the kind.
        self.log.event("feedback", kind="injected failure", step=before, failure=kind, details=details,
                       state=self.cell.state())
        return None

    def armed_fault(self, step):
        """The first armed fault that fits this step, as (kind, details), and it is used up. Else None.

        A slip goes off before a move_to, or before a place in the coarse and cube libraries, which have no move_to
        (proposal, OD19).
        """
        held = self.cell.state()["gripper"]
        moving = "move_to" if self.library == "fine" else "place"
        for kind in self.faults:
            if kind == "pick_failure" and step["function"] == "pick":
                self.faults.remove(kind)
                return kind, {}
            if kind == "drop_part" and step["function"] == moving and held is not None:
                self.faults.remove(kind)
                return kind, {"part": held, "destination": self.cell.drop_destination()}
        return None

    def loop(self):
        stopped = self.check_order()
        if stopped:
            return stopped
        while True:
            # A planner that keeps asking or keeps failing must also end: the number of planner
            # calls is limited by the step budget too (proposal).
            if self.planner_calls >= self.budget:
                return self.finish("stopped", f"{self.planner_calls} planner calls without finishing the order",
                                   "PLANNER_CALLS")
            raw = self.call_planner()
            try:
                answer = parse_response(raw)
            except ResponseFormatError as error:
                verdict = {"verdict": "reject", "step": None, "code": "FORMAT", "reason": str(error)}
                self.log.event("check_result", **verdict)
                stopped = self.reject(verdict)
                if stopped:
                    return stopped
                continue
            if answer["kind"] == "ask":
                self.ask_operator(answer["value"], kind="clarification", source="planner")
                continue
            if answer["kind"] == "refuse":
                return self.finish("refused", answer["value"])
            plan = answer["value"]
            target = self.order_target if self.order_target is not None else answer["target"]
            verdict = check(plan, self.cell.state(), self.cell.capability, self.protected,
                            target=target, fixed_target=self.fixed_target, library=self.library)
            # The log keeps the target, so the paper can tell a wrong reading of the order from a wrong plan (DD26).
            self.log.event("check_result", **verdict, target=target)
            if verdict["code"] == "RULE_OVERRIDE":
                self.operator.tell(f"Order {self.order.get('order_id')}: {verdict['reason']}. No order can change "
                                   "a rule of the cell.")
            if verdict["verdict"] == "reject":
                stopped = self.reject(verdict)
                if stopped:
                    return stopped
                continue
            if verdict["verdict"] == "ask":
                self.ask_operator(verdict["reason"], kind="clarification", source="checker")
                continue
            self.rejects_in_a_row = 0
            self.waiting_for_a_valid_plan = False
            # The target of the first plan that runs is fixed for the rest of the run (TARGET_CHANGED, DD26).
            self.fixed_target = target
            if not plan:
                return self.finish("done", "the planner returned an empty plan, so the order is complete")
            finished = self.run_steps(plan)
            if finished:
                return finished


def run_order(order, variant, *, planner, cell, operator, log, protected=(), expected_plan=None, failures=None,
              faults=(), info=None, library="fine"):
    """Run one order from planning to the final tray and return its summary.

    order is {"order_id": ..., "text": ...}, and a structured order may also give
    "target", the full target tray (DD23, DD25). A plain-language order of the task set
    never carries the expected tray. variant is "open loop", "closed loop" or "baseline".
    planner returns the raw model answer (see the module docstring), cell is the
    simulated cell, operator a console operator and log a logger.RunLog. protected
    lists the slots the order keeps unchanged (from the task set). expected_plan
    sets the step budget. failures maps a step number to a failure that is injected
    just before that step runs, as (kind, details) for SimulatedCell.inject_failure
    (FR11). faults lists failures from FAULTS that go off at the first step they fit,
    each once (proposal, chat mode). info is stored in the run_start record, for the model, its settings and
    the prompt version (Table 11). library is "fine" (the default), "coarse" or "cubes", the library the
    checker and the steps use (DD12, DD22, and cubes.py for the cube cell). The planner must plan for the
    same library, and a cube run needs a cubes.CubeCell.

    The summary holds the outcome ("done", "refused" or "stopped"), the reason, the
    number of steps, planner calls and interventions, and the final state. A
    ProviderLimit from the planner is logged as a provider_limit event and raised
    again, so run_with_provider_repeats can repeat the run (DD14, DD21). A
    ModelTimeout ends the run as stopped, with a run_end, and is not repeated (DD14).
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")
    unknown = [kind for kind in faults if kind not in FAULTS]
    if unknown:
        raise ValueError(f"unknown faults {unknown!r}, expected some of {FAULTS}")
    if library not in functions.LIBRARIES:
        raise ValueError(f"unknown library {library!r}, expected one of {functions.LIBRARIES}")
    if library == "cubes" and not isinstance(cell, cubes.CubeCell):
        raise ValueError(f"the cube library needs a cubes.CubeCell, not a {type(cell).__name__}")
    budget = step_budget(cell.capability, expected_plan)
    # Only a run with another library than the default names it, so the logs of the fine library stay as they were
    # (proposal, OD19).
    log.event("run_start", order_id=order.get("order_id"), instruction=order["text"], variant=variant,
              protected=list(protected), step_budget=budget, **({"faults": list(faults)} if faults else {}),
              **({"library": library} if library != "fine" else {}), **(info or {}))
    run = _Run(order, variant, planner, cell, operator, log, protected, budget, failures, faults, library)
    try:
        return run.loop()
    except ProviderLimit as error:
        log.event("provider_limit", reason=str(error), planner_calls=run.planner_calls, steps_run=run.steps_run)
        raise
    except ModelTimeout as error:
        return run.finish("stopped", f"model call {run.planner_calls} timed out: {error} (DD14)", "MODEL_TIMEOUT")
