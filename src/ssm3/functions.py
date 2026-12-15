"""Function library (Design Document, Chapter 5, Table 6).

Five predefined functions act on the simulated cell. The LLM only chooses four of
them and sets their order. It never writes robot code or raw coordinates (DD2).
Every function returns a step result with a status, a message and the new cell
state (Table 7), so the planner never decides by itself whether an action worked.

move_to, pick, place and locate work on the simulated cell. A blocked call never
changes the state, and in the fine library a failed one does not either.
ask_operator is only called by the orchestrator, never inside a plan (DD11). It
passes the question to the operator of the console.

The preconditions of each function live in one place, the *_problem functions
below. The function turns a problem into a status of Table 6, and the checker
reports the same problem with its code of Table 9, so the two can never disagree
(DD5). Every tray slot has a base and a top level (DD18). The order of placement
follows from two preconditions, NO_BASE and PART_COVERED, with no extra field (DD19).

There are two libraries (DD12, DD22). The fine library is the default: the plan moves
the arm with move_to, and pick and place need the arm at their position. In the coarse
library, a pilot condition, pick and place move the arm to their position themselves,
so a plan holds only pick, place and locate, and ARM_NOT_THERE falls away. Every other
precondition is the same. A coarse pick or place that succeeds leaves the arm at its
position. A pick that fails after its preconditions held, such as an injected pick
failure, also leaves the arm at the source, because the arm went there before the
gripper closed empty (proposal, OD19). That is the same end state as in the fine library, where such a
pick needs the arm at the source. A blocked call still changes nothing.

A third library, "cubes", belongs to the cube cell (proposal of 15 December 2026). Its
two functions, pick(cube, source) and place(cube, slot, letter), live in cubes.py, and
step_problem and run_step only send that library there. The fine and coarse libraries
do not change.
"""

from dataclasses import dataclass

# The statuses come from the feedback design of 30 September 2026 (Chapter 5).
STATUSES = ("success", "failed", "blocked", "not found")

# The function libraries and the functions a plan may use in each (DD11, DD12, DD22). "cubes" is the library of the
# cube cell (cubes.py, proposal).
LIBRARIES = ("fine", "coarse", "cubes")
PLAN_FUNCTIONS_OF = {"fine": ("move_to", "pick", "place", "locate"), "coarse": ("pick", "place", "locate"),
                     "cubes": ("pick", "place")}

# Not a position in the capability file: raise at the design review.
GRIPPER = "GRIPPER"


@dataclass(frozen=True)
class StepResult:
    """The result of one step: a status, a plain message and the new cell state.

    Table 7 also lists a step number. The orchestrator adds it, because it owns the numbering.
    """

    status: str
    message: str
    state: dict
    locations: tuple = ()


@dataclass(frozen=True)
class Problem:
    """A precondition that does not hold: the status of Table 6, the code of Table 9 and a reason."""

    status: str
    code: str
    reason: str


def _result(cell, status, message, locations=()):
    assert status in STATUSES
    return StepResult(status, message, cell.state(), tuple(locations))


# Preconditions, shared with the checker

def _position_problem(cell, position, allowed, action):
    """A known position of the wrong kind gets BAD_POSITION, an unknown one UNKNOWN_POSITION (Table 9, Arguments).

    BAD_POSITION was agreed by the team for a pick from the return position and a place into a bin. The name is a
    proposal until the design review.
    """
    if position in cell.positions():
        return Problem("blocked", "BAD_POSITION", f"Cannot {action} {position}, only {allowed}")
    return Problem("blocked", "UNKNOWN_POSITION", f"{position} is not a known position")


def move_to_problem(cell, position):
    """The position exists (Table 6)."""
    if position not in cell.positions():
        return Problem("blocked", "UNKNOWN_POSITION", f"{position} is not a known position")
    return None


def pick_problem(cell, part, source, library="fine"):
    """Gripper empty, source a bin or slot, arm at the source, part there, nothing on top of it (Table 6).

    The coarse library moves the arm itself, so it does not need the arm at the source.
    """
    state = cell.state()
    if state["gripper"] is not None:
        return Problem("blocked", "GRIPPER_FULL", f"The gripper already holds {state['gripper']}")
    if not (cell.is_bin(source) or cell.is_slot(source)):
        return _position_problem(cell, source, "a bin or a tray slot", "pick from")
    if library == "fine" and state["arm"] != source:
        return Problem("blocked", "ARM_NOT_THERE", f"The arm is at {state['arm']}, not at {source}")
    if part not in cell.contents(source):
        return Problem("not found", "PART_MISSING", f"{part} is not at {source}")
    if cell.is_covered(part, source):
        top = cell.contents(source)[-1]
        return Problem("blocked", "PART_COVERED", f"{top} lies on top of {part} at {source}")
    return None


def level_problem(cell, slot, level):
    """A level only for a tray slot, and only base or top (BAD_LEVEL, Chapters 5 and 8)."""
    if cell.is_return(slot) and level is not None:
        return Problem("blocked", "BAD_LEVEL", f"{slot} has no levels, so no level may be given")
    if cell.is_slot(slot) and level is not None and level not in cell.levels():
        return Problem("blocked", "BAD_LEVEL", f"{level} is not a level, expected one of {', '.join(cell.levels())}")
    return None


def place_problem(cell, part, slot, level=None, library="fine"):
    """Gripper holds the part, arm at the slot, level free, base before top, room in the return position (Table 6).

    The coarse library moves the arm itself, so it does not need the arm at the slot.
    """
    state = cell.state()
    if not (cell.is_slot(slot) or cell.is_return(slot)):
        return _position_problem(cell, slot, "a tray slot or the return position", "place into")
    bad_level = level_problem(cell, slot, level)
    if bad_level:
        return bad_level
    # The team agreed on PART_MISSING, with a reason that names both parts (proposal until the design review).
    if state["gripper"] is None:
        return Problem("blocked", "PART_MISSING", f"The gripper is empty, so it does not hold {part}")
    if state["gripper"] != part:
        return Problem("blocked", "PART_MISSING", f"The gripper holds {state['gripper']}, not {part}")
    if library == "fine" and state["arm"] != slot:
        return Problem("blocked", "ARM_NOT_THERE", f"The arm is at {state['arm']}, not at {slot}")
    if cell.is_return(slot):
        if not cell.is_free(slot):
            if not cell.capability["limits"]["return_capacity"]:
                return Problem("blocked", "LIMIT", f"{slot} takes no parts in this cell (return_capacity 0)")
            return Problem("blocked", "LIMIT", f"{slot} is full (return_capacity)")
        return None
    # A place without a level means the base, only so that older plans stay valid (Chapter 5).
    level = level or "base"
    index = cell.levels().index(level)
    filled = len(cell.contents(slot))
    if filled > index:
        return Problem("blocked", "SLOT_OCCUPIED", f"The {level} of {slot} holds {cell.contents(slot)[index]}")
    if filled < index:
        return Problem("blocked", "NO_BASE", f"The base of {slot} is empty, so nothing can go on top")
    return None


# The functions of Table 6

def move_to(cell, position):
    """Move the arm to a named position from the capability file.

    Precondition: the position exists. Returns success, or blocked when the
    position is unknown.
    """
    problem = move_to_problem(cell, position)
    if problem:
        return _result(cell, problem.status, problem.reason)
    cell.set_arm(position)
    return _result(cell, "success", f"The arm is at {position}")


def pick(cell, part, source, library="fine"):
    """Pick a known part from a bin or a tray slot.

    Preconditions: gripper empty, arm at the source, part at the source, no part
    on top of it. Returns success, not found when the part is missing, blocked
    when the gripper is full or a part is on top of it, or failed when a failure
    is injected. In the coarse library the pick first moves the arm to the source
    itself, so the arm is at the source after a success or a failure (proposal, OD19).
    """
    problem = pick_problem(cell, part, source, library)
    if problem:
        return _result(cell, problem.status, problem.reason)
    if library == "coarse":
        cell.set_arm(source)
    if cell.consume_pick_failure():
        return _result(cell, "failed",
                       f"The pick of {part} from {source} failed: the gripper closed but is still empty")
    cell.take_into_gripper(part, source)
    return _result(cell, "success", f"The gripper holds {part} from {source}")


def place(cell, part, slot, level=None, library="fine"):
    """Place the held part on a level of a tray slot, or in the return position.

    level is "base" or "top", only for a tray slot. Left out, it means the base.
    Preconditions: gripper holds the part, arm at the slot, the level is free, the
    base holds a part before a place on top, the return position has room. Returns
    success, or blocked when the level is occupied, the base is missing, the return
    position is full or the level is not valid. In the coarse library the place
    first moves the arm to the slot itself.
    """
    problem = place_problem(cell, part, slot, level, library)
    if problem:
        return _result(cell, problem.status, problem.reason)
    if library == "coarse":
        cell.set_arm(slot)
    cell.release_from_gripper(slot)
    where = slot if cell.is_return(slot) else f"the {level or 'base'} of {slot}"
    return _result(cell, "success", f"{part} is placed at {where}")


def locate(cell, part):
    """Report where a part is, or not found. Only reads the state."""
    state = cell.state()
    found = []
    for group in ("bins", "slots"):
        found += [name for name, parts in state[group].items() if part in parts]
    if part in state["return"]:
        found.append(cell.capability["positions"]["return"])
    if state["gripper"] is not None and state["gripper"] == part:
        found.append(GRIPPER)
    if not found:
        return _result(cell, "not found", f"{part} is not in the cell")
    return _result(cell, "success", f"{part} is at {', '.join(found)}", found)


def step_problem(cell, name, args, library="fine"):
    """The precondition problem of one plan step in this library, or None (the checker's replay).

    name is a function of the library and args are its arguments: the checker tests both first.
    """
    if library == "cubes":
        from ssm3 import cubes  # imported here, because cubes.py imports this module

        return cubes.step_problem(cell, name, args)
    if name == "move_to":
        return move_to_problem(cell, **args)
    if name == "pick":
        return pick_problem(cell, **args, library=library)
    if name == "place":
        return place_problem(cell, **args, library=library)
    return None  # locate only reads the state and has no preconditions (Table 6)


def run_step(cell, name, args, library="fine"):
    """Run one plan step on the cell with the functions of this library and return its step result."""
    if library == "cubes":
        from ssm3 import cubes  # imported here, because cubes.py imports this module

        return cubes.run_step(cell, name, args)
    if name == "move_to":
        return move_to(cell, **args)
    if name == "pick":
        return pick(cell, **args, library=library)
    if name == "place":
        return place(cell, **args, library=library)
    if name == "locate":
        return locate(cell, **args)
    raise ValueError(f"{name!r} is not a function of a plan")


def ask_operator(question, operator):
    """Ask the operator a plain-text question and return the answer (DD11, Chapter 9).

    operator is a console operator (console.py). Only the orchestrator calls this.
    """
    return operator.ask(question)
