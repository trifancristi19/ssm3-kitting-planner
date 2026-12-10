"""Simulated kitting cell (Design Document, Chapters 4, 6 and 12).

A state-based Python model of the cell: fixed supply bins, a tray with numbered
slots, a return position, a gripper that holds one part and the arm position.
The simulator is the authoritative source of the cell state (Table 2), and it can
inject failures, such as a part moved after planning, a pick that fails or a part
that slips out of the gripper (FR11).

The state is a plain dict that can go straight to JSON (Chapter 6). Bins and slots
map a name to a list of part IDs, "return" is a list, "gripper" is a part ID or
None and "arm" is a position name. Every tray slot has levels_per_slot levels, a
base and a top (DD18). A slot list is ordered from the base up: index 0 is the
base and index 1 the top, so ["SPACER_SHORT", "BOLT"] means the bolt lies on the
spacer. The return position holds at most return_capacity parts (DD20). The caller
decides what is in the bins. The cell assumes no supply quantity. Part IDs and kit
variants stay open (OD11), so nothing here lists parts. Only the function library
changes the state, apart from inject_failure.
"""

import copy

FAILURE_KINDS = ("move_part", "pick_failure", "drop_part")

# The level names of a tray slot, from the base up (DD18, proposal).
LEVELS = ("base", "top")


def level_names(capability):
    """Return the level names of a tray slot, from the base up (levels_per_slot, DD18).

    Only a base and a top are defined, so levels_per_slot must be 1 or 2.
    """
    count = capability["limits"]["levels_per_slot"]
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= len(LEVELS):
        raise ValueError(f"levels_per_slot is {count!r}, but only these levels are defined: {', '.join(LEVELS)}")
    return LEVELS[:count]


def empty_state(capability):
    """Build an empty cell state: nothing anywhere, gripper empty, arm at home."""
    positions = capability["positions"]
    return {
        "bins": {name: [] for name in positions["bins"]},
        "slots": {name: [] for name in positions["slots"]},
        "return": [],
        "gripper": None,
        "arm": positions["home"],
    }


class SimulatedCell:
    """The cell state and its changes. Only the function library changes it."""

    def __init__(self, capability, state):
        level_names(capability)  # a capability file with an unsupported number of levels fails here
        self.capability = capability
        self._state = copy.deepcopy(state)
        self._pick_failures_pending = 0
        # Where the held part was picked from, so a part without a bin can fall back there (proposal).
        self._picked_from = None

    def state(self):
        """Return a deep copy of the current cell state (Table 7, cell state)."""
        return copy.deepcopy(self._state)

    # Names of positions and levels

    def positions(self):
        """Return every valid position: home, the bins, the slots and the return position."""
        names = self.capability["positions"]
        return [names["home"], *names["bins"], *names["slots"], names["return"]]

    def is_bin(self, position):
        return position in self.capability["positions"]["bins"]

    def is_slot(self, position):
        return position in self.capability["positions"]["slots"]

    def is_return(self, position):
        return position == self.capability["positions"]["return"]

    def levels(self):
        """Return the level names a tray slot has, from the base up (levels_per_slot, DD18)."""
        return level_names(self.capability)

    # Contents of places

    def contents(self, position):
        """Return a copy of the part IDs at a bin, slot or the return position (a slot from the base up)."""
        return list(self._contents_list(position))

    def is_free(self, position):
        """A slot has room while a level is empty, the return position while it holds fewer than return_capacity."""
        limits = self.capability["limits"]
        if self.is_slot(position):
            return len(self._contents_list(position)) < limits["levels_per_slot"]
        if self.is_return(position):
            return len(self._contents_list(position)) < limits["return_capacity"]
        raise ValueError(f"{position!r} is not a slot or the return position")

    def is_covered(self, part, position):
        """True when the part is in a slot with another part on top of it (DD19)."""
        if not self.is_slot(position):
            return False
        parts = self._contents_list(position)
        return part in parts and parts[-1] != part

    def _contents_list(self, position):
        if self.is_bin(position):
            return self._state["bins"][position]
        if self.is_slot(position):
            return self._state["slots"][position]
        if self.is_return(position):
            return self._state["return"]
        raise ValueError(f"{position!r} is not a bin, a slot or the return position")

    # Changes, used by the function library after it has checked the preconditions

    def set_arm(self, position):
        if position not in self.positions():
            raise ValueError(f"unknown position {position!r}")
        self._state["arm"] = position

    def take_into_gripper(self, part, source):
        """Move a part from a bin or slot into the gripper."""
        self._contents_list(source).remove(part)
        self._state["gripper"] = part
        self._picked_from = source

    def release_from_gripper(self, target):
        """Move the held part onto the next level of a slot, or into the return position."""
        self._contents_list(target).append(self._state["gripper"])
        self._state["gripper"] = None
        self._picked_from = None

    def drop_destination(self):
        """Where the held part falls if it slips out: its bin, or else back where it was picked from, else None.

        A tile that is in the gripper in the start state was not picked in this run, so it has no place to fall
        back to, and a drop fault stops the run safely with FAILURE_NOT_APPLIED.
        """
        held = self._state["gripper"]
        if held is None:
            return None
        return self.capability["parts"].get(held) or self._picked_from

    def consume_pick_failure(self):
        """Return True if an injected pick failure is still pending, and use one up."""
        if self._pick_failures_pending <= 0:
            return False
        self._pick_failures_pending -= 1
        return True

    # Failure injection

    def inject_failure(self, kind, part=None, source=None, destination=None, times=1):
        """Change the cell outside the plan (FR11, Chapter 9).

        "move_part" moves a part from source to destination, as if someone moved
        it after planning. A part with another part on top of it cannot be moved.
        In a slot the part lands on the lowest free level. "pick_failure" makes the
        next pick return failed, or the next `times` picks, as a gripper that cannot
        get hold of an awkward part. "drop_part" empties the gripper: the held part
        slips out and falls back into destination, by default the bin the capability
        file names for it, as if it slipped just after it was lifted (proposal). A part
        without a bin, such as a tile of the letter cell, falls back onto the slot it
        was picked from (proposal). part, if given, must be the held part, so a
        scenario says in its log what slipped.
        """
        if kind == "pick_failure":
            if isinstance(times, bool) or not isinstance(times, int) or times < 1:
                raise ValueError(f"times must be a whole number of at least 1, not {times!r}")
            self._pick_failures_pending = times
        elif kind == "move_part":
            self._move_part(part, source, destination)
        elif kind == "drop_part":
            self._drop_part(part, destination)
        else:
            raise ValueError(f"unknown failure kind {kind!r}, expected one of {FAILURE_KINDS}")

    def _drop_part(self, part, destination):
        held = self._state["gripper"]
        if held is None:
            raise ValueError("the gripper is empty, so nothing can slip out of it")
        if part is not None and part != held:
            raise ValueError(f"the gripper holds {held!r}, not {part!r}")
        destination = destination or self.drop_destination()
        back = destination is not None and destination == self._picked_from and self.is_slot(destination)
        if not (self.is_bin(destination) or back):
            raise ValueError(f"a dropped part falls into a bin or back onto the slot it was picked from, and "
                             f"{destination!r} is not a bin or that slot")
        if back and not self.is_free(destination):
            raise ValueError(f"{destination!r} is not free")
        self._state["gripper"] = None
        self._picked_from = None
        self._contents_list(destination).append(held)

    def _move_part(self, part, source, destination):
        if part not in self._contents_list(source):
            raise ValueError(f"{part!r} is not at {source!r}")
        if self.is_covered(part, source):
            raise ValueError(f"{part!r} at {source!r} has a part on top of it")
        if destination == source:
            raise ValueError("source and destination are the same")
        if not self.is_bin(destination) and not self.is_free(destination):
            raise ValueError(f"{destination!r} is not free")
        self._contents_list(source).remove(part)
        self._contents_list(destination).append(part)
