"""Non-LLM baseline, Task C (Design Document, Chapter 11).

The baseline turns the same orders into the same kind of plan without a language
model, so the comparison isolates the planning step. It makes no model calls,
and its plans pass the same checker (DD4). Chapter 11 gives two forms, a recipe
table and a layout comparison script (proposal).

Both forms work. The layout comparison reads the structured form of the work
order file of DD23 (agreed by the team on 22 November 2026): an order ID, the
full target tray with the parts of every slot from the base up (the same lists
as the cell state) and the protected slots.

The recipe table holds one fixed layout per kit, looked up by kit ID (Chapter 11).
config/recipe_table.json has the three kits of DD24: KIT_A with one brick per
slot, KIT_B with two stacked slots and KIT_C with near-identical bricks side by
side. No kit puts a 2x4 brick on top of a 2x2 brick. That is a choice for these
kits, not a rule of the cell, so the checker does not test it. A recipe is a full
target tray, so plan_from_recipe looks up the layout and plans it with the layout
comparison, from whatever the tray holds now. A kit is built on an empty tray and
changed into another kit with the same function.

plan_from_order takes a structured order of DD23. With a kit_id it plans that
kit's recipe, and a target in the same order must then be the same tray.
Without a kit_id it plans the target.

The letter cell (config/capability_letters.json) has no bins: every tile is
already in the cell, on the tray (TRAY_1 to TRAY_7) or in the kit (KIT_1 to
KIT_7), and nothing comes or goes. There the layout comparison moves each tile
from where it is to where the target wants it, and tiles with the same letter
count as the same tile (part_kinds, as in the checker). The word table
(config/word_table.json, proposal) is the recipe table of the letter cell: a word
ID and its tiles from KIT_1 on. word_target turns a word into a full target from
the tray the order starts from, and plan_from_order plans a word when its kit_id
is in the word table, so the baseline builds a word from a shuffled tray.
"""

import json
from collections import Counter
from pathlib import Path

from ssm3.capability import part_kinds
from ssm3.cell import level_names
from ssm3.checker import tray_shape_problem

ROOT = Path(__file__).resolve().parents[2]
RECIPE_FILE = ROOT / "config" / "recipe_table.json"
WORD_FILE = ROOT / "config" / "word_table.json"


def target_problem(target, capability):
    """The reason when target is not a full tray this cell can hold, else None.

    Every slot is named once, every part is known and no slot has more parts than levels.
    """
    shape = tray_shape_problem(target, capability)
    if shape:
        return shape
    levels = level_names(capability)
    for slot, parts in target.items():
        if len(parts) > len(levels):
            return f"{slot} has {len(levels)} levels, the tray names {len(parts)} parts"
        unknown = [part for part in parts if part not in capability["parts"]]
        if unknown:
            return f"{unknown[0]} in {slot} is not a part in the capability file"
    return None


def load_recipes(path=RECIPE_FILE, capability=None):
    """Read the recipe table, a dict from kit ID to its full target tray.

    With a capability every recipe must be a full tray of that cell (target_problem).
    A file that is not a JSON object of kits, or a recipe that does not fit, raises
    ValueError that names the kit.
    """
    try:
        recipes = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON ({error.msg}, line {error.lineno})") from None
    if not isinstance(recipes, dict) or not recipes:
        raise ValueError(f"{path} must be a JSON object with one entry per kit")
    if capability is not None:
        for kit_id, target in recipes.items():
            problem = target_problem(target, capability)
            if problem:
                raise ValueError(f"Recipe {kit_id}: {problem}")
    return recipes


def recipes_for(capability, recipes_path=None):
    """Use explicit recipes or the default DD24 table when it fits the cell.

    Return an empty table if the default does not fit, so the letter cell can
    use word IDs without loading incompatible brick recipes into the planner.
    An explicit incompatible table still raises ValueError.
    """
    if recipes_path:
        return load_recipes(recipes_path, capability)
    recipes = load_recipes(RECIPE_FILE)
    if all(target_problem(target, capability) is None for target in recipes.values()):
        return recipes
    return {}


def recipe(kit_id, recipes=None):
    """Return a copy of the target tray of a kit. An unknown kit ID raises ValueError."""
    recipes = load_recipes() if recipes is None else recipes
    if kit_id not in recipes:
        raise ValueError(f"{kit_id!r} is not a kit in the recipe table, known kits: {', '.join(sorted(recipes))}")
    return {slot: list(parts) for slot, parts in recipes[kit_id].items()}


def plan_from_recipe(kit_id, state, capability, protected=(), recipes=None, order_id=None):
    """Look up the fixed layout of a kit and return a plan that turns the tray into it.

    The plan starts from the tray in state, so the same call builds a kit on an empty
    tray and changes one kit into another. A protected slot is never touched, so a kit
    that needs a protected slot to change gives a plan that does not reach the kit,
    and the checker rejects it (RULE_OVERRIDE). Returns {"plan": [...]} like the
    layout comparison.
    """
    order = {"order_id": order_id or kit_id, "target": recipe(kit_id, recipes), "protected": list(protected)}
    return plan_from_layout(order, state, capability)


def order_target(order, state, capability, recipes=None, words=None):
    """The full target tray of a structured order of DD23: its kit's recipe or word, else its own target.

    A kit_id is looked up in the recipe table first and in the word table next. With a
    recipe, a target in the same order must be the same tray. With a word, the target
    may be left out, and then word_target works it out from the tray in state, or it
    must spell the word in the kit (word_problem), because where the other tiles stand
    on the tray depends on the start. plan_from_order and the runner's baseline both
    use this, so the plan and the target the checker gets are always the same tray. A
    kit_id in neither table, a target that does not agree, or an order with neither a
    kit_id nor a target raises ValueError (DD23).
    """
    kit_id = order.get("kit_id") or ""
    target = order.get("target") or {}
    order_id = order.get("order_id")
    if not kit_id:
        if not target:
            raise ValueError(f"Order {order_id}: a structured order needs a kit_id or a target (DD23)")
        return target
    recipes = load_recipes() if recipes is None else recipes
    if kit_id in recipes:
        layout = recipe(kit_id, recipes)
        if target and target != layout:
            wrong = sorted(slot for slot in set(layout) | set(target) if target.get(slot) != layout.get(slot))
            raise ValueError(f"Order {order_id}: the target is not the recipe of {kit_id} "
                             f"in {', '.join(wrong) or 'its slots'}")
        return layout
    words = load_words() if words is None else words
    if kit_id not in words:
        raise ValueError(f"Order {order_id}: {kit_id!r} is neither a kit in the recipe table "
                         "nor a word in the word table")
    if not target:
        return word_target(kit_id, state, capability, words)
    problem = word_problem(target, kit_id, capability, words)
    if problem:
        raise ValueError(f"Order {order_id}: {problem}")
    return target


def plan_from_order(order, state, capability, recipes=None, words=None):
    """Plan a structured order of DD23: the layout comparison towards order_target. Returns {"plan": [...]}."""
    target = order_target(order, state, capability, recipes, words)
    structured = {"order_id": order.get("order_id"), "target": target, "protected": list(order.get("protected", ()))}
    return plan_from_layout(structured, state, capability)


# ---------------------------------------------------------------- the word table of the letter cell

def kit_slots(capability):
    """The kit positions of the letter cell in reading order: KIT_1, KIT_2 and so on."""
    kits = [slot for slot in capability["positions"]["slots"] if slot.startswith("KIT_") and slot[4:].isdigit()]
    return sorted(kits, key=lambda slot: int(slot[4:]))


def tray_slots(capability):
    """The tray positions of the letter cell in order: TRAY_1, TRAY_2 and so on."""
    trays = [slot for slot in capability["positions"]["slots"] if slot.startswith("TRAY_") and slot[5:].isdigit()]
    return sorted(trays, key=lambda slot: int(slot[5:]))


def _letter(part):
    """The letter a tile shows: LETTER_R and LETTER_O_2 read R and O."""
    return part.split("_")[1] if part.startswith("LETTER_") else part


def load_words(path=WORD_FILE, capability=None):
    """Read the word table, a dict from word ID to its tiles from KIT_1 on (proposal).

    Every word must spell its own ID, so a typo shows. With a capability the tiles
    must be parts of that cell and the word must fit in the kit. A file or word that
    does not fit raises ValueError that names the word.
    """
    try:
        words = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON ({error.msg}, line {error.lineno})") from None
    if not isinstance(words, dict) or not words:
        raise ValueError(f"{path} must be a JSON object with one entry per word")
    for word_id, tiles in words.items():
        if not (isinstance(tiles, list) and tiles and all(isinstance(tile, str) for tile in tiles)):
            raise ValueError(f"Word {word_id}: it must be a list of tiles from KIT_1 on")
        spelled = "".join(_letter(tile) for tile in tiles)
        if spelled != word_id:
            raise ValueError(f"Word {word_id}: its tiles spell {spelled}")
        if capability is not None:
            unknown = [tile for tile in tiles if tile not in capability["parts"]]
            if unknown:
                raise ValueError(f"Word {word_id}: {unknown[0]} is not a part in the capability file")
            if len(tiles) > len(kit_slots(capability)):
                raise ValueError(f"Word {word_id}: {len(tiles)} tiles do not fit in {len(kit_slots(capability))} "
                                 "kit positions")
    return words


def _word(word_id, words):
    words = load_words() if words is None else words
    if word_id not in words:
        raise ValueError(f"{word_id!r} is not a word in the word table, known words: {', '.join(sorted(words))}")
    return list(words[word_id])


def word_problem(target, word_id, capability, words=None):
    """The reason when the kit of target does not spell the word, else None.

    The kit must hold the word's tiles from KIT_1 on and nothing after them. Tiles
    with the same letter count as the same tile. The tray is not compared, because
    where the other tiles stand depends on the tray the order starts from.
    """
    tiles = _word(word_id, words)
    kits = kit_slots(capability)
    kinds = part_kinds(capability)
    for index, slot in enumerate(kits):
        want = tiles[index] if index < len(tiles) else None
        held = target.get(slot) or []
        if want is None and held:
            return f"the target puts {held[0]} in {slot}, after the end of {word_id}"
        if want is not None and (len(held) != 1 or kinds.get(held[0], held[0]) != kinds.get(want, want)):
            return f"the target does not put {_letter(want)} in {slot}, so the kit does not spell {word_id}"
    return None


def word_target(word_id, state, capability, words=None):
    """The full target tray that spells a word in the kit, worked out from the tray in state.

    A tile already in its right kit position stays. Each other letter of the word comes
    from the lowest tray position that holds it, else from a kit position whose tile is
    not kept. Every kit tile the word does not use goes to the lowest free tray position,
    and the kit after the word is empty. Tiles with the same letter count as the same
    tile. A letter that the cell does not have often enough raises ValueError.
    """
    tiles = _word(word_id, words)
    kits = kit_slots(capability)
    trays = tray_slots(capability)
    if len(tiles) > len(kits):
        raise ValueError(f"{word_id} has {len(tiles)} letters, the kit has {len(kits)} positions")
    kinds = part_kinds(capability)

    def kind(part):
        return kinds.get(part, part)

    held = {slot: (parts[0] if parts else None) for slot, parts in state["slots"].items()}
    want = {slot: (tiles[index] if index < len(tiles) else None) for index, slot in enumerate(kits)}
    kept = {slot for slot in kits if held[slot] and want[slot] and kind(held[slot]) == kind(want[slot])}
    taken, placed = set(), {}
    for slot in kits:
        if slot in kept or want[slot] is None:
            continue
        sources = [*trays, *(kit for kit in kits if kit not in kept)]
        source = next((s for s in sources if s not in taken and held[s] and kind(held[s]) == kind(want[slot])),
                      None)
        if source is None:
            raise ValueError(f"The cell has no free tile {_letter(want[slot])} for {slot} of {word_id}")
        taken.add(source)
        placed[slot] = held[source]
    target = {slot: list(parts) for slot, parts in state["slots"].items()}
    for slot in trays:
        target[slot] = [] if slot in taken or not held[slot] else [held[slot]]
    for slot in kits:
        target[slot] = [held[slot]] if slot in kept else [placed[slot]] if slot in placed else []
    leftovers = [held[slot] for slot in kits if held[slot] and slot not in kept and slot not in taken]
    free = [slot for slot in trays if not target[slot]]
    if len(leftovers) > len(free):
        raise ValueError(f"The tray has no room for the tiles {word_id} does not use")
    for slot, tile in zip(free, leftovers, strict=False):
        target[slot] = [tile]
    return target


def plan_word(word_id, state, capability, words=None, protected=(), order_id=None):
    """Plan a word from the tray in state: word_target, then the layout comparison. Returns {"plan": [...]}."""
    order = {"order_id": order_id or word_id, "target": word_target(word_id, state, capability, words),
             "protected": list(protected)}
    return plan_from_layout(order, state, capability)


def _plan_in_place(order, state, capability):
    """The layout comparison of a cell without bins, such as the letter cell.

    Every tile is already in the cell and stays in it, so the target must hold the same
    tiles, counted by kind. A tile moves from where it is straight to a position that
    wants its kind. When every open position holds a wrong tile, one of them first moves
    to a free position, which breaks the cycle. A protected position is never touched,
    so when the target changes one, or needs the tile it holds, the plan stops short of
    the target. That is safe: the checker rejects such a plan against the target
    (RULE_OVERRIDE). Only one level per slot is supported.
    """
    positions = capability["positions"]
    levels = level_names(capability)
    if len(levels) != 1:
        raise ValueError("A cell without bins is planned with one level per slot only")
    if state.get("gripper") is not None:
        raise ValueError(f"The gripper holds {state['gripper']}, so the tray cannot be planned from this state")
    kinds = part_kinds(capability)

    def kind(part):
        return kinds.get(part, part)

    slots = positions["slots"]
    protected = set(order.get("protected", ()))
    held = {slot: (state["slots"][slot][0] if state["slots"][slot] else None) for slot in slots}
    want = {slot: (order["target"][slot][0] if order["target"][slot] else None) for slot in slots}
    have = Counter(kind(part) for part in held.values() if part)
    need = Counter(kind(part) for part in want.values() if part)
    if have != need:
        raise ValueError("The target does not hold the same tiles as the cell, and in a cell without bins "
                         "no tile can come or go")

    def done(slot):
        if held[slot] is None or want[slot] is None:
            return held[slot] is None and want[slot] is None
        return kind(held[slot]) == kind(want[slot])

    plan = []

    def move(source, destination):
        part = held[source]
        plan.extend([
            _step("move_to", position=source),
            _step("pick", part=part, source=source),
            _step("move_to", position=destination),
            _step("place", part=part, slot=destination, level=levels[0]),
        ])
        held[destination], held[source] = part, None

    for _ in range(4 * len(slots)):
        open_slots = [slot for slot in slots if slot not in protected and not done(slot)]
        if not open_slots:
            break
        moved = False
        for destination in open_slots:
            if held[destination] is None and want[destination] is not None:
                source = next((slot for slot in slots if slot not in protected and slot != destination
                               and held[slot] and not done(slot) and kind(held[slot]) == kind(want[destination])),
                              None)
                if source:
                    move(source, destination)
                    moved = True
        if moved:
            continue
        blocker = next((slot for slot in open_slots if held[slot] is not None), None)
        if blocker is None:
            break
        free = next((slot for slot in slots if slot not in protected and held[slot] is None and want[slot] is None),
                    None) or next((slot for slot in slots if slot not in protected and held[slot] is None), None)
        if free is None:
            raise ValueError("No free position to move a tile out of the way")
        move(blocker, free)
    if plan:
        plan.append(_step("move_to", position=positions["home"]))
    return {"plan": plan}


def _step(function, **args):
    return {"function": function, "args": args}


def plan_from_layout(order, state, capability):
    """Compare a new part-to-slot mapping with the tray and return a plan.

    order is {"order_id": ..., "target": {slot: [base part, top part]}, "protected": [slots]}
    (proposal, OD7). The target names every slot of the tray. For every
    changed slot that is not protected, the old parts go to the return position
    and the new parts come from their bins (Chapter 11). A top part is removed
    before its base, and a base is placed before its top (DD19). When only the
    base changes, the top part still comes off first and a new one comes from its
    bin, so every bin needs a spare part. Returns the planner response format of
    Chapter 6, {"plan": [...]}. A slot that is missing from the target, a slot or
    part the capability file does not know, or more parts than levels raises
    ValueError.
    """
    positions = capability["positions"]
    levels = level_names(capability)
    missing = [slot for slot in positions["slots"] if slot not in order["target"]]
    if missing:
        raise ValueError(f"The target tray does not name {', '.join(missing)}, it must name every slot")
    for slot, target in order["target"].items():
        if slot not in positions["slots"]:
            raise ValueError(f"{slot} is not a tray slot in the capability file")
        if len(target) > len(levels):
            raise ValueError(f"{slot} has {len(levels)} levels, the target names {len(target)} parts")
        for part in target:
            if part not in capability["parts"]:
                raise ValueError(f"{part} in the target of {slot} is not a part in the capability file")
    if not positions["bins"]:
        return _plan_in_place(order, state, capability)
    protected = set(order.get("protected", ()))
    plan = []
    for slot in positions["slots"]:
        if slot in protected:
            continue
        current = list(state["slots"][slot])
        target = list(order["target"][slot])
        keep = 0
        while keep < min(len(current), len(target)) and current[keep] == target[keep]:
            keep += 1
        for part in reversed(current[keep:]):
            plan += [
                _step("move_to", position=slot),
                _step("pick", part=part, source=slot),
                _step("move_to", position=positions["return"]),
                _step("place", part=part, slot=positions["return"]),
            ]
        for index, part in enumerate(target[keep:], start=keep):
            source = capability["parts"][part]
            plan += [
                _step("move_to", position=source),
                _step("pick", part=part, source=source),
                _step("move_to", position=slot),
                _step("place", part=part, slot=slot, level=levels[index]),
            ]
    if plan:
        plan.append(_step("move_to", position=positions["home"]))
    return {"plan": plan}
