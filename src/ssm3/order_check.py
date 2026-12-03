"""Order check before planning: AMBIGUOUS (Design Document, Chapter 8 and DD25).

The ambiguity check runs once, on the order text, before the planner is called, so
the closed loop never asks the same question twice. It stays fixed code outside the
model (DD7).

A mention of a part is a noun with the colour and size words just before it, as in
"the red brick" or "the big red one". The capability file lists the nouns and the
words of every part under "vocabulary" (DD25). A part matches a mention when it has
all the words of the mention. The check looks at the parts in the cell, and at the
slot where the order says the part is now, as in "the red brick from slot 1" or
"replace the red brick in slot 1 with ..." (proposal). In "put a spacer in slot 1"
the slot is where the part goes, so it settles nothing.

- One matching part: the mention is clear.
- More than one: the order is ambiguous, unless "any" or "either" stands before the
  mention (DD25). A plural ("the red bricks") is a mention too, and it also asks
  when it fits more than one kind of part.
- No matching part, or a word right before the mention that the vocabulary does
  not know ("the green brick"): the check also asks, so it never guesses.
- An order that names a part only by its ID or its slot, or names no part, passes.

The orchestrator asks the operator once for every unclear mention. An answer that
narrows the mention to exactly one part settles it. If it does not, the run stops
(DD25). A capability file without a vocabulary, such as the Chapter 6 example, gets
its words from the part IDs: SPACER_SHORT is a "spacer" that is "short". "One" is a
noun only after a describing word, so "put one red brick" is not read as two parts.

The letter cell (config/capability_letters.json) adds these rules (proposal). A
cell is a letter cell when its parts are told apart by single letters. The brick
cell keeps the rules above unchanged.

- A tile is described by its letter, before the noun ("the R tile") or right after
  it ("the letter R", "tile r"). The article a is not the letter A, so "a tile"
  asks which tile, and so do "A tile" at the start of a sentence and "A" in an
  order written all in capitals. "I" right after the noun is the letter only at
  the end of the order or before a word such as "and", "in" or "to", so "the tile
  I need" asks.
- Several letters name one tile each: "the R, I and N tiles", "letters R and I".
- A noun right before another noun describes it, so "the letter tiles" is one mention.
- "All", "every" and "each" ask for every matching part, so several matching parts
  are fine, as with "any" and "either" (an extension of DD25). These words may
  stand before "the" or "of the", as in "all of the tiles".
- A plain plural, a plural noun without a letter, right after "the", "these" or
  "all", means all the tiles, as in "sort the letters alphabetically into the kit"
  or "put the tiles back" (an extension of DD25, to agree in the group). After a
  number or another word, as in "two tiles" or "the other letters", it still asks.
  In the brick cell a plural still asks (DD25).
- Tiles with the same words, such as LETTER_O_1 and LETTER_O_2 for a repeated
  letter, are the same to the operator, so a mention that fits only such tiles is
  clear, and an answer that fits only such tiles takes the first.
- A slot is named by its row and number: "slot 2", "TRAY_3" or "kit 1".

In every cell, "back" right after a slot and followed by "in", "on", "into", "onto"
or "to", as in "put the tile in KIT_3 back on the tray", makes that slot the place
where the part is now (proposal). "Put the small brick in slot 2 back." keeps slot 2
as the place the brick goes, as before.
"""

import re
from dataclasses import dataclass

# Words that let several matching parts be fine (DD25).
ANY_WORDS = {"any", "either"}
# Words that ask for every matching part, so several matching parts are fine too (proposal, for the letter cell).
ALL_WORDS = {"all", "every", "each"}
# Words that may stand between those words and the mention, as in "all of the tiles" (proposal).
LINK_WORDS = {"the", "of"}
# The words after which a plain plural means all the tiles, as in "the tiles" (proposal, for the letter cell).
# After a number or a word such as "other", as in "two tiles", a plural still asks.
ALL_PLURAL_WORDS = {"the", "these", "all"}

# When a slot named after a mention says where the part is now, not where it goes (proposal).
LOCATION_WORDS = {"in", "on", "at"}
DESTINATION_WORDS = {"to", "into", "onto", "with"}
# "back" right after a slot and then one of these words: the slot is where the part is now (proposal).
BACK_WORDS = {"in", "on", "into", "onto", "to"}
# The words after which a capital I right after the noun is the letter I, not the word I (proposal).
AFTER_LETTER_I = {"and", "or", "then", "but", "in", "on", "at", "to", "into", "onto", "from", "with", "back"}
TAKE_AWAY_VERBS = {"replace", "remove", "take", "swap"}

# Words that may stand before a part description without describing it (proposal). Any other word there is
# read as a describing word the vocabulary does not know.
FILLER_WORDS = {
    "a", "an", "the", "one", "two", "both", "all", "any", "either", "that", "this", "these", "those", "each",
    "every", "other", "another", "same", "its", "their", "put", "place", "move", "take", "pick", "get", "fetch",
    "bring", "replace", "swap", "remove", "add", "stack", "use", "with", "and", "or", "then", "on", "onto", "in",
    "into", "from", "to", "for", "by", "of", "at", "top", "base", "is", "are", "be", "it", "them", "but", "not",
}


@dataclass(frozen=True)
class Mention:
    """A part named in the order: its words, where it stands, and how many parts it may mean."""

    index: int
    phrase: str
    said: frozenset
    noun: str
    several: bool
    unknown: str | None
    # The last word of the mention: the noun, or the letter after it, as in "the letter R".
    end: int


def normalise(text):
    """Lower case, with "2 x 4", "2×4" and "2 by 4" all written as "2x4"."""
    text = text.lower().replace("×", "x")
    return re.sub(r"(\d)\s*(?:x|by)\s*(\d)", r"\1x\2", text)


def words(text):
    return re.findall(r"[a-z0-9]+", normalise(text))


def vocabulary(capability):
    """The nouns of each part and the describing words of each part, as two dicts of sets."""
    listed = capability.get("vocabulary", {})
    nouns, describing = {}, {}
    for part in capability["parts"]:
        if part in listed.get("parts", {}):
            nouns[part] = set(listed.get("nouns", ()))
            describing[part] = {normalise(word) for word in listed["parts"][part]}
        else:
            kind, *rest = words(part.replace("_", " "))
            nouns[part] = {kind}
            describing[part] = set(rest)
    return nouns, describing


def _letter(word):
    """A single letter, as the words of the letter cell are."""
    return len(word) == 1 and word.isalpha()


def _article(raw, position, capitals=False):
    """True when a word is the article a and not the letter A: "a", "A" as the first word of a sentence, or
    "A" in an order written all in capitals."""
    return raw[position] == "a" or (raw[position] == "A" and (position == 0 or capitals))


def mentions(text, capability):
    """The mentions of parts in the order text, in order, and the words of the text (lower case)."""
    nouns, describing = vocabulary(capability)
    all_nouns = set().union(*nouns.values()) if nouns else set()
    all_words = set().union(*describing.values()) if describing else set()
    # A cell whose parts are told apart by single letters, such as the letter cell.
    letters = any(_letter(word) for word in all_words)
    longest = len(capability["parts"]) if letters else 4
    # The steps of normalise, but with the case kept, so the article "a" is not read as the letter A.
    text = re.sub(r"(\d)\s*(?:x|by)\s*(\d)", r"\1x\2", text.replace("×", "x"), flags=re.IGNORECASE)
    for part in sorted(capability["parts"], key=len, reverse=True):
        text = re.sub(re.escape(part), " ", text, flags=re.IGNORECASE)  # a part named by its ID is clear
    raw = re.findall(r"[A-Za-z0-9]+", text)
    tokens = [word.lower() for word in raw]
    # An order written all in capitals, such as "PUT A TILE IN KIT_1", gives no case to tell "A" apart.
    long_words = [word for word in raw if len(word) > 1 and word.isalpha()]
    capitals = bool(long_words) and all(word.isupper() for word in long_words)

    def noun_at(position):
        word = tokens[position] if 0 <= position < len(tokens) else ""
        return word in all_nouns or (word.endswith("s") and word[:-1] in all_nouns)

    def describes(position):
        return (0 <= position < len(tokens) and tokens[position] in all_words
                and not _article(raw, position, capitals))

    def letter_after(position):
        """In the letter cell a letter right after the noun describes it, as in "the letter R"."""
        if not (letters and 0 <= position < len(tokens) and _letter(tokens[position])
                and not _article(raw, position, capitals)):
            return False
        # "the tile I need": a capital I followed by another word is the word I, not the letter (proposal).
        following = tokens[position + 1] if position + 1 < len(tokens) else None
        return raw[position] != "I" or following is None or following in AFTER_LETTER_I or _letter(following)

    found = []
    for index, token in enumerate(tokens):
        plural = token not in all_nouns and token.endswith("s") and token[:-1] in all_nouns
        noun = token[:-1] if plural else token
        if noun not in all_nouns or (letters and noun_at(index + 1)):
            continue  # in the letter cell a noun right before another noun describes it, as in "the letter tiles"
        said, back = [], index - 1
        while back >= 0 and len(said) < longest:
            if describes(back):
                said.insert(0, tokens[back])
            elif not ((letters and noun_at(back) and not said)
                      or (letters and said and tokens[back] == "and" and describes(back - 1))):
                break
            back -= 1
        after, end = [], index
        while not said and len(after) < longest:
            if letter_after(end + 1):
                after.append(tokens[end + 1])
                end += 1
            elif after and end + 2 < len(tokens) and tokens[end + 1] == "and" and letter_after(end + 2):
                end += 1  # "letters R and I"
            else:
                break
        if noun == "one" and not said:
            continue  # "one" alone is a number, not a part
        before = tokens[back] if back >= 0 else None
        # "Any" and "either" make several matching parts fine (DD25). A plural alone does not (DD25).
        several = before in ANY_WORDS
        if letters:
            # In the letter cell "all", "every" and "each" do too, also before "the" or "of the", and so does a
            # plain plural right after "the", "these" or "all", which means all the tiles (proposal, an extension
            # of DD25).
            lead = back
            while lead >= 0 and tokens[lead] in LINK_WORDS and back - lead < 2:
                lead -= 1
            plain_plural = plural and not said and not after and before in ALL_PLURAL_WORDS
            several = (lead >= 0 and tokens[lead] in ANY_WORDS | ALL_WORDS) or plain_plural
        unknown = before if before and before not in FILLER_WORDS and not before.isdigit() else None
        if letters and len(said) + len(after) > 1:
            # Several letters name one tile each, as in "the R, I and N tiles" (proposal).
            phrases = [f"{word} {token}" for word in said] + [f"{token} {word}" for word in after]
            for phrase, word in zip(phrases, said + after, strict=True):
                found.append(Mention(index, phrase, frozenset({word}), noun, several, unknown, end))
            continue
        phrase = " ".join([*said, token, *after])
        found.append(Mention(index, phrase, frozenset(said + after), noun, several, unknown, end))
    return found, tokens


def _parts_in_cell(state):
    present = set(state["return"])
    for group in ("bins", "slots"):
        for parts in state[group].values():
            present.update(parts)
    if state["gripper"] is not None:
        present.add(state["gripper"])
    return present


def _slot_at(tokens, position, slots):
    """The slot named at a position by its row and number, as in "slot 2", "TRAY_3" or "kit 1", else None."""
    if 0 <= position < len(tokens) - 1:
        return slots.get(f"{tokens[position]}_{tokens[position + 1]}")
    return None


def _source_slot(tokens, mention, capability):
    """The slot the order names as where the mentioned part is now, else None (proposal).

    A slot right after the mention says where the part is only after "from" ("the spacer from slot 1"), or
    after "in", "on" or "at" when the sentence also names where the part goes ("to", "into", "onto", "with"),
    when "back" and one of BACK_WORDS follow the slot right away ("in KIT_3 back on the tray"), or when the
    sentence starts with a verb that takes a part away ("replace", "remove", "take", "swap"). Otherwise, as in
    "put a spacer in slot 1", the slot is where the part should go and settles nothing.
    """
    slots = {name.lower(): name for name in capability["positions"]["slots"]}
    start = mention.end + 1
    window = tokens[start:start + 5]
    for index in range(len(window)):
        slot = _slot_at(window, index, slots)
        if slot is None:
            continue
        before = window[index - 1] if index > 0 else None
        after = set(tokens[start + index + 2:])
        going_back = tokens[start + index + 2:start + index + 3] == ["back"] and (
            tokens[start + index + 3:start + index + 4] and tokens[start + index + 3] in BACK_WORDS)
        if before == "from":
            return slot
        if before in LOCATION_WORDS and (after & DESTINATION_WORDS or going_back
                                         or set(tokens[:mention.index]) & TAKE_AWAY_VERBS):
            return slot
        return None
    return None


def _matches(mention, parts, nouns, describing):
    return sorted(part for part in parts if mention.noun in nouns[part] and mention.said <= describing[part])


def _interchangeable(parts, describing):
    """True when the parts have the same words, as LETTER_O_1 and LETTER_O_2 do, so no one tells them apart."""
    return len({frozenset(describing[part]) for part in parts}) == 1


def _answer_part(answers, options, capability):
    """The part uniquely selected by an operator answer, or None.

    Parts with the same words, such as LETTER_O_1 and LETTER_O_2, count as one, and the first is taken (proposal).
    """
    nouns, describing = vocabulary(capability)
    all_words = set().union(*describing.values()) if describing else set()
    for answer in answers:
        named = [part for part in options if part.lower() in normalise(answer)]
        if len(named) == 1:
            return named[0]
        said = set(words(answer)) & all_words
        fitting = [part for part in options if said and said <= describing[part]]
        if not fitting:
            # The described parts, as in "I mean the R tile", where the word "I" is not the letter I.
            fitting = sorted({part for mention in mentions(answer, capability)[0]
                              for part in _matches(mention, options, nouns, describing)})
        if fitting and (len(fitting) == 1 or _interchangeable(fitting, describing)):
            return fitting[0]
    return None


def _ambiguities(text, state, capability):
    """Yield unclear mentions with their candidate parts and sentence context."""
    nouns, describing = vocabulary(capability)
    present = _parts_in_cell(state) & set(capability["parts"])
    # Each sentence is read on its own, so a destination in one sentence does not change another.
    sentences = [mentions(sentence, capability) for sentence in re.split(r"[.!?\n]+", text)]
    found = [(mention, tokens) for sentence, tokens in sentences for mention in sentence]
    for number, (mention, tokens) in enumerate(found):
        candidates = _matches(mention, present, nouns, describing)
        slot = _source_slot(tokens, mention, capability)
        if slot is not None:
            in_slot = [part for part in candidates if part in state["slots"][slot]]
            if len(in_slot) == 1:
                continue
        if mention.unknown:
            reason = f'The word "{mention.unknown}" in "{mention.unknown} {mention.phrase}" is not in the vocabulary.'
        elif not candidates:
            reason = f'No part in the cell fits "{mention.phrase}".'
        elif len(candidates) > 1 and not mention.several and not _interchangeable(candidates, describing):
            reason = f'"{mention.phrase}" fits {", ".join(candidates)}.'
        else:
            continue
        options = candidates if len(candidates) > 1 else sorted(present)
        yield number, reason + " Which part is meant?", options, mention, tokens, slot


def find_ambiguity(text, state, capability, answers=None):
    """Return (mention number, reason) for the first unclear mention, or None.

    Answers are keyed by mention number, so an answer cannot settle another mention.
    """
    answers = answers or {}
    for number, reason, options, _, _, _ in _ambiguities(text, state, capability):
        if _answer_part(answers.get(number, ()), options, capability) is None:
            return number, reason
    return None


def answer_selection(text, state, capability, number, answer):
    """Return the selected part, source slot and destination slot for one question.

    Use the same candidates and matching rules as find_ambiguity. For a placement,
    a named destination after the mention is checked against the structured target.
    A source slot is not a destination. Stop at a conjunction.
    """
    for index, _, options, mention, tokens, source in _ambiguities(text, state, capability):
        if index != number:
            continue
        part = _answer_part([answer], options, capability)
        slots = {name.lower(): name for name in capability["positions"]["slots"]}
        destination = None
        after = tokens[mention.end + 1:]
        for offset, token in enumerate(after):
            if token in {"and", "then", "but", "with"}:
                break
            slot = _slot_at(after, offset, slots)
            if slot is not None and slot != source:
                destination = slot
                break
        # In "replace ... in slot N with [part]", the destination precedes the new part.
        before = tokens[:mention.index]
        if destination is None and source is None and "replace" in before and "with" in before:
            for offset in range(len(before) - 2, -1, -1):
                destination = _slot_at(before, offset, slots)
                if destination is not None:
                    break
        return part, source, destination
    return None, None, None
