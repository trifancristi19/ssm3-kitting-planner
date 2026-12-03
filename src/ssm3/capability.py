"""Capability file loader and part kinds (Design Document, Chapters 4 and 6).

One capability file feeds both the planner prompt and the checker, so the two can
never describe a different cell (NFR2, decision DD5). The file lists the named
positions, the part IDs and the limits. config/capability_example.json is the
example from Chapter 6, with names invented for illustration.
config/capability_kitting.json holds the parts and bins of DD24, agreed by the
team on 22 November 2026: 2x2 and 2x4 bricks in three colours, six part types,
one bin each.
"""

import json
from pathlib import Path


def load_capability(path):
    """Read a capability file and return its content as a dict."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def part_kinds(capability):
    """Map every part to its kind: parts with the same bin and the same describing words are one kind (proposal).

    Two tiles with one letter, such as LETTER_O_1 and LETTER_O_2 with the words ["o"] and no bin,
    cannot be told apart by the operator or in the finished kit, so the checker and the evaluator
    treat them as the same part when they compare a tray with a target. The describing words come
    from the vocabulary of the order check (DD25), lower-cased, so they must tell different parts
    apart. Parts in different bins are never one kind, whatever their words, so two bricks of DD24
    can never be mixed up even with a vocabulary that names only their colour. A part without
    describing words, as in a capability file without a vocabulary, is a kind of its own, so the
    comparison stays exact there. The bricks of DD24 all have different words, so nothing changes
    for them.
    """
    words = (capability.get("vocabulary") or {}).get("parts") or {}
    kinds = {}
    for part, bin_name in capability["parts"].items():
        listed = words.get(part)
        if isinstance(listed, list) and listed and all(isinstance(word, str) for word in listed):
            kinds[part] = (bin_name, frozenset(word.strip().lower() for word in listed))
        else:
            kinds[part] = part
    return kinds


def same_parts(first, second, kinds=None):
    """True when two lists of parts, from the base up, hold the same kinds in the same order.

    kinds comes from part_kinds. Without it, or for a part it does not know, the part names are compared.
    """
    kinds = kinds or {}
    return len(first) == len(second) and all(kinds.get(one, one) == kinds.get(other, other)
                                             for one, other in zip(first, second, strict=True))
