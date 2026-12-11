"""Whether a turn's reasoning has degenerated into garbage: runs of symbols (``?:?:?:``, ``$$ @@ ###``), a burst of
``Hmm!!`` (one now and then is a model's style), a short piece repeated over and over (``hmm: hmm: hmm:``) or runs of
a few digits (``2522352255502``), which RL from a high-entropy start drifts into. Whitespace is dropped first:
indentation is not degeneration. onset() finds where a degenerate reasoning's garbage starts."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

SYMBOL_WINDOW = 300  # characters a run of symbols is judged over
MIN_WORD_SHARE = 0.35  # of letters and digits in each window
MAX_HMM = 2  # "Hmm!!" a reasoning may hold within HMM_WINDOW characters
HMM_WINDOW = 1000
MAX_UNIT = 30  # characters of a repeated piece
REPEATS = 8  # times in a row a piece with a letter repeats in garbage
# a window of SYMBOL_WINDOW characters with fewer letters than this share is garbage when its three commonest characters
# make up FEW_CHARACTERS of it (``8525252.25352``); a list of coordinates (``(55.8,14.1,16.9);(47.8,22.0``) spreads over
# its digits and signs
MIN_LETTER_SHARE = 0.15
FEW_CHARACTERS = 0.6
LETTER = re.compile(r"[A-Za-z一-鿿]")


def degenerate(text: str) -> bool:
    """Returns whether the reasoning of ``text`` (before ``</think>``, all of it without one) has degenerated."""
    reasoning = "".join(text.split("</think>")[0].split())
    hmm = [match.start() for match in re.finditer(re.escape("Hmm!!"), reasoning)]
    if any(hmm[i + MAX_HMM] - hmm[i] < HMM_WINDOW for i in range(len(hmm) - MAX_HMM)):
        return True

    if len(reasoning) >= SYMBOL_WINDOW:
        words = np.cumsum([0] + [c.isalnum() for c in reasoning])
        if (words[SYMBOL_WINDOW:] - words[:-SYMBOL_WINDOW]).min() < MIN_WORD_SHARE * SYMBOL_WINDOW:
            return True

        letters = np.cumsum([0] + [c.isalpha() for c in reasoning])
        few_letters = letters[SYMBOL_WINDOW:] - letters[:-SYMBOL_WINDOW] < MIN_LETTER_SHARE * SYMBOL_WINDOW
        last = -SYMBOL_WINDOW
        for start in np.flatnonzero(few_letters):
            if start - last >= SYMBOL_WINDOW // 3:  # one window every third of one
                last = start
                window = reasoning[start : start + SYMBOL_WINDOW]
                if sum(n for _, n in Counter(window).most_common(3)) >= FEW_CHARACTERS * SYMBOL_WINDOW:
                    return True

    codes = np.frombuffer(reasoning.encode("utf-32-le"), dtype=np.uint32)
    for unit in range(2, MAX_UNIT + 1):
        span = unit * (REPEATS - 1)  # positions equal to the one a unit before, through REPEATS copies
        if len(codes) - unit < span:
            break
        same = np.cumsum(np.concatenate(([0], codes[unit:] == codes[:-unit])))
        starts = np.flatnonzero(same[span:] - same[:-span] == span)
        # a run of symbols is the windows' to judge; check one start per unit of each run
        if any(LETTER.search(reasoning[start : start + unit]) for start in starts[::unit][:100]):
            return True

    return False


def onset(text: str) -> int | None:
    """Where the reasoning of ``text`` degenerated, as an offset in ``text``: the first character of the earliest window
    or run any of degenerate()'s rules flags, also among those its sampled checks skip; None when degenerate() judges
    the reasoning sound. No rule flags anything in the text before it, and a window starts at most SYMBOL_WINDOW
    characters before the garbage that fills it."""
    if not degenerate(text):
        return None
    head = text.split("</think>")[0]
    kept = [i for i, c in enumerate(head) if not c.isspace()]  # where the reasoning's characters are in text
    reasoning = "".join(head[i] for i in kept)
    starts = []

    hmm = [match.start() for match in re.finditer(re.escape("Hmm!!"), reasoning)]
    starts += [hmm[i] for i in range(len(hmm) - MAX_HMM) if hmm[i + MAX_HMM] - hmm[i] < HMM_WINDOW][:1]

    if len(reasoning) >= SYMBOL_WINDOW:
        words = np.cumsum([0] + [c.isalnum() for c in reasoning])
        starts += np.flatnonzero(words[SYMBOL_WINDOW:] - words[:-SYMBOL_WINDOW] < MIN_WORD_SHARE * SYMBOL_WINDOW)[
            :1
        ].tolist()
        letters = np.cumsum([0] + [c.isalpha() for c in reasoning])
        few_letters = np.flatnonzero(
            letters[SYMBOL_WINDOW:] - letters[:-SYMBOL_WINDOW] < MIN_LETTER_SHARE * SYMBOL_WINDOW
        )
        for start in few_letters:  # every window, not one every third of one
            window = reasoning[start : start + SYMBOL_WINDOW]
            if sum(n for _, n in Counter(window).most_common(3)) >= FEW_CHARACTERS * SYMBOL_WINDOW:
                starts.append(int(start))
                break

    codes = np.frombuffer(reasoning.encode("utf-32-le"), dtype=np.uint32)
    lower = codes | 32
    letter = np.cumsum(
        np.concatenate(([0], ((lower >= 97) & (lower <= 122)) | ((codes >= 0x4E00) & (codes <= 0x9FFF))))
    )
    for unit in range(2, MAX_UNIT + 1):
        span = unit * (REPEATS - 1)
        if len(codes) - unit < span:
            break
        same = np.cumsum(np.concatenate(([0], codes[unit:] == codes[:-unit])))
        runs = np.flatnonzero(same[span:] - same[:-span] == span)
        runs = runs[letter[runs + unit] > letter[runs]]  # every start of a run whose piece has a letter (LETTER)
        starts += runs[:1].tolist()

    return kept[min(starts)]
