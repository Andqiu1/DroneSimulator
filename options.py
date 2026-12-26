"""Checks on what is typed on the command line, shared by the programs that take options.

Each of these makes something to hand to argparse as ``type=``. A value that
will not do is then turned down straight away, in a line that says why,
instead of turning up later as an error from deep inside the simulator.
"""

from __future__ import annotations

import argparse
import math
import os
import zipfile


def whole(least: int = 0, most: int | None = None):
    """A whole number, ``least`` or more (and ``most`` or less, if that is given)."""

    def read(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
        if value < least:
            raise argparse.ArgumentTypeError(f"{value} will not do: it has to be {least} or more")
        if most is not None and value > most:
            raise argparse.ArgumentTypeError(f"{value} will not do: it has to be {most} or less")
        return value

    return read


SEED = whole(0, 2**32 - 1)  # what the random number generators will take as a seed


def run_name(text: str) -> str:
    """A name for a run: it becomes part of a file's name, so it must be a plain word, not a path."""
    # (No full stops either: a network called "v1.5_latest" is saved without its ".zip", since what follows the
    # stop is taken for an ending already, and then it is not found under the name the program printed.)
    if not text or not all(c.isalnum() or c in "_-" for c in text):
        raise argparse.ArgumentTypeError(f"{text!r} will not do as a name: letters, digits, _ and - only")
    return text


def saved_network(text: str) -> str:
    """The path of a saved network (.zip, with or without the ending). It has to be there, and to be a zip file."""
    found = [text + ending for ending in ("", ".zip") if text and os.path.isfile(text + ending)]
    if not found:
        raise argparse.ArgumentTypeError(f"there is no file called {text}")
    if not zipfile.is_zipfile(found[0]):  # (the one that would be opened: the name as given comes first)
        raise argparse.ArgumentTypeError(f"{text} is not a network saved by train.py or teach.py")
    return text


def number(least: float | None = None, most: float | None = None, above: float | None = None):
    """A number (not "nan", not "inf"): ``least`` or more, ``most`` or less, more than ``above``, whichever are given."""

    def read(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
        if not math.isfinite(value):
            raise argparse.ArgumentTypeError(f"{text!r} is not a number that can be used here")
        if least is not None and value < least:
            raise argparse.ArgumentTypeError(f"{value:g} will not do: it has to be {least:g} or more")
        if most is not None and value > most:
            raise argparse.ArgumentTypeError(f"{value:g} will not do: it has to be {most:g} or less")
        if above is not None and value <= above:
            raise argparse.ArgumentTypeError(f"{value:g} will not do: it has to be more than {above:g}")
        return value

    return read


SCALE = number(least=0.5, most=4.0)  # how big a window is drawn: 1 = 1240 x 680, 4 = 4960 x 2720


def picture(text: str) -> str:
    """A file to save a picture to. Its folder has to be there: found out now, not after the whole flight."""
    folder = os.path.dirname(os.path.abspath(text))
    if not text or os.path.isdir(text):
        raise argparse.ArgumentTypeError(f"{text!r} is not the name of a file")
    if not os.path.isdir(folder):
        raise argparse.ArgumentTypeError(f"there is no folder called {folder}")
    return text
