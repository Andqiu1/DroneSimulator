"""Checks on what is typed on the command line, shared by the programs that take options.

Each of these makes something to hand to argparse as ``type=``. A value that
will not do is then turned down straight away, in a line that says why,
instead of turning up later as an error from deep inside the simulator.
"""

from __future__ import annotations

import argparse
import math


def whole(least: int = 0):
    """A whole number, ``least`` or more."""

    def read(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
        if value < least:
            raise argparse.ArgumentTypeError(f"{value} will not do: it has to be {least} or more")
        return value

    return read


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
