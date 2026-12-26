"""Are options that make no sense turned down when they are typed, in plain words?"""

import argparse

import pytest

import play_manual
from options import number, whole


def test_a_whole_number_has_to_be_one_and_big_enough():
    assert whole(0)("0") == 0 and whole(1)("3") == 3 and whole(-5)("-5") == -5
    for least, text in ((0, "-1"), (1, "0"), (0, "2.5"), (0, "seven"), (0, "")):
        with pytest.raises(argparse.ArgumentTypeError):
            whole(least)(text)


def test_a_number_has_to_be_one_and_in_range():
    assert number()("-2.5") == -2.5 and number(least=0.0)("0") == 0.0 and number(most=1.0)("1") == 1.0
    assert number(above=0.0)("0.001") == 0.001
    for check, text in (
        (number(), "nan"), (number(), "inf"), (number(), "-inf"), (number(), "fast"),
        (number(least=0.0), "-0.1"), (number(most=1.0), "1.5"), (number(above=0.0), "0"), (number(above=0.0), "-3"),
    ):  # fmt: skip
        with pytest.raises(argparse.ArgumentTypeError):
            check(text)


@pytest.mark.parametrize(
    "arguments, says",
    [
        (["--seed", "-1"], "0 or more"), (["--drones", "0"], "1 or more"), (["--drones", "-2"], "1 or more"),
        (["--drain", "-1"], "0 or more"), (["--drain", "nan"], "not a number"), (["--obstacles", "-3"], "0 or more"),
        (["--max-frames", "-1"], "0 or more"),
    ],
)  # fmt: skip
def test_the_game_turns_down_options_that_make_no_sense(monkeypatch, capsys, arguments, says):
    """--seed -1 used to end in an error from deep inside; --drones 0 started a game that was over at -1 drones."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr("sys.argv", ["play_manual.py", *arguments])
    with pytest.raises(SystemExit) as stopped:
        play_manual.main()
    assert stopped.value.code == 2 and says in capsys.readouterr().err
