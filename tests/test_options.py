"""Are options that make no sense turned down when they are typed, in plain words?"""

import argparse
import zipfile

import pytest

import play_manual
from options import SCALE, SEED, number, picture, run_name, saved_network, whole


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
        (["--max-frames", "-1"], "0 or more"), (["--obstacles", "41"], "40 or less"), (["--obstacles", "100000"], "40 or less"),
        (["--mouse", "nan"], "not a number"), (["--mouse", "inf"], "not a number"), (["--mouse", "400"], "10 or less"),
        (["--scale", "50"], "4 or less"), (["--scale", "inf"], "not a number"), (["--scale", "0.01"], "0.5 or more"),
        (["--screenshot", "no/such/folder/shot.png"], "no folder called"), (["--screenshot", "."], "not the name of a file"),
    ],
)  # fmt: skip
def test_the_game_turns_down_options_that_make_no_sense(monkeypatch, capsys, arguments, says):
    """--seed -1 used to end in an error from deep inside; --drones 0 started a game that was over at -1 drones;
    with --mouse nan every take-off was a crash; --scale 50 and a --screenshot with nowhere to go ended in tracebacks
    (the second only after the whole flight); --obstacles 100000 sat building its room for the best part of half an hour."""
    def started(*args, **kwargs):  # (were one of them let through, this test would otherwise sit and play the game)
        raise AssertionError("the game was started")

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr(play_manual, "Game", started)
    monkeypatch.setattr("sys.argv", ["play_manual.py", *arguments])
    with pytest.raises(SystemExit) as stopped:
        play_manual.main()
    assert stopped.value.code == 2 and says in capsys.readouterr().err


def test_a_whole_number_can_have_a_most_and_a_seed_has_one():
    assert whole(0, 5)("5") == 5 and SEED("0") == 0 and SEED(str(2**32 - 1)) == 2**32 - 1
    for check, text in ((whole(0, 5), "6"), (SEED, "-1"), (SEED, str(2**32)), (SEED, "1.5")):
        with pytest.raises(argparse.ArgumentTypeError):
            check(text)


def test_the_name_of_a_run_is_a_plain_word_and_never_a_path():
    assert run_name("land2") == "land2" and run_name("my-run_3-b") == "my-run_3-b"
    # ("v1.5": its network was saved as "v1.5_latest", with no ".zip", and not found again under the name printed.)
    for text in ("", "../elsewhere", "a/b", "a\\b", ".hidden", "two words", "c:name", "v1.5", "my-run_3.b"):
        with pytest.raises(argparse.ArgumentTypeError):
            run_name(text)


def test_a_saved_network_has_to_be_there(tmp_path):
    zipfile.ZipFile(tmp_path / "net.zip", "w").close()
    assert saved_network(str(tmp_path / "net.zip")) == str(tmp_path / "net.zip")
    assert saved_network(str(tmp_path / "net")) == str(tmp_path / "net")  # (the ending may be left off, as it may be when loading)
    for text in ("", str(tmp_path / "other"), str(tmp_path / "other.zip"), str(tmp_path)):
        with pytest.raises(argparse.ArgumentTypeError, match="no file called"):
            saved_network(text)
    # A file that is there and is no zip file at all: said in one line, not found out deep inside the loading of it.
    (tmp_path / "notes.zip").write_text("not a network")
    for text in (str(tmp_path / "notes.zip"), str(tmp_path / "notes")):
        with pytest.raises(argparse.ArgumentTypeError, match="is not a network saved by"):
            saved_network(text)


def test_a_picture_is_saved_in_a_folder_that_is_there(tmp_path):
    assert picture(str(tmp_path / "shot.png")) == str(tmp_path / "shot.png") and picture("shot.png") == "shot.png"
    for text in ("", str(tmp_path), str(tmp_path / "no" / "such" / "shot.png")):
        with pytest.raises(argparse.ArgumentTypeError):
            picture(text)


def test_a_window_is_drawn_no_smaller_than_half_size_and_no_bigger_than_four_times():
    assert SCALE("0.5") == 0.5 and SCALE("1.25") == 1.25 and SCALE("4") == 4.0
    for text in ("0.1", "0.49", "0", "-1", "4.01", "50", "1e9", "inf", "nan", "big"):
        with pytest.raises(argparse.ArgumentTypeError):
            SCALE(text)
