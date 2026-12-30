"""Obstacles on the race track (env/hurdles.py): do they leave a way through, and does everybody cope with them?"""

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from env import RaceEnv, hurdles
from env import race as rc
from env.drone_env import ROOMS
from env.palette import MATERIALS
from env.world import Mover, World
from game import CRASHED, LANDED, Controls
from race_game import RaceGame

HUGE = ROOMS["huge"]


def shown(app):
    """What is on the window now, as ``(rows, columns, 3)``."""
    import pygame

    return np.transpose(pygame.surfarray.array3d(app.renderer.screen), (1, 0, 2))


def track(seed):
    course = rc.build(HUGE, seed)
    strewn = hurdles.strew(HUGE, course, seed)
    return course, strewn, rc.RaceLine(course, via=strewn.via)


def everywhere(course, strewn):
    """Every box on the track, and for one that moves the whole space it sweeps through."""
    return rc.frames(course) + [box[:6] for box in strewn.boxes] + [mover.swept() for mover in strewn.movers]


# ---------------------------------------------------------------- what is put on the track
@pytest.mark.parametrize("seed", range(24))
def test_the_racing_line_keeps_clear_of_everything_on_the_track(seed):
    course, strewn, line = track(seed)
    boxes = np.array(everywhere(course, strewn))
    assert len(strewn.kinds) == len(strewn.via) >= 2  # (there is something to fly round)
    assert boxes[:, :3].min() >= -1e-9 and (boxes[:, 3:] <= np.array(HUGE) + 1e-9).all()
    assert rc.gaps(boxes, line.points).min() >= rc.CLEAR
    # Nothing stands close to a gate, and nothing over the pad: the way up from it to the line is free.
    apart = boxes[len(rc.frames(course)) :]
    assert rc.gaps(apart, [gate.centre for gate in course]).min() >= hurdles.FROM_A_GATE
    x, y, _ = rc.start_spot(course, line)
    top = line.point(line.marks[-1] + 0.5 * ((line.marks[0] - line.marks[-1]) % line.length))[2]
    assert rc.gaps(apart, [(x, y, z) for z in np.arange(0.0, top, 0.5)]).min() >= 2.9
    # The line still goes through the middle of every gate, in order, and it can be flown at the speeds it says.
    assert line.marks == sorted(line.marks) and len(line.marks) == len(course)
    for gate, mark in zip(course, line.marks):
        assert math.dist(line.point(mark), gate.centre) < 0.3
    assert line.speeds.min() > 3.0


def test_obstacles_make_it_a_slower_track():
    for seed in range(6):
        course, _, line = track(seed)
        clear = rc.RaceLine(course)
        assert (line.spacing / line.speeds).sum() > 1.05 * (clear.spacing / clear.speeds).sum()


def test_the_same_number_strews_the_same_and_every_kind_turns_up():
    a, b, c = track(5)[1], track(5)[1], track(6)[1]
    assert a == b and a != c
    kinds = {kind for seed in range(40) for kind in track(seed)[1].kinds}
    assert kinds == set(hurdles.KINDS)
    for seed in range(10):
        got = track(seed)[1]
        assert all(box[6] in MATERIALS for box in got.boxes) and all(mover.box[6] in MATERIALS for mover in got.movers)
        assert not any(k == len(rc.build(HUGE, seed)) - 1 for k in got.via)  # nothing on the way to the first gate


def test_a_line_that_is_led_round_nothing_is_the_line_it_always_was():
    course = rc.build(HUGE, 3)
    a, b = rc.RaceLine(course), rc.RaceLine(course, via={})
    assert np.array_equal(a.points, b.points) and np.array_equal(a.speeds, b.speeds) and a.marks == b.marks


def test_a_line_goes_through_the_points_it_is_led_by():
    course = rc.build(HUGE, 3)
    half = tuple(0.5 * (p + q) for p, q in zip(course[1].centre, course[2].centre))
    point = (half[0], half[1], half[2] + 2.0)
    line = rc.RaceLine(course, via={1: [point]})
    start, end = line.stretch(2)
    along, off = line.nearest(point, 2)
    assert off < line.spacing and start < along < end


# ---------------------------------------------------------------- boxes that move
def test_a_mover_slides_to_and_fro_inside_the_space_it_says_it_sweeps():
    mover = Mover((4.0, 4.0, 2.0, 5.0, 5.0, 3.0, "crate"), axis=1, reach=1.5, period=4.0, phase=0.25)
    low, high = np.array(mover.swept()[:3]), np.array(mover.swept()[3:])
    places = np.array([mover.at(t) for t in np.linspace(0.0, 4.0, 81)])
    assert (places[:, :3] >= low - 1e-9).all() and (places[:, 3:] <= high + 1e-9).all()
    assert places[:, 1].min() == pytest.approx(2.5) and places[:, 1].max() == pytest.approx(5.5)  # all the way, both ways
    assert np.ptp(places[:, [0, 2, 3, 5]], axis=0).max() < 1e-12  # and along one axis only
    assert np.allclose(places[:, 3:] - places[:, :3], 1.0)  # it stays the same size
    assert mover.at(0.0) == pytest.approx(mover.at(4.0))  # there and back


def test_a_world_moves_its_boxes_without_becoming_another_room():
    world = World((10.0, 10.0, 5.0))
    world.add_obstacle(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, "brick")
    world.add_mover(Mover((4.0, 4.0, 2.0, 5.0, 5.0, 3.0, "crate"), axis=0, reach=2.0, period=4.0))
    world.add_obstacle(8.0, 8.0, 0.0, 9.0, 9.0, 1.0)
    boxes = world.obstacles
    assert world.looks == ["brick", "crate", "box"]
    assert world.collision(np.array([[4.5, 4.5, 2.5]])) == "obstacle" and world.collision(np.array([[6.5, 4.5, 2.5]])) is None
    world.move(1.0)  # a quarter of the way through: as far over as it goes
    assert world.obstacles is boxes and boxes[1, 0] == pytest.approx(6.0)
    assert boxes[0].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0] and boxes[2, 0] == 8.0
    assert world.collision(np.array([[4.5, 4.5, 2.5]])) is None and world.collision(np.array([[6.5, 4.5, 2.5]])) == "obstacle"
    world.clear()
    assert world.movers == [] and len(world.obstacles) == 0


# ---------------------------------------------------------------- in the simulator
def with_movers(seed=0):
    """The first course from this number on that has something moving on it."""
    while not track(seed)[1].movers:
        seed += 1
    return seed


def test_the_simulator_has_none_unless_it_is_asked():
    """The networks were taught on the clear track, and every number in the README was measured on it."""
    env = RaceEnv()
    env.reset(seed=3, options={"start": "pad"})
    assert len(env.world.obstacles) == len(rc.frames(env.course)) and not env.world.movers and not env.strewn.kinds
    clear = env.line.points.copy()
    env.obstacles = True
    env.reset(seed=3, options={"start": "pad"})
    assert len(env.world.obstacles) == len(rc.frames(env.course)) + len(env.strewn.boxes) + len(env.strewn.movers)
    assert env.strewn.kinds and env.line.length > 0 and not np.array_equal(env.line.points[: len(clear)], clear)
    env.obstacles = False
    env.reset(seed=3, options={"start": "pad"})
    assert np.array_equal(env.line.points, clear) and len(env.world.obstacles) == len(rc.frames(env.course))


def test_what_moves_goes_by_the_clock_and_starts_again_with_the_race():
    env, seed = RaceEnv(), with_movers()
    env.obstacles = True
    env.reset(seed=seed, options={"start": "pad"})
    row, mover = env.world.movers[0]
    boxes = env.world.obstacles
    began = boxes[row].copy()
    for _ in range(45):
        env.step(np.zeros(4))
    assert env.world.obstacles is boxes and boxes[row] == pytest.approx(mover.at(45 * env.dt))
    assert not np.allclose(boxes[row], began)
    env.reset(seed=seed, options={"start": "pad"})
    assert env.world.obstacles[env.world.movers[0][0]] == pytest.approx(began)


# ---------------------------------------------------------------- the racing pilot, and the game
def fly(game, seconds):
    for _ in range(int(60 * seconds)):
        game.update(game.autopilot.controls())
        if game.race.finished is not None or game.state == CRASHED:
            break
    return game


@pytest.mark.parametrize("faster", [False, True])
@pytest.mark.parametrize("seed", [1, 3, 8])
def test_the_racing_pilot_gets_round_a_track_with_obstacles(seed, faster):
    game = RaceGame(seed=seed, laps=2, faster=faster, obstacles=True)
    game.env.use_camera(False)
    fly(game, 90.0)
    assert game.race.finished is not None, (game.state, game.env.crash, game.env.dyn.position, game.env.strewn.kinds)


def test_o_takes_the_obstacles_away_and_puts_them_back():
    game = RaceGame(seed=3, laps=1, obstacles=True)
    count = len(game.env.strewn.kinds)
    assert count and f"{count} obstacles (O)" in game.course_note
    full = len(game.env.world.obstacles)
    game.env.use_camera(False)
    fly(game, 60.0)
    assert game.best_lap is not None
    game.set_obstacles(True)  # (as it is already: nothing happens)
    assert game.best_lap is not None
    game.set_obstacles(False)
    assert game.state == LANDED and game.race.clock is None and game.best_lap is None and game.best_race is None
    assert len(game.env.world.obstacles) == len(rc.frames(game.race.course)) < full and "a clear track" in game.course_note
    game.set_obstacles(True)
    assert len(game.env.world.obstacles) == full
    game.new_game()
    assert game.course == 4 and game.env.strewn.kinds  # the next course has them too
    assert "a clear track" in RaceGame(seed=3).course_note  # (the game itself has none unless it is asked for them)


def test_flying_into_something_that_moves_ends_the_race():
    seed = with_movers()
    game = RaceGame(seed=seed, obstacles=True)
    env = game.env
    row, _ = env.world.movers[0]
    for _ in range(30):
        game.update(Controls(up=1.0))
    assert game.state != CRASHED
    box = env.world.obstacles[row]
    env.dyn.x, env.dyn.y, env.dyn.z = (float(v) for v in 0.5 * (box[:3] + box[3:]))
    game.update(Controls(up=1.0))
    assert game.state == CRASHED and env.crash == "obstacle"


# ---------------------------------------------------------------- the window and the page
@pytest.mark.parametrize("view", ["room", "chase"])
def test_the_window_shows_things_moving(view):
    from play_manual import App

    seed = with_movers()
    game = RaceGame(seed=seed, obstacles=True)
    app = App(game, view, window=False)
    renderer, world = app.renderer, game.env.world
    row, mover = world.movers[0]
    app.show_help = False
    if view == "chase":  # stand in front of it, and look at it
        x, y, z = (0.5 * (mover.box[k] + mover.box[k + 3]) for k in range(3))
        inward = 1.0 if x < HUGE[0] / 2 else -1.0
        game.env.dyn.x, game.env.dyn.y, game.env.dyn.z = x + 9.0 * inward, y, z
        half = 0.0 if inward < 0 else math.pi / 2
        game.env.dyn.qw, game.env.dyn.qz = math.cos(half), math.sin(half)
    pictures = []
    for t in (0.25, 0.75):  # at one end of its slide and at the other
        world.move((t - mover.phase) * mover.period)
        for _ in range(3):
            renderer.draw()
        pictures.append(shown(app)[:, : renderer.view_w].astype(int).copy())
    app.close()
    changed = np.abs(pictures[0] - pictures[1]).sum(axis=2) > 30
    assert changed.sum() > (30 if view == "room" else 300)


def test_the_camera_picture_on_the_panel_is_of_the_boxes_as_they_are():
    from play_manual import App

    seed = with_movers()
    game = RaceGame(seed=seed, obstacles=True)
    app = App(game, "chase", window=False)
    world = game.env.world
    shot = app.renderer._camera_shot()
    then = shot[0].copy()
    world.move(1.0)
    assert np.array_equal(shot[0], then) and not np.array_equal(world.obstacles, then)  # (the picture is of one moment)
    game.set_obstacles(False)
    assert app.renderer._camera_shot()[0] is world.obstacles  # with nothing that moves there is nothing to copy
    app.close()


def test_the_page_is_told_where_the_boxes_that_move_are():
    from web_game import WebGame

    seed = with_movers()
    page = WebGame(seed=seed, race=True, demo=True)
    room = json.loads(page.room())
    world = page.game.env.world
    assert room["movers"] == [row for row, _ in world.movers] and len(room["boxes"]) == len(world.obstacles)
    first = json.loads(page.frame(1))
    for _ in range(40):
        state = json.loads(page.frame(1))
    assert state["room"] == room["id"]  # the same room: the page does not build it again for a box that has moved
    assert [row for row, *_ in state["movers"]] == room["movers"] and state["movers"] != first["movers"]
    for row, *corner in state["movers"]:
        assert corner == pytest.approx(world.obstacles[row, :3], abs=1e-3)
    page.key("KeyO", True)
    state = json.loads(page.frame(1))
    assert not page.game.with_obstacles and state["movers"] == [] and state["room"] != room["id"] and state["trail"] == 1
    assert not WebGame(seed=seed, race=True, clear=True).game.with_obstacles
    with pytest.raises(ValueError, match="clear is for a race"):
        WebGame(seed=seed, clear=True)
    delivery = WebGame(seed=seed, room="big")
    delivery.key("KeyO", True)  # (nothing to do with a delivery game)
    assert json.loads(delivery.frame(1))["movers"] == []


def test_the_command_line_can_ask_for_a_clear_track():
    def run(*words):
        return subprocess.run(
            [sys.executable, "play_manual.py", "--seed", "3", "--max-frames", "3", *words],
            capture_output=True, text=True, env={**os.environ, "SDL_VIDEODRIVER": "dummy"},
        )  # fmt: skip

    assert run("--race", "--clear-track").returncode == 0
    wrong = run("--clear-track")
    assert wrong.returncode == 2 and "--clear-track is for --race" in wrong.stderr
