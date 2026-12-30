"""The missions (missions.py): parcels, rings, photographs, somebody lost, and a campaign of all four."""

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import missions
from env import terrain
from env.palette import TARGET
from game import AWARE, CRASHED, GAME_OVER, KNOWS_WORDS, LANDED, Controls, Game, demo_pilot
from missions import (
    BLUE, CAMPAIGN, COURIER, DELIVERY, DROP, FIND, INSPECT, LAND, LOAD, LOOK, MISSIONS, RESCUE, RING, RINGS, TOUR, Searcher,
    distance, strength,
)  # fmt: skip


def shown(app):
    """What is on the window now, as ``(rows, columns, 3)``."""
    import pygame

    return np.transpose(pygame.surfarray.array3d(app.renderer.screen), (1, 0, 2))


def play(mission, seed=7, room="big", **more):
    return Game(seed=seed, room=room, mission=mission, kinds=terrain.ALL_STYLES, **more)


def put(game, x, y, z, yaw=None, velocity=(0.0, 0.0, 0.0)):
    """Put the drone somewhere in the air, holding still."""
    dyn = game.env.dyn
    dyn.x, dyn.y, dyn.z = float(x), float(y), float(z)
    dyn.vx, dyn.vy, dyn.vz = velocity
    if yaw is not None:
        dyn.qw, dyn.qx, dyn.qy, dyn.qz = math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)


def fly(game, seconds, until=lambda game: False):
    for _ in range(int(60 * seconds)):
        game.update(demo_pilot(game))
        assert game.state not in (CRASHED, GAME_OVER), (game.tasks.note, game.env.crash, game.env.dyn.position)
        if until(game):
            return True
    return False


# ---------------------------------------------------------------- what there is
def test_the_plain_game_has_no_missions_in_it():
    game = Game(seed=7)
    assert game.tasks is None and game.mission == DELIVERY and game.mission_note is None and game.signal is None
    assert game.parcels == 0 and game.gates_drawn == [] and game.beacon == (*game.pad, game.pad_height)
    assert Game(seed=7, mission=DELIVERY).tasks is None
    with pytest.raises(ValueError, match="no such mission"):
        Game(seed=7, mission="laundry")


@pytest.mark.parametrize("mission", MISSIONS[1:])
def test_a_course_has_the_same_missions_for_everyone(mission):
    a, b, other = play(mission), play(mission), play(mission, seed=8)
    assert a.tasks.steps == b.tasks.steps and a.pad == b.pad
    assert other.pad != a.pad or other.tasks.steps != a.tasks.steps
    assert a.score == 0 and a.mission == mission and a.tasks.level == 1
    # The room itself is the one the plain game has on this course.
    plain = play(None)
    assert np.array_equal(plain.env.world.obstacles, a.env.world.obstacles) and plain.home == a.home


def test_j_goes_round_the_missions_and_back_to_the_plain_game():
    game, seen = play(None), []
    boxes = game.env.world.obstacles.copy()
    for _ in MISSIONS:
        game.next_mission()
        seen.append(game.mission)
        assert game.course == 7 and game.state == LANDED and game.env.dyn.mass == game.env.dyn.airframe.mass
    assert seen == [*MISSIONS[1:], DELIVERY] and game.tasks is None
    assert np.array_equal(game.env.world.obstacles, boxes)


def test_missions_get_harder_and_a_campaign_does_all_four_in_turn():
    game = play(CAMPAIGN)
    tasks, kinds, sizes = game.tasks, [], {}
    for done in range(12):
        tasks.done = done
        tasks._begin()
        kinds.append(tasks.kind)
        sizes.setdefault(tasks.kind, []).append(len(tasks.steps))
        assert tasks.level == 1 + done // 4 and tasks.par > 0
    assert tuple(kinds[:4]) == TOUR and kinds[4:8] == kinds[:4]
    assert all(size == sorted(size) and size[-1] > size[0] for size in sizes.values()), sizes


# ---------------------------------------------------------------- parcels
def test_a_parcel_weighs_something_and_the_flight_controller_knows():
    game = play(COURIER)
    tasks, bare = game.tasks, game.env.dyn.airframe.mass
    assert [step.kind for step in tasks.steps] == [LOAD, DROP] and game.parcels == 0
    assert game.pads_drawn[1][3] == BLUE and "blue pad" in game.mission_note
    assert fly(game, 40.0, lambda g: g.parcels == 1), game.mission_note
    assert game.env.dyn.mass == pytest.approx(1.2 * bare, abs=0.006) == game.controller.mass
    assert game.pads_drawn[1][3] == TARGET and game.message[0].startswith("PARCEL ON BOARD")
    # Knocked back to its pad, it still has it. (And a new game has nothing on board.)
    game.respawn()
    assert game.parcels == 1 and game.env.dyn.mass > bare
    game.new_game()
    assert game.parcels == 0 and game.env.dyn.mass == game.controller.mass == bare


def test_a_parcel_is_set_down_whole_or_broken():
    for broken in (False, True):
        game = play(COURIER)
        assert fly(game, 40.0, lambda g: g.parcels == 1)
        score = game.score
        if broken:
            game.tasks.bump(missions.FRAGILE - 0.1)
            assert not game.tasks.broken  # (gently enough)
            game.tasks.bump(missions.FRAGILE + 0.1)
            assert game.message[0] == "PARCEL BROKEN"
        assert fly(game, 40.0, lambda g: g.tasks.done == 1), game.mission_note
        assert game.parcels == 0 and game.env.dyn.mass == game.env.dyn.airframe.mass
        assert (game.score == score) if broken else (game.score > score + 200)
        assert game.message[0].startswith("MISSION OVER" if broken else "MISSION COMPLETE")
        assert game.tasks.level == 2 and len(game.tasks.steps) == 3  # the next one: two parcels


# ---------------------------------------------------------------- rings
@pytest.mark.parametrize("room", ["small", "big", "huge"])
def test_rings_hang_in_the_open_where_they_can_be_got_to(room):
    game = play(RINGS, room=room)
    course, free = game.tasks._open_cells()
    rings = [step for step in game.tasks.steps if step.kind == RING]
    assert len(rings) == 4 and game.tasks.steps[-1].kind == LAND
    for ring in rings:
        assert free[course.cell_of(ring.at)] and 0 <= ring.facing <= 3
        assert not game.env.world.anything_within(*ring.at, 0.3 * game.scale)


def test_a_ring_is_passed_by_flying_through_it_and_not_past_it():
    game = play(RINGS)
    tasks = game.tasks
    ring = tasks.step
    x, y, z = ring.at
    assert len(game.gates_drawn) == 2 and game.gates_drawn[0][:3] == ring.at  # this one, and the one after
    assert game.beacon is None and len(game.pads_drawn) == 1 and game.aim_name == "NEXT RING"
    across = (0.0, 1.0) if ring.facing % 2 == 0 else (1.0, 0.0)
    half = 0.5 * missions.RING_SIZE
    for off, up in ((half + 0.1, 0.0), (0.0, half + 0.1)):  # just outside it
        put(game, x + off * across[0], y + off * across[1], z + up)
        tasks.tick(1 / 60)
        assert tasks.at == 0
    put(game, x + 0.8 * half * across[0], y + 0.8 * half * across[1], z)
    tasks.tick(1 / 60)
    assert tasks.at == 1 and game.score == 40 and game.gates_drawn[0][:3] == tasks.step.at


# ---------------------------------------------------------------- photographs
@pytest.mark.parametrize("seed", range(4))
def test_a_mark_is_on_a_wall_that_can_be_looked_at(seed):
    game = play(INSPECT, seed=seed, terrain="downtown")
    tasks = game.tasks
    course, free = tasks._open_cells()
    marks = [step for step in tasks.steps if step.kind == LOOK]
    assert marks
    for step in marks:
        assert free[course.cell_of(step.stand)] and tasks._sees(step.stand, step.at)
        behind = tuple(a + 0.1 * (a - s) / math.dist(step.at, step.stand) for a, s in zip(step.at, step.stand))
        assert game.env.world.collision(np.array([behind])) == "obstacle"  # there is a wall right behind it


def test_a_photograph_takes_standing_still_and_looking_at_it():
    game = play(INSPECT, terrain="downtown")
    tasks = game.tasks
    step = tasks.step
    way = math.atan2(step.at[1] - step.stand[1], step.at[0] - step.stand[0])
    put(game, *step.stand, yaw=way + math.pi)
    tasks.tick(0.5)
    assert tasks.held == 0.0 and "turn the nose" in tasks.instruction
    put(game, *step.stand, yaw=way, velocity=(1.5, 0.0, 0.0))
    tasks.tick(0.5)
    assert tasks.held == 0.0 and "stop here" in tasks.instruction
    put(game, *step.stand, yaw=way)
    tasks.tick(0.75)
    assert "50%" in tasks.instruction and tasks.at == 0
    put(game, *step.stand, yaw=way, velocity=(1.5, 0.0, 0.0))  # it moved: from the beginning
    tasks.tick(0.1)
    put(game, *step.stand, yaw=way)
    tasks.tick(0.9)
    assert tasks.at == 0
    tasks.tick(0.7)
    assert tasks.at == 1 and game.score == 60


# ---------------------------------------------------------------- somebody lost
def test_the_signal_only_says_how_far():
    away = np.linspace(0.0, 80.0, 60)
    heard = [strength(a, 4.0) for a in away]
    assert heard[0] == 1.0 and all(a > b > 0.0 for a, b in zip(heard, heard[1:]))
    assert strength(missions.FADES * 4.0, 4.0) == pytest.approx(0.5)
    assert [distance(s, 4.0) for s in heard] == pytest.approx(away.tolist(), abs=1e-6)


def test_nothing_on_the_screen_gives_away_where_they_are():
    from web_game import WebGame

    page = WebGame(seed=7, room="big", mission="rescue")
    game = page.game
    assert game.tasks.searching and game.beacon is None and [pad[:2] for pad in game.pads_drawn] == [game.home]
    assert game.env.waypoint[:2] == game.home and game.aim_name == "START PAD" and 0.0 < game.signal < 1.0
    state = json.loads(page.frame(1))
    assert state["signal"] == pytest.approx(game.signal, abs=1e-3) and state["beacon"] is None and len(state["pads"]) == 1
    near = [pair for pair in json.dumps(state).replace("[", " ").replace("]", " ").split() if f"{game.pad[0]:.3f}" in pair]
    assert not near  # (their place is nowhere in what the page is sent)
    # Found: the pad beside them lights up, and the instruments point at it.
    put(game, *game.pad, game.pad_height + 1.0)
    game.tasks.tick(1 / 60)
    assert game.tasks.step.kind == LAND and game.signal is None and game.beacon == (*game.pad, game.pad_height)
    assert game.env.waypoint[:2] == game.pad and json.loads(page.frame(1))["signal"] is None


def test_they_are_not_found_through_a_wall_until_right_beside_them():
    game = play(RESCUE)
    game.env.world.clear()
    x, y = game.pad
    side = 1.0 if x < 8.0 else -1.0
    game.env.world.add_obstacle(*sorted((x + side * 1.2, x + side * 1.4))[:1], 0.0, 0.0, max(x + side * 1.2, x + side * 1.4), 12.0, 5.0)
    game.pad_height = 0.0
    put(game, x + side * 2.0, y, 1.0)
    game.tasks.tick(1 / 60)
    assert game.tasks.searching  # near enough, but there is a wall in between
    put(game, x + side * 0.9, y, 1.0)
    game.tasks.tick(1 / 60)
    assert not game.tasks.searching


def test_the_searcher_works_out_where_they_are_from_a_few_readings():
    rng = np.random.default_rng(3)
    for scale, size in ((1.0, (16.0, 12.0, 5.0)), (4.0, (80.0, 60.0, 20.0))):
        for _ in range(20):
            lost = rng.uniform(0.1, 0.9, 2) * size[:2]
            here = rng.uniform(0.1, 0.9, 2) * size[:2]
            told = Searcher(here, scale, size)
            flown = 0.0
            while math.dist(here, lost) > missions.FOUND_ANYWAY * scale and flown < 5.0 * max(size):
                told.listen(here, strength(math.dist(here, lost), scale))
                if math.dist(here, told.guess) < 0.6 * scale:
                    told.nobody_here(here)
                way = np.array(told.guess) - here
                step = min(0.5 * scale, float(np.linalg.norm(way)))
                here = here + step * way / max(1e-9, np.linalg.norm(way))
                flown += step
            assert math.dist(here, lost) <= missions.FOUND_ANYWAY * scale, (scale, lost, here)


def test_a_searcher_that_does_not_know_where_in_the_room_it_is_finds_them_too():
    """Kept to its senses, the drone only knows how far it has come. Shift the whole world and it makes no difference."""
    lost, there = np.array([9.0, 4.0]), []
    for shift in (np.zeros(2), np.array([100.0, -50.0])):
        here = np.array([2.0, 2.0]) + shift
        told = Searcher(here, 1.0)
        for _ in range(25):
            told.listen(here, strength(math.dist(here, lost + shift), 1.0))
            if math.dist(here, told.guess) < 0.6:
                told.nobody_here(here)
            way = np.array(told.guess) - here
            here = here + min(0.5, float(np.linalg.norm(way))) * way / max(1e-9, np.linalg.norm(way))
            if math.dist(here, lost + shift) < missions.FOUND_ANYWAY:
                break
        there.append(here - shift)
    assert all(math.dist(place, lost) < missions.FOUND_ANYWAY for place in there), there


def test_coming_home_ends_a_rescue_where_it_began():
    game = play(RESCUE)
    began = (*game.home, game.home_height)
    assert [step.kind for step in game.tasks.steps] == [FIND, LAND, LAND] and game.tasks.steps[-1].home == began
    assert fly(game, 90.0, lambda g: g.tasks.done == 1), game.mission_note
    assert math.dist(game.env.dyn.position[:2], began[:2]) < 0.6


# ---------------------------------------------------------------- the autopilot
@pytest.mark.parametrize("seed", [3, 11])
@pytest.mark.parametrize("mission", TOUR)
def test_the_autopilot_finishes_each_sort_of_mission(mission, seed):
    game = play(mission, seed=seed, knows=AWARE)
    assert fly(game, 90.0, lambda g: g.tasks.done == 1), game.mission_note


@pytest.mark.parametrize("knows", ["map", "sensors"])
@pytest.mark.parametrize("mission", TOUR)
def test_so_does_one_that_knows_less(mission, knows):
    game = play(mission, seed=11, terrain="ruins", knows=KNOWS_WORDS[knows])
    assert fly(game, 110.0, lambda g: g.tasks.done == 1), game.mission_note


def test_the_battery_comes_before_the_mission():
    game = play(RINGS)
    fly(game, 2.0)
    game.env.dyn.charge = 0.25
    assert fly(game, 40.0, lambda g: g.autopilot.to_charger)
    assert game.autopilot.aloft is None and game.autopilot.goal == game.charger


def test_a_crash_costs_a_drone_and_not_the_mission():
    game = play(RINGS)
    ring = game.tasks.step.at
    put(game, *ring)
    game.tasks.tick(1 / 60)
    assert game.tasks.at == 1
    game.env.crash = "obstacle"
    game._crashed()
    for _ in range(10):
        game.update(Controls())
    assert game.state == CRASHED and game.drones == 2
    game.respawn()
    assert game.state == LANDED and game.tasks.at == 1 and game.tasks.step.kind == RING


# ---------------------------------------------------------------- on the screen
def test_the_window_shows_how_the_mission_stands():
    from play_manual import App

    game = play(COURIER)
    app = App(game, window=False, demo=True)
    app.frame(1)
    bare = app.renderer.signal is None and app.renderer.parcels == 0 and app.renderer.waypoint_name == "PARCEL"
    assert bare
    game.tasks.loads = [0.1, 0.1]
    app.frame(1)
    assert app.renderer.parcels == 2
    app.close()
    game = play(RESCUE)
    app = App(game, window=False)
    app.frame(1)
    assert app.renderer.signal == game.signal and app.renderer.waypoint_name == "START PAD"
    app.close()


def test_the_light_over_a_blue_pad_is_blue():
    from play_manual import App

    def most_like(colour):
        """How many pixels of the light over the pad (over the pad: nothing of the pad itself) look like this."""
        x, y, foot = app.renderer.beacon
        proj = app.renderer._make_projection()
        px, py = proj._pixel_array(proj.camera([(x, y, foot + 1.4)]))[0]
        around = shown(app)[int(py) - 25 : int(py) + 25, int(px) - 25 : int(px) + 25].astype(int)
        return int((np.abs(around - colour).sum(axis=2) < 90).sum())

    app = App(play(COURIER, seed=4), "room", window=False)
    app.game.env.world.obstacles = np.zeros((0, 6))
    app.frame(1)
    assert app.game.tasks.step.kind == LOAD and app.renderer.beacon == app.game.beacon
    assert most_like(BLUE) > 20 and most_like(TARGET) == 0
    app.game.tasks.step.kind = LAND  # the very same pad, green
    app.frame(1)
    assert most_like(TARGET) > 20 and most_like(BLUE) == 0
    app.close()


@pytest.mark.parametrize("tip", [0.0, math.pi])
def test_parcels_are_painted_under_the_drone(tip):
    from play_manual import App

    game = play(COURIER)
    app = App(game, window=False)
    put(game, 8.0, 6.0, 2.5)
    dyn = game.env.dyn
    dyn.qw, dyn.qx, dyn.qy, dyn.qz = math.cos(tip / 2), math.sin(tip / 2), 0.0, 0.0  # (the right way up, and on its back)
    pictures = []
    for count in (0, 3):
        app.renderer.parcels = count
        for _ in range(2):
            app.renderer.draw()
        pictures.append(shown(app)[:, : app.renderer.view_w].astype(int).copy())
    app.close()
    changed = (np.abs(pictures[0] - pictures[1]).sum(axis=2) > 30).sum()
    assert changed > (150 if tip else 20)  # (seen from behind and above, most of them are hidden by the drone)


def test_the_page_plays_missions():
    from web_game import WebGame

    page = WebGame(seed=7, room="big", mission="rings", demo=True)
    state = json.loads(page.frame(1))
    assert any(line.startswith("RINGS 1  (1 of 5)") for line in state["hud"]) and len(state["gates"]) == 2
    assert state["parcels"] == 0 and state["signal"] is None and state["aim_name"] == "NEXT RING"
    page.key("KeyJ", True)
    state = json.loads(page.frame(1))
    assert page.game.mission == INSPECT and state["trail"] == 1 and len(state["gates"]) == 1
    for wrong, says in ((dict(mission="laundry"), "mission must be one of"), (dict(mission="rings", race=True), "mission is for the delivery game")):
        with pytest.raises(ValueError, match=says):
            WebGame(seed=7, **wrong)


def test_the_command_line_takes_a_mission():
    def run(*words):
        return subprocess.run(
            [sys.executable, "play_manual.py", "--seed", "3", "--max-frames", "30", *words],
            capture_output=True, text=True, env={**os.environ, "SDL_VIDEODRIVER": "dummy"},
        )  # fmt: skip

    done = run("--mission", "campaign", "--room", "big", "--demo")
    assert done.returncode == 0, done.stderr
    wrong = run("--race", "--mission", "rings")
    assert wrong.returncode == 2 and "--mission is for the delivery game" in wrong.stderr
