"""The six places: a forest, a canyon, a downtown, a warehouse, ruins and islands. Are they fair rooms, and do they look like something?"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from env import palette, terrain
from env.drone_env import MAGNIFY, ROOMS
from env.pathfinder import Map
from env.world import PLAIN, World
from game import CRASHED, GAME_OVER, Game, demo_pilot

PLACES = terrain.PLACES


def shown(app):
    """What is on the window now, as ``(rows, columns, 3)``."""
    import pygame

    return np.transpose(pygame.surfarray.array3d(app.renderer.screen), (1, 0, 2))


def built(seed, place, room="huge", keep_out=(), amount=4):
    world = World(ROOMS[room])
    return world, terrain.generate(world, seed, place, amount, keep_out, magnify=MAGNIFY.get(room, 1.0))


def test_the_places_are_a_list_of_their_own():
    """"any" means what it always meant, and so a course number still means the course it did."""
    assert len(PLACES) == 6 and not set(PLACES) & set(terrain.ALL_STYLES)
    assert terrain.EVERY_STYLE == terrain.ALL_STYLES + PLACES
    for kinds in (terrain.STYLES, terrain.ALL_STYLES):
        for seed in range(30):
            world = World(ROOMS["big"])
            assert terrain.generate(world, seed, "any", 4, kinds=kinds) not in PLACES
            assert world.scene not in palette.SCENES  # (and the room keeps its usual colours)


@pytest.mark.parametrize("place", PLACES)
def test_a_place_is_the_same_for_the_same_number_and_different_for_another(place):
    rooms = [built(seed, place)[0] for seed in (5, 5, 6)]
    assert np.array_equal(rooms[0].obstacles, rooms[1].obstacles) and rooms[0].looks == rooms[1].looks
    assert not np.array_equal(rooms[0].obstacles, rooms[2].obstacles)
    assert built(5, place)[1] == place and rooms[0].scene == place


@pytest.mark.parametrize("room", ["small", "big", "huge"])
@pytest.mark.parametrize("place", PLACES)
def test_a_place_is_real_boxes_inside_the_room_with_a_way_through(place, room):
    size, far = np.array(ROOMS[room]), MAGNIFY.get(room, 1.0)
    for seed in range(3):
        start, end = (0.15 * size[0], 0.2 * size[1], 0.5 * far), (0.85 * size[0], 0.8 * size[1], 0.5 * far)
        balls = [(*start, 1.2 * far), (*end, 1.2 * far)]
        world, _ = built(seed, place, room, keep_out=balls)
        boxes = world.obstacles
        assert (len(boxes) or room == "small") and (boxes[:, 3:] - boxes[:, :3] > 0.0).all()
        assert (boxes[:, :3] >= -1e-9).all() and (boxes[:, 3:] <= size + 1e-9).all()
        assert not any(World._sphere_touches(box, *ball) for box in boxes.tolist() for ball in balls)
        path = Map.of_world(world, 0.25 * far, 0.5 if far == 1.0 else 1.5).find_path(start, end)
        assert path is not None, (place, room, seed)


@pytest.mark.parametrize("place", PLACES)
def test_a_place_is_made_of_its_own_stuff_in_its_own_light(place):
    world, _ = built(7, place)
    assert set(world.looks) <= set(palette.MATERIALS) and set(world.looks) != {PLAIN}
    assert len(world.looks) == len(world.obstacles) == len(world.boxes())
    light = palette.scene(place)
    assert light != palette.scene("") and set(light) == set(palette.scene(""))
    # Built again box by box (which the game does, to clear a way to a pad), everything is still made of what it was.
    again = World(ROOMS["huge"])
    for box in world.boxes():
        again.add_obstacle(*box)
    assert np.array_equal(again.obstacles, world.obstacles) and again.looks == world.looks


def test_paint_is_the_same_for_the_same_box_and_plain_boxes_are_the_old_orange():
    box = (1.0, 2.0, 0.0, 3.0, 4.0, 5.0)
    assert palette.paint("brick", box) == palette.paint("brick", box)
    assert palette.paint("box", box) == (palette.OBSTACLE, palette.OBSTACLE) == palette.paint("no such stuff", box)
    shades = {palette.paint("brick", (x, 2.0, 0.0, x + 1, 3.0, 1.0)) for x in range(20)}
    assert 1 < len(shades) < 20  # (not all one shade, and not all different)
    assert all(0 <= v <= 255 for look in palette.MATERIALS for side in palette.paint(look, box) for v in side)


# ---------------------------------------------------------------- in the game
def test_g_goes_round_the_places_on_the_same_course():
    game = Game(seed=7, room="big", terrain="any", kinds=terrain.ALL_STYLES)
    first, seen = game.env.world.obstacles.copy(), []
    for _ in range(len(PLACES) + 1):
        game.next_place()
        seen.append((game.place, game.course, game.env.terrain_built))
    assert [place for place, _, _ in seen] == [*PLACES, "any"] and {course for _, course, _ in seen} == {7}
    assert [kind for _, _, kind in seen[:-1]] == list(PLACES)
    assert np.array_equal(game.env.world.obstacles, first)  # back where it began: the very same room


@pytest.mark.parametrize("place", PLACES)
def test_a_place_keeps_its_looks_through_a_crash_and_a_new_drone(place):
    game = Game(seed=3, room="big", terrain=place, kinds=terrain.ALL_STYLES)
    boxes = game.env.world.boxes()
    assert any(look != PLAIN for *_, look in boxes) and game.env.world.scene == place
    game.respawn()
    assert game.env.world.boxes() == boxes and game.env.world.scene == place


@pytest.mark.parametrize("place, room, seed", [("islands", "huge", 50), ("islands", "big", 12), ("forest", "big", 12), ("warehouse", "small", 0)])
def test_nothing_hangs_over_the_start(place, room, seed):
    """An island half a metre over the pad shut the drone in: on course 50 the autopilot never took off."""
    game = Game(seed=seed, room=room, terrain=place, kinds=terrain.ALL_STYLES)
    x, y = game.home
    over = [box for box in game.env.world.obstacles.tolist() if box[0] - 1.0 < x < box[3] + 1.0 and box[1] - 1.0 < y < box[4] + 1.0]
    assert not over
    assert game._can_get_to(*game.home) and game._ways[1] is not None  # (None: the planner has nowhere to begin)


@pytest.mark.parametrize("place", PLACES)
def test_a_small_room_is_not_an_empty_one(place):
    counts = [len(Game(seed=seed, room="small", terrain=place).env.world.obstacles) for seed in range(12)]
    assert sorted(counts)[2] >= 2, counts  # (the way to the pads is always cleared, so now and then little is left)


@pytest.mark.parametrize("place", PLACES)
def test_the_autopilot_delivers_in_every_place(place):
    game = Game(seed=4, room="big", terrain=place, kinds=terrain.ALL_STYLES)
    for _ in range(60 * 30):
        game.update(demo_pilot(game))
        assert game.state not in (CRASHED, GAME_OVER), (place, game.env.crash, game.env.dyn.position)
        if game.deliveries >= 2:
            return
    pytest.fail(f"{game.deliveries} deliveries in half a minute in the {place}")


# ---------------------------------------------------------------- on the screen
def test_the_window_paints_each_place_in_its_own_colours():
    from env.rendering import CHASE, ROOM
    from play_manual import App

    game = Game(seed=7, room="big", kinds=terrain.ALL_STYLES)
    app = App(game, CHASE, window=False)
    pictures = []
    for _ in range(3):
        game.next_place()
        for view in (CHASE, ROOM):
            app.renderer.view_mode = view
            app.frame(1)
            app.frame(1)
            pictures.append(shown(app).copy())
    app.close()
    for a in range(len(pictures)):
        for b in range(a):
            assert np.mean(np.abs(pictures[a].astype(int) - pictures[b].astype(int))) > 2.0


def test_the_page_is_sent_what_everything_is_made_of():
    from web_game import WebGame

    page = WebGame(seed=7, room="big", terrain_kind="forest")
    room, state = json.loads(page.room()), json.loads(page.frame(1))
    world = page.game.env.world
    assert room["terrain"] == "forest" and len(room["paints"]) == len(room["boxes"]) == len(world.obstacles)
    sides, top = palette.paint(world.looks[0], world.obstacles[0].tolist())
    assert room["paints"][0] == [*sides, *top]
    assert room["scene"] == {name: list(colour) for name, colour in palette.scene("forest").items()}
    assert state["room"] == room["id"]
    page.key("KeyG", True)
    state = json.loads(page.frame(1))
    assert page.game.place == "canyon" and state["room"] != room["id"] and state["trail"] == 1
    # In a race there is no other place to go to.
    race = WebGame(seed=7, race=True)
    before = json.loads(race.room())["id"]
    race.key("KeyG", True)
    assert json.loads(race.room())["id"] == before


def test_the_command_line_takes_a_place():
    done = subprocess.run(
        [sys.executable, "play_manual.py", "--terrain", "canyon", "--room", "big", "--demo", "--seed", "3", "--max-frames", "30"],
        capture_output=True, text=True, env={**os.environ, "SDL_VIDEODRIVER": "dummy"},
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
