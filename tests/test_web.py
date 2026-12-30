"""The game in a web page: the bridge to the browser (web_game.py), and what the page (play/) asks of it.

No browser is run here. The page loads the project's own Python files and runs them, so what can be checked
without one is: that those files load with nothing but numpy; that the stand-in for Gymnasium builds the same
rooms; that the bridge flies the very game the window flies; and that the page asks only for things that exist.
"""

import base64
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pygame
import pytest

from env import palette, terrain
from game import AWARE, CRASHED, EASY, FLYING, GAME_OVER, KNOWS_NOTES, LANDED, OWN_MAP, SENSORS, SPORT, TOLD_FOR, Controls, Game  # fmt: skip
import play_manual
from play_manual import App
from race_game import RaceGame
import web_game
from web_game import WebGame

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "play"
SCRIPT = (PAGE / "play.js").read_text(encoding="utf-8")
LOGIC = (PAGE / "logic.js").read_text(encoding="utf-8")  # (the page's own decisions: run for real in tests/test_page.py)

#: The window's name for each key the page knows by the browser's name.
KEYS = {
    "KeyW": pygame.K_w, "KeyS": pygame.K_s, "KeyA": pygame.K_a, "KeyD": pygame.K_d, "KeyQ": pygame.K_q,
    "KeyE": pygame.K_e, "Space": pygame.K_SPACE, "ShiftLeft": pygame.K_LSHIFT, "ShiftRight": pygame.K_RSHIFT,
    "ArrowLeft": pygame.K_LEFT, "ArrowRight": pygame.K_RIGHT, "ArrowUp": pygame.K_UP, "ArrowDown": pygame.K_DOWN,
    "Digit1": pygame.K_1, "Digit2": pygame.K_2, "Digit3": pygame.K_3, "KeyV": pygame.K_v, "KeyB": pygame.K_b, "KeyR": pygame.K_r,
    "KeyN": pygame.K_n, "KeyK": pygame.K_k, "KeyF": pygame.K_f, "KeyI": pygame.K_i, "KeyP": pygame.K_p,
    "KeyC": pygame.K_c, "KeyX": pygame.K_x, "KeyH": pygame.K_h, "KeyT": pygame.K_t,
    "KeyG": pygame.K_g, "KeyJ": pygame.K_j, "KeyO": pygame.K_o,
    "BracketLeft": pygame.K_LEFTBRACKET, "BracketRight": pygame.K_RIGHTBRACKET,
}  # fmt: skip


def sources() -> list[str]:
    """The files play.js fetches from the repository and hands to Python."""
    listed = re.search(r"const SOURCES = \[(.*?)\];", SCRIPT, re.S).group(1)
    return re.findall(r'"([^"]+)"', listed)


def same_game(seed: int, knows: str = AWARE, room: str = "huge") -> Game:
    """The game as `python play_manual.py --seed N` starts it, which is how the page starts its own."""
    return Game(seed, 4, True, EASY, 3, "any", None, knows=knows, room=room, kinds=terrain.ALL_STYLES)


def window(seed: int) -> App:
    """The game in its window (no window is opened)."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    return App(same_game(seed), window=False)


def press(app: App, page: WebGame, code: str, down: bool = True) -> None:
    """The same key, in the window and on the page."""
    app.handle(pygame.event.Event(pygame.KEYDOWN if down else pygame.KEYUP, key=KEYS[code]))
    page.key(code, down)


# ---------------------------------------------------------------- it loads with numpy and nothing else
LOADS_ALONE = r"""
import json, sys

class Refuse:  # the browser has none of these: loading one here would be a file the page cannot have
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("pygame", "torch", "scipy", "stable_baselines3", "matplotlib", "pytest"):
            raise ImportError(name + " is not there in a browser")

sys.meta_path.insert(0, Refuse())
sys.path.insert(0, sys.argv[1])  # the stand-in for Gymnasium, as the page supplies it
sys.path.insert(1, sys.argv[2])  # the project
import gymnasium, web_game
assert gymnasium.__file__.replace("\\", "/").endswith("play/gymnasium.py"), gymnasium.__file__
game = web_game.WebGame(seed=301, demo=True, knows=sys.argv[3])
states = [json.loads(game.frame(1)) for _ in range(int(sys.argv[4]))]
root = sys.argv[2].replace("\\", "/").rstrip("/") + "/"
own = sorted(
    m.__file__.replace("\\", "/")[len(root):] for m in list(sys.modules.values())
    if getattr(m, "__file__", None) and m.__file__.replace("\\", "/").startswith(root) and "/play/" not in m.__file__.replace("\\", "/")
)
print(json.dumps({"loaded": own, "room": json.loads(game.room()), "last": states[-1], "setup": json.loads(game.setup())}))
"""


def loaded_alone(knows: str = "everything", ticks: int = 240) -> dict:
    """The game loaded the way the page loads it: no pygame, no Gymnasium (the stand-in), no window. Then flown."""
    run = subprocess.run(
        [sys.executable, "-c", LOADS_ALONE, str(PAGE), str(ROOT), knows, str(ticks)],
        capture_output=True, text=True, cwd=str(ROOT), timeout=600,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr[-2000:]
    return json.loads(run.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def in_the_browser() -> dict:
    return loaded_alone()


def test_the_page_fetches_exactly_the_files_the_game_loads(in_the_browser):
    """A file left off the list is "No module named ..." on the page; one too many is a download for nothing."""
    listed = sources()
    assert sorted(listed) == in_the_browser["loaded"]
    assert len(set(listed)) == len(listed)
    for name in listed:
        assert (ROOT / name).is_file(), name


@pytest.mark.parametrize("knows", ["map", "sensors"])
def test_an_autopilot_that_has_to_look_loads_in_the_browser_too(knows):
    """Mapping the room and feeling the way use code the fully aware autopilot never touches: it must be on the list."""
    alone = loaded_alone(knows, 150)
    assert set(alone["loaded"]) <= set(sources()), set(alone["loaded"]) - set(sources())
    here = WebGame(seed=301, demo=True, knows=knows)
    states = [json.loads(here.frame(1)) for _ in range(150)]
    assert alone["last"] == states[-1]  # and it flies there what it flies here


def test_the_game_in_the_browser_is_the_game_on_a_computer(in_the_browser):
    """Loaded with the stand-in for Gymnasium and nothing but numpy, the same course is built and the same flight flown."""
    here = WebGame(seed=301, demo=True)
    states = [json.loads(here.frame(1)) for _ in range(240)]
    assert in_the_browser["room"] == json.loads(here.room())
    assert in_the_browser["room"]["boxes"]  # (a room with something in it)
    assert in_the_browser["last"] == states[-1]
    assert in_the_browser["setup"] == json.loads(here.setup())
    assert math.dist(states[-1]["position"], states[0]["position"]) > 1.0  # and it has been somewhere


def test_the_stand_in_makes_random_numbers_as_gymnasium_does():
    import importlib.util

    import gymnasium

    spec = importlib.util.spec_from_file_location("gymnasium_stand_in", PAGE / "gymnasium.py")
    stand_in = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stand_in)
    for seed in (0, 7, 301, 2**31 - 1):
        real, ours = gymnasium.Env(), stand_in.Env()
        real.reset(seed=seed)
        ours.reset(seed=seed)
        assert np.array_equal(real.np_random.random(8), ours.np_random.random(8))
        assert np.array_equal(real.np_random.integers(0, 1000, 8), ours.np_random.integers(0, 1000, 8))
        assert [a.random() for a in real.np_random.spawn(2)] == [b.random() for b in ours.np_random.spawn(2)]
    box = stand_in.spaces.Box(0, 255, shape=(32, 32, 3), dtype=np.uint8)
    both = stand_in.spaces.Dict({"camera": box})
    assert both["camera"].shape == (32, 32, 3) and both.spaces["camera"] is box


def test_the_rules_of_the_game_need_no_window():
    """game.py is what the page runs. It must never come to need pygame (play_manual.py is the window)."""
    for name in ("game.py", "web_game.py", "env/palette.py", *sources()):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(import|from) (pygame|scipy|torch|stable_baselines3)\b", text, re.M), name
    assert play_manual.Game is Game  # the window flies the same game


def test_the_site_serves_the_files_the_page_needs():
    """GitHub Pages leaves out files whose names begin with an underscore unless told to keep them."""
    config = (ROOT / "_config.yml").read_text(encoding="utf-8")
    assert re.search(r'^include:\s*\[\s*"__init__\.py"\s*\]', config, re.M)
    page = (PAGE / "index.html").read_text(encoding="utf-8")
    assert 'src="play.js"' in page and 'href="play.css"' in page and 'from "./logic.js"' in SCRIPT
    for name in ("play.js", "logic.js", "play.css", "gymnasium.py", "index.html"):
        assert (PAGE / name).is_file()
    for name in ("assets/quadcopter.obj", "assets/quadcopter.mtl"):
        assert (ROOT / name).is_file()
    # The two libraries come from a file server at fixed versions: a new release cannot change the page.
    assert re.search(r"three@\d+\.\d+\.\d+/build/three\.module\.js", page)
    assert re.search(r"pyodide/v\d+\.\d+\.\d+/full/", SCRIPT)


# ---------------------------------------------------------------- the page asks only for what there is
def test_the_page_uses_only_colours_and_numbers_the_bridge_sends():
    page = WebGame(seed=5, demo=True, knows="map")
    for code in ("KeyC", "KeyX"):
        page.key(code, True)
    state = json.loads(page.frame(1))
    setup = json.loads(page.setup())
    assert set(re.findall(r"\bC\.([A-Z_]+)\b", SCRIPT)) <= set(setup["colours"])
    assert set(re.findall(r"\bsetup\.(\w+)", SCRIPT)) <= set(setup)
    assert set(re.findall(r"\bstate\.(\w+)", SCRIPT)) <= set(state) | {"map"}
    assert set(re.findall(r"\bp\.(\w+)", SCRIPT)) <= set(state["panel"])
    assert set(re.findall(r"\broom\.(\w+)", SCRIPT)) <= set(json.loads(page.room()))
    assert set(re.findall(r"\bmapDrawn\.(\w+)", SCRIPT)) - {"heights_bytes", "seen_bytes"} <= set(page.map_drawn(page.game.autopilot.mapper))
    # ...and every method the page calls is one the bridge has.
    called = re.search(r"py = \{(.*?)\};", SCRIPT, re.S).group(1)
    for name in re.findall(r"game\.(\w+)", called):
        assert hasattr(page, name), name
    assert setup["colours"]["TARGET"] == list(palette.TARGET) and len(setup["rotors"]) == 4
    assert setup["tick"] == pytest.approx(1 / 60)


def test_a_frame_is_everything_the_page_draws():
    page = WebGame(seed=5)
    state = json.loads(page.frame(1))
    assert state["state"] == LANDED and state["view"] == "chase" and state["mode"] == EASY and not state["auto"]
    assert len(state["position"]) == 3 and len(state["quat"]) == 4 and len(state["rotors"]) == 4
    assert np.linalg.norm(state["quat"]) == pytest.approx(1.0, abs=1e-4)
    assert state["status"][0] == "SCORE 0" and state["status"][1] == "DRONES 3" and state["status"][2] == "BATTERY 100%"
    assert len(state["pads"]) == 2 and state["charger"] is not None and state["path"] == []
    assert state["hud"][-1] == "click to steer with the mouse" and len(state["footer"]) == 4
    assert state["banner"] is None or isinstance(state["banner"], str)
    panel = state["panel"]
    assert panel["battery"] == pytest.approx(1.0, abs=0.01) and len(panel["motors"]) == 4 and "camera" not in panel
    room = json.loads(page.room())
    assert room["id"] == state["room"] and room["size"] == [80.0, 60.0, 20.0] and room["course"] == 5
    assert all(len(box) == 6 for box in room["boxes"])
    assert json.loads(WebGame(seed=5, room="small").room())["size"] == [8.0, 6.0, 4.0]
    assert json.loads(WebGame(seed=5, room="big").room())["size"] == [16.0, 12.0, 5.0]


def test_a_slow_computer_flies_several_ticks_a_frame_but_never_too_many():
    page = WebGame(seed=5)
    for asked, flown in ((1, 1), (3, 3), (0, 1), (100, 8)):
        before = page.game.env.steps
        page.frame(asked)
        assert page.game.env.steps - before == flown


# ---------------------------------------------------------------- it flies the window's game
def test_the_page_flies_the_same_game_as_the_window():
    """Key for key, tick for tick: the same flight, the same words on the screen, the same score."""
    app, page = window(11), WebGame(seed=11)
    page.pointer(True)  # (the window catches the mouse as it opens; a page has to be clicked first)
    script = {
        0: [("Space", True)], 50: [("KeyW", True)], 110: [("Space", False), ("KeyD", True)], 150: [("KeyQ", True)],
        170: [("KeyQ", False), ("KeyW", False), ("Digit2", True), ("Digit2", False)], 210: [("KeyD", False), ("KeyK", True)],
        260: [("KeyV", True), ("KeyV", False), ("KeyP", True), ("KeyP", False)], 300: [("ShiftLeft", True)],
        330: [("ShiftLeft", False), ("KeyF", True), ("KeyF", False)], 600: [("KeyI", True), ("KeyI", False)],
        700: [("KeyA", True)], 720: [("KeyA", False), ("KeyR", True), ("KeyR", False)], 760: [("KeyF", True), ("KeyF", False)],
    }  # fmt: skip
    shown = {}
    real_draw = app.renderer.draw
    app.renderer.draw = lambda **said: shown.update(said)  # (what the window would have written; nothing is painted)
    for tick in range(900):
        for code, down in script.get(tick, []):
            press(app, page, code, down)
        app.frame(1)
        state = json.loads(page.frame(1))
        assert page.game.env.dyn.position == app.game.env.dyn.position, tick  # the same to the last decimal
        assert page.game.env.dyn.quat == app.game.env.dyn.quat and page.game.env.dyn.charge == app.game.env.dyn.charge, tick
        assert state["position"] == [round(float(v), 4) for v in app.game.env.dyn.position], tick
        assert state["hud"] == shown["hud"] and state["status"] == list(shown["status"]), tick
        assert state["banner"] == shown["banner"] and state["note"] == shown["note"], tick
        assert state["footer"] == list(shown["footer"])
        assert app.game.env.sensors.camera_on is page.game.env.sensors.camera_on  # (the window saves the work too)
        assert state["path"] == [[round(float(v), 3) for v in point] for point in app.renderer.path]
    app.renderer.draw = real_draw
    assert page.game.score == app.game.score and page.game.state == app.game.state
    assert page.auto and app.auto and page.game.knows == app.game.knows == OWN_MAP
    assert page.game.mode == app.game.mode == SPORT
    app.close()


@pytest.mark.parametrize("room, least", [("big", 2), ("huge", 0)])  # (25 seconds is not long in the huge room)
@pytest.mark.parametrize("knows, level", [("everything", AWARE), ("map", OWN_MAP), ("sensors", SENSORS)])
def test_the_autopilot_delivers_on_the_page_as_it_does_in_the_window(knows, level, room, least):
    page = WebGame(seed=301, demo=True, knows=knows, room=room)
    game = same_game(301, level, room)
    start, furthest = game.env.dyn.position, 0.0
    for tick in range(1500):
        page.frame(1)
        game.update(game.autopilot.controls())
        assert np.array_equal(page.game.env.dyn.position, game.env.dyn.position), tick
        furthest = max(furthest, math.dist(start, game.env.dyn.position))
    assert page.game.deliveries == game.deliveries >= least and page.game.drones == 3
    assert furthest > 5.0  # (it has been somewhere)


def test_the_camera_is_only_on_while_something_looks_through_it():
    """Taking the drone's picture is half the work of a tick, and Python in a browser is slow."""
    page = WebGame(seed=7)
    sensors = page.game.env.sensors
    page.key("Space", True)
    page.frame(4)
    assert not page.wants_pictures() and not sensors.camera_on and page.game.env.readings.camera is None
    for code, wanted in (("KeyX", True), ("KeyX", False), ("KeyC", True), ("KeyC", False)):  # the panel's own picture; the lens lines
        page.key(code, True)
        page.key(code, False)
        state = json.loads(page.frame(3))
        assert sensors.camera_on is wanted and (page.game.env.readings.camera is not None) is wanted
    assert "frustum" not in state
    page.key("Space", False)
    page.key("KeyF", True)  # the autopilot, knowing everything: it does not look
    page.frame(2)
    assert page.auto and not sensors.camera_on
    page.key("KeyI", True)  # ...mapping the room for itself: it has to
    page.frame(4)
    assert page.game.knows == OWN_MAP and sensors.camera_on and page.game.autopilot.mapper.pictures >= 1
    page.key("KeyW", True)  # the pilot takes over, and the path is still shown: the map is still being drawn
    page.frame(2)
    assert not page.auto and page.show_path and sensors.camera_on
    page.key("KeyP", True)
    page.frame(2)
    assert not page.show_path and not sensors.camera_on


def test_a_camera_turned_on_in_mid_flight_has_missed_nothing():
    """Flown by hand with the camera off, then handed to an autopilot that maps the room: from its first look the
    map, and so the flight, must be what they would have been had the camera never been off."""
    flights = []
    for off_at_first in (False, True):
        game = same_game(301, OWN_MAP)
        places = []
        for tick in range(700):
            if tick < 333:  # (an odd tick: no picture is due on it, so the one to catch up with is a tick old)
                game.env.use_camera(not off_at_first)
                game.update(Controls(up=1) if tick < 70 else Controls(turn=1))  # up, then turning on the spot
                assert (game.env.readings.camera is None) is (off_at_first and tick > 0)
            else:
                game.env.use_camera(True)
                assert game.env.readings.camera is not None
                game.update(game.autopilot.controls())
            places.append(game.env.dyn.position)
        mapper = game.autopilot.mapper
        assert game.drones == 3 and mapper is not None
        flights.append((places, mapper.pictures, mapper.seen.copy(), mapper.hits.copy()))
    (plain, pictures, seen, hits), (switched, pictures_2, seen_2, hits_2) = flights
    assert plain == switched and pictures == pictures_2 > 100
    assert np.array_equal(seen, seen_2) and np.array_equal(hits, hits_2) and seen.sum() > 5000


def test_a_flight_is_the_same_with_the_camera_off():
    """Turning the camera off must not change one number of the flight: the same noise is drawn for everything else."""
    from env import DroneEnv

    flown = []
    for on in (True, False):
        env = DroneEnv()
        env.sensors.camera_on = on
        env.reset(seed=3)
        rng = np.random.default_rng(0)
        for _ in range(200):
            observation, *_ = env.step(rng.uniform(0.3, 0.8, size=4).astype(np.float32))
        assert observation["camera"].shape == (32, 32, 3)  # (black, with the camera off: the same shape)
        assert (env.readings.camera is None) is not on and bool(observation["camera"].any()) is on
        flown.append((env.dyn.position, env.readings.gyro, env.readings.below, observation["telemetry"].tolist()))
    assert flown[0] == flown[1]


# ---------------------------------------------------------------- keys and mouse
def test_the_keys_do_on_the_page_what_they_do_in_the_window():
    page = WebGame(seed=3)
    assert set(web_game.FLIGHT_KEYS) | set(web_game.MODE_KEYS) <= set(KEYS)
    assert {KEYS[code] for code in web_game.FLIGHT_KEYS} == set(play_manual.FLIGHT_KEYS) - {pygame.K_LCTRL}
    keys_listed = set(re.findall(r'"([A-Z]\w+)"', re.search(r"const GAME_KEYS = new Set\(\[(.*?)\]\)", SCRIPT, re.S).group(1)))
    assert keys_listed == set(KEYS) | {"KeyM"}  # (M frees the mouse: the page's own business)
    page.key("Digit2", True)
    assert page.game.mode == SPORT
    page.key("Digit1", True)
    assert page.game.mode == EASY
    for code, view in (("KeyV", "fpv"), ("KeyV", "chase"), ("KeyB", "room"), ("KeyV", "fpv"), ("KeyB", "room"), ("KeyB", "chase")):
        page.key(code, True)
        page.key(code, False)
        assert page.view == view
    page.key("KeyH", True)
    assert json.loads(page.frame(1))["footer"] == ["H  show the keys"]
    page.key("KeyV", True)
    page.key("KeyV", True)  # a key held down repeats itself: only the first press counts
    assert page.view == "fpv"
    room, trail = page.room_id(), page.trail
    page.key("KeyN", True)
    assert page.room_id() != room and page.trail == trail + 1 and page.game.course == 4
    page.key("BracketRight", True)
    assert json.loads(page.frame(1))["orbit"] == 1
    page.let_go()  # the page lost the keyboard: no key-up will come
    assert not page.held and json.loads(page.frame(1))["orbit"] == 0


def test_the_keys_for_places_missions_and_obstacles_do_the_same_in_the_window_and_on_the_page():
    def alike(app, page):
        """One frame of each, and then: is it the same game, in the same room, with the same thing to do?"""
        app.frame(1)
        state, a, b = json.loads(page.frame(1)), app.game, page.game
        assert a.env.world.boxes() == b.env.world.boxes() and a.env.world.scene == b.env.world.scene
        assert a.course == b.course and a.pad == b.pad and a.aim == b.aim and a.gates_drawn == b.gates_drawn
        assert a.course_note in state["hud"] and (not a.mission_note or a.mission_note in state["hud"])

    app, page = window(11), WebGame(seed=11)
    places, missions = [], []
    for code, said in ("KeyG", places), ("KeyJ", missions), ("KeyG", places), ("KeyJ", missions), ("KeyO", []):
        trail = page.trail
        press(app, page, code)
        press(app, page, code, False)
        alike(app, page)
        assert page.trail == trail + (code != "KeyO")  # (a delivery game has no track to clear)
        said.append((app.game.place, page.game.place) if code == "KeyG" else (app.game.mission, page.game.mission))
    assert places == [("forest", "forest"), ("canyon", "canyon")] and missions == [("courier", "courier"), ("rings", "rings")]
    app.close()

    app, page = App(RaceGame(seed=3, obstacles=True), window=False), WebGame(seed=3, race=True)
    for code, there in ("KeyO", False), ("KeyG", False), ("KeyJ", False), ("KeyO", True):
        press(app, page, code)
        press(app, page, code, False)
        alike(app, page)
        assert app.game.with_obstacles == page.game.with_obstacles == there
    app.close()


def test_a_flight_key_takes_the_controls_back_and_a_demonstration_cannot_be_interrupted():
    page = WebGame(seed=3)
    page.key("KeyF", True)
    page.frame(30)
    assert page.auto and page.show_path and page.game.state == FLYING
    page.key("KeyX", True)  # not a key that flies
    page.key("ArrowUp", True)  # nor is this (it does nothing in the game)
    page.frame(1)
    assert page.auto
    page.key("KeyS", True)
    page.frame(1)
    assert not page.auto and page.show_path

    demo = WebGame(seed=3, demo=True)
    for code in ("KeyW", "KeyF", "Space"):
        demo.key(code, True)
    demo.pointer(True)
    demo.drag(True)
    demo.mouse(120.0)
    demo.frame(1)
    assert demo.auto and not demo.mouse_look and not demo.dragging and demo.mouse_dx == 0.0


def test_the_mouse_steers_only_while_the_page_has_hold_of_it():
    def turned(page: WebGame) -> float:
        yaw = json.loads(page.frame(1))["panel"]["euler"][2]
        for _ in range(90):
            last = json.loads(page.frame(1))["panel"]["euler"][2]
        return math.degrees(last - yaw)

    def airborne() -> WebGame:
        page = WebGame(seed=3, noise=False)
        page.key("Space", True)
        page.frame(8)
        for _ in range(12):
            page.frame(8)
        page.key("Space", False)
        return page

    page = airborne()
    page.mouse(300.0)  # the pointer is free: moving it is not steering
    assert abs(turned(page)) < 1.0
    page.pointer(True)
    for _ in range(3):
        page.mouse(100.0)  # 300 pixels to the right...
    assert turned(page) == pytest.approx(-45.0, abs=3.0)  # ...is an eighth of a turn to the right
    page.pointer(False)
    page.drag(True)  # the right button held down steers too
    page.mouse(-100.0)
    assert turned(page) == pytest.approx(15.0, abs=2.0)
    page.drag(False)
    page.mouse(float("nan"))
    page.mouse(1e9)
    assert page.mouse_dx == 0.0


# ---------------------------------------------------------------- what it is asked for
@pytest.mark.parametrize(
    "options, says",
    [
        (dict(room="vast"), "room"), (dict(knows="nothing"), "knows"), (dict(view="top"), "view"),
        (dict(mode="manual"), "mode"), (dict(terrain_kind="lava"), "terrain"),
    ],
)  # fmt: skip
def test_the_bridge_turns_down_what_it_does_not_know(options, says):
    with pytest.raises(ValueError, match=says):
        WebGame(seed=1, **options)


def test_the_address_chooses_the_game():
    """play/?seed=7&room=small&knows=map&view=first&mode=sport&terrain=hills&demo=1"""
    page = WebGame(seed=7, room="small", knows="map", view="first", mode="sport", terrain_kind="hills", demo=True)
    state, room = json.loads(page.frame(1)), json.loads(page.room())
    assert room["course"] == 7 and room["terrain"] == "hills" and room["size"][0] == 8.0
    assert state["view"] == "fpv" and state["auto"] and page.game.knows == OWN_MAP and page.game.mode == SPORT
    asked = re.search(r"export function options\(search\) \{(.*?)\n\}", LOGIC, re.S).group(1)
    for name in ("seed", "room", "knows", "view", "mode", "terrain", "demo"):
        assert f'"{name}"' in asked  # (what the page makes of an address is run for real in tests/test_page.py)


def test_the_map_an_exploring_autopilot_draws_reaches_the_page():
    page = WebGame(seed=301, demo=True, knows="map")
    maps = []
    for _ in range(240):
        state = json.loads(page.frame(1))
        assert state["mapping"]
        if "map" in state:
            maps.append(state["map"])
    assert len(maps) == 240 // web_game.MAP_EVERY
    drawn = maps[-1]
    nx, ny = drawn["shape"]
    seen = np.frombuffer(base64.b64decode(drawn["seen"]), dtype=np.uint8).reshape(nx, ny)
    heights = np.frombuffer(base64.b64decode(drawn["heights"]), dtype=np.uint8).reshape(nx, ny)
    assert (nx * drawn["cell"], ny * drawn["cell"]) == (80.0, 60.0)
    assert 0 < seen.sum() < seen.size and heights.max() > 0  # some of the room looked at, and something found in it
    first = np.frombuffer(base64.b64decode(maps[0]["seen"]), dtype=np.uint8)
    assert first.sum() < seen.sum()  # more of it than at the start
    assert not json.loads(WebGame(seed=301, demo=True).frame(1))["mapping"]  # knowing everything, there is no map to draw


def test_the_drones_own_picture_reaches_the_page_when_asked_for():
    page = WebGame(seed=5)
    page.key("KeyX", True)
    pictures = 0
    for _ in range(9):
        panel = json.loads(page.frame(1))["panel"]
        if "camera" in panel:
            pictures += 1
            raw, n = base64.b64decode(panel["camera"]), panel["camera_size"]
            assert n == 32 and len(raw) == n * n * 3
            assert np.array_equal(np.frombuffer(raw, dtype=np.uint8).reshape(n, n, 3), page.game.env.readings.camera)
    assert pictures == 9 // web_game.PANEL_EVERY
    page.key("KeyC", True)
    corners = json.loads(page.frame(1))["frustum"]
    assert len(corners) == 4 and all(len(corner) == 3 for corner in corners)


# ---------------------------------------------------------------- found by the second audit
def test_a_demonstration_carries_on_by_itself_when_a_drone_is_lost():
    """Nobody is at the keys of a demonstration, and a phone has none: it must not wait for R for ever."""
    page = WebGame(seed=5, demo=True, drones=2)
    course = page.game.course
    for _ in range(120):
        state = json.loads(page.frame(1))
    assert page.game.state == FLYING
    page.game.env.dyn.charge = 0.002  # the battery gives out in mid-air
    for _ in range(600):
        state = json.loads(page.frame(1))
        if page.game.state == CRASHED:
            break
    assert page.game.state == CRASHED and page.game.drones == 1
    assert state["banner"].startswith("CRASHED") and state["note"] == "the next drone is on its way"
    trail, waited = state["trail"], 0
    while page.game.state == CRASHED:
        state = json.loads(page.frame(1))
        waited += 1
        assert waited < 600
    assert waited == pytest.approx(web_game.DEMO_WAIT * 60, abs=2)  # long enough to read what happened
    assert page.game.drones == 1 and state["trail"] == trail + 1 and page.game.env.dyn.charge == 1.0
    for _ in range(120):
        page.frame(1)
    assert page.game.state == FLYING  # and it is flying again
    page.game.env.dyn.charge = 0.002  # the last drone
    for _ in range(600):
        state = json.loads(page.frame(1))
        if page.game.state == GAME_OVER:
            break
    assert page.game.state == GAME_OVER and state["note"] == "the next course is coming up"
    for _ in range(int(web_game.DEMO_WAIT * 60) + 2):
        state = json.loads(page.frame(1))
    assert page.game.course == course + 1 and page.game.drones == 2 and page.game.state != GAME_OVER
    # A pilot at the keys is left to press R in their own time.
    mine = WebGame(seed=5, drones=2)
    mine.key("Space", True)
    for _ in range(90):
        mine.frame(1)
    mine.game.env.dyn.charge = 0.002
    for _ in range(900):
        state = json.loads(mine.frame(1))
    assert mine.game.state == CRASHED and state["note"].startswith("press R")


def test_the_big_message_keeps_clear_of_the_lines_above_it_on_the_page_too():
    from env import rendering

    assert web_game.BANNER_CLEAR == rendering.BANNER_CLEAR  # (the window's number: the page cannot load that file)
    page = WebGame(seed=5, demo=True, knows="sensors")
    lowered = set()
    for _ in range(200):
        state = json.loads(page.frame(1))
        assert state["banner_lower"] == max(0, len(state["hud"]) - web_game.BANNER_CLEAR)
        lowered.add(state["banner_lower"])
    assert max(lowered) >= 1  # (an autopilot feeling its way writes more lines than the message clears as it is)
    assert re.search(r"fillText\(state\.banner, cx, 110 \+ 19 \* state\.banner_lower\)", SCRIPT)
    assert re.search(r"fillText\(state\.note, cx, 142 \+ 19 \* state\.banner_lower\)", SCRIPT)


@pytest.mark.parametrize("knows", ["everything", "map", "sensors"])
def test_whatever_is_pressed_the_page_is_sent_text_a_browser_can_read(knows):
    """A browser's JSON.parse refuses NaN and Infinity, which Python's json writes without a murmur."""
    def strict(text: str) -> dict:
        return json.loads(text, parse_constant=lambda word: pytest.fail(f"{word} in what the page is sent"))

    rng = np.random.default_rng(7)
    page = WebGame(seed=9, room="small", knows=knows, drones=1, drain=40.0)
    codes = [*KEYS, "ControlLeft", "Enter"]
    over = False
    for frame in range(900):
        for _ in range(int(rng.integers(0, 3))):
            page.key(str(rng.choice(codes)), bool(rng.integers(0, 2)))
        if frame % 7 == 0:
            page.pointer(bool(rng.integers(0, 2)))
            page.mouse(float(rng.choice([3.0, -40.0, 1e30, float("nan"), float("inf")])))
        state = strict(page.frame(int(rng.integers(1, 5))))
        over = over or state["state"] == GAME_OVER
        if frame == 450:
            page.game.env.dyn.charge = 0.0005  # (so that the game is certainly lost once on the way)
    assert over  # it was lost, R or N was pressed among the rest, and nothing went wrong
    strict(page.room()), strict(page.setup())


def test_i_says_what_it_has_been_set_to_on_the_page_as_in_the_window():
    """With the autopilot off and no path shown: the line comes up for a few seconds, the same in both."""
    app, page = window(11), WebGame(seed=11)
    page.pointer(True)  # (the window catches the mouse as it opens; a page has to be clicked first)
    shown = {}
    app.renderer.draw = lambda **said: shown.update(said)
    app.frame(1)
    notes = tuple(KNOWS_NOTES.values())
    assert not any(line.startswith(notes) for line in json.loads(page.frame(1))["hud"])
    press(app, page, "KeyI")
    press(app, page, "KeyI", False)
    for tick in range(int(60 * TOLD_FOR) + 10):
        app.frame(1)
        state = json.loads(page.frame(1))
        assert state["hud"] == shown["hud"], tick
        if tick < 60 * TOLD_FOR - 10:
            assert KNOWS_NOTES[OWN_MAP] + "  (I)" in state["hud"], tick
    assert not any(line.startswith(notes) for line in state["hud"])
    assert not page.auto and not page.show_path and page.game.knows == app.game.knows == OWN_MAP
    app.close()


def test_one_jerk_of_the_mouse_is_no_more_than_150_pixels_and_letting_go_lets_go_of_the_drag_too():
    page = WebGame(seed=3)
    page.pointer(True)
    page.mouse(1e9)  # (a browser can report a wild jump when the pointer is caught or let go)
    assert page.mouse_dx == 150.0
    page.mouse(-1e9)
    page.mouse(-40.0)
    assert page.mouse_dx == -40.0
    page.pointer(False)
    assert page.mouse_dx == 0.0
    page.drag(True)  # the right button is down, and then the page loses the keyboard: no button-up will come
    page.key("KeyW", True)
    page.let_go()
    page.mouse(60.0)
    assert not page.held and not page.dragging and page.mouse_dx == 0.0


def test_either_shift_key_comes_down():
    page = WebGame(seed=3)
    for code in ("ShiftLeft", "ShiftRight"):
        page.key(code, True)
        assert page.controls().up == -1
        page.key(code, False)
        assert page.controls().up == 0
    page.key("Space", True)
    page.key("ShiftRight", True)  # both at once cancel out, as in the window
    assert page.controls().up == 0


def test_a_slow_browser_turns_the_drone_no_further_for_the_same_move_of_the_mouse():
    """The mouse's movement is shared out between the ticks of a frame. Handed to every tick whole, a browser
    flying four ticks a frame would have turned four times as far."""
    def turned(ticks: int) -> float:
        page = WebGame(seed=3, noise=False)
        page.key("Space", True)
        for _ in range(13):
            page.frame(8)
        page.key("Space", False)
        page.pointer(True)
        before = json.loads(page.frame(1))["panel"]["euler"][2]
        page.mouse(100.0)
        page.frame(ticks)
        for _ in range(90):
            after = json.loads(page.frame(1))["panel"]["euler"][2]
        return math.degrees(after - before)

    one, four = turned(1), turned(4)
    assert one == pytest.approx(-15.0, abs=1.5)  # 100 pixels at 0.15 degrees a pixel, to the right
    assert four == pytest.approx(one, abs=0.5)


def test_the_page_is_told_when_the_autopilot_only_knows_which_way_the_pad_is():
    """Kept to its senses the autopilot is not told how far the pad is, and the page's panel must not show it."""
    feeling = WebGame(seed=5, demo=True, knows="sensors")
    assert json.loads(feeling.frame(1))["panel"]["direction_only"] is True
    assert json.loads(WebGame(seed=5, demo=True, knows="map").frame(1))["panel"]["direction_only"] is False
    mine = WebGame(seed=5, knows="sensors")  # flown by hand, the panel shows the pilot everything
    assert json.loads(mine.frame(1))["panel"]["direction_only"] is False


def test_the_page_is_told_when_the_room_has_changed_and_not_only_when_the_course_has():
    page = WebGame(seed=5)
    room = page.room_id()
    assert page.room_id() == room  # (asking does not change it)
    page.game.env.world.add_obstacle(1.0, 1.0, 0.0, 1.4, 1.4, 1.0)  # something new in the same course
    changed = page.room_id()
    assert changed != room and page.game.course == 5
    assert len(json.loads(page.room())["boxes"]) == len(page.game.env.world.obstacles)
