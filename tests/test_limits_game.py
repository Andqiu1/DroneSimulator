"""The game's rules, the window's picture, the page, the model file and the command line at their limits.

A reviewer planted small bugs in those files, one at a time, and no test noticed. Each test here fails with one
of them in: a landing beside the pad that counts, a score that is not reset, a compass that turns the wrong
way, a page that flies too many ticks in a frame, and so on.
"""

import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pytest

from game import LANDED, PAD_RADIUS, Game


def _set_down(game, x, y, height=0.0):
    """Stand the drone at a spot as if it had just flown there and touched down gently."""
    dyn = game.env.dyn
    dyn.x, dyn.y, dyn.z = x, y, height + dyn.rest_height
    game._flown, game._touchdown = True, 0.1
    game._touch_down()


# ---------------------------------------------------------------- the game's rules
def test_a_landing_just_off_the_green_pad_is_no_delivery():
    game = Game(seed=1, obstacles=0)
    off = 1.4 * PAD_RADIUS
    toward_the_middle = -off if game.pad[0] > game.env.world.size[0] / 2 else off
    _set_down(game, game.pad[0] + toward_the_middle, game.pad[1], game.pad_height)
    assert game.state == LANDED and game.deliveries == 0 and game.score == 0
    assert game.message[0] == "LANDED"


def test_a_new_game_counts_its_deliveries_from_none():
    game = Game(seed=1, obstacles=0)
    _set_down(game, *game.pad, game.pad_height)
    assert game.deliveries == 1
    game.new_game()
    assert game.deliveries == 0 and game.score == 0


def test_the_hardest_touch_of_a_flight_is_the_one_that_is_scored():
    """A drone that hits hard, bounces and settles gently has not made a soft landing."""
    game = Game(seed=1, obstacles=0)
    env = game.env
    real_step, touches = env.step, [1.2, 0.1]

    def step(action):
        result = real_step(action)
        env.touchdown_speed = touches.pop(0) if touches else None
        return result

    env.step = step
    from game import Controls

    game.update(Controls(up=1))  # take off
    game.update(Controls(up=1))
    assert not touches and game._touchdown == pytest.approx(1.2)


def test_k_does_nothing_to_a_drone_that_is_not_flying():
    game = Game(seed=1, obstacles=0)
    dice = game.rng.bit_generator.state
    game.knock()
    assert tuple(game.env.dyn.velocity) == (0.0, 0.0, 0.0)
    assert game.rng.bit_generator.state == dice  # nor are the dice that place the next pad thrown


# ---------------------------------------------------------------- the materials file
def _materials(tmp_path, text):
    from env.model import read_materials

    path = tmp_path / "some.mtl"
    path.write_text(text)
    return read_materials(path)


def test_a_material_written_with_how_see_through_it_is_reads_as_how_solid_it_is(tmp_path):
    (glass,) = _materials(tmp_path, "newmtl glass\nTr 0.25\n")
    assert glass.solid == pytest.approx(0.75)


def test_a_highlight_is_as_bright_as_its_brightest_colour(tmp_path):
    (paint,) = _materials(tmp_path, "newmtl paint\nKs 0.2 0.5 0.1\n")
    assert paint.shine == pytest.approx(0.5)


def test_a_glow_of_black_is_no_lamp(tmp_path):
    """Modelling programs write "Ke 0 0 0" for everything that does not glow: taken as a lamp, it is painted black."""
    (paint,) = _materials(tmp_path, "newmtl paint\nKd 1 0 0\nKe 0.0 0.0 0.0\n")
    assert paint.glow is None


# ---------------------------------------------------------------- reading a model file
def _model(tmp_path, obj, mtl=""):
    from env.model import Model

    (tmp_path / "it.mtl").write_text(mtl)
    (tmp_path / "it.obj").write_text(obj)
    return Model.load(tmp_path / "it.obj")


def test_a_material_named_before_its_file_is_given_still_gets_its_colour(tmp_path):
    model = _model(tmp_path, "usemtl red\nmtllib it.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", "newmtl red\nKd 1 0 0\n")
    assert model.materials[model.face_material[0]].colour == (1.0, 0.0, 0.0)


def test_a_mistake_in_a_carried_on_line_is_reported_where_the_line_begins(tmp_path):
    with pytest.raises(ValueError, match="line 4:"):
        _model(tmp_path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 \\\n x\n")


def test_a_file_that_ends_on_a_carried_on_line_keeps_that_line(tmp_path):
    model = _model(tmp_path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3 \\")
    assert model.faces == [[0, 1, 2]]


# ---------------------------------------------------------------- the page's own code (needs Node.js)
def _node(tmp_path, body):
    """Run some JavaScript with the page's logic.js as ``logic``; returns what it prints, read as JSON."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    logic = (Path(__file__).resolve().parent.parent / "play" / "logic.js").as_uri()
    script = tmp_path / "job.mjs"
    script.write_text(f"const logic = await import({json.dumps(logic)});\n{body}\n", encoding="utf-8")
    done = subprocess.run([node, str(script)], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_after_a_second_away_the_page_starts_counting_afresh(tmp_path):
    """Time spent behind another tab is not owed to the game: the first frame back flies nothing."""
    ticks = _node(tmp_path, "const pace = new logic.Pace(1 / 60, 0); pace.due(17);\nconsole.log(JSON.stringify([pace.due(1017), pace.due(1034)]));")
    assert ticks == [0, 1]


def test_one_long_frame_is_not_made_up_for_over_the_frames_that_follow(tmp_path):
    """At most a tenth of a second is owed: a hiccup must not leave the game running fast for a second afterwards."""
    total = _node(tmp_path, "const pace = new logic.Pace(1 / 60, 0); let now = 400, n = pace.due(now);\n"
                  "for (let i = 0; i < 30; i++) { now += 1000 / 60; n += pace.due(now); }\nconsole.log(JSON.stringify(n));")
    assert total <= 37


def test_the_line_under_the_picture_gives_the_time_python_takes_for_one_tick(tmp_path):
    line = _node(tmp_path, "const pace = new logic.Pace(1 / 60, 0); let now = 0, line = null;\n"
                 "while (!line) { now += 1000 / 30; const t = pace.due(now); line = pace.spent(now, t, 5 * t, 1); }\n"
                 "console.log(JSON.stringify(line));")
    assert line.startswith("Python 5.0 ms a tick")


def test_a_poor_delivery_after_a_better_game_leaves_the_best_score_alone():
    game = Game(seed=1, obstacles=0)
    game.best = 1000
    _set_down(game, *game.pad, game.pad_height)
    assert game.deliveries == 1 and game.best == 1000


def test_levelling_a_site_leaves_tall_things_standing():
    """Only low ground is cleared at first: a column three quarters of the way to the ceiling is not low ground."""
    game = Game(seed=1, obstacles=0)
    ceiling = float(game.env.world.size[2])
    game.env.world.add_obstacle(2.0, 2.0, 0.0, 2.4, 2.4, 0.75 * ceiling)
    game.env.world.add_obstacle(5.0, 3.0, 0.0, 5.4, 3.4, 0.3 * ceiling)
    assert game._blocked(2.2, 2.2, tall_only=True)
    assert not game._blocked(5.2, 3.2, tall_only=True) and game._blocked(5.2, 3.2)


def test_the_roof_a_pad_stands_on_is_never_levelled_away():
    game = Game(seed=1, obstacles=0)
    game.env.world.add_obstacle(2.0, 2.0, 0.0, 3.4, 3.4, 1.0)
    game.env.world.add_obstacle(5.0, 2.0, 0.0, 6.4, 3.4, 1.0)
    game.home, game.home_height = (2.7, 2.7), 1.0
    assert game._holds_a_pad(2.7, 2.7) and not game._holds_a_pad(5.7, 2.7)
    game.home_height = 0.0
    game.pad, game.pad_height = (5.7, 2.7), 1.0
    assert game._holds_a_pad(5.7, 2.7)  # the green pad counts too...
    assert not game._holds_a_pad(5.7, 2.7, next_pad=False)  # ...but not while a new place for it is being chosen


def test_the_unstabilised_throttle_stays_between_off_and_full():
    from game import MANUAL, Controls

    game = Game(seed=1, obstacles=0, mode=MANUAL)
    for _ in range(200):
        game._pilot(Controls(up=1))
    assert game.throttle == 1.0
    for _ in range(200):
        game._pilot(Controls(up=-1))
    assert game.throttle == 0.0


def test_two_keys_at_once_fly_no_faster_than_one():
    from game import EASY_SPEED, Controls

    game = Game(seed=1, obstacles=0)
    for _ in range(90):
        game._pilot(Controls(forward=1.0, right=1.0))
    assert math.hypot(*game._speed[:2]) == pytest.approx(EASY_SPEED, rel=0.01)


def _autopilot_in_the_air():
    """A fully aware autopilot, a second and a half into its flight to the pad in an empty room."""
    game = Game(seed=4, obstacles=0)
    for _ in range(90):
        game.update(game.autopilot.controls())
    assert game.autopilot.follower is not None and game.state != LANDED
    return game, game.autopilot


def test_blown_away_from_the_pad_on_the_way_down_the_autopilot_flies_back_first():
    game, pilot = _autopilot_in_the_air()
    pilot.landing = True
    dyn = game.env.dyn
    dyn.x = game.pad[0] + (-1.5 if game.pad[0] > 4.0 else 1.5)
    dyn.y = game.pad[1]
    c = pilot.controls()
    assert not pilot.landing and c.up > -1.0


def _knock_off_the_path(game, pilot):
    """Put the drone well over a metre to the side of the path and let the follower notice."""
    a, b = pilot.path[0], pilot.path[-1]
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    side = (-(b[1] - a[1]) / length, (b[0] - a[0]) / length)
    dyn = game.env.dyn
    if not 1.6 < dyn.y + 1.5 * side[1] < 4.4 or not 1.6 < dyn.x + 1.5 * side[0] < 6.4:
        side = (-side[0], -side[1])
    dyn.x, dyn.y = dyn.x + 1.5 * side[0], dyn.y + 1.5 * side[1]
    pilot.follower.update(dyn.position)
    assert pilot.follower.off_path > 0.8


def test_knocked_far_off_its_path_the_autopilot_plans_again_at_once():
    game, pilot = _autopilot_in_the_air()
    _knock_off_the_path(game, pilot)
    old, pilot._since_plan = pilot.follower, 2.0
    pilot.refresh(flying=True)
    assert pilot.follower is not old


def test_but_not_again_until_a_second_has_gone_by():
    """Off the path for a few ticks after a new plan, it must not plan afresh on every one of them."""
    game, pilot = _autopilot_in_the_air()
    _knock_off_the_path(game, pilot)
    old, pilot._since_plan = pilot.follower, 0.2
    pilot.refresh(flying=True)
    assert pilot.follower is old


def test_a_drone_on_one_foot_has_not_landed():
    game = Game(seed=1, obstacles=0)
    assert game.env.landed
    game.env.dyn.feet_on_ground = 1
    assert not game.env.landed


# ---------------------------------------------------------------- the environment, terrain and scoring
def test_battery_practice_never_starts_an_episode_nearly_flat():
    from env.drone_env import DroneEnv

    env = DroneEnv()
    env.set_battery_practice(0.0)
    assert env.lowest_charge == 0.05
    env.set_battery_practice(3.0)
    assert env.lowest_charge == 1.0


def test_each_episode_draws_the_instruments_errors_afresh():
    from env.drone_env import DroneEnv

    env = DroneEnv()
    env.reset(seed=1)
    first = list(env.sensors._gyro_bias)
    env.reset(seed=2)
    assert list(env.sensors._gyro_bias) != first
    env.reset(seed=1)
    assert list(env.sensors._gyro_bias) == first


@pytest.mark.parametrize("seed", [1, 4, 6, 8, 9, 24])
def test_nothing_stands_or_hangs_in_the_doorway_of_a_mixed_course(seed, monkeypatch):
    from env import terrain
    from env.world import World

    built = []
    real = terrain._walls

    def walls(*args, **kwargs):
        built.append(real(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(terrain, "_walls", walls)
    world = World((8.0, 6.0, 4.0))  # low enough for a hanging block to reach down to a doorway
    terrain.generate(world, seed, "mixed", amount=8)
    (wall, doorways), = built
    others = {tuple(box) for box in world.obstacles.tolist()} - {tuple(box) for box in wall}
    assert not [box for box in others for ball in doorways if World._sphere_touches(box, *ball)]


def test_settled_means_within_15_cm_for_good_and_the_final_error_is_of_the_last_5_s():
    from env.drone_env import DroneEnv
    from evaluate import PidPilot, fly_episode

    env = DroneEnv()
    distances, real = [], env.step

    def step(action):
        result = real(action)
        distances.append(result[4]["distance"])
        return result

    env.step = step
    run = fly_episode(env, PidPilot(env), seed=5000)
    last_outside = max(i for i, d in enumerate(distances) if d > 0.15)
    assert run["settle"] == pytest.approx((last_outside + 1) * env.dt)
    last = distances[-int(5.0 / env.dt):]
    assert run["error"] == pytest.approx(sum(last) / len(last), rel=1e-9)


def test_a_crashed_episode_is_counted_as_a_crash_and_left_out_of_the_averages(capsys, monkeypatch):
    import evaluate

    def flown(env, pilot, seed, charge=1.0):
        crashed = seed == 100
        error = 9.0 if crashed else 0.02
        return dict(crashed=crashed, reward=1.0, settle=2.0, seconds=20.0, past=0.01, error=error, tilt=0.5)

    class Pilot:
        name = "someone"

    monkeypatch.setattr(evaluate, "fly_episode", flown)
    evaluate.score([Pilot()], episodes=3, seed=100)
    row = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("someone"))
    assert "1/3" in row and "2/2" in row and row.count("2.0 cm") == 2 and "900" not in row


def test_a_drone_on_the_floor_with_its_rotors_still_turning_is_not_standing():
    """It has to let go: resting on its legs at part throttle is still flying, as far as the test is concerned."""
    import numpy as np

    from evaluate import PidPilot, fly_landing, landing_room

    env = landing_room()

    class NeverLetsGo(PidPilot):
        def act(self, observation, env):
            if env.landing_spot is not None and env.landed:
                return np.full(4, 0.35, dtype=np.float32)
            return super().act(observation, env)

    run = fly_landing(env, NeverLetsGo(env), seed=3000)
    assert run["battery"] > 0.99  # it did get there, and stood long enough to fill up
    assert not run["standing"] and not run["on_station"]


def test_the_wind_asked_for_blows_while_the_hovers_are_scored(monkeypatch):
    import evaluate

    seen = []

    def flown(env, pilot, seed, charge=1.0):
        seen.append(env.wind_strength)
        return dict(crashed=False, reward=1.0, settle=2.0, seconds=20.0, past=0.01, error=0.02, tilt=0.5)

    class Pilot:
        name = "someone"

    monkeypatch.setattr(evaluate, "fly_episode", flown)
    evaluate.score([Pilot()], episodes=1, seed=100, wind=3.0)
    assert seen == [3.0]


def test_standing_a_metre_from_the_station_is_not_standing_on_it(monkeypatch):
    import evaluate

    env = evaluate.landing_room()
    real = evaluate.LandingApproach

    def elsewhere(env, station):
        toward_target = math.atan2(env.target[1] - station[1], env.target[0] - station[0])
        return real(env, (station[0] + math.cos(toward_target), station[1] + math.sin(toward_target)))

    monkeypatch.setattr(evaluate, "LandingApproach", elsewhere)
    run = evaluate.fly_landing(env, evaluate.PidPilot(env), seed=3000)
    assert run["standing"] and run["off"] > 0.7 and not run["on_station"]


def test_a_working_day_reports_how_close_it_came_to_anything_in_the_air():
    from evaluate import PidPilot, fly_rounds, rounds_room

    run = fly_rounds(PidPilot(rounds_room()), seed=3, minutes=0.2)
    assert 0.0 < run["closest"] < 10.0


def test_feeling_its_way_is_not_reported_as_finding_no_way():
    """It has no planner to fail: "no way found yet" must not appear after switching to SENSORS in mid-flight."""
    from game import SENSORS

    game, pilot = _autopilot_in_the_air()
    game.set_knows(SENSORS)
    game.update(pilot.controls())
    assert pilot.feeling and pilot.follower is None and not pilot.lost


# ---------------------------------------------------------------- the wayfinder
def test_late_in_a_flight_it_still_remembers_that_the_pad_is_underneath():
    """Held off the pad by a beam (as in test_wayfinder.py) more than a minute into its flight: what it works out
    then is good for a minute from then, not from when it set off."""
    from test_wayfinder import Ghost, room

    world = room((0.6, 2.6, 0.0, 1.4, 3.4, 2.6), (3.0, 3.07, 2.07, 7.5, 3.37, 2.37))
    drone = Ghost(world, (1.0, 3.0), (5.0, 3.0, 0.0))
    drone.finder.time = 100.0  # it has been flying for a while
    assert drone.fly(25.0), f"not down after {drone.time:.0f} s"
    assert drone.finder.under


# ---------------------------------------------------------------- the game in the page
def _page(**kwargs):
    from web_game import WebGame

    return WebGame(seed=3, **kwargs)


def test_the_line_about_what_the_autopilot_knows_runs_out_as_fast_on_a_slow_computer():
    """Counted in the game's time: a frame of four ticks takes four ticks off it, not one."""
    page = _page()
    page.told = 1.0
    page.frame(4)
    assert page.told == pytest.approx(1.0 - 4 * page.game.env.dt)


def test_a_demonstration_waits_its_full_time_after_every_crash():
    from game import CRASHED, FLYING
    from web_game import DEMO_WAIT

    page = _page(demo=True)
    page.game.state = CRASHED
    page._carry_on(0.75 * DEMO_WAIT)
    page.game.state = FLYING  # (R, or N: the drone is back)
    page._carry_on(0.1)
    page.game.state = CRASHED
    page._carry_on(0.75 * DEMO_WAIT)
    assert page.game.state == CRASHED  # not yet: the wait for the first crash is not carried over


def test_the_mouse_never_steers_a_demonstration():
    page = _page(demo=True)
    page.pointer(True)
    page.mouse(50.0)
    assert not page.mouse_look and page.mouse_dx == 0.0
    page.drag(True)
    page.mouse(50.0)
    assert not page.dragging and page.mouse_dx == 0.0


def test_the_page_is_told_how_high_the_thing_under_the_drone_is():
    import json

    page = _page()
    dyn = page.game.env.dyn
    page.game.env.world.add_obstacle(dyn.x - 0.5, dyn.y - 0.5, 0.0, dyn.x + 0.5, dyn.y + 0.5, 0.75)
    dyn.z = 2.0
    assert page.state()["ground"] == 0.75


def test_a_path_that_was_asked_for_stays_when_the_autopilot_is_switched_off():
    page = _page()
    for _ in range(2):  # F on, F off
        page.key("KeyF", True)
        page.key("KeyF", False)
    assert not page.auto and page.show_path
    page.key("KeyP", True)
    page.key("KeyP", False)
    page.key("KeyF", True)
    assert page.auto and page.show_path


def test_b_goes_to_the_room_view_and_back():
    page = _page()
    seen = []
    for _ in range(2):
        page.key("KeyB", True)
        page.key("KeyB", False)
        seen.append(page.view)
    assert seen == ["room", "chase"]


def test_the_pages_map_runs_from_floor_to_ceiling():
    import base64

    import numpy as np

    page = _page(demo=True, knows="map")
    page.frame(1)
    mapper = page.game.autopilot.mapper
    mapper.hits[5, 5, :4] = mapper.believe_after  # one metre built up
    drawn = page.map_drawn(mapper)
    heights = np.frombuffer(base64.b64decode(drawn["heights"]), np.uint8).reshape(drawn["shape"])
    ceiling = page.game.env.world.size[2]
    assert heights[5, 5] == round(255 * 4 * mapper.course.cell / ceiling)


def test_lines_to_what_the_camera_sees_go_no_further_than_it_can_see():
    import numpy as np

    page = _page(view="first")
    env = page.game.env
    camera = env.sensors.camera
    page.show_frustum = True
    page.frame(1)
    camera.last_depth = np.full_like(camera.last_depth, 1000.0)
    lens, _ = env.sensors.camera_pose(env.dyn)
    for hit in page.frustum():
        assert math.dist(hit, lens) <= camera.params.max_range * 1.6  # (the corner rays are longer than one unit)


def test_the_page_says_when_no_way_is_found(monkeypatch):
    from game import AutoPilot

    page = _page()
    page.show_path = True
    monkeypatch.setattr(AutoPilot, "lost", property(lambda self: True))
    assert "no way found yet: looking again" in page.hud()


def test_the_big_message_moves_down_past_the_lines_above_it():
    from web_game import BANNER_CLEAR

    page = _page(knows="sensors")
    page.key("KeyF", True)
    state = page.state()
    assert len(state["hud"]) > BANNER_CLEAR and state["banner_lower"] == len(state["hud"]) - BANNER_CLEAR


def test_h_hides_the_lines_of_keys_on_the_page():
    from web_game import HELP

    page = _page()
    assert page.state()["footer"] == list(HELP)
    page.key("KeyH", True)
    assert page.state()["footer"] == ["H  show the keys"]


def test_flown_by_hand_again_the_page_no_longer_shows_the_autopilots_map():
    page = _page(knows="map")
    page.key("KeyF", True)
    page.frame(1)
    assert page.state()["mapping"]
    page.auto = page.show_path = False
    assert page.game.autopilot.mapper is not None and not page.state()["mapping"]


def test_the_height_on_the_panel_is_never_less_than_nothing():
    """The position sensor jitters: standing on the floor it can read a centimetre below it."""
    page = _page()
    env = page.game.env
    way = env.readings.to_waypoint
    env.readings = env.exact_readings()
    from dataclasses import replace

    env.readings = replace(env.readings, to_waypoint=(way[0], way[1], env.waypoint[2] + 0.05))
    assert page.panel()["height"] == 0.0


# ---------------------------------------------------------------- the window's picture
@pytest.fixture()
def view():
    """A renderer drawing in memory, with everything it writes on the screen written down in ``view.said``."""
    from env.drone_env import DroneEnv, EnvConfig
    from env.rendering import Renderer

    env = DroneEnv(EnvConfig(landing=True))
    env.reset(seed=2)
    renderer = Renderer(env, window=False, scale=1.0)
    renderer.show_hud = True
    renderer.draw()
    yield renderer
    renderer.close()
    env.close()


def _set(view, **readings):
    from dataclasses import replace

    view.env.readings = replace(view.env.readings, **readings)


def _record(view, monkeypatch, name):
    """The arguments of every call of one of the renderer's own drawing methods."""
    calls, real = [], getattr(view, name)

    def spy(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(view, name, spy)
    return calls


def _count(view, colour, area=None):
    import numpy as np
    import pygame

    picture = pygame.surfarray.array3d(view.screen)
    if area is not None:
        x, y, w, h = area
        picture = picture[x : x + w, y : y + h]
    return int((picture == np.array(colour)).all(axis=2).sum())


def test_the_battery_gauge_turns_red_when_it_is_low(view):
    red, green = (240, 110, 80), (90, 220, 120)
    _set(view, battery=0.2)
    view._draw_panel()
    assert _count(view, red) > 100 and _count(view, green) == 0
    _set(view, battery=0.8)
    view._draw_panel()
    assert _count(view, green) > 100


def test_the_compass_counts_clockwise_from_north(view, monkeypatch):
    """Yaw is anticlockwise from east: 45 degrees is north-east, and so is a heading of 045."""
    from env.rotations import quat_from_euler

    written = []
    real = view.font

    class Font:
        def render(self, text, *args):
            written.append(text)
            return real.render(text, *args)

    monkeypatch.setattr(view, "font", Font())
    _set(view, quat=quat_from_euler(0.0, 0.0, math.radians(45.0)))
    view._draw_hud(view._projection)
    assert "045" in written


def test_the_marker_for_a_pad_behind_stays_on_the_end_of_the_compass(view, monkeypatch):
    from env.rendering import TARGET

    shapes = _record(view, monkeypatch, "_shape")
    _set(view, quat=(1.0, 0.0, 0.0, 0.0), to_waypoint=(-3.0, 0.3, 0.0))
    view._draw_hud(view._projection)
    (marker,) = [spots for _, colour, spots in shapes if colour == TARGET]
    assert abs(marker[0][0] - view.view_w // 2) <= 62.0 * 2.6 * view.scale + 1


def test_only_the_first_person_view_has_a_gun_sight(view, monkeypatch):
    from env.rendering import CHASE, FPV

    dots = _record(view, monkeypatch, "_dot")
    view.view_mode = CHASE
    view._draw_hud(view._projection)
    assert not dots
    view.view_mode = FPV
    view._draw_hud(view._projection)
    assert dots


def test_the_artificial_horizon_shows_more_ground_with_the_nose_down(view):
    from env.rendering import GROUND

    seen = []
    for pitch in (0.4, -0.4):  # nose down, nose up
        view._draw_horizon(0, 0, 0.0, pitch)
        r = view._horizon_radius
        seen.append(_count(view, GROUND, (0, 0, 2 * r, 2 * r)))
    assert seen[0] > 2 * seen[1]


def test_a_gauge_off_its_scale_does_not_grow_out_of_its_track(view):
    red = (240, 110, 80)
    view.screen.fill((0, 0, 0))
    view._bar(100, 100, "yaw", 1000.0, 200.0, "{:+5.0f}")
    assert 0 < _count(view, red) == _count(view, red, (100 + view.u(38), 100, view.u(72) + 1, view.u(14)))


def test_the_disc_for_a_rotor_on_the_left_is_drawn_on_the_left(view, monkeypatch):
    dots = _record(view, monkeypatch, "_dot")
    rotors = view.env.dyn.airframe.rotors
    _set(view, motors=tuple(1.0 if rotor.y > 0 else 0.0 for rotor in rotors))
    view._draw_panel()
    big = [centre for _, _, centre, radius, *rim in dots if radius == 27.0 * view.scale and not rim]
    spun = dots  # every rotor has a full-size backing; the spinning ones have a second full-size disc
    centres = [centre for _, _, centre, radius, *rim in spun if radius == 27.0 * view.scale and not rim]
    twice = {centre for centre in centres if big.count(centre) == 2}
    middle = view.view_w + view.u(16) + view.u(80)
    assert len(twice) == 2 and all(x < middle for x, _ in twice)


def test_the_panel_can_be_drawn_with_the_camera_turned_off(view):
    view.sharp_camera = False
    _set(view, camera=None)
    assert view.camera_picture().shape == (1, 1, 3)
    view._draw_panel()


def test_told_only_the_direction_the_panel_gives_no_distance(view, monkeypatch):
    lines = _record(view, monkeypatch, "_text")
    view.direction_only = True
    view._draw_panel()
    said = " | ".join(args[0] for args in lines)
    assert "no distance" in said
    view.direction_only = False
    lines.clear()
    view._draw_panel()
    assert "no distance" not in " | ".join(args[0] for args in lines)


def test_the_map_leaves_off_a_waypoint_that_is_not_to_be_shown(view, monkeypatch):
    from env.rendering import TARGET

    dots = _record(view, monkeypatch, "_dot")
    view.pads, view.show_waypoint = (), False
    view._draw_map(0, 0, 160, 120)
    assert not [args for args in dots if args[1] == TARGET]
    view.show_waypoint = True
    view._draw_map(0, 0, 160, 120)
    assert [args for args in dots if args[1] == TARGET]


def test_the_map_outlines_what_reaches_the_ceiling(view):
    from env.rendering import OBSTACLE

    view.env.world.clear()
    view.screen.fill((0, 0, 0))
    view._draw_map(0, 0, 160, 120)
    before = _count(view, OBSTACLE)
    view.env.world.add_obstacle(2.0, 2.0, 0.0, 3.0, 3.0, float(view.env.world.size[2]))
    view._draw_map(0, 0, 160, 120)
    assert _count(view, OBSTACLE) > before


def test_a_square_looked_at_at_any_height_is_not_shown_as_fog(view):
    from types import SimpleNamespace

    import numpy as np

    from env.rendering import FOG

    seen = np.zeros((32, 24, 16), dtype=bool)
    seen[:, :, 3] = True  # every square has been looked at, at one height
    view.mapper = SimpleNamespace(seen=seen, plan_view=lambda: np.zeros((32, 24)), course=SimpleNamespace(cell=0.25))
    view._draw_map(0, 0, 160, 120)
    assert _count(view, FOG, (0, 0, 160, 120)) == 0


def test_the_viewers_right_is_a_quarter_turn_clockwise_from_away(view):
    (fx, fy), (rx, ry) = view.ground_axes()
    assert (rx, ry) == pytest.approx((fy, -fx))


def test_walking_the_viewer_up_stops_short_of_straight_overhead(view):
    view.orbit(0.0, 10.0)
    assert view.elevation == pytest.approx(math.radians(85.0))
    view.orbit(0.0, -10.0)
    assert view.elevation == pytest.approx(math.radians(5.0))


def test_a_pick_beside_the_view_or_into_the_sky_is_no_place(view):
    from env.rendering import ROOM

    view.view_mode = ROOM
    view.draw()
    middle = (view.view_w // 2, view.view_h // 2)
    assert view.pick(middle, 0.0) is not None
    assert view.pick((view.view_w + 5, view.view_h // 2), 0.0) is None
    assert view.pick(middle, 100.0) is None  # a floor that high is behind the viewer's line of sight


# ---------------------------------------------------------------- the path planner
def test_where_there_is_room_the_path_stays_a_cell_clear_of_the_safety_margin():
    from env.pathfinder import Map

    course = Map((8.0, 6.0, 4.0))
    start, goal = (1.625, 0.875, 2.125), (6.625, 0.875, 2.125)  # one cell out from the edge of the margin
    path = course.find_path(start, goal, shorten=False)
    assert max(y for _, y, _ in path) > 1.0


def test_from_inside_the_margin_the_path_goes_by_the_nearest_free_cell():
    from env.pathfinder import Map

    course = Map((8.0, 6.0, 4.0))
    start = (0.2, 3.1, 2.1)  # closer to the wall than the margin allows
    path = course.find_path(start, (5.0, 3.1, 2.1), shorten=False)
    assert path[0] == start and path[1] == course.centre_of(course.nearest_free(start))


def test_the_maps_height_is_the_top_of_the_highest_solid_cube():
    from env.drone_env import DroneEnv
    from env.perception_mapper import Mapper

    mapper = Mapper(DroneEnv())
    mapper.hits[3, 3, :4] = mapper.believe_after  # four cubes of 25 cm, from the floor up
    assert mapper.plan_view()[3, 3] == pytest.approx(1.0) and mapper.plan_view()[4, 4] == 0.0


# ---------------------------------------------------------------- the command line
@pytest.mark.parametrize(
    "program, arguments, says",
    [
        ("train", ["--low-battery", "2"], "1 or less"),
        ("train", ["--checkpoint-every", "0"], "1 or more"),
        ("train", ["--seed", "-1"], "0 or more"),
        ("teach", ["--seed", "-1"], "0 or more"),
    ],
)
def test_training_programs_turn_down_more_options_that_make_no_sense(program, arguments, says, tmp_path, monkeypatch, capsys):
    import importlib

    module = importlib.import_module(program)
    monkeypatch.setattr(module, "CHECKPOINTS", tmp_path / "checkpoints", raising=False)
    monkeypatch.setattr(module, "LOGS", tmp_path / "logs", raising=False)
    # (the shortest run there is, should an option get through: the check then fails in seconds, not hours)
    short = ["--timesteps", "1", "--n-envs", "1"] if program == "train" else []
    monkeypatch.setattr("sys.argv", [f"{program}.py", *short, *arguments])
    with pytest.raises(SystemExit) as stopped:
        module.main()
    assert stopped.value.code == 2 and says in capsys.readouterr().err


# ---------------------------------------------------------------- when the autopilot plans again
def _refreshing(monkeypatch, knows, state, gave_up=False, off_path=0.0):
    """An autopilot with a path for the present pad already, whose planning is only counted. Returns (pilot, calls)."""
    from types import SimpleNamespace

    game = Game(seed=4, obstacles=0, knows=knows)
    game.state = state
    pilot, calls = game.autopilot, []
    follower = SimpleNamespace(off_path=off_path, update=lambda position: None)
    pilot.navigator = SimpleNamespace(
        gave_up=gave_up, follower=follower, update=lambda: None, replan=lambda: calls.append("replan")
    )
    pilot.follower, pilot._on_floor = follower, False
    pilot._planned_for = pilot._wanted()
    monkeypatch.setattr(pilot, "plan", lambda **how: calls.append("plan"))
    return pilot, calls


def test_after_a_landing_a_fresh_path_is_planned_once(monkeypatch):
    from game import AWARE

    pilot, calls = _refreshing(monkeypatch, AWARE, LANDED)
    pilot.refresh(flying=True)
    pilot.refresh(flying=True)
    assert calls == ["plan"]


def test_mapping_for_itself_it_replans_no_more_than_once_a_second_when_off_the_path(monkeypatch):
    from game import FLYING, OWN_MAP

    pilot, calls = _refreshing(monkeypatch, OWN_MAP, FLYING, off_path=2.0)
    pilot._since_plan = 2.0
    for _ in range(30):
        pilot.refresh(flying=True)
    assert calls == ["replan"]


def test_mapping_for_itself_and_standing_with_no_way_it_does_not_go_on_planning(monkeypatch):
    """On the ground the camera sees nothing new: planning again every few seconds would change nothing."""
    from game import OWN_MAP

    pilot, calls = _refreshing(monkeypatch, OWN_MAP, LANDED, gave_up=True)
    pilot._on_floor = True
    for _ in range(int(60 * (2 * pilot.TRY_AGAIN + 1))):
        pilot.refresh(flying=True)
    assert calls == []
