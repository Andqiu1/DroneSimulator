"""FPV flying (any angle, nothing levels it) and the huge room it is flown in."""

import json
import math
import os
import shutil
import subprocess

import numpy as np
import pygame
import pytest

from controllers import FlightController
from controllers.wayfinder import Senses, Wayfinder
from env import DroneEnv, EnvConfig, terrain
from env.drone_env import MAGNIFY, ROOMS
from env.rendering import view_yaw
from env.sensors import SensorNoise
from env.world import World
from game import (
    ACRO, ACRO_IDLE, ACRO_LOOK_UP, ACRO_RATE, AWARE, CRASHED, DRAIN, EASY, FAR_CLIMB, FAR_DRAIN, FAR_SPEED, FLYING,
    GAME_OVER, LANDED, MODE_NOTES, MOUSE_PITCH, OWN_MAP, SENSORS, SPORT, Controls, Game,
)  # fmt: skip

HUGE = ROOMS["huge"]


def tilt(env) -> float:
    """How far over the drone is (degrees): 0 level, 90 on its side, 180 on its back."""
    return math.degrees(env.dyn.tilt)


def in_the_air(height: float = 10.0, **start) -> tuple[DroneEnv, FlightController]:
    """A drone hovering in the middle of the huge room, with perfect instruments, and its flight controller."""
    env = DroneEnv(EnvConfig(arena=HUGE, num_obstacles=0, flips=True, noise=SensorNoise.none(), episode_seconds=1e9))
    env.use_camera(False)
    still = {"position": (40.0, 30.0, height), "velocity": (0.0, 0.0, 0.0), "omega": (0.0, 0.0, 0.0), "euler": (0.0, 0.0, 0.0)}
    env.reset(seed=1, options={**still, **start})
    return env, FlightController.for_drone(env.dyn)


def acro(env, controller, rates, seconds: float, thrust: float | None = None) -> list[float]:
    """Fly the acro way for this long. Returns how far over it was at each step."""
    weight = controller.mass * controller.gravity
    seen = []
    for _ in range(int(round(seconds * 60))):
        env.step(np.array(controller.fly_acro(env.readings, rates, weight if thrust is None else thrust, env.dt), dtype=np.float32))
        seen.append(tilt(env))
    return seen


# ---------------------------------------------------------------- the flight controller
def test_acro_holds_whatever_lean_it_is_left_at():
    env, controller = in_the_air(euler=(math.radians(40.0), 0.0, 0.0))
    seen = acro(env, controller, (0.0, 0.0, 0.0), 2.0)
    assert env.crash is None
    assert seen[-1] == pytest.approx(40.0, abs=3.0)  # nothing levels it
    assert max(seen) - min(seen) < 6.0


def test_acro_rolls_right_over_and_round_again():
    env, controller = in_the_air(height=14.0)
    weight = controller.mass * controller.gravity
    seen = acro(env, controller, (6.0, 0.0, 0.0), 1.2, thrust=0.6 * weight)
    assert env.crash is None  # (going over is not a crash in a simulator that allows flips)
    assert max(seen) > 170.0  # right over on its back...
    assert seen[-1] < 80.0  # ...and round again, the right way up: it did not stop at any lean


def test_acro_stops_turning_when_the_pilot_lets_go():
    env, controller = in_the_air(height=14.0)
    acro(env, controller, (0.0, 5.0, 0.0), 0.35)
    left_at = tilt(env)
    assert left_at > 60.0
    seen = acro(env, controller, (0.0, 0.0, 0.0), 0.8)
    # It carries on a little (the attitude asked for is never more than acro_lead ahead), and then holds.
    assert abs(seen[-1] - left_at) < math.degrees(controller.gains.acro_lead) + 5.0
    assert max(seen[-12:]) - min(seen[-12:]) < 2.0
    assert max(abs(w) for w in (env.dyn.wx, env.dyn.wy, env.dyn.wz)) < 0.3


def test_acro_never_asks_for_more_spin_than_its_limit():
    env, controller = in_the_air(height=14.0)
    fastest = 0.0
    weight = controller.mass * controller.gravity
    for _ in range(60):
        env.step(np.array(controller.fly_acro(env.readings, (100.0, 0.0, 0.0), 0.7 * weight, env.dt), dtype=np.float32))
        fastest = max(fastest, abs(env.dyn.wx))
    assert 6.0 < fastest < controller.gains.acro_rate * 1.25  # (a rate loop overshoots a little: not by much)


def test_the_other_modes_still_have_their_lean_limit():
    env, controller = in_the_air()
    most = 0.0
    for _ in range(120):
        env.step(np.array(controller.fly_tilt(env.readings, math.radians(80.0), 0.0, 0.0, 0.0, env.dt), dtype=np.float32))
        most = max(most, tilt(env))
    assert most < math.degrees(controller.gains.max_tilt) + 6.0  # asked for 80 degrees, it stops at its limit
    env, controller = in_the_air()
    most = 0.0
    for _ in range(120):
        throttles = controller.fly_tilt(env.readings, math.radians(80.0), 0.0, 0.0, 0.0, env.dt, most=math.radians(50.0))
        env.step(np.array(throttles, dtype=np.float32))
        most = max(most, tilt(env))
    assert 44.0 < most < 58.0  # ...or at the limit it is given


# ---------------------------------------------------------------- the simulator
def test_going_over_is_a_crash_only_where_flips_are_not_allowed():
    def roll_over(flips: bool):
        env = DroneEnv(EnvConfig(arena=HUGE, num_obstacles=0, flips=flips, noise=SensorNoise.none(), episode_seconds=1e9))
        env.use_camera(False)
        still = {"position": (40.0, 30.0, 14.0), "velocity": (0.0, 0.0, 0.0), "omega": (0.0, 0.0, 0.0), "euler": (0.0, 0.0, 0.0)}
        env.reset(seed=1, options=still)
        controller = FlightController.for_drone(env.dyn)
        weight = controller.mass * controller.gravity
        for _ in range(60):
            _, _, crashed, _, _ = env.step(np.array(controller.fly_acro(env.readings, (6.0, 0.0, 0.0), 0.6 * weight, env.dt), dtype=np.float32))
            if crashed or tilt(env) > 150.0:
                break
        return env

    assert not EnvConfig().flips  # (the networks' lessons end an episode there, as they always did)
    strict = roll_over(False)
    assert strict.crash == "flip" and 90.0 < tilt(strict) < 120.0
    free = roll_over(True)
    assert free.crash is None and tilt(free) > 150.0
    # Upside down or not, hitting the floor is a crash.
    for _ in range(600):
        _, _, crashed, _, _ = free.step(np.zeros(4, dtype=np.float32))
        if crashed:
            break
    assert free.crash in ("ground", "boundary")


# ---------------------------------------------------------------- the game
def play(game, controls, seconds):
    for _ in range(int(round(seconds * 60))):
        game.update(controls)
        if game.state in (CRASHED, GAME_OVER):
            break


def flying_fpv(seed: int = 1, height: float = 9.0) -> Game:
    """A game in the huge, empty room, flown the FPV way, with the drone well up in the air and nearly still."""
    game = Game(seed=seed, obstacles=0, mode=EASY, room="huge", noise=False)
    for _ in range(60 * 20):  # up the easy way, which holds a height...
        game.update(Controls(up=1))
        if game.env.dyn.z >= height:
            break
    play(game, Controls(), 1.5)
    game.set_mode(ACRO)  # ...and then the FPV way
    play(game, Controls(), 0.2)
    assert game.state == FLYING and game._flying_as == ACRO and abs(game.env.dyn.z - height) < 1.5 and tilt(game.env) < 5.0
    return game


def test_fpv_is_a_mode_of_its_own_with_no_levelling():
    assert MODE_NOTES[ACRO] == "FPV: any angle, no levelling"
    game = flying_fpv()
    # A tap on A or D, whichever leans it towards the middle of the room (leaning, it is going to go that way).
    dyn = game.env.dyn
    yaw = dyn.euler[2]
    towards = (HUGE[0] / 2 - dyn.x) * math.sin(yaw) - (HUGE[1] / 2 - dyn.y) * math.cos(yaw)
    play(game, Controls(right=math.copysign(1.0, towards)), 0.1)
    play(game, Controls(), 0.4)
    leaning = tilt(game.env)
    assert 15.0 < leaning < 70.0
    play(game, Controls(), 1.0)  # hands off: it stays leaning as it was left (EASY and SPORT would level it)
    assert game.state == FLYING, game.env.crash
    # (Not to the degree: as it gathers speed the air pushes on it, and nothing here is trying to hold an angle.)
    assert tilt(game.env) == pytest.approx(leaning, abs=8.0) and tilt(game.env) > 12.0
    # The same tap flown the EASY way: it levels itself as soon as the key is let go.
    game.set_mode(EASY)
    play(game, Controls(), 1.5)
    assert tilt(game.env) < 6.0


def test_fpv_has_no_limit_on_the_angle():
    game = flying_fpv(height=12.0)
    seen = []
    for _ in range(50):  # hold D: right over, in under a second
        game.update(Controls(right=1))
        seen.append(tilt(game.env))
    assert game.state == FLYING and max(seen) > 170.0
    assert math.degrees(ACRO_RATE) == pytest.approx(400.0)


def test_upside_down_the_rotors_stop_pushing_at_the_floor():
    game = flying_fpv(height=12.0)
    for _ in range(120):
        game.update(Controls(right=1))
        if tilt(game.env) > 170.0:
            break
    assert tilt(game.env) > 170.0
    game.update(Controls())
    weight = game.controller.mass * game.controller.gravity
    assert sum(game.env.dyn.thrust) < 0.5 * weight  # on its back, with no key held: next to nothing
    assert ACRO_IDLE < 0.2


@pytest.mark.parametrize("to", [EASY, SPORT])
def test_one_or_two_rights_the_drone_from_any_angle(to):
    game = flying_fpv(height=13.0)
    for _ in range(120):
        game.update(Controls(right=1))
        if tilt(game.env) > 150.0:
            break
    assert tilt(game.env) > 150.0
    game.set_mode(to)
    height = game.env.dyn.z
    upright_after = None
    for k in range(180):
        game.update(Controls())
        if upright_after is None and tilt(game.env) < 15.0:
            upright_after = (k + 1) / 60.0
    assert game.state == FLYING, game.env.crash
    assert upright_after is not None and upright_after < 1.2
    assert height - game.env.dyn.z < 9.0  # (it falls while it turns over: this is why it is done with height in hand)


def test_tipping_over_is_no_crash_in_the_game_until_something_is_hit():
    game = Game(seed=1, obstacles=0, mode=ACRO)  # the small room
    assert game.env.config.flips
    play(game, Controls(up=1), 0.5)
    for _ in range(40):
        game.update(Controls(right=1))
        if tilt(game.env) > 100.0:
            break
    assert tilt(game.env) > 100.0 and game.state == FLYING  # over on its side at half a metre: still flying...
    play(game, Controls(), 3.0)
    assert game.state == CRASHED and game.env.crash in ("ground", "boundary", "obstacle")  # ...until it meets the floor


def test_the_mouse_pitches_the_nose_in_fpv_and_only_there():
    game = flying_fpv()
    for _ in range(20):
        game.update(Controls(pitch_by=math.radians(1.0)))  # 20 degrees in all, nose down
    assert game.env.dyn.euler[1] == pytest.approx(math.radians(20.0), abs=math.radians(8.0))
    easy = Game(seed=1, obstacles=0, mode=EASY, room="huge", noise=False)
    play(easy, Controls(up=1), 1.5)
    for _ in range(20):
        easy.update(Controls(pitch_by=math.radians(1.0)))
    assert abs(easy.env.dyn.euler[1]) < math.radians(4.0)


def test_the_autopilot_flies_the_easy_way_whatever_the_pilot_chose():
    game = Game(seed=3, obstacles=4, mode=ACRO, room="huge")
    for _ in range(60 * 8):
        game.update(game.autopilot.controls())
        assert tilt(game.env) < 50.0
        if game.state != FLYING and game.env.dyn.time > 2.0:
            break
    assert game._flying_as in (EASY, None) and game.mode == ACRO and game.state != CRASHED


# ---------------------------------------------------------------- the window
def window(game, **more):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from play_manual import App

    return App(game, window=False, **more)


def test_three_is_the_fpv_key_and_fpv_is_a_mode_the_window_can_start_in():
    from play_manual import MODE_KEYS, MODE_WORDS, read_controls

    assert MODE_KEYS[pygame.K_3] == ACRO and MODE_WORDS["fpv"] == ACRO
    app = window(Game(seed=1, obstacles=0, room="huge"))
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_3))
    assert app.game.mode == ACRO
    # The mouse, pushed away (up the screen), puts the nose down; pulled back, up. Sideways it turns, as ever.
    controls = read_controls(set(), 10.0, 0.2, -20.0)
    assert controls.pitch_by == pytest.approx(math.radians(MOUSE_PITCH * 20.0)) and controls.turn_by == pytest.approx(-math.radians(2.0))
    assert read_controls(set(), 0.0, 0.2).pitch_by == 0.0
    app.close()


def test_only_a_caught_mouse_pitches():
    app = window(Game(seed=1, obstacles=0, room="huge", mode=ACRO))
    app.mouse_look, app._skip_motion = True, False
    app.handle(pygame.event.Event(pygame.MOUSEMOTION, rel=(4, -6), pos=(0, 0), buttons=(0, 0, 0)))
    assert (app.mouse_dx, app.mouse_dy) == (4, -6)
    app.frame(1)
    assert (app.mouse_dx, app.mouse_dy) == (0.0, 0.0)  # (it only steers for as long as it keeps moving)
    app.mouse_look, app.dragging = False, True  # dragging with the right button turns, and does not pitch
    app.handle(pygame.event.Event(pygame.MOUSEMOTION, rel=(4, -6), pos=(0, 0), buttons=(0, 0, 1)))
    assert app.mouse_dx != 0.0 and app.mouse_dy == 0.0
    app.close()


def test_first_person_looks_up_from_the_nose_only_when_flown_the_fpv_way():
    app = window(Game(seed=1, obstacles=0, room="huge", mode=ACRO))
    app.frame(1)
    assert app.renderer.look_up == ACRO_LOOK_UP == pytest.approx(math.radians(25.0))
    app.game.set_mode(EASY)
    app.frame(1)
    assert app.renderer.look_up == 0.0
    app.game.set_mode(ACRO)
    app.auto = True  # the autopilot flies level: the camera looks along the nose again
    app.frame(1)
    assert app.renderer.look_up == 0.0
    app.close()


def test_the_window_starts_in_the_huge_room_and_takes_fpv_from_the_command_line():
    done = subprocess.run(
        [os.sys.executable, "play_manual.py", "--mode", "fpv", "--seed", "3", "--max-frames", "3"],
        capture_output=True, text=True, env={**os.environ, "SDL_VIDEODRIVER": "dummy"},
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    refused = subprocess.run(
        [os.sys.executable, "play_manual.py", "--mode", "acrobat", "--max-frames", "3"],
        capture_output=True, text=True, env={**os.environ, "SDL_VIDEODRIVER": "dummy"},
    )  # fmt: skip
    assert refused.returncode == 2 and "fpv" in refused.stderr


# ---------------------------------------------------------------- the viewer behind the drone
def axes(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> list[float]:
    """The drone's axes as the nine numbers the renderer has (row by row: where its nose, left and up point)."""
    from env.rotations import quat_from_euler, quat_to_matrix

    return list(quat_to_matrix(quat_from_euler(roll, pitch, yaw)))


VIEWS = [
    (0.3, axes(1.0), 1.0),  # the right way up: the way the nose points
    (0.3, axes(-2.0, 0.3, 0.4), -2.0),
    (0.2, axes(0.2, math.radians(89.5)), 0.2),  # nose straight down: no way at all, so it stays as it was
    (0.2, axes(0.2, 0.0, math.pi), 0.2),  # rolled onto its back: the nose still points the same way
    (0.2, axes(0.2, math.pi, 0.0), 0.2),  # pitched onto its back: the nose points backwards, the viewer does not turn
]


@pytest.mark.parametrize("had,m,wanted", VIEWS)
def test_the_viewer_behind_the_drone_does_not_swing_round_in_a_flip(had, m, wanted):
    got = view_yaw(had, m)
    assert math.atan2(math.sin(got - wanted), math.cos(got - wanted)) == pytest.approx(0.0, abs=0.02)


def test_through_a_whole_loop_the_viewer_never_jumps():
    had, jumps = 0.4, []
    for step in range(361):  # pitched right round, a degree at a time
        got = view_yaw(had, axes(0.4, math.radians(step)))
        jumps.append(abs(math.atan2(math.sin(got - had), math.cos(got - had))))
        had = got
    assert max(jumps) < 0.05
    # (Reversing the fix: a viewer that simply faced the way the nose points turns right round, twice.)
    naive, swings = 0.4, 0
    for step in range(361):
        m = axes(0.4, math.radians(step))
        if m[0] * m[0] + m[3] * m[3] > 0.05:
            now = math.atan2(m[3], m[0])
            swings += abs(math.atan2(math.sin(now - naive), math.cos(now - naive))) > 3.0
            naive = now
    assert swings == 2


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed: the page's JavaScript was not run")
def test_the_page_turns_its_viewer_by_the_same_rule(tmp_path):
    (tmp_path / "logic.mjs").write_text(open("play/logic.js", encoding="utf-8").read(), encoding="utf-8")
    (tmp_path / "job.mjs").write_text(
        'import { viewYaw } from "./logic.mjs";\n'
        "const jobs = JSON.parse(process.argv[2]);\n"
        "console.log(JSON.stringify(jobs.map(([had, nose, up]) => viewYaw(had, nose, up))));\n",
        encoding="utf-8",
    )
    jobs = []
    for step in range(0, 361, 7):
        for had in (0.4, -2.5):
            m = axes(0.4, math.radians(step), 0.2)
            jobs.append((had, [m[0], m[3], m[6]], [m[2], m[5], m[8]], m))
    done = subprocess.run(
        [shutil.which("node"), str(tmp_path / "job.mjs"), json.dumps([job[:3] for job in jobs])], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    for (had, _, _, m), got in zip(jobs, json.loads(done.stdout)):
        assert got == pytest.approx(view_yaw(had, m), abs=1e-9)


# ---------------------------------------------------------------- the page
def test_the_page_flies_fpv_too():
    from web_game import MODE_KEYS, WebGame

    assert MODE_KEYS["Digit3"] == ACRO
    page = WebGame(seed=5, mode="fpv")
    assert page.game.mode == ACRO and json.loads(page.frame(1))["look_up"] == pytest.approx(ACRO_LOOK_UP)
    page.key("Digit1", True)
    assert page.game.mode == EASY and json.loads(page.frame(1))["look_up"] == 0.0
    page.key("Digit3", True)
    assert page.game.mode == ACRO
    # The mouse: sideways it turns whenever it steers, and towards the pilot it pitches only while it is caught.
    page.mouse(5.0, -8.0)
    assert (page.mouse_dx, page.mouse_dy) == (0.0, 0.0)  # (not caught, not dragged: nothing)
    page.drag(True)
    page.mouse(5.0, -8.0)
    assert (page.mouse_dx, page.mouse_dy) == (5.0, 0.0)
    page.drag(False)
    page.pointer(True)
    page.mouse(5.0, -8.0)
    page.mouse(float("nan"), float("inf"))
    assert (page.mouse_dx, page.mouse_dy) == (5.0, -8.0)
    controls = page.controls(page.mouse_dx, page.mouse_dy)
    assert controls.pitch_by == pytest.approx(math.radians(MOUSE_PITCH * 8.0))
    page.frame(1)
    assert (page.mouse_dx, page.mouse_dy) == (0.0, 0.0)
    with pytest.raises(ValueError, match="easy, sport, fpv"):
        WebGame(seed=5, mode="manual")  # (no flight controller at all: not offered on the page)


def test_the_page_starts_in_the_huge_room():
    from web_game import HELP, WebGame

    page = WebGame(seed=5)
    assert json.loads(page.room())["size"] == list(HUGE) and page.game.scale == 4.0
    assert WebGame(seed=5, room="big").game.env.config.arena == ROOMS["big"]
    assert any("3 FPV" in line for line in HELP)


# ---------------------------------------------------------------- the huge room
def test_the_huge_room_is_built_four_times_larger_than_life():
    assert HUGE == (80.0, 60.0, 20.0) and MAGNIFY == {"huge": 4.0}
    assert all(HUGE[k] >= 4 * ROOMS["big"][k] for k in range(3))  # a lot bigger, and four times as high
    for style in ("pillars", "hills", "gates"):
        model = World((20.0, 15.0, 5.0))
        terrain.generate(model, 11, style, amount=6)
        huge = World(HUGE)
        terrain.generate(huge, 11, style, amount=6, magnify=4.0)
        assert len(huge.obstacles) == len(model.obstacles) > 0
        assert np.allclose(huge.obstacles, 4.0 * model.obstacles)
    # Places to keep clear are where they are in the big room, not four times further off.
    keep = [(40.0, 30.0, 2.0, 6.0)]
    huge = World(HUGE)
    terrain.generate(huge, 11, "pillars", amount=20, keep_out=keep, magnify=4.0)
    for x0, y0, z0, x1, y1, z1 in huge.obstacles.tolist():
        nearest = (min(max(40.0, x0), x1), min(max(30.0, y0), y1), min(max(2.0, z0), z1))
        assert math.dist(nearest, (40.0, 30.0, 2.0)) >= 6.0 - 1e-6


def test_the_game_is_flown_faster_and_planned_coarser_in_the_huge_room():
    from game import CLIMB_RATE, EASY_SPEED

    small, huge = Game(seed=1), Game(seed=1, room="huge")
    assert (small.scale, small.cell, small.margin, small.easy_speed, small.climb_rate) == (1.0, 0.25, 0.5, EASY_SPEED, CLIMB_RATE)
    assert (huge.scale, huge.cell, huge.margin, huge.easy_speed, huge.climb_rate) == (4.0, 1.0, 1.5, FAR_SPEED, FAR_CLIMB)
    assert huge.env.config.arena == HUGE and huge.env.config.terrain_magnify == 4.0
    assert huge.env.sensors.camera.params.max_range == 4.0 * small.env.sensors.camera.params.max_range
    assert small.env.config.battery.drain_scale == DRAIN and huge.env.config.battery.drain_scale == FAR_DRAIN
    assert Game(seed=1, room="huge", drain=1.5).env.config.battery.drain_scale == 1.5
    # Held forward the easy way, it gets to the huge room's speed and no faster.
    game = Game(seed=1, obstacles=0, room="huge", noise=False)
    play(game, Controls(up=1), 2.0)
    play(game, Controls(forward=1), 4.0)
    speed = math.hypot(game.env.dyn.vx, game.env.dyn.vy)
    assert speed == pytest.approx(FAR_SPEED, abs=0.8) and game.state == FLYING


@pytest.mark.parametrize("seed", [100, 103])
def test_the_autopilot_delivers_in_the_huge_room(seed):
    game = Game(seed=seed, room="huge", knows=AWARE, kinds=terrain.ALL_STYLES, terrain="any")
    for _ in range(60 * 90):
        game.update(game.autopilot.controls())
        if game.deliveries or game.state in (CRASHED, GAME_OVER):
            break
    assert game.deliveries == 1 and game.state not in (CRASHED, GAME_OVER)


def test_a_pad_keeps_four_times_as_far_from_things_in_the_huge_room():
    from game import HEADROOM, PAD_RADIUS

    small, huge = Game(seed=1), Game(seed=1, room="huge")
    assert (small.pad_clear, small.pad_edge, small.pad_inset) == pytest.approx((PAD_RADIUS + 0.45, PAD_RADIUS + 0.4, PAD_RADIUS + 0.1))
    assert (small.pad_apart, small.headroom, small.low_over, small.short_hop) == pytest.approx((2 * PAD_RADIUS + 0.5, HEADROOM, 1.6, 1.2))
    for name in ("pad_clear", "pad_edge", "pad_inset", "pad_apart", "headroom", "low_over", "short_hop"):
        assert getattr(huge, name) == pytest.approx(4.0 * getattr(small, name)), name
    width, depth, _ = HUGE
    too_close = on_roofs = 0
    for seed in (100, 101, 104, 107, 109, 111):  # hills, pillars, a city, platforms...
        game = Game(seed=seed, room="huge", kinds=terrain.ALL_STYLES, terrain="any")
        station = game.charger
        assert station is not None and not game._blocked(*station)
        assert huge.pad_edge <= station[0] <= width - huge.pad_edge and huge.pad_edge <= station[1] <= depth - huge.pad_edge
        for _ in range(8):  # the first pad, and the next few
            x, y = game.pad
            assert huge.pad_edge - 1e-9 <= x <= width - huge.pad_edge + 1e-9 and huge.pad_edge - 1e-9 <= y <= depth - huge.pad_edge + 1e-9
            assert math.hypot(x - station[0], y - station[1]) >= huge.pad_apart
            on_roofs += game.pad_height > 0.0
            if game.pad_height > 0.0:  # up on a roof: the whole pad well inside its edges, and nothing higher beside it
                assert any(
                    x0 <= x <= x1 and y0 <= y <= y1 and top == game.pad_height for x0, y0, x1, y1, top in game.roofs()
                ) and game._open_above(x, y, game.pad_height)
                roof = [box for box in game.env.world.obstacles.tolist() if box[0] <= x <= box[3] and box[1] <= y <= box[4] and box[5] == game.pad_height]
                assert any(min(x - b[0], b[3] - x, y - b[1], b[4] - y) >= huge.pad_inset - 1e-9 for b in roof)
            else:
                assert not game._blocked(x, y)
                # (As far as the small rooms ask, 0.95 m, would not do here: many of these pads would be nearer
                # than that to something if the lengths had not grown with the room.)
            too_close += game.pad_height == 0.0 and game._blocked(x, y, clear=4.0 * small.pad_clear + 0.01)
            game.home, game.home_height = game.pad, game.pad_height
            game._choose_pad()
    assert too_close == 0 and on_roofs >= 3  # (and pads still go up on roofs, where a roof is big enough)


def test_the_autopilot_is_drawn_to_the_middle_of_the_pad_as_strongly_in_every_room():
    """Coming down, the stick eases off over the last 0.8 m at the small rooms' speed, and over more where it is flown faster."""
    from game import EASY_SPEED

    pulls = {}
    for room in ("small", "huge"):
        game = Game(seed=3, obstacles=0, room=room, noise=False)
        pilot = game.autopilot
        seen = []
        for _ in range(60 * 60):
            c = pilot.controls()
            if pilot.landing and game.state == FLYING:
                x, y, _ = game.position(True)
                off = math.hypot(pilot.goal[0] - x, pilot.goal[1] - y)
                if off > 0.05:
                    seen.append(math.hypot(c.forward, c.right) * game.easy_speed / off)  # (m/s asked for) per m off the pad
            game.update(c)
            if game.deliveries:
                break
        assert game.deliveries == 1 and len(seen) > 10, room
        pulls[room] = float(np.median(seen))
    assert pulls["small"] == pytest.approx(EASY_SPEED / 0.8, rel=0.02)
    assert pulls["huge"] == pytest.approx(pulls["small"], rel=0.02)  # (it was 2.4 times that: 6 m/s over the same 0.8 m)


@pytest.mark.parametrize("knows", [AWARE, OWN_MAP])
@pytest.mark.parametrize("room, clear", [("small", 0.25), ("huge", 1.0)])
def test_taking_off_the_autopilot_climbs_clear_of_what_it_stood_on_and_plans_again_from_there(room, clear, knows):
    """A quarter of a metre in the small rooms, four times that in the room built four times larger: and then a fresh plan.

    (A way planned standing on a roof begins with a hop to the nearest free cube. In the huge room that can be
    the cube under the roof, and a drone that was led there bobbed over its roof until the battery sent it off.)
    """
    game = Game(seed=3, room=room, knows=knows, noise=False)
    pilot = game.autopilot
    assert game.state == LANDED
    stood_at = game.position(True)[2]
    again, plan_again = [], pilot._plan_again

    def watched():
        again.append((game.env.exact_readings().below, game.position(True)[2]))
        plan_again()

    pilot._plan_again = watched
    for _ in range(60 * 10):
        c = pilot.controls()
        if not again:  # still taking off: straight up, and nothing else
            assert (c.up, c.forward, c.right, c.turn) == (1.0, 0.0, 0.0, 0.0)
        game.update(c)
        if again:
            break
    assert len(again) == 1 and not pilot._lifting
    below, height = again[0]
    assert clear <= below < clear + 0.25 * game.scale  # it planned again as soon as it was that far clear, and not before
    assert pilot.follower is not None and pilot.path[0][2] == pytest.approx(height, abs=0.02)  # ...from up there
    assert pilot.path[0][2] > stood_at + clear - 0.05
    # It does not plan again for having taken off once: only the next time it has stood on something.
    for _ in range(30):
        game.update(pilot.controls())
    assert len(again) == 1


def test_on_its_own_map_the_autopilot_leaves_a_roof_in_the_huge_room():
    """Course 111: the second pad stands on a roof 11 m up, and the third is across the room on the floor.

    Planning the way there while it stood on the roof, it was led to the free cube under the roof it stood on.
    It bobbed over that roof from 44 s to 200 s, when its battery sent it to charge: two deliveries in four minutes.
    Planning again once it is a metre clear, it makes the third at 64 s (and fourteen in the four minutes).
    """
    game = Game(seed=111, room="huge", knows=OWN_MAP, kinds=terrain.ALL_STYLES, terrain="any")
    for _ in range(60 * 75):
        game.update(game.autopilot.controls())
        if game.deliveries >= 3 or game.state in (CRASHED, GAME_OVER):
            break
    assert game.deliveries >= 3 and game.state not in (CRASHED, GAME_OVER)


@pytest.mark.parametrize("room, near", [("small", 0.15), ("big", 0.15), ("huge", 0.36)])
def test_over_the_pad_is_a_wider_place_where_the_room_is_flown_faster(room, near):
    """15 cm from the end of its path counts as there in the small rooms; in the huge one, flown 2.4 times faster, 36 cm."""
    for knows in (AWARE, OWN_MAP):
        game = Game(seed=3, room=room, knows=knows, noise=False)
        pilot = game.autopilot
        pilot.controls()  # (it plans)
        assert pilot.arrive == pytest.approx(near)
        assert pilot.follower is not None and pilot.follower.arrive == pytest.approx(near)
        if knows == OWN_MAP:  # ...and every path its navigator plans from now on is flown to the same nearness
            assert pilot.navigator.follow["arrive"] == pytest.approx(near)
            pilot.navigator.replan()
            assert pilot.navigator.follower.arrive == pytest.approx(near)


def test_senses_can_be_shown_a_room_made_smaller():
    picture = np.zeros((32, 32, 3), dtype=np.uint8)
    senses = Senses(
        quat=(1.0, 0.0, 0.0, 0.0), velocity=(4.0, -2.0, 1.0), camera=picture, below=8.0, above=6.0, feet=0, goal=(1.0, 0.0, 0.0)
    )
    small = senses.shrunk(4.0, 2.0)
    assert small.velocity == (2.0, -1.0, 0.5) and small.below == 2.0 and small.above == 1.5
    # Which way up, which way the pad is, and the picture itself are what they were.
    assert small.quat == senses.quat and small.goal == senses.goal and small.camera is picture and small.feet == 0
    assert senses.shrunk(1.0, 1.0) is senses


def test_a_wayfinder_can_be_told_its_drone_is_in_a_room_made_smaller():
    env = Game(seed=1, room="huge", knows=SENSORS).env
    life, small = Wayfinder.for_drone(env), Wayfinder.for_drone(env, shrink=4.0)
    seen, shown = life.memory.camera.params, small.memory.camera.params
    assert shown.max_range == pytest.approx(seen.max_range / 4.0)  # its picture is read as reaching a quarter as far
    assert shown.resolution == seen.resolution and shown.fov == seen.fov
    assert small.body == pytest.approx(life.body / 4.0) and small.drop == pytest.approx(life.drop / 4.0)
    assert small.memory._lens == pytest.approx(tuple(c / 4.0 for c in life.memory._lens))
