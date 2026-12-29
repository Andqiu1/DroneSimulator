"""Does the flying game follow its own rules: take off, stay stable, land, score, crash?"""

import math
import os

import numpy as np
import pygame
import pytest

from play_manual import (
    ACRO,
    AWARE,
    CRASHED,
    EASY,
    FLYING,
    GAME_OVER,
    KNOWS_NOTES,
    LANDED,
    MANUAL,
    MAX_LEAD,
    MODE_KEYS,
    MODE_NOTES,
    MOUSE_TURN,
    PAD_RADIUS,
    RED,
    OWN_MAP,
    SENSORS,
    SPORT,
    TURN_RATE,
    App,
    AutoPilot,
    Controls,
    Game,
    demo_pilot,
    read_controls,
)

from env import terrain
from env.drone_env import CHARGER_RADIUS
from env.rendering import TEXT

HANDS_OFF = Controls()


def play(game, controls, seconds):
    for _ in range(int(round(seconds * 60))):
        game.update(controls)
        if game.state in (CRASHED, GAME_OVER):
            break


def airborne(mode=EASY, seed=1):
    """A game with the drone already hovering about a metre up, in an empty room."""
    game = Game(seed=seed, obstacles=0, mode=mode)
    play(game, Controls(up=1), 0.8)
    play(game, HANDS_OFF, 1.5)
    assert game.state == FLYING and game.env.dyn.z > 0.6
    return game


def toward_the_middle(game):
    """Controls that fly the drone flat out toward the middle of the room, whichever way it is facing."""
    dyn = game.env.dyn
    dx, dy, yaw = 4.0 - dyn.x, 3.0 - dyn.y, dyn.euler[2]
    ahead = math.cos(yaw) * dx + math.sin(yaw) * dy
    leftward = -math.sin(yaw) * dx + math.cos(yaw) * dy
    size = math.hypot(ahead, leftward)
    return Controls(forward=ahead / size, right=-leftward / size)


# ---------------------------------------------------------------- the start
def test_starts_standing_on_a_pad_with_the_motors_off():
    game = Game(seed=3)
    dyn = game.env.dyn
    assert game.state == LANDED and game.env.landed
    assert max(dyn.n) == 0.0 and dyn.z == pytest.approx(dyn.rest_height)
    assert (dyn.x, dyn.y) == pytest.approx(game.home)
    play(game, HANDS_OFF, 2.0)  # nothing happens until the pilot asks
    assert game.state == LANDED and max(dyn.cmd) == 0.0
    assert dyn.z == pytest.approx(dyn.rest_height, abs=2e-3)


@pytest.mark.parametrize("seed", range(6))
def test_the_target_pad_is_on_clear_floor_and_a_real_flight_away(seed):
    game = Game(seed=seed, obstacles=6)
    width, depth, _ = game.env.world.size
    x, y = game.pad
    assert PAD_RADIUS < x < width - PAD_RADIUS and PAD_RADIUS < y < depth - PAD_RADIUS
    assert math.hypot(x - game.home[0], y - game.home[1]) >= 1.2
    for x0, y0, z0, x1, y1, _ in game.env.world.obstacles.tolist():
        over_the_pad = x0 - PAD_RADIUS < x < x1 + PAD_RADIUS and y0 - PAD_RADIUS < y < y1 + PAD_RADIUS
        assert not (over_the_pad and z0 < 1.6)
    assert game.env.waypoint == pytest.approx((x, y, 0.0))  # the drone's sensors point at the pad


# ---------------------------------------------------------------- the keys
def test_keys_map_to_controls():
    assert read_controls(set()) == Controls()
    assert read_controls({pygame.K_w}).forward == 1
    assert read_controls({pygame.K_s}).forward == -1
    assert read_controls({pygame.K_d}).right == 1
    assert read_controls({pygame.K_a}).right == -1
    assert read_controls({pygame.K_SPACE}).up == 1
    assert read_controls({pygame.K_LSHIFT}).up == -1
    assert read_controls({pygame.K_RSHIFT}).up == -1
    assert read_controls({pygame.K_LCTRL}).up == -1
    assert read_controls({pygame.K_SPACE, pygame.K_LSHIFT}).up == 0
    assert read_controls({pygame.K_q}).turn == 1  # left
    assert read_controls({pygame.K_e}).turn == -1
    assert read_controls({pygame.K_LEFT}).turn == 1 and read_controls({pygame.K_RIGHT}).turn == -1
    assert read_controls(set(), mouse_dx=5).turn_by < 0  # mouse to the right turns right
    assert read_controls(set(), mouse_dx=-100).turn_by == pytest.approx(math.radians(100 * MOUSE_TURN))
    assert read_controls(set(), mouse_dx=100, mouse_turn=0.3).turn_by == pytest.approx(-math.radians(30))
    assert read_controls({pygame.K_w, pygame.K_d, pygame.K_SPACE}) == Controls(forward=1, right=1, up=1)


def test_the_unstabilised_mode_is_not_on_any_key():
    assert set(MODE_KEYS.values()) == {EASY, SPORT, ACRO} and MANUAL not in MODE_KEYS.values()


# ---------------------------------------------------------------- flying: the flight controller does the stabilising
def test_space_takes_off():
    game = Game(seed=1, obstacles=0)
    play(game, Controls(up=1), 1.0)
    dyn = game.env.dyn
    assert game.state == FLYING and dyn.feet_on_ground == 0
    assert 0.6 < dyn.z < 1.6 and dyn.vz == pytest.approx(1.5, abs=0.3)
    assert dyn.tilt < math.radians(5)


@pytest.mark.parametrize("mode", [EASY, SPORT])
def test_hands_off_it_stays_level_and_stops_climbing(mode):
    game = airborne(mode)
    dyn = game.env.dyn
    height = dyn.z
    worst_tilt = 0.0
    for _ in range(300):
        game.update(HANDS_OFF)
        worst_tilt = max(worst_tilt, dyn.tilt)
    assert game.state == FLYING
    assert worst_tilt < math.radians(3)
    assert abs(dyn.z - height) < 0.1 and abs(dyn.vz) < 0.1


def test_easy_mode_holds_its_position_with_hands_off():
    game = airborne(EASY)
    start = np.array(game.env.dyn.position)
    play(game, HANDS_OFF, 10.0)
    assert np.linalg.norm(np.array(game.env.dyn.position) - start) < 0.08
    assert np.linalg.norm(game.env.dyn.velocity) < 0.1


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_easy_mode_recovers_by_itself_from_a_knock(seed):
    game = airborne(EASY, seed)
    dyn = game.env.dyn
    start = np.array(dyn.position)
    dyn.apply_impulse(dv=(1.2, -1.0, 0.4), domega=(4.0, -3.0, 3.0))
    play(game, HANDS_OFF, 4.0)
    assert game.state == FLYING
    assert dyn.tilt < math.radians(3) and np.linalg.norm(dyn.velocity) < 0.15
    assert np.linalg.norm(np.array(dyn.position) - start) < 0.15  # and it came back to where it was


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_sport_mode_levels_itself_after_a_knock(seed):
    game = airborne(SPORT, seed)
    dyn = game.env.dyn
    dyn.apply_impulse(domega=(4.0, -3.0, 3.0))
    play(game, HANDS_OFF, 2.0)
    assert game.state == FLYING and dyn.tilt < math.radians(3)
    assert math.sqrt(dyn.wx**2 + dyn.wy**2 + dyn.wz**2) < 0.3


def test_w_flies_where_the_nose_points_and_letting_go_stops_it():
    game = airborne(EASY)
    dyn = game.env.dyn
    yaw = dyn.euler[2]
    start = np.array(dyn.position)
    play(game, Controls(forward=1), 0.8)
    moved = np.array(dyn.position) - start
    along_nose = moved[0] * math.cos(yaw) + moved[1] * math.sin(yaw)
    sideways = -moved[0] * math.sin(yaw) + moved[1] * math.cos(yaw)
    assert along_nose > 0.5 and abs(sideways) < 0.1 and abs(moved[2]) < 0.15
    play(game, HANDS_OFF, 2.0)
    assert math.hypot(dyn.vx, dyn.vy) < 0.15 and dyn.tilt < math.radians(3)


def test_d_slides_right_and_q_turns_left():
    game = airborne(EASY)
    dyn = game.env.dyn
    yaw = dyn.euler[2]
    start = np.array(dyn.position)
    play(game, Controls(right=1), 0.6)
    moved = np.array(dyn.position) - start
    assert -moved[0] * math.sin(yaw) + moved[1] * math.cos(yaw) < -0.25  # to the drone's right
    play(game, HANDS_OFF, 1.5)
    yaw = dyn.euler[2]
    play(game, Controls(turn=1), 0.5)
    play(game, HANDS_OFF, 1.0)
    turned = math.atan2(math.sin(dyn.euler[2] - yaw), math.cos(dyn.euler[2] - yaw))
    assert turned == pytest.approx(math.radians(55), abs=math.radians(10))  # anticlockwise seen from above


def test_sport_mode_leans_only_as_far_as_it_is_told():
    game = airborne(SPORT)
    worst = 0.0
    for _ in range(40):
        game.update(toward_the_middle(game))
        worst = max(worst, game.env.dyn.tilt)
    assert math.radians(15) < worst < math.radians(32)


# ---------------------------------------------------------------- landing
@pytest.mark.parametrize("mode", [EASY, SPORT])
def test_holding_shift_lands_and_stops_the_motors(mode):
    game = airborne(mode)
    dyn = game.env.dyn
    play(game, Controls(up=-1), 4.0)
    assert game.state == LANDED and game.env.crash is None
    play(game, Controls(up=-1), 0.5)
    assert max(dyn.cmd) == 0.0 and max(dyn.n) < 0.05  # motors off and spun down
    assert dyn.z == pytest.approx(dyn.rest_height, abs=3e-3) and dyn.tilt < math.radians(1)
    assert game.message[0] == "LANDED"  # a landing, but not on the pad: no points
    assert game.score == 0 and game.drones == 3


def test_easy_mode_touches_down_gently():
    game = airborne(EASY)
    play(game, Controls(up=-1), 4.0)
    assert game.state == LANDED
    assert 0.0 < game.env.touchdown_speed < 0.9  # full descent rate is 1.5 m/s: it slowed itself down


def test_space_takes_off_again_after_landing():
    game = airborne(EASY)
    play(game, Controls(up=-1), 4.0)
    assert game.state == LANDED
    play(game, Controls(up=1), 1.0)
    assert game.state == FLYING and game.env.dyn.z > 0.6


def test_landing_on_the_pad_scores_and_sets_a_new_pad():
    game = Game(seed=1, obstacles=0)
    first_pad = game.pad
    for _ in range(20 * 60):
        game.update(demo_pilot(game))
        if game.deliveries:
            break
    assert game.deliveries == 1 and game.state == LANDED
    assert 100 < game.score <= 250 and game.best == game.score
    assert game.message[0].startswith("DELIVERED")
    assert game.home == first_pad and game.pad != first_pad  # the pad you landed on is now home
    dyn = game.env.dyn
    assert math.hypot(dyn.x - first_pad[0], dyn.y - first_pad[1]) < PAD_RADIUS


def test_a_whole_minute_of_deliveries_without_a_crash():
    game = Game(seed=2, obstacles=0)
    for _ in range(60 * 60):
        game.update(demo_pilot(game))
    assert game.deliveries >= 5 and game.drones == 3
    assert np.isfinite(game.env.dyn.position).all()


# ---------------------------------------------------------------- crashing
def fly_into_a_wall(game):
    play(game, Controls(up=1), 1.0)
    for _ in range(600):
        game.update(Controls(up=1))  # straight up into the ceiling
        if game.state in (CRASHED, GAME_OVER):
            return
    raise AssertionError("never reached the ceiling")


def test_a_crash_costs_a_drone_and_r_brings_out_the_next_one():
    game = Game(seed=1, obstacles=3)
    home, pad, room = game.home, game.pad, game.env.world.obstacles.copy()
    fly_into_a_wall(game)
    assert game.state == CRASHED and game.drones == 2 and game.env.crash == "boundary"
    assert game.banner()[0] == "CRASHED: hit a wall"
    frozen = game.env.dyn.position
    play(game, Controls(up=1), 0.5)
    assert game.env.dyn.position == frozen  # nothing moves until R is pressed

    game.respawn()
    dyn = game.env.dyn
    assert game.state == LANDED and game.env.crash is None and game.drones == 2
    assert (dyn.x, dyn.y) == pytest.approx(home) and game.pad == pad
    assert np.array_equal(game.env.world.obstacles, room)  # same room
    assert game.env.waypoint == pytest.approx((*pad, 0.0))


def test_game_over_after_the_last_drone_then_a_fresh_game():
    game = Game(seed=1, obstacles=0, drones=2)
    fly_into_a_wall(game)
    game.respawn()
    fly_into_a_wall(game)
    assert game.state == GAME_OVER and game.drones == 0
    assert game.banner()[0].startswith("GAME OVER")
    game.respawn()
    assert game.state == LANDED and game.drones == 2 and game.score == 0


def test_falling_out_of_the_sky_is_a_hard_landing():
    game = airborne(EASY)
    game.set_mode(MANUAL)  # no flight controller...
    game.throttle = 0.0  # ...and the motors cut
    play(game, HANDS_OFF, 3.0)
    assert game.state == CRASHED and game.env.crash == "hard landing"
    assert game.banner()[0] == "CRASHED: landed too hard"


def test_r_while_flying_goes_back_to_the_pad_for_free():
    game = airborne(EASY)
    game.respawn()
    assert game.state == LANDED and game.drones == 3
    assert (game.env.dyn.x, game.env.dyn.y) == pytest.approx(game.home)


def test_r_is_not_a_charging_station():
    """R in mid-flight used to hand back a full battery: no need to charge, and a flat drone falling was saved."""
    game = Game(seed=4, terrain="hills", obstacles=6)
    kind = game.env.terrain_built
    play(game, Controls(up=1), 0.8)
    play(game, HANDS_OFF, 1.0)
    game.env.dyn.charge = 0.4
    game.pad_time = 50.0
    game.respawn()
    assert game.state == LANDED and game.drones == 3 and game.env.dyn.charge == pytest.approx(0.4, abs=0.01)
    assert game.pad_time == 0.0  # the clock for a quick delivery starts again
    assert game.env.terrain_built == kind == "hills"  # (the label at the top left used to change to "custom")
    # Flat in the air, and R: back on the pad, still flat, and so lost.
    play(game, Controls(up=1), 0.8)
    game.env.dyn.charge = 0.0
    game.respawn()
    play(game, HANDS_OFF, 0.2)
    assert game.state == CRASHED and game.drones == 2 and game.lost_to == "battery"
    game.respawn()  # the next drone comes with a full one
    assert game.state == LANDED and game.env.dyn.charge == 1.0


# ---------------------------------------------------------------- the whole thing, driven by key presses
@pytest.fixture()
def app():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    app = App(Game(seed=1, obstacles=0), window=False)
    yield app
    app.close()


def press(app, key, frames=0):
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=key))
    for _ in range(frames):
        app.frame()


def release(app, key, frames=0):
    app.handle(pygame.event.Event(pygame.KEYUP, key=key))
    for _ in range(frames):
        app.frame()


def test_playing_with_the_keyboard_from_take_off_to_landing(app):
    game, dyn = app.game, app.game.env.dyn
    for _ in range(30):
        app.frame()
    assert game.state == LANDED

    press(app, pygame.K_SPACE, frames=50)  # hold SPACE: take off and climb
    assert game.state == FLYING and dyn.z > 0.5
    release(app, pygame.K_SPACE, frames=90)  # let go: it stops climbing and hovers
    height = dyn.z
    assert abs(dyn.vz) < 0.1 and dyn.tilt < math.radians(3)

    yaw, start = dyn.euler[2], np.array(dyn.position)
    press(app, pygame.K_w, frames=30)  # W: forward, where the nose points
    release(app, pygame.K_w, frames=120)
    moved = np.array(dyn.position) - start
    assert moved[0] * math.cos(yaw) + moved[1] * math.sin(yaw) > 0.3
    assert abs(dyn.z - height) < 0.15 and math.hypot(dyn.vx, dyn.vy) < 0.15

    press(app, pygame.K_LSHIFT, frames=240)  # hold SHIFT: down onto the legs
    assert game.state == LANDED and game.env.crash is None and max(dyn.cmd) == 0.0
    release(app, pygame.K_LSHIFT, frames=5)
    assert game.state == LANDED


def test_view_keys_switch_between_first_and_third_person(app):
    renderer = app.renderer
    assert renderer.view_mode == "chase"  # third person to begin with
    press(app, pygame.K_v, frames=2)
    assert renderer.view_mode == "fpv"
    release(app, pygame.K_v)
    press(app, pygame.K_v, frames=2)
    assert renderer.view_mode == "chase"
    press(app, pygame.K_b, frames=2)
    assert renderer.view_mode == "room"
    press(app, pygame.K_v, frames=2)  # from the room view, V goes to first person
    assert renderer.view_mode == "fpv"


def test_other_keys(app):
    game = app.game
    press(app, pygame.K_2)
    assert game.mode == SPORT
    press(app, pygame.K_3)  # FPV: no levelling, no limit (tests/test_fpv.py)
    assert game.mode == ACRO
    press(app, pygame.K_4)  # there is no fourth mode on the keyboard
    assert game.mode == ACRO
    press(app, pygame.K_1)
    assert game.mode == EASY
    press(app, pygame.K_h, frames=1)
    assert not app.show_help
    home = game.home
    press(app, pygame.K_n, frames=1)  # new game: a different room
    assert game.home != home and game.state == LANDED
    press(app, pygame.K_ESCAPE)
    assert not app.running


def test_keys_are_let_go_when_the_window_loses_focus(app):
    press(app, pygame.K_SPACE, frames=40)
    assert app.game.state == FLYING
    app.handle(pygame.event.Event(pygame.WINDOWFOCUSLOST))
    assert not app.held
    height = app.game.env.dyn.z
    for _ in range(120):
        app.frame()
    assert not app.mouse_look  # the pointer is handed back as well
    dyn = app.game.env.dyn
    # It coasts up about half a metre while it brakes, then hovers: it did not carry on into the ceiling.
    assert abs(dyn.z - height) < 0.7 and abs(dyn.vz) < 0.1 and app.game.state == FLYING


def hover(app):
    press(app, pygame.K_SPACE, frames=50)
    release(app, pygame.K_SPACE, frames=90)
    return app.game.env.dyn.euler[2]


def move_mouse(app, dx, frames=1, buttons=(0, 0, 0)):
    """Slide the mouse ``dx`` pixels to the right on each of ``frames`` frames."""
    for _ in range(frames):
        app.handle(pygame.event.Event(pygame.MOUSEMOTION, rel=(dx, 0), pos=(0, 0), buttons=buttons))
        app.frame()


def turned(app, yaw):
    """How far the drone has turned since it pointed along ``yaw`` (degrees, + = to the left)."""
    now = app.game.env.dyn.euler[2]
    return math.degrees(math.atan2(math.sin(now - yaw), math.cos(now - yaw)))


def test_moving_the_mouse_turns_the_drone(app):
    yaw = hover(app)
    assert app.mouse_look  # the game has the mouse from the start
    spot = np.array(app.game.env.dyn.position)
    move_mouse(app, 0)  # (the very first movement is thrown away: see the next test)
    move_mouse(app, 10, frames=30)  # 300 pixels to the right
    move_mouse(app, 0, frames=60)
    assert turned(app, yaw) == pytest.approx(-300 * MOUSE_TURN, abs=3.0)  # 45 degrees to the right
    move_mouse(app, -10, frames=60)  # and 600 pixels back to the left
    move_mouse(app, 0, frames=60)
    assert turned(app, yaw) == pytest.approx(300 * MOUSE_TURN, abs=3.0)
    dyn = app.game.env.dyn
    assert app.game.state == FLYING and dyn.tilt < math.radians(3)
    assert np.linalg.norm(np.array(dyn.position) - spot) < 0.15  # it turned on the spot


def test_the_jump_when_the_mouse_is_caught_does_not_turn_the_drone(app):
    yaw = hover(app)
    move_mouse(app, 140)  # catching the pointer makes it leap to the middle of the window: not a real movement
    move_mouse(app, 0, frames=60)
    assert abs(turned(app, yaw)) < 2.0


def test_m_lets_go_of_the_mouse_and_a_click_takes_it_back(app):
    yaw = hover(app)
    move_mouse(app, 0)
    press(app, pygame.K_m)
    release(app, pygame.K_m)
    assert not app.mouse_look
    move_mouse(app, 10, frames=30)
    move_mouse(app, 0, frames=30)
    assert abs(turned(app, yaw)) < 2.0  # the pointer is free: moving it does nothing
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(0, 0)))  # ...unless the right button is held
    move_mouse(app, 10, frames=20, buttons=(0, 0, 1))
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=3, pos=(0, 0)))
    move_mouse(app, 10, frames=20)  # let go again: nothing
    move_mouse(app, 0, frames=60)
    assert turned(app, yaw) == pytest.approx(-200 * MOUSE_TURN, abs=3.0)
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(400, 300)))  # click: caught again
    assert app.mouse_look
    move_mouse(app, 0)
    move_mouse(app, -10, frames=20)
    move_mouse(app, 0, frames=60)
    assert turned(app, yaw) == pytest.approx(0.0, abs=3.0)


def test_a_wild_swing_of_the_mouse_is_followed_the_same_way_round(app):
    """Throw the mouse far to the right. The drone cannot spin that fast, so it must not be left
    with a heading that is quicker to reach by turning left."""
    yaw = hover(app)
    game, dyn = app.game, app.game.env.dyn
    move_mouse(app, 0)
    total, last, most_left, lean = 0.0, 0.0, 0.0, 0.0
    for frame in range(240):
        move_mouse(app, 150 if frame < 20 else 0)  # 3000 pixels = 450 degrees in a third of a second
        now = turned(app, yaw)
        step = (now - last + 180.0) % 360.0 - 180.0
        total, last = total + step, now
        most_left, lean = max(most_left, step), max(lean, dyn.tilt)
    assert most_left < 0.5  # never turned left, not even for one frame (degrees per frame)
    assert -220.0 < total < -math.degrees(MAX_LEAD) + 5.0  # a big turn to the right, but not all 450 degrees
    assert abs(dyn.omega[2]) < 0.1  # and it has stopped turning
    assert game.state == FLYING and lean < math.radians(5)


def test_the_mouse_turn_is_exact():
    game = airborne()
    yaw = game.env.dyn.euler[2]
    play(game, Controls(turn_by=math.radians(0.5)), 1.0)  # half a degree per tick for a second: 30 degrees left
    play(game, Controls(), 1.5)
    now = game.env.dyn.euler[2]
    assert math.degrees(math.atan2(math.sin(now - yaw), math.cos(now - yaw))) == pytest.approx(30.0, abs=1.5)


def test_the_turn_keys_start_and_stop_smoothly():
    game = airborne()
    dyn = game.env.dyn
    yaw = dyn.euler[2]
    play(game, Controls(turn=-1), 1.0)  # E for a second
    play(game, Controls(), 1.5)
    turn = math.degrees(math.atan2(math.sin(dyn.euler[2] - yaw), math.cos(dyn.euler[2] - yaw)))
    assert turn == pytest.approx(-math.degrees(TURN_RATE), abs=4.0)  # 110 degrees to the right, and it stays there
    assert abs(dyn.omega[2]) < 0.05


# ---------------------------------------------------------------- stopping dead
def let_go(game, controls, seconds, watch=5.0):
    """Fly with ``controls``, let go of everything, and watch what the drone does next.

    Returns how far it ran on after the keys were let go (m), how far it then
    came *back* (m), its fastest speed backwards (m/s) and how far it finally
    was from the spot where it stopped (m): all measured along the way it had
    been flying.
    """
    play(game, controls, seconds)
    dyn = game.env.dyn
    yaw = dyn.euler[2]
    way = np.array([
        math.cos(yaw) * controls.forward + math.sin(yaw) * controls.right,
        math.sin(yaw) * controls.forward - math.cos(yaw) * controls.right,
        controls.up,
    ])
    way /= np.linalg.norm(way)
    start = np.array(dyn.position)
    along, speed = [], []
    for _ in range(int(watch * 60)):
        game.update(HANDS_OFF)
        along.append(float((np.array(dyn.position) - start) @ way))
        speed.append(float(np.array(dyn.velocity) @ way))
    assert game.state == FLYING
    along = np.array(along)
    furthest = int(along.argmax())
    return along[furthest], along[furthest] - along[furthest:].min(), min(speed), abs(along[-1] - along[furthest])


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize("seconds", [0.15, 0.4, 1.2])
def test_letting_go_of_w_stops_the_drone_and_it_does_not_come_back(seed, seconds):
    """Before this was fixed it sailed past, then came back 5 to 17 cm, at up to 0.25 m/s."""
    game = airborne(EASY, seed=seed)
    ran_on, came_back, backwards, moved = let_go(game, toward_the_middle(game), seconds)
    assert 0.03 < ran_on < 1.3  # it does need room to stop
    assert came_back < 0.04 and backwards > -0.08
    assert moved < 0.04  # and five seconds later it is still where it stopped


@pytest.mark.parametrize("controls", [Controls(up=1), Controls(up=-1), Controls(forward=1, up=1), Controls(right=1)])
def test_it_stops_dead_in_every_direction(controls):
    game = airborne(EASY, seed=2)
    play(game, Controls(up=1), 0.5)  # some room underneath
    play(game, HANDS_OFF, 1.5)
    ran_on, came_back, backwards, moved = let_go(game, controls, 0.4)
    assert ran_on > 0.03
    assert came_back < 0.04 and backwards > -0.08 and moved < 0.04


def test_the_spot_to_hold_is_only_chosen_once_the_drone_has_stopped():
    """Choosing it at the moment the keys are let go would mean flying back to it after running on."""
    game = airborne(EASY)
    dyn = game.env.dyn
    play(game, toward_the_middle(game), 1.0)
    assert game._stay_xy is None and math.hypot(dyn.vx, dyn.vy) > 1.5
    released = np.array(dyn.position)
    for frame in range(300):
        game.update(HANDS_OFF)
        if game._stay_xy is not None:
            break
    assert 20 < frame < 200  # not straight away, but it does happen
    assert math.hypot(dyn.vx, dyn.vy) < 0.12  # it had stopped...
    assert np.linalg.norm(np.array(dyn.position) - released) > 0.5  # ...a good way on from where the keys were let go
    assert math.hypot(game._stay_xy[0] - dyn.x, game._stay_xy[1] - dyn.y) < 0.05  # and the spot is where it stopped


def test_height_is_held_while_flying_forward_and_braking():
    game = airborne(EASY)
    dyn = game.env.dyn
    height, lowest, highest = dyn.z, dyn.z, dyn.z
    for controls, seconds in ((toward_the_middle(game), 1.2), (HANDS_OFF, 3.0)):
        for _ in range(int(seconds * 60)):
            game.update(controls)
            lowest, highest = min(lowest, dyn.z), max(highest, dyn.z)
    assert height - lowest < 0.06 and highest - height < 0.06


def test_tapping_a_key_while_stopping_starts_a_new_stop():
    game = airborne(EASY)
    play(game, toward_the_middle(game), 0.5)
    play(game, HANDS_OFF, 3.0)
    first = game._stay_xy
    assert first is not None
    play(game, Controls(right=1), 0.3)
    assert game._stay_xy is None  # flying again: the old spot is forgotten
    play(game, HANDS_OFF, 3.0)
    assert game._stay_xy is not None and math.hypot(game._stay_xy[0] - first[0], game._stay_xy[1] - first[1]) > 0.1


# ---------------------------------------------------------------- numbered courses
TERRAINS = ["scatter", "pillars", "walls", "hills", "mixed"]


@pytest.mark.parametrize("style", TERRAINS + ["any"])
def test_a_course_number_always_builds_the_same_game(style):
    a, b = Game(seed=7, terrain=style), Game(seed=7, terrain=style)
    assert a.course == b.course == 7
    assert np.array_equal(a.env.world.obstacles, b.env.world.obstacles)
    assert a.home == b.home and a.pad == b.pad
    assert a.env.terrain_built == b.env.terrain_built
    other = Game(seed=8, terrain=style)
    assert not np.array_equal(a.env.world.obstacles, other.env.world.obstacles) or a.pad != other.pad


def test_a_new_game_is_the_next_course_and_can_be_replayed_by_number():
    game = Game(seed=41, terrain="mixed")
    game.new_game()
    assert game.course == 42
    room, pad = game.env.world.obstacles.copy(), game.pad
    replay = Game(seed=42, terrain="mixed")
    assert np.array_equal(replay.env.world.obstacles, room) and replay.pad == pad


def test_without_a_number_a_course_is_picked_and_named():
    game = Game(terrain="hills")
    assert isinstance(game.course, int) and 0 <= game.course < 100000
    again = Game(seed=game.course, terrain="hills")  # the number on the screen is enough to get it back
    assert np.array_equal(again.env.world.obstacles, game.env.world.obstacles)


@pytest.mark.parametrize("style", TERRAINS)
def test_pads_are_on_clear_level_floor_in_every_kind_of_course(style):
    for seed in range(8):
        game = Game(seed=seed, terrain=style)
        for _ in range(4):  # the first pad, and the next few
            for x, y in (game.home, game.pad):
                assert not game._blocked(x, y, clear=PAD_RADIUS + 0.2), f"{style} seed {seed}"
            game.home = game.pad
            game._choose_pad()


def test_a_site_is_levelled_for_the_pad_when_the_hills_leave_no_room():
    game = Game(seed=0, obstacles=0)
    world = game.env.world
    for i in range(8):  # low ground everywhere except right around the drone
        for j in range(6):
            if math.hypot(i + 0.5 - game.home[0], j + 0.5 - game.home[1]) > 1.6:
                world.add_obstacle(i, j, 0.0, i + 1, j + 1, 0.5)
    world.add_obstacle(7.0, 0.0, 0.0, 7.4, 6.0, 4.0)  # and one real wall
    bricks = len(world.obstacles)
    game._choose_pad()
    assert not game._blocked(*game.pad)
    assert math.hypot(game.pad[0] - game.home[0], game.pad[1] - game.home[1]) >= 1.2
    assert len(world.obstacles) < bricks  # some ground was cleared away...
    assert any(box[5] == 4.0 for box in world.obstacles.tolist())  # ...but the wall still stands


def test_an_empty_room_stays_empty_whatever_the_terrain():
    for style in TERRAINS:
        assert len(Game(seed=3, obstacles=0, terrain=style).env.world.obstacles) == 0


# ---------------------------------------------------------------- the autopilot
def autoplay(game, seconds):
    """Let the autopilot fly. Returns the nearest any part of the drone came to anything while clear of the floor."""
    from evaluate import clearance

    closest = math.inf
    for _ in range(int(seconds * 60)):
        game.update(game.autopilot.controls())
        assert game.state not in (CRASHED, GAME_OVER), f"crashed: {game.env.crash}"
        if game.state == FLYING and game.env.dyn.z > 0.45:
            closest = min(closest, clearance(game.env))
    return closest


@pytest.mark.parametrize("style,seed", [("scatter", 1), ("pillars", 2), ("walls", 3), ("walls", 0), ("hills", 1), ("mixed", 2)])
def test_the_autopilot_delivers_round_the_obstacles(style, seed):
    game = Game(seed=seed, terrain=style, obstacles=6)
    closest = autoplay(game, 45.0)
    assert game.deliveries >= 4 and game.drones == 3
    assert closest > 0.15  # it never came close to hitting anything
    assert game.score >= 180 * game.deliveries  # and they were tidy landings


def test_the_autopilot_plans_a_path_that_avoids_the_wall_in_the_way():
    game = Game(seed=1, obstacles=0)
    home = game.home
    game.pad = (home[0] + (3.0 if home[0] < 4.0 else -3.0), home[1])
    middle = (home[0] + game.pad[0]) / 2
    game.env.world.add_obstacle(middle - 0.15, max(0.0, home[1] - 2.0), 0.0, middle + 0.15, min(6.0, home[1] + 2.0), 4.0)
    assert game.autopilot.plan()
    path = game.autopilot.path
    assert len(path) >= 4  # not a straight line
    assert path[-1] == pytest.approx((*game.pad, 0.9))
    assert max(abs(p[1] - home[1]) for p in path) > 1.5  # it goes round the end of the wall
    autoplay(game, 20.0)
    assert game.deliveries >= 1


def test_the_autopilot_only_uses_the_game_controls():
    game = Game(seed=1, obstacles=0)
    for _ in range(600):
        c = game.autopilot.controls()
        assert isinstance(c, Controls)
        assert all(-1.0 <= v <= 1.0 for v in (c.forward, c.right, c.up, c.turn)) and c.turn_by == 0.0
        game.update(c)


def test_the_autopilot_recovers_from_a_knock_and_plans_again():
    game = Game(seed=4, obstacles=0)
    for _ in range(90):
        game.update(game.autopilot.controls())
    assert game.state == FLYING
    first = game.autopilot.follower
    game.env.dyn.apply_impulse(dv=(1.5, -1.5, 0.3), domega=(2.0, -2.0, 1.0))
    autoplay(game, 20.0)
    assert game.deliveries >= 1 and game.drones == 3
    assert game.autopilot.follower is not first


# ---------------------------------------------------------------- what the autopilot is allowed to know
@pytest.mark.parametrize("knows", [AWARE, OWN_MAP])
@pytest.mark.parametrize("style,seed", [("pillars", 2), ("walls", 3), ("hills", 1), ("mixed", 2)])
def test_the_autopilot_delivers_whether_it_knows_everything_or_only_what_its_sensors_say(knows, style, seed):
    game = Game(seed=seed, terrain=style, obstacles=6, knows=knows)
    closest = autoplay(game, 60.0)
    assert game.deliveries >= (5 if knows == AWARE else 3) and game.drones == 3
    assert closest > 0.12


def test_kept_to_its_sensors_the_autopilot_starts_with_an_empty_map_and_fills_it_in_from_its_camera():
    game = Game(seed=3, terrain="walls", obstacles=6, knows=OWN_MAP)
    pilot = game.autopilot
    assert pilot.mapper is None  # nothing at all, until it first looks
    game.update(pilot.controls())
    mapper = pilot.mapper
    assert mapper is not None and pilot.navigator.course is mapper.course  # it plans on its own map, and only that
    assert not mapper.solid.any()  # standing on its pad it has seen floor, and no obstacle yet
    seen_at_first = mapper.seen.mean()
    assert 0.0 < seen_at_first < 0.2  # most of the room has not been looked at
    autoplay(game, 40.0)
    assert mapper.seen.mean() > 3 * seen_at_first and mapper.solid.sum() > 20
    # Everything it believes to be solid really is there: each such cube is within reach of a real box.
    cell = mapper.course.cell
    boxes = game.env.world.obstacles
    for cube in np.argwhere(mapper.solid):
        centre = (cube + 0.5) * cell
        nearest = np.clip(centre, boxes[:, :3], boxes[:, 3:])
        assert np.linalg.norm(nearest - centre, axis=1).min() < 1.5 * cell
    # And it never asked the simulator what the room looks like.
    assert pilot.navigator.mapper is mapper and pilot.follower is pilot.navigator.follower


def test_fully_aware_the_autopilot_plans_from_exactly_where_it_is_and_kept_to_its_sensors_from_where_they_say():
    for knows in (AWARE, OWN_MAP):
        game = Game(seed=5, obstacles=0, knows=knows)
        play(game, Controls(up=1), 0.8)
        play(game, HANDS_OFF, 1.0)
        game.autopilot.plan()
        start, true, measured = game.autopilot.path[0], game.env.dyn.position, game.measured_position()
        assert math.dist(true, measured) > 1e-4  # (the position fix is a little out, as always)
        assert start == pytest.approx(true if knows == AWARE else measured, abs=1e-12)


def test_a_fully_aware_autopilot_is_flown_on_the_simulators_own_numbers(monkeypatch):
    for knows, exact in ((AWARE, True), (OWN_MAP, False)):
        game = Game(seed=5, obstacles=0, knows=knows)
        dyn = game.env.dyn
        handed = []  # was the flight controller handed the true attitude and spin, each tick?
        fly = game.controller.fly_velocity
        monkeypatch.setattr(
            game.controller, "fly_velocity",
            lambda s, *a, fly=fly, dyn=dyn, handed=handed, **k: (
                handed.append(s.quat == dyn.quat and s.gyro == tuple(dyn.omega)) or fly(s, *a, **k)
            ),
        )  # fmt: skip
        for _ in range(120):
            game.update(game.autopilot.controls())
        assert game.state == FLYING and len(handed) > 60
        assert all(handed) if exact else not any(handed)


def test_exact_readings_only_ever_reach_the_autopilot_never_a_pilot_at_the_keys(monkeypatch):
    game = Game(seed=5, obstacles=0, knows=AWARE)
    monkeypatch.setattr(game.env, "exact_readings", lambda: pytest.fail("a pilot at the keys flies on the instruments"))
    play(game, Controls(up=1), 0.8)
    play(game, Controls(forward=1), 1.0)
    play(game, HANDS_OFF, 1.0)
    assert game.state == FLYING


def test_what_the_autopilot_knows_changes_nothing_for_a_pilot_at_the_keys():
    flown = []
    for knows in (AWARE, OWN_MAP):
        game = Game(seed=6, terrain="pillars", knows=knows)
        play(game, Controls(up=1), 0.8)
        play(game, Controls(forward=1, turn=0.5), 1.5)
        play(game, HANDS_OFF, 1.5)
        flown.append((game.env.dyn.position, game.env.dyn.quat, game.env.dyn.charge))
    assert flown[0] == flown[1]


def test_what_the_autopilot_knows_can_be_changed_in_mid_flight():
    game = Game(seed=2, terrain="pillars", obstacles=6)
    pilot = game.autopilot
    autoplay(game, 4.0)
    assert game.state == FLYING and pilot.mapper is None and pilot.aware
    known = pilot.follower
    game.set_knows(OWN_MAP)
    game.update(pilot.controls())
    assert pilot.stopping and pilot.follower is known  # on the move: it stops before it turns onto another path
    autoplay(game, 1.0)
    assert pilot.mapper is not None and pilot.follower is not known  # and it has planned again, on its own map
    autoplay(game, 40.0)
    delivered = game.deliveries
    assert delivered >= 2
    game.set_knows(AWARE)
    game.update(pilot.controls())
    assert pilot.mapper is None and pilot.aware
    autoplay(game, 20.0)
    assert game.deliveries > delivered and game.drones == 3


def test_the_camera_s_map_is_kept_for_the_next_delivery_and_thrown_away_in_a_new_room():
    game = Game(seed=2, terrain="pillars", obstacles=6, knows=OWN_MAP)
    pilot = game.autopilot
    autoplay(game, 25.0)
    assert game.deliveries >= 1
    mapper, seen = pilot.mapper, pilot.mapper.seen_cells
    autoplay(game, 10.0)
    assert pilot.mapper is mapper and mapper.seen_cells >= seen  # the same map, still growing
    game.respawn()  # the next drone, in the same room: the map is still good
    autoplay(game, 3.0)
    assert pilot.mapper is mapper
    game.new_game()
    game.update(pilot.controls())
    assert pilot.mapper is not mapper and pilot.mapper.seen.mean() < 0.2


def test_kept_to_its_sensors_the_autopilot_still_goes_and_charges():
    game = Game(seed=11, knows=OWN_MAP)
    on_the_station(game, 0.9)
    play(game, Controls(up=1), 0.8)
    game.env.dyn.charge = 0.28
    pilot = game.autopilot
    charged = False
    for _ in range(60 * 60):
        game.update(pilot.controls())
        assert game.state not in (CRASHED, GAME_OVER), game.env.crash
        if game.env.on_charger and game.env.dyn.charge > 0.99:
            charged = True
            break
    assert charged and pilot.mapper is not None


def test_kept_to_its_sensors_with_no_way_to_the_pad_the_autopilot_keeps_looking_and_hits_nothing():
    game = Game(seed=1, obstacles=0, knows=OWN_MAP)
    x, y = game.pad
    for box in ((x - 1.2, y - 1.2, 0.0, x + 1.2, y - 0.9, 4.0), (x - 1.2, y + 0.9, 0.0, x + 1.2, y + 1.2, 4.0),
                (x - 1.2, y - 1.2, 0.0, x - 0.9, y + 1.2, 4.0), (x + 0.9, y - 1.2, 0.0, x + 1.2, y + 1.2, 4.0)):
        game.env.world.add_obstacle(*[min(max(v, 0.0), limit) for v, limit in zip(box, (8, 6, 4, 8, 6, 4))])
    pilot = game.autopilot
    gave_up = 0
    for _ in range(90 * 60):
        game.update(pilot.controls())
        assert game.state not in (CRASHED, GAME_OVER), game.env.crash
        gave_up += pilot.lost
    assert game.deliveries == 0  # the pad is walled in on every side, right up to the ceiling
    assert gave_up > 0 and pilot.mapper.solid.sum() > 50  # it found that out by looking


def test_i_switches_what_the_autopilot_knows_and_the_screen_says_which(app):
    shown = []
    real = app.renderer.draw
    app.renderer.draw = lambda **kwargs: shown.append(kwargs) or real(**kwargs)
    app.frame()
    assert app.game.knows == AWARE and not any(line.startswith(KNOWS_NOTES[AWARE]) for line in shown[-1]["hud"])
    press(app, pygame.K_f, frames=2)
    release(app, pygame.K_f)
    assert any(line.startswith(KNOWS_NOTES[AWARE]) for line in shown[-1]["hud"])
    assert app.renderer.mapper is None  # given the map: the panel shows the room as it is
    press(app, pygame.K_i, frames=2)
    release(app, pygame.K_i)
    assert app.game.knows == OWN_MAP and app.auto
    assert any(line.startswith(KNOWS_NOTES[OWN_MAP]) for line in shown[-1]["hud"])
    assert app.renderer.mapper is app.game.autopilot.mapper is not None  # the panel shows what the camera has found
    press(app, pygame.K_i, frames=2)
    release(app, pygame.K_i)
    assert app.game.knows == SENSORS and app.auto
    assert any(line.startswith(KNOWS_NOTES[SENSORS]) for line in shown[-1]["hud"])
    assert app.renderer.mapper is app.game.autopilot.mapper is not None  # ...and so it does with no planner
    assert app.renderer.mapper is not app.game.autopilot.navigator.mapper
    press(app, pygame.K_i, frames=2)
    release(app, pygame.K_i)
    assert app.game.knows == AWARE and app.renderer.mapper is None


def test_the_game_can_be_started_mapping_the_room_for_itself(monkeypatch, capsys):
    import play_manual

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr("sys.argv", ["play_manual.py", "--demo", "--knows", "map", "--seed", "3", "--max-frames", "240"])
    made = []
    real = play_manual.Game
    monkeypatch.setattr(play_manual, "Game", lambda *a, **k: made.append(real(*a, **k)) or made[-1])
    play_manual.main()
    assert made[0].knows == OWN_MAP and made[0].autopilot.mapper is not None
    assert "frames" in capsys.readouterr().out


# ---------------------------------------------------------------- nothing but its senses, and which way the pad is
def no_planning(monkeypatch):
    """From here on, planning a path, or mapping the room for a planner, fails the test.

    With one exception, which is not the autopilot's doing: before the game puts a pad anywhere it asks the
    planner whether there is a way to it at all (``Game._can_get_to``). The autopilot is never told the answer.
    """
    import sys

    import controllers.navigator as navigator
    import env.pathfinder as pathfinder
    import env.perception_mapper as perception_mapper

    def guarded(real):
        def method(*args, **kwargs):
            frame = sys._getframe(1)
            while frame is not None:
                if frame.f_code.co_name == "_can_get_to":
                    return real(*args, **kwargs)  # the game, choosing where a pad may go
                frame = frame.f_back
            pytest.fail("kept to its senses, the autopilot has no planner and no map to plan on")

        return method

    for owner, names in (
        (pathfinder.Map, ("__init__", "of_world", "find_path", "_a_star", "clear_line")),
        (perception_mapper.Mapper, ("__init__", "look")),
        (navigator.Navigator, ("__init__", "go_to", "replan", "update")),
        (navigator.PathFollower, ("__init__", "update")),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, guarded(getattr(owner, name)))


def test_the_guard_against_planning_lets_the_game_place_its_pads_and_nothing_else(monkeypatch):
    from env.pathfinder import Map

    no_planning(monkeypatch)
    game = Game(seed=2, terrain="pillars", obstacles=6, knows=SENSORS)  # (pads are placed: the planner is asked)
    assert game._can_get_to(*game.pad)
    with pytest.raises(pytest.fail.Exception):
        Map.of_world(game.env.world)
    with pytest.raises(pytest.fail.Exception):
        game.set_knows(AWARE)
        game.autopilot.plan()


@pytest.mark.parametrize("style,seed", [("pillars", 2), ("walls", 3), ("hills", 1), ("mixed", 2), ("scatter", 1)])
def test_kept_to_its_senses_the_autopilot_delivers_with_no_planner_and_no_map(monkeypatch, style, seed):
    no_planning(monkeypatch)
    game = Game(seed=seed, terrain=style, obstacles=6, knows=SENSORS)
    pilot = game.autopilot
    closest = autoplay(game, 75.0)
    assert game.deliveries >= 3 and game.drones == 3
    assert closest > 0.08
    assert pilot.navigator is None and pilot.follower is None and not pilot.lost
    assert pilot.finder is not None and pilot.finder.memory.pictures > 500


def test_kept_to_its_senses_it_is_told_the_pads_direction_and_never_how_far(monkeypatch):
    """Everything the Wayfinder is handed goes through ``Senses.of``: watch what comes out of it."""
    import play_manual

    handed = []
    real = play_manual.Senses.of
    monkeypatch.setattr(play_manual.Senses, "of", classmethod(lambda cls, readings, toward: handed.append(real(readings, toward)) or handed[-1]))
    game = Game(seed=2, terrain="pillars", obstacles=6, knows=SENSORS)
    autoplay(game, 20.0)
    assert len(handed) > 1000 and game.deliveries >= 1
    for s in handed:
        assert math.hypot(*s.goal) == pytest.approx(1.0)  # a direction: its length says nothing
    # And the direction is right: it points from the drone to the pad, as near as its instruments can tell.
    s = handed[-1]
    truly = np.array((*game.autopilot.goal, game.autopilot.goal_height)) - np.array(game.env.dyn.position)
    assert np.array(s.goal) @ (truly / np.linalg.norm(truly)) > 0.95


def test_kept_to_its_senses_the_drone_holds_its_place_by_dead_reckoning_not_by_a_position_fix():
    game = Game(seed=5, obstacles=0, knows=SENSORS)
    start = np.array(game.env.dyn.position)
    autoplay(game, 6.0)
    assert game.state == FLYING and not game._fix
    # Where it believes it is: how far it has come, by adding up its own speed. Close, and not exact.
    # (Measured from where it took off: nothing tells it where in the room that was.)
    moved = np.array(game.env.dyn.position) - start
    assert np.linalg.norm(moved) > 1.0
    assert 1e-4 < np.linalg.norm(np.array(game._reckoned) - moved) < 0.3
    assert np.linalg.norm(game.autopilot.finder.position - moved) < 0.3
    # A pilot at the keys gets the position fix back, whatever the autopilot is allowed to know.
    play(game, HANDS_OFF, 0.5)
    assert game._fix


def test_kept_to_its_senses_a_new_drone_remembers_nothing_and_a_new_pad_keeps_the_sketch():
    game = Game(seed=2, terrain="pillars", obstacles=6, knows=SENSORS)
    pilot = game.autopilot
    autoplay(game, 6.0)
    finder, sketch, pictures = pilot.finder, pilot.mapper, pilot.finder.memory.pictures
    delivered = game.deliveries
    while game.deliveries == delivered:
        autoplay(game, 1.0)
    autoplay(game, 1.0)
    assert pilot.finder is finder and pilot.mapper is sketch and finder.memory.pictures > pictures  # the same memory
    game.respawn()  # a new drone has not seen the room
    game.update(pilot.controls())
    assert pilot.finder is not finder and pilot.mapper is not sketch
    assert pilot.finder.memory.pictures <= 1 and np.allclose(pilot.finder.position, 0.0)


def test_kept_to_its_senses_the_panel_gives_the_pads_direction_and_not_its_distance(monkeypatch):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    app = App(Game(seed=3, knows=SENSORS), window=False)
    written = []
    renderer = app.renderer
    label, text = renderer._label, renderer._text
    monkeypatch.setattr(renderer, "_label", lambda words, *a, **k: written.append(words) or label(words, *a, **k))
    monkeypatch.setattr(renderer, "_text", lambda words, *a, **k: written.append(words) or text(words, *a, **k))

    def panel():
        """Paint until the panel has been painted once more (it is only repainted on every third frame)."""
        written.clear()
        for _ in range(3):
            app.frame()

    try:
        panel()  # a pilot at the keys: the instrument reads east, north and up, in metres
        metres = [w for w in written if w.startswith("east ") and "north" in w]
        assert any(w.startswith("TO LANDING PAD") for w in written) and len(metres) == 2  # (optical flow is the other)
        assert not any("WHICH WAY" in w for w in written)
        app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_f))  # the autopilot takes over, kept to its senses
        for _ in range(90):
            app.frame()
        panel()
        assert "WHICH WAY TO LANDING PAD" in written and not any(w.startswith("TO LANDING PAD") for w in written)
        line = next(w for w in written if w.startswith("bearing "))
        way = app.game.env.readings.to_waypoint
        assert int(line.split()[1]) == pytest.approx((90.0 - math.degrees(math.atan2(way[1], way[0]))) % 360.0, abs=1.0)
        # Nothing on that line is a length: a compass bearing, up or down, an angle. The metres are gone.
        assert line.split()[2] in ("up", "down") and line.split()[4] == "deg" and line.endswith("no distance")
        assert len([w for w in written if w.startswith("east ") and "north" in w]) == 1  # (only the optical flow)
        app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_i))  # ...and with everything known, metres again
        panel()
        assert any(w.startswith("TO LANDING PAD") for w in written) and not any("WHICH WAY" in w for w in written)
        assert len([w for w in written if w.startswith("east ") and "north" in w]) == 2
    finally:
        app.close()


def test_kept_to_its_senses_the_map_panel_shows_only_what_the_drone_has_seen():
    game = Game(seed=3, terrain="walls", obstacles=6, knows=SENSORS)
    pilot = game.autopilot
    assert pilot.mapper is None  # nothing, until it first looks
    game.update(pilot.controls())
    sketch = pilot.mapper
    width, depth, _ = game.env.world.size
    assert sketch.seen.shape == (round(width / sketch.cell), round(depth / sketch.cell), 1)
    assert sketch.course.cell == sketch.cell == pytest.approx(0.4)
    at_first = sketch.seen.mean()
    assert 0.0 < at_first < 0.3
    autoplay(game, 30.0)
    assert sketch.seen.mean() > 2 * at_first
    tallest = sketch.plan_view()
    assert tallest.shape == sketch.seen.shape[:2]
    assert tallest.max() < 3.9  # (the ceiling is not drawn as something standing in the room)
    # What it has drawn as standing up from the floor really is there: under each such square is a box, or a wall.
    boxes = game.env.world.obstacles
    assert (tallest > 0.6).sum() > 10
    for i, j in np.argwhere(tallest > 0.6):
        x, y = (i + 0.5) * sketch.cell, (j + 0.5) * sketch.cell
        near_a_box = ((boxes[:, 0] - 0.6 <= x) & (x <= boxes[:, 3] + 0.6) & (boxes[:, 1] - 0.6 <= y) & (y <= boxes[:, 4] + 0.6)).any()
        near_a_wall = min(x, width - x, y, depth - y) < 0.6
        assert near_a_box or near_a_wall, (x, y)
    # The path drawn on the panel is only the stretch it has just chosen (up or down to a height, then
    # a metre and a half along): there is no plan to draw, and nothing that reaches the pad.
    stretch = np.asarray(pilot.path, dtype=float).reshape(-1, 3)
    assert 2 <= len(stretch) <= 3  # (in the air it always has a next stretch to draw)
    assert np.allclose(stretch[0], game.env.dyn.position)
    assert np.hypot(*(stretch[-1, :2] - stretch[0, :2])) <= 1.5 + 1e-9


def test_kept_to_its_senses_the_autopilot_still_goes_and_charges(monkeypatch):
    no_planning(monkeypatch)
    game = Game(seed=11, knows=SENSORS)
    on_the_station(game, 0.9)
    play(game, Controls(up=1), 0.8)
    game.env.dyn.charge = 0.28
    pilot = game.autopilot
    charged = False
    for _ in range(90 * 60):
        game.update(pilot.controls())
        assert game.state not in (CRASHED, GAME_OVER), game.env.crash
        if game.env.on_charger and game.env.dyn.charge > 0.99:
            charged = True
            break
    assert charged and pilot.to_charger
    # Standing on the station, it notes "I shall want to get back here": its trail starts where it stands.
    assert len(pilot.finder._trail) == 1 and np.allclose(pilot.finder._trail[0], pilot.finder.position)
    asked = []
    real = type(pilot.finder).new_goal
    monkeypatch.setattr(type(pilot.finder), "new_goal", lambda self, back=False: asked.append(back) or real(self, back))
    autoplay(game, 30.0)  # ...and then it carries on delivering
    assert not pilot.to_charger and game.deliveries >= 1
    assert len(pilot.finder._trail) > 5 and asked and not any(asked)  # (pads are not somewhere to go *back* to)
    game.env.dyn.charge = 0.3
    game.update(pilot.controls())
    game.update(pilot.controls())
    assert pilot.to_charger and asked[-1] is True and pilot.finder._retrace  # the station is


def test_kept_to_its_senses_it_goes_through_a_window_and_finds_it_again_on_the_way_back(monkeypatch):
    """Small course 208: a wall right across the room whose only opening is a window a metre up.

    The first pad is through the window, a little to one side of it. An earlier Wayfinder began
    feeling its way round a wall there with its hand on nothing, circled, wrote off every height
    in turn and took 90 seconds. Coming back, it slid along the wall just under the window's
    sill and missed it. (One delivery in the first minute then; four now.)
    """
    no_planning(monkeypatch)
    game = Game(seed=208, terrain="any", room="small", kinds=terrain.ALL_STYLES, knows=SENSORS)
    assert game.env.terrain_built == "walls"
    autoplay(game, 60.0)
    assert game.deliveries >= 3 and game.drones == 3


def test_kept_to_its_senses_it_lands_on_a_pad_up_on_a_roof(monkeypatch):
    no_planning(monkeypatch)
    game = game_with_a_block(pad_on_it=True, knows=SENSORS)
    autoplay(game, 40.0)
    assert game.deliveries >= 1 and game.drones == 3


def test_all_three_levels_can_be_changed_between_in_mid_flight():
    game = Game(seed=2, terrain="pillars", obstacles=6)
    pilot = game.autopilot
    autoplay(game, 4.0)
    assert pilot.aware and not pilot.feeling
    game.set_knows(SENSORS)
    game.update(pilot.controls())
    assert pilot.feeling and pilot.finder is not None and pilot.follower is None and not game._fix
    autoplay(game, 45.0)
    delivered = game.deliveries
    assert delivered >= 2
    game.set_knows(OWN_MAP)
    game.update(pilot.controls())
    assert not pilot.feeling and pilot.navigator is not None and pilot.follower is not None and game._fix
    assert pilot.mapper is pilot.navigator.mapper
    autoplay(game, 30.0)
    game.set_knows(AWARE)
    game.update(pilot.controls())
    assert pilot.aware and pilot.mapper is None
    autoplay(game, 15.0)
    assert game.deliveries > delivered and game.drones == 3


def test_the_game_can_be_started_knowing_only_its_senses(monkeypatch, capsys):
    import play_manual

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr("sys.argv", ["play_manual.py", "--demo", "--knows", "sensors", "--seed", "3", "--max-frames", "240"])
    made = []
    real = play_manual.Game
    monkeypatch.setattr(play_manual, "Game", lambda *a, **k: made.append(real(*a, **k)) or made[-1])
    play_manual.main()
    pilot = made[0].autopilot
    assert made[0].knows == SENSORS and pilot.feeling and pilot.navigator is None and pilot.mapper is not None
    assert "frames" in capsys.readouterr().out


def test_the_three_levels_have_three_names_and_one_key_goes_round_them():
    from play_manual import KNOWS, KNOWS_WORDS

    assert KNOWS == (AWARE, OWN_MAP, SENSORS) and len(set(KNOWS)) == 3
    assert KNOWS_WORDS == {"everything": AWARE, "map": OWN_MAP, "sensors": SENSORS}
    assert set(KNOWS_NOTES) == set(KNOWS) and len(set(KNOWS_NOTES.values())) == 3


def test_with_no_way_to_the_pad_the_autopilot_stays_on_the_ground():
    game = Game(seed=1, obstacles=0)
    x, y = game.pad
    for box in ((x - 1.2, y - 1.2, 0.0, x + 1.2, y - 0.9, 4.0), (x - 1.2, y + 0.9, 0.0, x + 1.2, y + 1.2, 4.0),
                (x - 1.2, y - 1.2, 0.0, x - 0.9, y + 1.2, 4.0), (x + 0.9, y - 1.2, 0.0, x + 1.2, y + 1.2, 4.0)):
        game.env.world.add_obstacle(*[min(max(v, 0.0), limit) for v, limit in zip(box, (8, 6, 4, 8, 6, 4))])
    for _ in range(120):
        game.update(game.autopilot.controls())
    assert game.state == LANDED and game.autopilot.path == []


def test_f_switches_the_autopilot_on_and_any_flight_key_takes_over(app):
    game = app.game
    assert not app.auto and not app.show_path
    press(app, pygame.K_f, frames=1)
    release(app, pygame.K_f)
    assert app.auto and app.show_path
    for _ in range(600):
        app.frame()
        if game.deliveries:
            break
    assert game.deliveries == 1  # it flew there and landed, hands off
    assert len(app.renderer.path) >= 2  # with the path on the screen
    press(app, pygame.K_w, frames=2)  # grab the controls
    assert not app.auto
    release(app, pygame.K_w)
    press(app, pygame.K_p, frames=1)
    assert not app.show_path and app.renderer.path == []
    press(app, pygame.K_p, frames=2)  # the path can be shown while flying by hand too
    assert app.show_path and len(app.renderer.path) >= 2


@pytest.mark.parametrize("mode", [SPORT, MANUAL])
def test_the_autopilot_delivers_whichever_mode_the_pilot_has_chosen(mode):
    """It used to press the pilot's own keys. In SPORT mode a key is a lean, nothing brakes, and it flew into the walls."""
    game = Game(seed=2, terrain="pillars", obstacles=6, mode=mode)
    closest = autoplay(game, 45.0)
    assert game.mode == mode  # the pilot's choice is left alone...
    assert game.deliveries >= 4 and game.drones == 3 and closest > 0.15  # ...and the autopilot flies as well as ever


def test_the_autopilot_flies_the_same_whatever_the_mode():
    flights = []
    for mode in (EASY, SPORT, MANUAL):
        game = Game(seed=3, terrain="walls", obstacles=6, mode=mode)
        autoplay(game, 20.0)
        flights.append((game.deliveries, game.score, game.env.dyn.position))
    assert flights[0][0] >= 1
    for flight in flights[1:]:
        assert flight[:2] == flights[0][:2] and flight[2] == pytest.approx(flights[0][2], abs=1e-9)


def test_taking_over_from_the_autopilot_gives_the_pilot_their_own_mode_back():
    game = Game(seed=1, obstacles=0, mode=SPORT)
    for _ in range(150):
        game.update(game.autopilot.controls())
    assert game.state == FLYING and game._flying_as == EASY and game.mode == SPORT
    game.set_mode(EASY)  # choosing a mode meanwhile changes what the pilot will get, not how the autopilot flies
    game.set_mode(SPORT)
    assert game._flying_as == EASY
    for _ in range(36):  # the pilot grabs the controls: a held key is a lean again...
        game.update(toward_the_middle(game))
    assert game._flying_as == SPORT and game.env.dyn.tilt > math.radians(15)
    play(game, HANDS_OFF, 1.0)
    dyn = game.env.dyn
    assert game.state == FLYING and dyn.tilt < math.radians(5)
    assert math.hypot(dyn.vx, dyn.vy) > 0.8  # ...and letting go levels the drone but does not stop it


def test_the_screen_says_how_the_autopilot_flies(app):
    shown = []
    real = app.renderer.draw
    app.renderer.draw = lambda **kwargs: shown.append(kwargs) or real(**kwargs)
    press(app, pygame.K_2, frames=1)
    release(app, pygame.K_2)
    assert shown[-1]["hud"][0] == MODE_NOTES[SPORT]
    press(app, pygame.K_f, frames=2)
    release(app, pygame.K_f)
    assert app.auto and app.game.mode == SPORT
    assert shown[-1]["hud"][0] == "AUTOPILOT: flies the easy way"
    press(app, pygame.K_w, frames=2)  # the pilot takes over: their own mode is on the screen again
    assert not app.auto and shown[-1]["hud"][0] == MODE_NOTES[SPORT]


def test_the_screen_names_the_course(app):
    shown = []
    real = app.renderer.draw
    app.renderer.draw = lambda **kwargs: shown.append(kwargs) or real(**kwargs)
    app.frame()
    assert f"course {app.game.course} (scatter)" in shown[-1]["hud"]
    press(app, pygame.K_n, frames=1)
    assert f"course {app.game.course} (scatter)" in shown[-1]["hud"] and app.game.course == 2


# ---------------------------------------------------------------- the battery and the charging station
def on_the_station(game, charge):
    """Stand the drone on the charging station, motors off, with the battery this full."""
    room = game.env.world.obstacles.tolist()
    game.env.reset(options={"on_ground": game.charger, "obstacles": room, "target": (*game.pad, 0.0), "charge": charge})
    game._stand()


@pytest.mark.parametrize("style", TERRAINS)
def test_every_course_has_a_charging_station_on_clear_floor_away_from_the_pads(style):
    for seed in range(8):
        game = Game(seed=seed, terrain=style)
        station = game.charger
        assert station is not None and game.env.charger == station
        assert Game(seed=seed, terrain=style).charger == station  # the same course, the same place
        assert not game._blocked(*station, clear=PAD_RADIUS + 0.2), f"{style} seed {seed}"
        assert 0.9 <= station[0] <= 7.1 and 0.9 <= station[1] <= 5.1  # clear of the walls
        for _ in range(6):  # the first pad, and the next few: none is ever put on the station
            for pad in (game.home, game.pad):
                assert math.dist(pad, station) >= 2 * PAD_RADIUS + 0.49, f"{style} seed {seed}"
            game.home = game.pad
            game._choose_pad()


def test_the_games_battery_lasts_a_couple_of_minutes():
    game = airborne()
    full = game.env.dyn.charge
    play(game, HANDS_OFF, 30.0)
    used = full - game.env.dyn.charge
    assert 0.15 < used < 0.25  # about a fifth in half a minute of hovering
    real = Game(seed=1, obstacles=0, drain=1.0)  # a real battery: six times as long
    play(real, Controls(up=1), 0.8)
    play(real, HANDS_OFF, 1.5)
    full = real.env.dyn.charge
    play(real, HANDS_OFF, 30.0)
    assert used / (full - real.env.dyn.charge) == pytest.approx(6.0, rel=0.1)


def test_landing_on_the_charging_station_fills_the_battery_and_scores_nothing():
    game = Game(seed=1, obstacles=0)
    on_the_station(game, 0.3)
    play(game, Controls(up=1), 0.8)  # take off...
    play(game, HANDS_OFF, 1.0)
    assert game.state == FLYING and not game.env.on_charger
    for _ in range(8 * 60):  # ...and come straight back down
        game.update(Controls(up=-1))
        if game.state == LANDED:
            break
    assert game.state == LANDED and game.over_charger
    assert game.score == 0 and game.deliveries == 0
    play(game, HANDS_OFF, 1.0)
    assert game.env.charging and 0.4 < game.env.dyn.charge < 0.7
    assert game.banner()[0].startswith("CHARGING")
    play(game, HANDS_OFF, 5.0)
    assert game.env.dyn.charge == 1.0 and game.message[0] == "FULLY CHARGED"
    assert game.state == LANDED and game.drones == 3
    play(game, Controls(up=1), 0.8)  # and off it goes again
    assert game.state == FLYING


def test_the_pilot_is_told_when_the_battery_is_low():
    game = airborne()
    assert game.banner()[1] is None
    game.env.dyn.charge = 0.2
    play(game, HANDS_OFF, 0.1)
    note = game.banner()[1]
    assert "BATTERY LOW (20%)" in note and "charging station" in note


def test_running_out_of_battery_in_the_air_loses_the_drone():
    game = airborne()
    game.env.dyn.charge = 0.003
    play(game, HANDS_OFF, 10.0)
    assert game.state == CRASHED and game.drones == 2
    assert game.env.dyn.charge == 0.0 and game.banner()[0] == "CRASHED: the battery ran out"
    game.respawn()  # the next drone comes with a full battery
    assert game.state == LANDED and game.env.dyn.charge == 1.0 and game.lost_to is None


def test_a_drone_standing_with_a_flat_battery_is_lost_unless_it_is_on_the_station():
    game = Game(seed=1, obstacles=0)
    game.env.dyn.charge = 0.0
    play(game, Controls(up=1), 0.5)  # it cannot take off
    assert game.state == CRASHED and game.banner()[0] == "CRASHED: the battery ran out"

    game = Game(seed=1, obstacles=0)
    on_the_station(game, 0.0)
    game.update(Controls(up=1))  # flat: asking to take off does nothing...
    assert game.state == LANDED and game.env.charging  # ...but the station has started on it
    play(game, HANDS_OFF, 5.2)
    assert game.state == LANDED and game.env.dyn.charge == 1.0 and game.drones == 3


@pytest.mark.parametrize("style,seed", [("scatter", 1), ("walls", 3), ("hills", 1), ("mixed", 2)])
def test_the_autopilot_goes_to_charge_when_the_battery_is_low_and_then_carries_on(style, seed):
    game = Game(seed=seed, terrain=style, obstacles=6)
    game.env.dyn.charge = 0.34  # nearly time to charge
    lowest, filled_at, after = 1.0, None, 0
    for tick in range(75 * 60):
        game.update(game.autopilot.controls())
        assert game.state not in (CRASHED, GAME_OVER), f"lost a drone: {game.banner()[0]}"
        lowest = min(lowest, game.env.dyn.charge)
        if filled_at is None and game.env.on_charger and game.env.dyn.charge == 1.0:
            filled_at, after = tick / 60, game.deliveries
    assert filled_at is not None and filled_at < 45.0  # it went, landed on the station and waited for a full battery
    assert 0.15 < lowest < AutoPilot.LOW  # without cutting it fine
    assert game.deliveries >= after + 3 and game.drones == 3  # and then went back to work


def test_the_autopilot_flies_two_batteries_worth_on_one_drone():
    game = Game(seed=5, terrain="any", obstacles=6)
    lowest, fills, full = 1.0, 0, True
    for _ in range(300 * 60):  # five minutes: one battery lasts two and a half
        game.update(game.autopilot.controls())
        assert game.state not in (CRASHED, GAME_OVER), f"lost a drone: {game.banner()[0]}"
        lowest = min(lowest, game.env.dyn.charge)
        now_full = game.env.dyn.charge == 1.0
        fills += now_full and not full
        full = now_full
    assert fills >= 2 and lowest > 0.15
    assert game.deliveries >= 35 and game.drones == 3


def test_the_path_on_the_screen_leads_to_the_station_when_the_battery_is_low():
    """So the yellow line helps a person flying by hand, too."""
    game = airborne()
    game.autopilot.refresh()
    assert game.autopilot.path[-1][:2] == pytest.approx(game.pad)
    game.env.dyn.charge = 0.2
    play(game, HANDS_OFF, 0.1)
    game.autopilot.refresh()
    assert game.autopilot.to_charger and game.autopilot.path[-1][:2] == pytest.approx(game.charger)


def test_the_screen_shows_the_battery_and_the_charging_station(app):
    shown = []
    real = app.renderer.draw
    app.renderer.draw = lambda **kwargs: shown.append(kwargs) or real(**kwargs)
    app.frame()
    assert "BATTERY 100%" in shown[-1]["status"]
    assert app.renderer.charger == (*app.game.charger, CHARGER_RADIUS)
    on_the_station(app.game, 0.5)
    for _ in range(30):
        app.frame()
    assert shown[-1]["banner"].startswith("CHARGING") and "BATTERY 5" in shown[-1]["status"][2]
    assert shown[-1]["note_colour"] == TEXT  # the line under a headline stays plain
    app.game.env.reset(options={"position": (2.0, 2.0, 1.5), "target": (2.0, 2.0, 1.5), "obstacles": [], "charge": 0.2})
    app.game.state = FLYING
    app.frame()
    assert "BATTERY LOW" in shown[-1]["note"] and shown[-1]["note_colour"] == RED  # a warning on its own is red


# ---------------------------------------------------------------- roofs: landing on top of things
ROOF = (4.5, 2.5, 0.0, 6.5, 4.5, 1.0)  # a block 2 m square and 1 m tall
ON_IT = (5.5, 3.5)  # the middle of it
SLAB = (4.5, 2.5, 2.0, 6.5, 4.5, 2.2)  # the same square floating two metres up: there is floor underneath it


def game_with_a_block(block=ROOF, pad_on_it=False, **kwargs):
    """An empty room with one block put in it. The drone starts on the floor, well away from the block."""
    game = Game(seed=3, obstacles=0, **kwargs)
    game.env.world.add_obstacle(*block)
    assert math.hypot(game.home[0] - ON_IT[0], game.home[1] - ON_IT[1]) > 2.5
    game.pad, game.pad_height = (ON_IT, block[5]) if pad_on_it else ((1.5, 4.8), 0.0)
    game.env.set_waypoint(*game.pad, game.pad_height)
    return game


def toward(game, x, y):
    """Controls that fly the drone toward a spot on the map, whichever way it is facing, easing off as it gets there."""
    dyn = game.env.dyn
    dx, dy, yaw = x - dyn.x, y - dyn.y, dyn.euler[2]
    ahead = math.cos(yaw) * dx + math.sin(yaw) * dy
    leftward = -math.sin(yaw) * dx + math.cos(yaw) * dy
    size = max(1.0, math.hypot(ahead, leftward))
    return Controls(forward=ahead / size, right=-leftward / size)


def fly_over_the_block(game, height):
    """By hand: take off, climb to ``height`` and stop over the middle of the block."""
    play(game, Controls(up=1), 0.5)
    while game.env.dyn.z < height:
        play(game, Controls(up=1), 0.1)
    for _ in range(900):
        game.update(toward(game, *ON_IT))
    assert game.state == FLYING and math.hypot(game.env.dyn.x - ON_IT[0], game.env.dyn.y - ON_IT[1]) < 0.2


def come_down(game, seconds=8.0):
    for _ in range(int(seconds * 60)):
        game.update(Controls(up=-1))
        if game.state != FLYING:
            break


def test_landing_on_top_of_an_obstacle_is_a_landing_not_a_crash():
    game = game_with_a_block()
    fly_over_the_block(game, 2.0)
    come_down(game)
    assert game.state == LANDED and game.drones == 3 and game.env.crash is None
    assert game.standing_at == pytest.approx(1.0, abs=0.01)  # standing on the block, a metre up
    assert game.banner()[0] == "LANDED" and "m from here" in game.banner()[1]  # and told where the pad is
    play(game, Controls(up=1), 1.0)  # and it can take off from there again
    assert game.state == FLYING and game.env.dyn.z > 1.3


def test_the_descent_slows_down_over_a_roof_as_it_does_over_the_floor():
    game = game_with_a_block()
    fly_over_the_block(game, 2.5)
    come_down(game)
    assert game.state == LANDED and game.standing_at == pytest.approx(1.0, abs=0.01)
    assert game.env.touchdown_speed < 0.6  # a gentle touchdown: the rangefinder said how far down the roof was


def test_flying_into_the_side_of_an_obstacle_is_still_a_crash():
    game = game_with_a_block()
    play(game, Controls(up=1), 0.5)
    play(game, HANDS_OFF, 1.0)
    assert game.env.dyn.z < 0.9  # lower than the top of the block
    for _ in range(600):
        game.update(Controls(forward=toward(game, *ON_IT).forward, right=toward(game, *ON_IT).right))
        if game.state != FLYING:
            break
    assert game.state == CRASHED and game.env.crash == "obstacle" and game.drones == 2


def test_a_pad_on_a_roof_is_delivered_by_landing_on_the_roof():
    game = game_with_a_block(pad_on_it=True)
    assert "up on the roof" in game.banner()[1]
    for _ in range(40 * 60):
        game.update(game.autopilot.controls())
        assert game.state not in (CRASHED, GAME_OVER), f"crashed: {game.env.crash}"
        if game.deliveries:
            break
    assert game.deliveries == 1 and game.score > 100
    assert game.home == ON_IT and game.home_height == 1.0 and game.standing_at == pytest.approx(1.0, abs=0.01)
    assert game.pad != ON_IT  # and the next pad has been put out


def test_landing_underneath_a_pad_that_is_up_on_something_does_not_count():
    game = game_with_a_block(block=SLAB, pad_on_it=True)
    fly_over_the_block(game, 0.8)  # (under it, that is)
    come_down(game)
    assert game.state == LANDED and game.standing_at == pytest.approx(0.0, abs=0.01)
    assert game.deliveries == 0 and game.score == 0
    assert game.banner() == ("LANDED", "the green pad is 2.2 m above you", TEXT)


def test_landing_on_a_roof_over_a_pad_that_is_on_the_floor_does_not_count_either():
    game = game_with_a_block(block=SLAB)
    game.pad, game.pad_height = ON_IT, 0.0
    fly_over_the_block(game, 3.0)
    come_down(game)
    assert game.state == LANDED and game.standing_at == pytest.approx(2.2, abs=0.01)
    assert game.deliveries == 0 and game.banner() == ("LANDED", "the green pad is 2.2 m below you", TEXT)


def test_a_new_drone_is_put_back_on_the_roof_it_last_delivered_to():
    game = game_with_a_block(pad_on_it=True)
    for _ in range(40 * 60):
        game.update(game.autopilot.controls())
        if game.deliveries:
            break
    assert game.home_height == 1.0
    fly_into_a_wall(game)
    assert game.state == CRASHED
    game.respawn()
    dyn = game.env.dyn
    assert game.state == LANDED and (dyn.x, dyn.y) == pytest.approx(game.home)
    assert dyn.z == pytest.approx(1.0 + dyn.rest_height) and game.env.landed
    play(game, HANDS_OFF, 1.0)
    assert game.state == LANDED and game.env.crash is None  # and it stands there


def test_standing_on_a_roof_over_the_charging_station_is_not_charging():
    game = game_with_a_block(block=SLAB)
    game.charger = ON_IT
    game.env.set_charger(game.charger)
    fly_over_the_block(game, 3.0)
    game.env.dyn.charge = 0.5
    come_down(game)
    play(game, HANDS_OFF, 2.0)
    assert game.state == LANDED and game.standing_at == pytest.approx(2.2, abs=0.01)
    assert not game.over_charger and not game.env.charging and game.env.dyn.charge < 0.51


def test_roofs_are_the_flat_tops_with_room_for_a_pad_and_clear_air_above_it():
    game = Game(seed=3, obstacles=0)
    world = game.env.world
    world.add_obstacle(1.0, 1.0, 0.0, 3.0, 3.0, 1.0)  # big enough
    world.add_obstacle(5.0, 1.0, 0.0, 5.9, 3.0, 1.0)  # too narrow for a pad
    world.add_obstacle(1.0, 4.0, 0.0, 3.0, 5.6, 3.0)  # too near the ceiling: no room to come down onto it
    world.add_obstacle(5.5, 3.5, 0.0, 7.5, 5.5, 1.5)  # big enough...
    world.add_obstacle(6.2, 4.2, 2.2, 6.8, 4.8, 4.0)  # ...but something hangs low over the middle of it
    world.add_obstacle(3.5, 5.0, 0.0, 5.0, 6.0, 1.2)  # a shelf along the wall: a pad would be too close to the wall
    world.add_obstacle(3.4, 0.0, 0.0, 4.8, 1.6, 0.8)  # one that sticks out far enough: only its outer part will do
    roofs = game.roofs()
    assert [roof[4] for roof in roofs] == [1.0, 1.5, 0.8]
    assert roofs[2] == pytest.approx((4.0, 0.9, 4.2, 1.0, 0.8))
    assert roofs[0] == pytest.approx((1.6, 1.6, 2.4, 2.4, 1.0))  # where the middle of a pad may go: all of it on the roof
    assert game._open_above(2.0, 2.0, 1.0)
    assert not game._open_above(6.5, 4.5, 1.5)  # under the hanging block
    game.home = (5.5, 1.0)  # too close to the shelf for a hop there, and the other roof has something over it
    sites = [game._roof_site() for _ in range(60)]
    assert 12 <= sum(site is not None for site in sites) <= 36  # about two times in five
    for site in filter(None, sites):  # so whenever the dice say "roof", it is the first one
        assert site[2] == 1.0 and 1.6 <= site[0] <= 2.4 and 1.6 <= site[1] <= 2.4


@pytest.mark.parametrize("style, seed", [("city", 1), ("platforms", 2)])
def test_some_pads_go_up_on_roofs_and_every_one_of_them_is_a_fair_place_to_land(style, seed):
    game = Game(seed=seed, terrain=style, room="big")
    world = game.env.world
    high = 0
    for _ in range(60):
        x, y = game.pad
        if game.pad_height > 0.0:
            high += 1
            assert world.top_under(x, y) == game.pad_height  # on top of something, with nothing above it
            assert game._open_above(x, y, game.pad_height)
            assert any(x0 <= x <= x1 and y0 <= y <= y1 and top == game.pad_height for x0, y0, x1, y1, top in game.roofs())
            assert game.pad_height <= world.size[2] - 1.6
        else:
            assert not game._blocked(x, y)
        assert math.hypot(x - game.home[0], y - game.home[1]) >= 1.2
        assert tuple(game.env.waypoint) == (x, y, game.pad_height)  # the beacon is on the pad
        game.home, game.home_height = game.pad, game.pad_height
        game._choose_pad()
    assert 12 <= high <= 36  # about two in five


def test_which_pads_go_on_roofs_is_decided_by_dice_of_their_own(monkeypatch):
    """So the pads on the floor are where they would have been in a room with no roofs."""
    import game as rules  # (the game's rules live in game.py; play_manual.py is the window)

    def pads(game, count):
        found = []
        for _ in range(count):
            found.append((game.pad, game.pad_height))
            game.home, game.home_height = game.pad, game.pad_height
            game._choose_pad()
        return found

    with_roofs = pads(Game(seed=3, terrain="city", room="big"), 12)
    monkeypatch.setattr(rules, "ROOF_SHARE", 0.0)
    without = pads(Game(seed=3, terrain="city", room="big"), 12)
    first_roof = next(i for i, (_, height) in enumerate(with_roofs) if height > 0.0)
    assert first_roof == 5 and all(height == 0.0 for _, height in without)
    assert with_roofs[:first_roof] == without[:first_roof]


def test_the_old_courses_have_their_pads_where_they_always_were():
    """A course number names a room and its pads. These were noted down before roofs and bigger rooms existed."""
    noted = {
        (3, "scatter"): ((1.8067, 4.0603), [(5.4746, 4.9163), (2.7501, 2.2187), (4.9951, 4.8121), (1.2354, 2.451)]),
        (7, "hills"): ((2.2325, 3.1675), [(7.0721, 4.2292), (3.7905, 4.7521), (6.0463, 1.5487), (4.0607, 4.458)]),
        (10, "walls"): ((6.6862, 4.0625), [(1.799, 4.0314), (4.1106, 2.2544), (1.3257, 4.3303), (6.066, 2.3323)]),
        (5, "mixed"): ((1.7845, 1.247), [(5.0955, 1.1554), (5.1109, 4.5544), (6.3076, 0.9778), (5.4968, 3.7324)]),
        (2, "pillars"): ((2.7093, 0.9697), [(6.5397, 4.9399), (1.2685, 1.7781), (4.7487, 2.5197), (1.8498, 2.5405)]),
    }
    for (seed, style), (charger, pads) in noted.items():
        game = Game(seed=seed, terrain=style)
        assert game.charger == pytest.approx(charger, abs=1e-4)
        for pad in pads:
            assert game.pad == pytest.approx(pad, abs=1e-4) and game.pad_height == 0.0
            game.home = game.pad
            game._choose_pad()


# ---------------------------------------------------------------- the big room, and the later kinds of course
def test_the_game_can_be_played_in_a_room_four_times_the_size():
    from env import terrain

    small, big = Game(seed=5), Game(seed=5, room="big", terrain="any", kinds=terrain.ALL_STYLES)
    assert small.env.world.size == (8.0, 6.0, 4.0) and big.env.world.size == (16.0, 12.0, 5.0)
    kinds = {Game(seed=seed, room="big", terrain="any", kinds=terrain.ALL_STYLES).env.terrain_built for seed in range(60)}
    assert kinds == set(terrain.ALL_STYLES)
    assert {Game(seed=seed, terrain="any").env.terrain_built for seed in range(40)} <= set(terrain.STYLES)


def test_the_pads_are_spread_all_over_a_big_room():
    """Not always in the same part of it: over a few games they turn up in every quarter, near and far."""
    quarters, hops = set(), []
    for seed in range(6):
        game = Game(seed=seed, room="big", obstacles=0)
        for _ in range(12):
            quarters.add((game.pad[0] > 8.0, game.pad[1] > 6.0))
            hops.append(math.hypot(game.pad[0] - game.home[0], game.pad[1] - game.home[1]))
            game.home = game.pad
            game._choose_pad()
    assert len(quarters) == 4
    assert min(hops) >= 2.5 and max(hops) > 12.0 and 5.0 < np.mean(hops) < 9.0


@pytest.mark.parametrize("style, seed", [("city", 1), ("platforms", 2), ("gates", 3), ("cave", 4), ("everything", 5)])
def test_the_autopilot_delivers_in_the_big_room_on_every_later_kind_of_course(style, seed):
    game = Game(seed=seed, terrain=style, room="big")
    autoplay(game, 75)
    assert game.deliveries >= 4 and game.drones == 3
    assert game.env.terrain_built == style


@pytest.mark.parametrize("style", ["walls", "hills"])
def test_the_autopilot_delivers_in_the_big_room_on_the_old_kinds_too(style):
    game = Game(seed=6, terrain=style, room="big")
    autoplay(game, 60)
    assert game.deliveries >= 2 and game.drones == 3


def test_the_autopilot_lands_on_roofs_all_over_a_city():
    game = Game(seed=1, terrain="city", room="big")
    on_roofs = 0
    for _ in range(150 * 60):
        height, before = game.pad_height, game.deliveries
        game.update(game.autopilot.controls())
        assert game.state not in (CRASHED, GAME_OVER), f"crashed: {game.env.crash}"
        if game.deliveries > before and height > 0.0:
            on_roofs += 1
            assert game.standing_at == pytest.approx(height, abs=0.02)
    assert on_roofs >= 3 and game.deliveries >= on_roofs + 2


def test_the_game_starts_in_the_huge_room_with_every_kind_on_offer(monkeypatch, capsys):
    import play_manual
    from env import terrain

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    made = []
    real = play_manual.Game
    monkeypatch.setattr(play_manual, "Game", lambda *a, **k: made.append(real(*a, **k)) or made[-1])
    monkeypatch.setattr("sys.argv", ["play_manual.py", "--demo", "--seed", "3", "--max-frames", "120"])
    play_manual.main()
    assert made[0].env.world.size == (80.0, 60.0, 20.0) and made[0].env.config.terrain_kinds == terrain.ALL_STYLES
    assert made[0].mode == EASY  # (the delivery game still starts the easy way: FPV is key 3, or --mode fpv)
    monkeypatch.setattr("sys.argv", ["play_manual.py", "--demo", "--seed", "3", "--room", "small", "--terrain", "cave",
                                     "--max-frames", "120"])  # fmt: skip
    play_manual.main()
    assert made[1].env.world.size == (8.0, 6.0, 4.0) and made[1].env.terrain_built == "cave"
    monkeypatch.setattr("sys.argv", ["play_manual.py", "--demo", "--seed", "3", "--room", "big", "--max-frames", "60"])
    play_manual.main()
    assert made[2].env.world.size == (16.0, 12.0, 5.0)
    said = capsys.readouterr().out
    assert said.count("120 frames in") == 2 and said.count("60 frames in") == 1


def test_a_pad_on_a_roof_is_drawn_on_the_roof_in_every_view(app):
    from env.rendering import CHASE, FPV, ROOM

    app.game = game = game_with_a_block(pad_on_it=True)
    app.renderer.env = game.env
    for view in (ROOM, CHASE, FPV):
        app.renderer.view_mode = view
        app.frame()
    assert app.renderer.pads[1] == (*ON_IT, PAD_RADIUS, app.renderer.pads[1][3], 1.0)
    assert app.renderer.beacon == (*ON_IT, 1.0)
    # The pad is paint on top of the block: looked at from above, there is green where the roof is.
    app.renderer.view_mode = ROOM
    app.renderer.elevation = math.radians(80.0)
    app.frame()
    spot = app.renderer._projection
    x, y, ahead = spot._point((ON_IT[0] + 0.4, ON_IT[1], 1.0))  # on the pad's outer ring
    pixel = app.renderer.view.get_at((int(spot.cx + x * spot.focal / ahead), int(spot.cy - y * spot.focal / ahead)))
    assert pixel.g > pixel.r and pixel.g > pixel.b


def test_only_keys_that_fly_take_the_controls_back_from_the_autopilot(app):
    """The up and down arrows do nothing in flight, and used to switch the autopilot off all the same."""
    from play_manual import FLIGHT_KEYS

    press(app, pygame.K_f, frames=1)
    release(app, pygame.K_f)
    assert app.auto
    for key in (pygame.K_UP, pygame.K_DOWN, pygame.K_v, pygame.K_p, pygame.K_c, pygame.K_h):
        assert key not in FLIGHT_KEYS
        press(app, key, frames=2)
        release(app, key)
        assert app.auto, pygame.key.name(key)
    for key in FLIGHT_KEYS:
        app.auto = True
        press(app, key, frames=1)
        release(app, key)
        assert not app.auto, pygame.key.name(key)


# ---------------------------------------------------------------- found by the audit
@pytest.mark.parametrize("seed", [26, 139, 321])
def test_every_pad_is_somewhere_the_planner_can_find_a_way_to(seed):
    """Columns can stand too close together for the planner to pass between (it keeps half a metre from
    everything). A pad on the far side left the autopilot standing on its pad for ever."""
    from env.pathfinder import Map

    game = Game(seed=seed, terrain="pillars", room="small", kinds=terrain.ALL_STYLES)
    course = Map.of_world(game.env.world)
    standing = game.env.dyn.rest_height
    assert course.find_path((*game.home, standing), (*game.charger, AutoPilot.CRUISE)) is not None
    for _ in range(6):
        way = course.find_path((*game.home, game.home_height + standing), (*game.pad, game.pad_height + AutoPilot.CRUISE))
        assert way is not None, (seed, game.home, game.pad)
        game.home, game.home_height = game.pad, game.pad_height
        game._choose_pad()


def test_the_autopilot_delivers_where_the_first_pad_used_to_be_cut_off():
    game = Game(seed=26, terrain="pillars", room="small", kinds=terrain.ALL_STYLES)
    for _ in range(40):
        autoplay(game, 1.0)
        if game.deliveries:
            break
    assert game.deliveries >= 1


@pytest.mark.parametrize("seed", [47, 274])
def test_nothing_is_cleared_away_in_the_middle_of_a_game(seed):
    """Where no floor was clear for the next pad, a site used to be levelled for it: boxes vanished after a delivery."""
    game = Game(seed=seed, terrain="hills", room="small", kinds=terrain.ALL_STYLES)
    room = game.env.world.obstacles.copy()
    pads = []
    for _ in range(8):
        game.home, game.home_height = game.pad, game.pad_height
        game._choose_pad()
        pads.append((game.pad, game.pad_height))
        assert np.array_equal(game.env.world.obstacles, room)
        assert math.hypot(game.pad[0] - game.home[0], game.pad[1] - game.home[1]) >= 1.2  # still a flight away
        assert game.pad_height > 0.0 or not game._blocked(*game.pad)  # and on clear floor (or up on a roof)
    assert len(set(pads)) >= 2


@pytest.mark.parametrize("room", ["big", "small"])
def test_a_room_built_full_of_walls_still_has_a_charging_station(room):
    """With 20 obstacles' worth of walls nowhere was clear, and the room was left with no station at all."""
    from env.pathfinder import Map

    for seed in range(4):
        game = Game(seed, 20, terrain="walls", room=room, kinds=terrain.ALL_STYLES)
        assert game.charger is not None, seed
        assert not game._blocked(*game.charger)  # clear floor (cleared, if it had to be)
        for (x, y), height in ((game.home, game.home_height), (game.pad, game.pad_height)):
            assert abs(game.env.world.top_under(x, y, height + 0.2) - height) < 0.06  # no pad left in mid-air
            assert math.hypot(x - game.charger[0], y - game.charger[1]) >= 2 * PAD_RADIUS + 0.5
    game = Game(12, 8, terrain="walls", room="small", kinds=terrain.ALL_STYLES)
    assert game.charger is not None


def test_kept_to_its_senses_it_still_knows_where_it_is_after_someone_else_has_flown():
    """Its dead reckoning used to stop while the pilot had the controls: handed them back, it believed it was
    still where it had been, metres away, and flew by a memory of the room that no longer fitted."""
    game = Game(seed=5, obstacles=0, knows=SENSORS)
    pilot = game.autopilot
    start = np.array(game.env.dyn.position)

    def out_by():
        return float(np.linalg.norm(pilot.finder.position - (np.array(game.env.dyn.position) - start)))

    autoplay(game, 3.0)
    finder, sketch = pilot.finder, pilot.mapper
    assert out_by() < 0.2
    was = np.array(game.env.dyn.position)
    play(game, Controls(forward=1.0), 1.5)  # the pilot takes over, and flies somewhere else
    play(game, HANDS_OFF, 1.5)
    assert game.state == FLYING and np.linalg.norm(np.array(game.env.dyn.position) - was) > 1.5
    game.update(pilot.controls())  # the autopilot has it again
    assert pilot.finder is finder and pilot.mapper is sketch  # with what it remembered of the room...
    assert out_by() < 0.35  # ...and knowing where in it the drone is now
    autoplay(game, 1.0)
    # The same when it is allowed to know everything for a while, and then kept to its senses again.
    game.set_knows(AWARE)
    was = np.array(game.env.dyn.position)
    for _ in range(150):
        game.update(pilot.controls())
        if game.state != FLYING:
            break
    game.set_knows(SENSORS)
    game.update(pilot.controls())
    assert pilot.finder is finder and out_by() < 0.4


def test_stood_back_on_its_pad_the_path_starts_from_the_pad():
    """With R pressed on the ground somewhere else, the yellow line still led from where the drone had been."""
    game = Game(seed=1, obstacles=0)
    pilot = game.autopilot

    def fly(controls, seconds):  # by hand, with the path shown (P): the window keeps it up to date every tick
        for _ in range(int(seconds * 60)):
            pilot.refresh()
            game.update(controls)

    fly(Controls(up=1.0), 1.0)
    fly(Controls(forward=1.0), 1.2)
    fly(Controls(up=-1.0), 6.0)
    assert game.state == LANDED and math.dist((game.env.dyn.x, game.env.dyn.y), game.home) > 1.0
    pilot.refresh()
    assert math.dist(pilot.path[0][:2], (game.env.dyn.x, game.env.dyn.y)) < 0.3  # from where it came down
    game.respawn()
    pilot.refresh()
    assert math.dist(pilot.path[0][:2], game.home) < 0.3  # and from the pad, once it is back on it


def test_kept_to_its_senses_the_sketch_of_one_room_is_not_shown_in_the_next():
    game = Game(seed=5, obstacles=4, knows=SENSORS)
    pilot = game.autopilot
    autoplay(game, 3.0)
    sketch = pilot.mapper
    assert sketch is not None and game.state == FLYING
    game.new_game()
    assert pilot.mapper is None and pilot.path == []  # nothing of the last room, until it has looked at this one
    game.update(pilot.controls())
    assert pilot.mapper is not None and pilot.mapper is not sketch


# ---------------------------------------------------------------- found by the second round of reviewers
@pytest.mark.parametrize("seed", [26, 30, 46, 70])
def test_in_a_crowded_room_a_path_still_leads_to_the_pad_and_to_the_charging_station(seed):
    """In four big rooms in three hundred with 20 obstacles' worth of everything, the station (26, 30, 46) or the
    pad (70) was put where walls stood all round it: the autopilot hovered until its battery ran out, or never
    left the ground."""
    from env.pathfinder import Map

    game = Game(seed, 20, terrain="any", room="big", kinds=terrain.ALL_STYLES)
    course = Map.of_world(game.env.world)
    start = (*game.home, game.home_height + game.env.dyn.rest_height)
    assert game.charger is not None and not game._blocked(*game.charger)
    assert course.find_path(start, (*game.charger, AutoPilot.CRUISE)) is not None
    assert course.find_path(start, (*game.pad, game.pad_height + AutoPilot.CRUISE)) is not None
    assert game.pad_height > 0.0 or not game._blocked(*game.pad)
    for (x, y), height in ((game.home, game.home_height), (game.pad, game.pad_height)):
        assert abs(game.env.world.top_under(x, y, height + 0.2) - height) < 0.06  # no pad left in mid-air
        assert math.hypot(x - game.charger[0], y - game.charger[1]) >= 2 * PAD_RADIUS + 0.5
    assert math.hypot(game.pad[0] - game.home[0], game.pad[1] - game.home[1]) >= 1.2
    if seed == 70:  # looking for a site, things are cleared away and put back: the same course is still the same room
        again = Game(seed, 20, terrain="any", room="big", kinds=terrain.ALL_STYLES)
        assert again.pad == game.pad and again.charger == game.charger
        assert np.array_equal(again.env.world.obstacles, game.env.world.obstacles)


def test_a_site_that_was_levelled_and_put_back_leaves_the_room_as_it_was():
    game = Game(3, 6, terrain="hills", room="small")
    before = game.env.world.obstacles.copy()
    spot = (float(before[0][0] + before[0][3]) / 2, float(before[0][1] + before[0][4]) / 2)  # the middle of a hill
    reach = game._can_get_to(*game.pad, game.pad_height)
    game._level(spot)
    assert len(game.env.world.obstacles) < len(before) and game._ways_for is None  # (the ways have to be worked out again)
    game._put_back(before.tolist())
    assert np.array_equal(game.env.world.obstacles, before)
    assert game._can_get_to(*game.pad, game.pad_height) == reach


def test_the_yellow_path_follows_a_pilot_who_takes_over_on_the_way_down():
    """Taken over while the autopilot was coming down on the pad, and flown away: the line stayed where it was,
    because the autopilot still thought it was landing, and leaving the path on the way down is not straying."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    game = Game(seed=3, obstacles=0, noise=False)
    app = App(game, window=False)
    press(app, pygame.K_f)
    release(app, pygame.K_f)
    for _ in range(3000):
        app.frame()
        if game.autopilot.landing and game.env.dyn.z > 0.5:
            break
    assert game.autopilot.landing and app.auto and app.show_path
    press(app, pygame.K_SPACE, frames=90)  # the pilot grabs the controls, climbs...
    release(app, pygame.K_SPACE)
    press(app, pygame.K_s, frames=100)  # ...and backs away
    release(app, pygame.K_s, frames=120)
    assert not app.auto and app.show_path and game.state == FLYING and not game.autopilot.landing
    drone, line = game.env.dyn.position, app.renderer.path
    assert math.hypot(drone[0] - game.pad[0], drone[1] - game.pad[1]) > 2.0  # well away from the pad...
    assert math.dist(drone, line[0]) < 0.9  # ...and the line starts where the drone is (it is drawn afresh once strayed 0.8 m)
    assert math.dist(line[-1], (*game.pad, game.pad_height + AutoPilot.CRUISE)) < 0.01
    press(app, pygame.K_f, frames=2)  # handed back, the autopilot gets on with it from there
    release(app, pygame.K_f)
    deliveries = game.deliveries
    for _ in range(1500):
        app.frame()
        if game.deliveries > deliveries:
            break
    assert game.deliveries == deliveries + 1 and game.drones == 3
    app.close()


def put(game, where):
    """Pick the drone up and set it down somewhere else, standing still (as if the pilot had flown it there)."""
    dyn = game.env.dyn
    dyn.x, dyn.y, dyn.z = where
    dyn.vx = dyn.vy = dyn.vz = 0.0
    game.env.readings = game.env.exact_readings()
    game._stay_xy = game._stay_z = game._seen_p = None  # (the place it was holding is not where it is any more)


def test_with_no_way_that_keeps_half_a_metre_off_it_takes_a_tighter_one_slowly():
    """Flown by hand to where the planner (which keeps half a metre from everything) has no way out, and then
    handed to the autopilot: it hovered there until the battery ran out, and the screen said only AUTOPILOT.
    (After the second audit it said "no way found yet", asked again every few seconds, got the same answer, and
    still hovered there until the battery ran out.)"""
    from env.pathfinder import Map

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    game = Game(seed=21, obstacles=8, terrain="walls", room="big", noise=False)
    app = App(game, window=False)
    shown = {}
    app.renderer.draw = lambda **said: shown.update(said)
    pilot, shut_in = game.autopilot, (13.54, 8.44, 0.95)
    over_the_pad = (*game.pad, game.pad_height + AutoPilot.CRUISE)
    assert Map.of_world(game.env.world).find_path(shut_in, over_the_pad) is None  # (this is such a place)
    assert Map.of_world(game.env.world, margin=AutoPilot.TIGHT).find_path(shut_in, over_the_pad) is not None

    press(app, pygame.K_SPACE, frames=40)
    release(app, pygame.K_SPACE)
    put(game, shut_in)
    press(app, pygame.K_f, frames=2)
    release(app, pygame.K_f)
    assert app.auto and pilot.tight and not pilot.lost and pilot.follower is not None
    assert "a tight way: taking it slowly" in shown["hud"] and "no way found yet: looking again" not in shown["hud"]
    fastest, nearest, boxes = 0.0, 9.0, game.env.world.obstacles.tolist()
    for _ in range(60 * 45):
        still_tight = pilot.tight
        app.frame()
        assert game.state not in (CRASHED, GAME_OVER), f"lost the drone: {game.banner()[0]}"
        dyn = game.env.dyn
        if pilot.tight:
            fastest = max(fastest, math.hypot(dyn.vx, dyn.vy))
        if game.state == FLYING:
            nearest = min(nearest, min(math.dist(dyn.position, np.clip(dyn.position, box[:3], box[3:])) for box in boxes))
        if game.deliveries:
            break
    assert game.deliveries == 1, "it never got out"
    assert not still_tight  # as soon as there was a way with room to spare it took that: well before the pad
    assert 0.2 < fastest < 1.0  # it went along the tight way at half the stick: 0.76 m/s (1.47 at the whole of it)
    assert nearest > 0.3  # and its middle never came closer than this to anything (its propellers reach 0.2 m)
    app.close()


def test_with_no_way_at_all_it_says_so_asks_again_and_comes_down_to_wait(monkeypatch):
    """Walled in on every side, from the floor to the ceiling. It used to hover there until the battery was flat,
    and that was a drone lost. Now it comes down, and standing uses no battery. When a wall goes, so does it."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    game = Game(seed=3, obstacles=0, room="small", noise=False)
    app = App(game, window=False)
    shown = {}
    app.renderer.draw = lambda **said: shown.update(said)
    pilot, dyn = game.autopilot, game.env.dyn
    x, y = 6.0, 1.5
    walls = [
        [x - 1.0, y - 1.0, 0.0, x - 0.8, y + 1.0, 4.0], [x + 0.8, y - 1.0, 0.0, x + 1.0, y + 1.0, 4.0],
        [x - 1.0, y - 1.0, 0.0, x + 1.0, y - 0.8, 4.0], [x - 1.0, y + 0.8, 0.0, x + 1.0, y + 1.0, 4.0],
    ]  # fmt: skip
    game._put_back(walls)
    put(game, (x, y, dyn.z))  # standing on the floor in the middle of them
    press(app, pygame.K_SPACE, frames=60)
    release(app, pygame.K_SPACE, frames=60)
    assert game.state == FLYING and dyn.z > 0.8
    plans = []
    real = pilot.plan
    monkeypatch.setattr(pilot, "plan", lambda **how: plans.append(dyn.time) or real(**how))
    press(app, pygame.K_f, frames=2)
    release(app, pygame.K_f)
    assert app.auto and pilot.lost and pilot.follower is None and not pilot.tight and not pilot.set_down
    assert "no way found yet: looking again" in shown["hud"]
    hovering = tuple(dyn.position)
    for _ in range(int(60 * (2 * AutoPilot.TRY_AGAIN + 1))):
        app.frame()
    assert game.state == FLYING and pilot.lost and len(plans) >= 3  # it has asked again, twice, and is still where it was
    assert math.dist(dyn.position, hovering) < 0.3 and not pilot.set_down
    state = game.state  # (a drone that goes down in there is not looking for a way any more, and the screen does not say so)
    game.state = CRASHED
    assert not pilot.lost and not pilot.set_down
    game.state = state
    for _ in range(int(60 * (AutoPilot.SET_DOWN + 8))):
        app.frame()
    assert game.state == LANDED and pilot.lost and pilot.set_down and game.standing_at == pytest.approx(0.0, abs=0.01)
    assert "no way found: down to save the battery, and still looking" in shown["hud"]
    charge, asked = dyn.charge, len(plans)
    for _ in range(60 * 30):
        app.frame()
    assert game.state == LANDED and dyn.charge > charge - 0.02  # (half a minute in the air costs ten times that)
    assert len(plans) >= asked + 5  # and it has gone on asking
    game._put_back(walls[:3])  # one of the walls is taken away
    for _ in range(60 * 40):
        app.frame()
        assert game.state not in (CRASHED, GAME_OVER), f"lost the drone: {game.banner()[0]}"
        if game.deliveries:
            break
    assert game.deliveries == 1 and not pilot.lost and not pilot.set_down
    assert not any("no way found" in line for line in shown["hud"])
    app.close()


def test_a_drone_that_has_crashed_is_not_looking_for_a_way():
    """"no way found yet: looking again" stood on the crash screen, with a way there for the asking: the autopilot
    had been feeling its way (no path), the drone was lost, and I made it fully aware again. Nothing plans on a
    crash screen, so the path it had been given before, for another state of affairs, was taken for "none found"."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    app = App(Game(seed=1, noise=False), window=False)
    shown = {}
    app.renderer.draw = lambda **said: shown.update(said)
    game, pilot = app.game, app.game.autopilot
    press(app, pygame.K_f, frames=60)  # fully aware: a path is planned
    release(app, pygame.K_f)
    assert pilot.follower is not None and not pilot.lost
    for _ in range(2):  # -> its own map -> sensors only
        press(app, pygame.K_i, frames=1)
        release(app, pygame.K_i)
    for _ in range(60):
        app.frame()
    assert game.knows == SENSORS and pilot.follower is None and not pilot.lost
    game._crashed()
    app.frame()
    press(app, pygame.K_i, frames=1)  # fully aware again, on the crash screen
    release(app, pygame.K_i)
    for _ in range(30):
        app.frame()
    assert game.state == CRASHED and game.knows == AWARE and not pilot.lost
    assert not any("no way found" in line for line in shown["hud"])
    app.close()


def test_told_the_whole_room_again_it_has_not_lost_its_way_before_it_has_looked():
    """Between I and the next tick, the path it was given before it was kept to its sensors (and has not got any
    more) was taken for "none found": the line could show for the one frame drawn in between."""
    game = Game(seed=1, noise=False)
    pilot = game.autopilot
    for _ in range(120):
        game.update(pilot.controls())
    assert pilot.follower is not None and not pilot.lost
    game.set_knows(SENSORS)
    for _ in range(60):
        game.update(pilot.controls())
    assert game.state == FLYING and pilot.follower is None and not pilot.lost
    game.set_knows(AWARE)
    assert pilot.follower is None and not pilot.lost  # it has not asked yet: that is not "no way"
    game.update(pilot.controls())
    assert pilot.follower is not None and not pilot.lost


def test_i_says_what_it_has_been_set_to_even_when_nothing_else_would(app):
    """With the autopilot off and no path shown, pressing I changed what F would do next and showed nothing."""
    from game import TOLD_FOR

    shown = {}
    app.renderer.draw = lambda **said: shown.update(said)
    app.frame()
    notes = tuple(KNOWS_NOTES.values())
    assert not any(line.startswith(notes) for line in shown["hud"])
    press(app, pygame.K_i, frames=1)
    release(app, pygame.K_i)
    assert not app.auto and not app.show_path and app.game.knows == OWN_MAP
    assert KNOWS_NOTES[OWN_MAP] + "  (I)" in shown["hud"]
    for _ in range(int(60 * TOLD_FOR) - 10):
        app.frame()
    assert KNOWS_NOTES[OWN_MAP] + "  (I)" in shown["hud"]
    for _ in range(20):
        app.frame()
    assert not any(line.startswith(notes) for line in shown["hud"])  # ...and then it gets out of the way again


@pytest.mark.parametrize(
    "speed, off_centre, seconds, soft, aim, quick",
    [
        (0.3, 0.0, 10.0, 50, 50, 50),  # as good as it gets: 250
        (0.9, 0.0, 10.0, 25, 50, 50),  # halfway between 0.3 m/s (full marks) and 1.5 m/s (none)
        (1.5, 0.0, 10.0, 0, 50, 50),
        (0.3, PAD_RADIUS / 2, 10.0, 50, 25, 50),  # halfway out from the middle of the pad
        (0.3, 0.0, 27.5, 50, 50, 25),  # halfway between 10 s (full marks) and 45 s (none)
        (0.3, 0.0, 45.0, 50, 50, 0),
        (1.9, 0.0, 300.0, 0, 50, 0),  # hard and slow still counts: 100 for the delivery, and the aim
    ],
)  # fmt: skip
def test_a_delivery_is_scored_for_a_soft_landing_for_aim_and_for_being_quick(speed, off_centre, seconds, soft, aim, quick):
    """What each part is worth was only ever checked as "between 100 and 250"."""
    game = Game(seed=1, obstacles=0)
    dyn = game.env.dyn
    dyn.x, dyn.y, dyn.z = game.pad[0] + off_centre, game.pad[1], game.pad_height + dyn.rest_height
    game._flown, game._touchdown, game.pad_time = True, speed, seconds
    game._touch_down()
    assert game.deliveries == 1 and game.score == game.best == 100 + soft + aim + quick
    assert game.message[0] == f"DELIVERED  +{100 + soft + aim + quick}"
    assert game.message[1] == f"soft landing {soft}    on target {aim}    quick {quick}"


def test_r_on_a_drone_that_is_standing_on_its_pad_does_not_fill_the_battery():
    """R was only ever tried in mid-flight. On the ground it must be no charging station either."""
    game = Game(seed=4, obstacles=0)
    game.env.dyn.charge = 0.4
    game.respawn()
    assert game.state == LANDED and game.drones == 3 and game.env.dyn.charge == pytest.approx(0.4, abs=0.01)
    play(game, Controls(up=1), 0.8)  # ...nor after a short hop and a landing
    for _ in range(10 * 60):
        game.update(Controls(up=-1))
        if game.state == LANDED:
            break
    assert game.state == LANDED
    left = game.env.dyn.charge
    game.respawn()
    assert game.env.dyn.charge == pytest.approx(left, abs=0.001) and left < 0.4


@pytest.mark.parametrize("knows, low", [(AWARE, 0.30), (OWN_MAP, 0.30), (SENSORS, 0.50)])
def test_the_autopilot_goes_to_charge_at_thirty_percent_and_at_fifty_when_it_has_to_feel_its_way(knows, low):
    """The two levels the README gives. Once on its way it stays with it until the battery is full."""
    game = Game(seed=4, obstacles=0, noise=False, knows=knows)
    pilot = game.autopilot

    def with_battery_at(charge):
        game.env.dyn.charge = charge
        game.env.readings = game.env.exact_readings()  # (what its own gauge says)
        pilot._mind_the_battery()
        return pilot.to_charger

    assert game.charger is not None and not with_battery_at(1.0)
    assert not with_battery_at(low + 0.02) and pilot.goal == game.pad
    assert with_battery_at(low - 0.02) and pilot.goal == game.charger and pilot.goal_height == 0.0
    assert with_battery_at(0.9) and with_battery_at(0.99)  # it is not done at 90%, nor at 99%
    assert not with_battery_at(1.0) and pilot.goal == game.pad


# ---------------------------------------------------------------- found in the third audit, and by a player
THIN = [3.875, 1.0, 0.0, 4.125, 5.0, 1.2]  # a wall a quarter of a metre thick: its top is hardly wider than the drone's feet


def hand_to(game, x, y, height, heading, seconds, down=False):
    """A pilot with a steady hand: the sticks towards a place, the nose to a heading (``down``: and SHIFT held)."""

    def stick(amount):
        return max(-1.0, min(1.0, amount))

    for _ in range(int(seconds * 60)):
        if game.state != FLYING:
            return
        dyn, yaw = game.env.dyn, game.env.exact_readings().euler[2]
        dx, dy = x - dyn.x, y - dyn.y
        ahead, left = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
        turn = math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))
        up = -1.0 if down else stick((height - dyn.z) / 0.5)
        game.update(Controls(forward=stick(ahead / 0.8), right=stick(-left / 0.8), up=up, turn=stick(turn / 0.5)))


@pytest.mark.parametrize("off, heading", [(0.03, 45), (0.0, 0), (0.06, 45), (0.09, 0), (0.12, 90)])
def test_a_drone_is_never_called_landed_with_a_foot_past_the_edge_of_what_it_is_on(off, heading):
    """A player's bug: "when you land on an obstacle you clip through it". Three feet on the top of a wall and one
    past its edge counted as a landing. The motors were cut, the drone tipped over the edge and hung inside the
    wall, upside down, and the screen went on saying LANDED (nothing looked at a standing drone again)."""
    game = Game(seed=3, obstacles=0, room="small", noise=False)
    game._put_back([THIN])
    play(game, Controls(up=1), 1.5)
    x, y, top = 4.0 + off, 3.0, THIN[5]
    hand_to(game, x, y, top + 0.8, math.radians(heading), 11.0)  # over the wall, that far from the middle of its top
    assert game.state == FLYING and math.hypot(game.env.dyn.x - x, game.env.dyn.y - y) < 0.05
    hand_to(game, x, y, 0.0, math.radians(heading), 10.0, down=True)
    dyn = game.env.dyn
    for _ in range(8 * 60):  # ...and then eight seconds with the keys let go
        game.update(HANDS_OFF)
        if game.state == LANDED:
            assert dyn.tilt < math.radians(5.0) and game.standing_square, "called landed, and toppling"
    assert game.state in (LANDED, CRASHED)
    if game.state == LANDED:  # on top of the wall, or (having slid off it in one piece) on the floor beside it
        assert game.standing_at == pytest.approx(top, abs=0.01) or game.standing_at == pytest.approx(0.0, abs=0.01)
    else:
        assert game.banner()[0] in ("CRASHED: hit an obstacle", "CRASHED: flipped over", "CRASHED: a propeller hit the floor")


def test_a_touchdown_counts_only_with_all_four_feet_over_the_same_ground():
    game = airborne()
    dyn = game.env.dyn
    assert game.standing_square and game.banner()[1] is None
    dyn.support, dyn.feet_on_ground = [1.2, 1.2, 1.2, 0.0], 3  # (as the physics leaves them: one foot is over the floor)
    assert not game.standing_square
    assert game.banner() == (None, "a foot is past the edge: it cannot stand here", RED)
    dyn.support = [1.2, 1.2, 1.2, 1.2]  # all four on the same roof (or on two that are level with each other)
    assert game.standing_square and game.banner()[1] is None


def test_a_standing_drone_that_is_knocked_over_is_lost_and_one_that_is_only_rocked_is_not():
    """Standing used to be safe whatever happened: nothing asked whether the drone was still in one piece."""
    game = Game(seed=3, obstacles=0, room="small", noise=False)
    game.env.dyn.apply_impulse(dv=(1.5, 0.0, 0.6), domega=(8.0, 0.0, 0.0))  # rocked on its legs: 25 degrees, and back
    play(game, HANDS_OFF, 4.0)
    assert game.state == LANDED and game.drones == 3 and game.env.dyn.tilt < math.radians(2.0)
    game.env.dyn.apply_impulse(dv=(0.0, 0.0, 1.0), domega=(14.0, 0.0, 0.0))  # thrown over
    play(game, HANDS_OFF, 4.0)
    assert game.state == CRASHED and game.drones == 2
    assert game.banner()[0] in ("CRASHED: a propeller hit the floor", "CRASHED: flipped over")


def test_a_room_built_as_full_as_it_can_be_still_has_a_way_to_every_pad_and_to_the_station():
    """Course 76, big room, 40 obstacles: 447 boxes of wall. The first pad was put where no path led. (Sites
    levelled for a pad were asked about twelve times in all, and those twelve were used up on low ground: the
    first site among the walls was then taken without asking.)"""
    from env.pathfinder import Map

    game = Game(seed=76, room="big", obstacles=40, terrain="any", kinds=terrain.ALL_STYLES)
    assert game.env.terrain_built == "walls" and len(game.env.world.obstacles) > 400
    for _ in range(4):
        course = Map.of_world(game.env.world)
        here = (*game.home, game.home_height + game.env.dyn.rest_height)
        assert course.find_path(here, (*game.pad, game.pad_height + AutoPilot.CRUISE)) is not None, f"no way to {game.pad}"
        assert course.find_path(here, (*game.charger, AutoPilot.CRUISE)) is not None, "no way to the charging station"
        assert math.dist(game.home, game.pad) >= 1.2
        game.home, game.home_height = game.pad, game.pad_height
        game._choose_pad()


def test_the_places_within_reach_are_places_the_planner_can_get_to():
    game = Game(seed=21, obstacles=8, terrain="walls", room="big", noise=False)
    first, again = game._within_reach(np.random.default_rng(1)), game._within_reach(np.random.default_rng(1))
    other = game._within_reach(np.random.default_rng(2))
    assert len(first) > 100 and first == again and first != other and sorted(first) == sorted(other)  # the dice only order them
    assert all(game._can_get_to(x, y) for x, y in first[:60])
    width, depth, _ = game.env.world.size
    assert all(0.0 < x < width and 0.0 < y < depth for x, y in first)
    shut_in = (13.54, 8.44)  # (where the planner has no way to: see the test of the tight way out)
    assert not game._can_get_to(*shut_in) and min(math.dist(shut_in, site) for site in first) > 0.2


@pytest.mark.parametrize("how", ["a new game", "a new drone", "charged to full by hand"])
def test_a_trip_to_the_charging_station_is_not_carried_into_another_flight(how):
    """Taken over on its way to charge, and then N, or a crash and R, or a full charge by hand: the autopilot's
    first act, given the controls back with a 98% battery, was to fly to the charging station."""
    game = Game(seed=7, obstacles=4, terrain="any", room="big", noise=False, kinds=terrain.ALL_STYLES)
    pilot = game.autopilot
    for _ in range(180):
        game.update(pilot.controls())
    game.env.dyn.charge = 0.28  # the battery runs low...
    for _ in range(30):
        game.update(pilot.controls())
    assert pilot.to_charger and pilot.goal == game.charger  # ...and it sets off for the station
    play(game, HANDS_OFF, 0.5)  # the pilot takes over
    if how == "a new game":
        game.new_game()
    elif how == "a new drone":
        game._crashed()
        game.respawn()
    else:
        game.env.reset(
            options={
                "on_ground": (*game.charger, 0.0), "obstacles": game.env.world.obstacles.tolist(),
                "target": (*game.pad, game.pad_height), "charge": 0.5,
            }
        )  # fmt: skip
        game._stand()
        play(game, HANDS_OFF, 8.0)
        assert game.banner()[0] == "FULLY CHARGED" or game.env.dyn.charge > 0.99
    assert game.state == LANDED and game.env.dyn.charge > 0.99
    play(game, Controls(up=1), 1.0)
    game.update(pilot.controls())  # and gives the controls back
    assert game.env.dyn.charge > 0.95 and not pilot.to_charger and pilot.goal == game.pad


def test_kept_to_its_senses_the_line_goes_when_the_pilot_takes_the_controls():
    """The yellow line is "the next stretch it has chosen". Taken off the controls it went on being drawn from the
    drone, wherever that was flown, with the heading and the height it had last chosen: even to a new pad."""
    game = Game(seed=7, obstacles=4, terrain="any", room="big", knows=SENSORS, kinds=terrain.ALL_STYLES)
    pilot = game.autopilot
    for _ in range(20 * 60):
        game.update(pilot.controls())
        if game.state == FLYING and pilot.path:
            break
    assert 2 <= len(pilot.path) <= 3  # it has chosen, and is flying it
    game.update(Controls(forward=-1.0))  # S: the pilot takes over
    game.update(Controls(forward=-1.0))
    assert pilot.path == []
    play(game, HANDS_OFF, 2.0)
    assert game.state == FLYING and pilot.path == []
    for _ in range(10 * 60):  # given back the controls, it chooses again, and the line is back
        game.update(pilot.controls())
        if pilot.path:
            break
    assert 2 <= len(pilot.path) <= 3


def test_on_the_station_the_game_keeps_step_with_a_height_that_has_just_been_put_right():
    """What the Wayfinder is told when somebody else has been flying is how far the game's own reckoning has
    moved on since its last tick. Its height is put right on the charging station, and the two are compared
    again there: left as they were, the next hand-over would have undone the correction."""
    game = Game(seed=7, obstacles=4, terrain="any", room="big", knows=SENSORS, noise=False, kinds=terrain.ALL_STYLES)
    pilot = game.autopilot
    game.update(pilot.controls())  # (it has a Wayfinder now)
    game.env.reset(
        options={
            "on_ground": (*game.charger, 0.0), "obstacles": game.env.world.obstacles.tolist(),
            "target": (*game.pad, game.pad_height), "charge": 0.3,
        }
    )  # fmt: skip
    game._stand()
    play(game, HANDS_OFF, 0.5)  # (the legs take its weight)
    assert game.state == LANDED and game.env.on_charger and game.env.dyn.charge < 0.995
    pilot.to_charger = True
    game.update(pilot.controls())  # standing on the station: this is how high it is, by its reckoning
    stood = float(pilot.finder.position[2])
    pilot.finder.position[2] -= 0.4  # (as if twenty minutes of flying had crept in)
    game.update(pilot.controls())
    assert game.state == LANDED and game.env.on_charger
    assert pilot.finder.position[2] == pytest.approx(stood)
    assert np.allclose(pilot._ahead_by, np.array(game.reckoned) - pilot.finder.position)


def test_asking_whether_a_bit_of_floor_is_clear_gives_the_old_answer_without_looking_at_every_box(monkeypatch):
    """Every box in the room used to be looked at, one by one, a few hundred times for each new pad. In a room
    built as full as it can be (over four hundred boxes) the game stood still for half a second at every
    delivery. Now only the boxes within reach of the spot are looked at, and the answer is the same."""
    game = Game(seed=4, obstacles=40, terrain="walls", room="big", kinds=terrain.ALL_STYLES)
    boxes = game.env.world.obstacles.tolist()
    width, depth, height = game.env.world.size
    assert len(boxes) > 300

    def every_box(x, y, clear, tall_only):
        return any(
            math.hypot(max(b[0] - x, 0.0, x - b[3]), max(b[1] - y, 0.0, y - b[4])) < clear and b[2] < 1.6
            and not (tall_only and b[5] <= 0.5 * height)
            for b in boxes
        )  # fmt: skip

    dice = np.random.default_rng(0)
    spots = [(dice.uniform(-0.5, width + 0.5), dice.uniform(-0.5, depth + 0.5)) for _ in range(300)]
    reach = PAD_RADIUS + 0.45
    for box in boxes[:30]:  # and right where the answer changes: a box's side, and exactly as far off it as counts
        for off in (0.0, reach, -reach):
            for hair in (0.0, 1e-12, -1e-12):
                spots.append((box[0] - off + hair, (box[1] + box[4]) / 2))
                spots.append(((box[0] + box[3]) / 2, box[4] + off + hair))
    looked = []
    over = Game._over
    monkeypatch.setattr(Game, "_over", staticmethod(lambda *asked: looked.append(1) or over(*asked)))
    answers = set()
    for clear in (reach, 0.3):
        for tall_only in (False, True):
            for x, y in spots:
                answer = game._blocked(x, y, clear, tall_only)
                assert answer == every_box(x, y, clear, tall_only), (x, y, clear, tall_only)
                answers.add(answer)
    assert answers == {True, False}  # (both answers were given)
    assert len(looked) < 0.1 * 4 * len(spots) * len(boxes)  # a tenth of the looking, at the very most
    assert not Game(seed=4, obstacles=0)._blocked(1.0, 1.0)  # and an empty room is clear
