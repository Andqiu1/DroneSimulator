"""The faster mode in the delivery game (the T key): the pilot's EASY keys twice as fast, and the autopilot in a hurry."""

import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import pygame
import pytest

import game as rules
from controllers import PathFollower
from env import terrain
from evaluate import clearance
from game import AWARE, CRASHED, EASY, FLYING, GAME_OVER, OWN_MAP, SENSORS, SPORT, Controls, Game


def aloft(room: str = "huge", faster: bool = False, charge: float = 1.0, mode: str = EASY, seed: int = 3) -> Game:
    """A game in an empty room, with the drone off its pad and holding still in the air."""
    game = Game(seed, 0, True, mode, 3, "scatter", None, room=room, faster=faster)
    game.env.use_camera(False)
    game.env.dyn.charge = charge
    for _ in range(90):
        game.update(Controls(up=1.0))
    for _ in range(60):
        game.update(Controls())
    assert game.state == FLYING
    return game


def to_the_middle(game: Game) -> Controls:
    """The keys held so that the drone flies at the middle of the room, whichever way its nose points."""
    d, world = game.env.dyn, game.env.world
    yaw = d.euler[2]
    dx, dy = 0.5 * world.width - d.x, 0.5 * world.depth - d.y
    ahead, leftward = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
    far = math.hypot(ahead, leftward)
    return Controls(forward=ahead / far, right=-leftward / far)


def held_and_let_go(game: Game, held: float) -> dict:
    """Hold the keys for ``held`` seconds, let go, and wait six seconds: how fast it went and where it ended up."""
    keys = to_the_middle(game)
    height = game.env.dyn.z
    top = lean = sank = 0.0
    for _ in range(int(held * 60)):
        game.update(keys)
        d = game.env.dyn
        top, lean, sank = max(top, math.hypot(d.vx, d.vy)), max(lean, d.tilt), max(sank, height - d.z)
    let_go = (game.env.dyn.x, game.env.dyn.y)
    furthest = 0.0
    for _ in range(6 * 60):
        game.update(Controls())
        d = game.env.dyn
        lean, sank = max(lean, d.tilt), max(sank, height - d.z)
        furthest = max(furthest, math.hypot(d.x - let_go[0], d.y - let_go[1]))
    assert game.state == FLYING
    rolled = math.hypot(d.x - let_go[0], d.y - let_go[1])
    return {"top": top, "lean": math.degrees(lean), "rolled": furthest, "back": furthest - rolled, "left": math.hypot(d.vx, d.vy), "sank": sank}


# ---------------------------------------------------------------- the mode itself
def test_the_faster_mode_is_off_until_it_is_asked_for():
    game = Game(seed=1, obstacles=0, room="huge")
    assert not game.faster and game.faster_note is None and game.auto_note == "AUTOPILOT: flies the easy way"
    game.set_faster(True)
    assert game.faster and game.faster_note == "FASTER MODE (T): the easy keys and the autopilot"
    assert game.auto_note == "AUTOPILOT: flies the easy way, in a hurry"
    # An autopilot that does not know the whole room does not hurry, and the screen says so.
    for knows in (OWN_MAP, SENSORS):
        game.set_knows(knows)
        assert game.faster_note == "FASTER MODE (T): the easy keys, not this autopilot"
        assert game.auto_note == "AUTOPILOT: flies the easy way"
    game.set_knows(AWARE)
    # The mode is the game's: another course, or the drone back on its pad, and it is still on.
    game.new_game()
    game.respawn()
    assert game.faster
    game.set_faster(False)
    assert not game.faster and game.faster_note is None
    assert Game(seed=1, obstacles=0, faster=True).faster


@pytest.mark.parametrize("room, held", [("huge", 3.0), ("small", 1.0)])
def test_in_the_faster_mode_a_held_key_is_twice_the_speed_and_it_still_stops_on_the_spot(room, held):
    usual, faster = held_and_let_go(aloft(room), held), held_and_let_go(aloft(room, faster=True), held)
    assert faster["top"] > 1.8 * usual["top"]  # (huge: 10.5 m/s against 5.3 in three seconds. small: 4.0 against 2.1 in one)
    assert usual["lean"] < 33.0 < faster["lean"] < 58.0  # it leans further to get there, and to stop
    # Letting go still means "stop, and stay exactly there": it brakes, and does not come back.
    for flown in (usual, faster):
        assert flown["back"] < 0.1 and flown["left"] < 0.1 and flown["sank"] < 0.3
    assert faster["rolled"] < 2.5 * usual["rolled"]  # twice the speed, and about twice as far to stop (huge: 6.7 m against 3.5)


def test_on_a_low_battery_it_leans_less_and_keeps_its_height():
    """Leaning 55 degrees takes 1.74 times the drone's weight to hold its height: more than a battery nearly flat can give."""
    game = aloft(faster=True)
    c, usual = game.controller, math.radians(30.0)
    weight = c.mass * c.gravity
    assert game.lean_in_a_hurry(c.full_voltage) == pytest.approx(rules.FASTER_LEAN) and math.degrees(rules.FASTER_LEAN) == pytest.approx(55.0)
    leans = [game.lean_in_a_hurry(volts) for volts in (16.8, 15.0, 14.0, 13.0, 12.5, 12.0, 11.0, 9.0)]
    assert leans == sorted(leans, reverse=True) and leans[-1] == pytest.approx(usual)  # never less than the usual 30 degrees
    assert math.radians(44.0) < game.lean_in_a_hurry(13.0) < math.radians(50.0)
    for volts in (14.0, 13.0, 12.5):  # at the lean it allows, the rotors still have a tenth more than it takes to stay up
        thrust = 4.0 * c.max_thrust * (volts / c.full_voltage) ** 2
        assert thrust * math.cos(game.lean_in_a_hurry(volts)) >= rules.FASTER_SPARE * weight - 1e-9
    # Flown on a battery at an eighth: it still goes nearly twice as fast, leaning less, and loses little height.
    low, full = held_and_let_go(aloft(faster=True, charge=0.12), 3.0), held_and_let_go(aloft(faster=True), 3.0)
    assert low["lean"] < full["lean"] - 4.0 and low["top"] > 9.0
    assert low["sank"] < 0.4 and low["back"] < 0.2 and low["left"] < 0.1


def facing(game: Game, bearing: float) -> None:
    """Turn the drone on the spot until its nose points along ``bearing`` (rad on the map), and let it settle."""
    for _ in range(240):
        off = bearing - game.env.dyn.euler[2]
        game.update(Controls(turn=max(-1.0, min(1.0, 3.0 * math.atan2(math.sin(off), math.cos(off))))))
    for _ in range(90):
        game.update(Controls())
    assert game.state == FLYING


@pytest.mark.parametrize("forward, right", [(1.0, 1.0), (0.0, 1.0), (0.5, -1.0), (1.0, 0.0)])
def test_in_the_faster_mode_held_keys_fly_where_they_say_and_steadily(forward, right):
    """"Forward" was where the nose points on the map. Leaning 55 degrees forward and to one side at once, a nose
    swings round on the map though the drone has not turned: held sideways at 10 m/s the drone flew a wavy line,
    anywhere from 12 degrees one side of where the key said to 25 the other, its nose 20 degrees to either side.
    (W and D together: a steady 6 to 11 degrees off.) Now it is steered by the heading its flight controller holds."""
    game = aloft(faster=True)
    d, world = game.env.dyn, game.env.world
    asked = math.atan2(-right, forward)  # where the keys point, from the nose (+ = to the left)
    facing(game, math.atan2(0.5 * world.depth - d.y, 0.5 * world.width - d.x) - asked)  # (so that it has the room to fly there)
    nose = game.env.dyn.euler[2]
    going, speeds, noses = [], [], []
    for tick in range(190):
        game.update(Controls(forward=forward, right=right))
        d = game.env.dyn
        if tick >= 120:  # (two seconds in: up to speed)
            off = math.atan2(d.vy, d.vx) - nose - asked
            going.append(math.degrees(math.atan2(math.sin(off), math.cos(off))))
            speeds.append(math.hypot(d.vx, d.vy))
            off = d.euler[2] - nose
            noses.append(math.degrees(math.atan2(math.sin(off), math.cos(off))))
    assert game.state == FLYING
    assert max(abs(off) for off in going) < 3.0  # it goes where the keys point...
    assert min(speeds) > 10.0 and max(speeds) - min(speeds) < 0.5  # ...at 10.5 m/s, steadily...
    assert max(noses) - min(noses) < 6.0 and max(abs(off) for off in noses) < 12.0  # ...and its nose is not swinging


def test_the_heading_is_the_one_the_flight_controller_leans_the_drone_about():
    """The flight controller points the drone's "up" where the push is wanted and keeps the nose as near the heading
    as that allows (``fly_velocity``). Read back from such an attitude, the heading is the one it was built with."""
    from env.rotations import cross, euler_from_quat, quat_from_matrix

    furthest = 0.0
    for yaw in (0.0, 1.0, -2.5):
        for lean, toward in ((0.0, 0.0), (0.96, 0.0), (0.96, 0.8), (0.96, 1.57), (0.6, -2.0), (0.3, 3.0)):
            up = (math.sin(lean) * math.cos(yaw + toward), math.sin(lean) * math.sin(yaw + toward), math.cos(lean))
            heading = (math.cos(yaw), math.sin(yaw), 0.0)
            left = cross(up, heading)
            size = math.sqrt(sum(v * v for v in left))
            left = tuple(v / size for v in left)
            nose = cross(left, up)
            quat = quat_from_matrix((nose[0], left[0], up[0], nose[1], left[1], up[1], nose[2], left[2], up[2]))
            assert rules._heading(quat, 9.0) == pytest.approx(yaw, abs=1e-9)
            off = euler_from_quat(quat)[2] - yaw
            furthest = max(furthest, abs(math.atan2(math.sin(off), math.cos(off))))
    assert math.radians(15.0) < furthest < math.radians(30.0)  # (where the nose points on the map is that far out, at 55 degrees)
    # Nearly on its side, or over, there is no such thing: it says what it is told to.
    assert rules._heading((math.cos(0.75), math.sin(0.75), 0.0, 0.0), 9.0) == 9.0  # (rolled 86 degrees)
    assert rules._heading((0.0, 1.0, 0.0, 0.0), 9.0) == 9.0  # (on its back)


def test_sport_and_fpv_are_flown_as_they_were():
    """Those two are as fast as they are leant already: the mode changes nothing about them, tick for tick."""
    for mode in (SPORT, rules.ACRO):
        flown = []
        for faster in (False, True):
            game = aloft(faster=faster)
            game.set_mode(mode)
            for tick in range(150):
                if mode == SPORT:
                    game.update(Controls(forward=0.6, right=-0.3 if tick < 60 else 0.2, up=0.4))
                else:  # (FPV: a nudge forward, and enough power to stay up)
                    game.update(Controls(forward=0.15 if tick < 30 else 0.0, up=0.3))
            flown.append((tuple(game.env.dyn.position), tuple(game.env.dyn.velocity)))
            assert game.controller.gains.max_tilt == pytest.approx(math.radians(30.0))  # (nothing was changed behind their backs)
        assert flown[0] == flown[1], mode


def test_switched_off_the_easy_keys_are_as_they_were():
    """On, then off again before the keys are touched: the same flight as if T had never been pressed."""
    flown = []
    for pressed in (False, True):
        game = aloft()
        if pressed:
            game.set_faster(True)
            game.update(Controls())
            game.set_faster(False)
        else:
            game.update(Controls())
        flown.append(held_and_let_go(game, 2.0))
    assert flown[0] == flown[1]


# ---------------------------------------------------------------- the autopilot in a hurry: how fast, and where not
def a_path(points, game: Game) -> PathFollower:
    pilot = game.autopilot
    return PathFollower(list(points), lookahead=pilot.LOOKAHEAD * game.scale, corner=0.5 * game.scale, arrive=pilot.arrive)


def put(f: PathFollower, position) -> PathFollower:
    """Bring a follower to where the drone is, as flying there does: it only ever looks a little way ahead of where it was."""
    start = f.path[0]
    steps = max(1, int(math.dist(start, position) / 2.0))
    for k in range(1, steps + 1):
        f.update(tuple(a + (b - a) * k / steps for a, b in zip(start, position)))
    return f


def flying_it(game: Game, position, velocity=(0.0, 0.0, 0.0), volts: float = 16.8, yaw: float = 0.0):
    """Put the drone somewhere, and say what its instruments read there."""
    d = game.env.dyn
    d.x, d.y, d.z = position
    return SimpleNamespace(velocity=velocity, voltage=volts, euler=(0.0, 0.0, yaw))


@pytest.fixture(scope="module")
def huge():
    game = Game(seed=1, obstacles=0, room="huge", faster=True)
    game.env.use_camera(False)
    return game


def test_it_hurries_on_a_straight_stretch_and_is_back_at_its_usual_speed_for_the_corner(huge):
    pilot = huge.autopilot
    f = a_path([(10.0, 10.0, 5.0), (70.0, 10.0, 5.0), (70.0, 40.0, 5.0)], huge)
    cruise = pilot.cruise(f)
    assert cruise == pytest.approx(4.8) and huge.easy_speed == pytest.approx(6.0)  # the carrot 4.8 m ahead, the stick pushed by 6 m
    asked = {}
    for x in (12.0, 30.0, 50.0, 56.0, 60.0, 62.0, 64.0, 66.0):
        put(f, (x, 10.0, 5.0))
        # (Already going as fast as it would be asked to: so that what is asked is not held back by what it is doing.)
        hurry = pilot.hurried(f, cruise, flying_it(huge, (x, 10.0, 5.0), velocity=(12.0, 0.0, 0.0)))
        asked[x] = None if hurry is None else hurry[0]
    # Far from the corner: twice what a held key gives. Nearer: what can still be braked off at 4 m/s^2 in the room
    # there is, from where it will be half a second later. And for the last stretch before the corner, not at all.
    assert asked[12.0] == asked[30.0] == pytest.approx(rules.FASTER * huge.easy_speed) == pytest.approx(12.0)
    for x in (50.0, 56.0):
        room = 70.0 - x - f.lookahead - rules.FASTER_LAG * 12.0
        assert asked[x] == pytest.approx(math.sqrt(cruise**2 + 2.0 * rules.FASTER_BRAKE * room)) and cruise < asked[x] < 12.0
    assert asked[50.0] > asked[56.0]
    assert asked[60.0] is None and asked[66.0] is None and pilot.unhurried == "a corner"
    # Going slower, it is asked for no more than 1.5 m/s above what it is doing: it gathers speed.
    f = put(a_path(f.path, huge), (12.0, 10.0, 5.0))
    speed, aim = pilot.hurried(f, cruise, flying_it(huge, (12.0, 10.0, 5.0), velocity=(5.0, 0.0, 0.0)))
    assert speed == pytest.approx(5.0 + rules.FASTER_GAIN)
    # It flies at a point a second ahead, on its stretch: further than the carrot, which is 4.8 m in front.
    assert aim == pytest.approx((12.0 + rules.FASTER_AHEAD * speed, 10.0)) and f.carrot[0] == pytest.approx(12.0 + 4.8)
    speed, aim = pilot.hurried(f, cruise, flying_it(huge, (12.0, 10.0, 5.0), velocity=(12.0, 0.0, 0.0)))
    assert aim == pytest.approx((24.0, 10.0))
    # ...and never at a point past the corner.
    put(f, (56.0, 10.0, 5.0))
    speed, aim = pilot.hurried(f, cruise, flying_it(huge, (56.0, 10.0, 5.0), velocity=(12.0, 0.0, 0.0)))
    assert aim[0] <= 70.0 and aim[1] == pytest.approx(10.0)


def test_it_does_not_hurry_until_it_is_flying_the_stretch_it_is_on(huge):
    pilot = huge.autopilot
    f = a_path([(10.0, 10.0, 5.0), (70.0, 10.0, 5.0), (70.0, 40.0, 5.0)], huge)
    cruise = pilot.cruise(f)

    def why(position, **reads):
        here = put(a_path(f.path, huge), position)
        return None if pilot.hurried(here, cruise, flying_it(huge, position, **reads)) else pilot.unhurried

    assert why((20.0, 10.0, 5.0), velocity=(5.0, 0.0, 0.0)) is None
    # Off to one side of its path, or above or below it: no.
    assert why((20.0, 10.5, 5.0)) is None and why((20.0, 10.7, 5.0)) == "off its path"
    assert why((20.0, 10.0, 5.5)) is None and why((20.0, 10.0, 4.3)) == "off its path"
    # Still moving across it, as it is just after a corner: no.
    assert why((20.0, 10.0, 5.0), velocity=(4.0, 1.0, 0.0)) is None
    assert why((20.0, 10.0, 5.0), velocity=(4.0, 1.5, 0.0)) == "coming round"
    assert why((20.0, 10.0, 5.0), velocity=(4.0, -1.5, 0.0)) == "coming round"
    # Its nose still swinging round to the new stretch: no.
    assert why((20.0, 10.0, 5.0), yaw=math.radians(15.0)) is None
    assert why((20.0, 10.0, 5.0), yaw=math.radians(-25.0)) == "coming round"
    # On a battery that is running down it leans less, so it cannot go as fast: and is asked for less.
    put(f, (20.0, 10.0, 5.0))
    full = pilot.hurried(f, cruise, flying_it(huge, (20.0, 10.0, 5.0), velocity=(12.0, 0.0, 0.0)))[0]
    low = pilot.hurried(f, cruise, flying_it(huge, (20.0, 10.0, 5.0), velocity=(12.0, 0.0, 0.0), volts=13.0))[0]
    lean = huge.lean_in_a_hurry(13.0)
    assert low == pytest.approx(full * math.sqrt(math.tan(lean) / math.tan(rules.FASTER_LEAN))) and 9.5 < low < 11.5
    # A stretch straight up: there is nothing to hurry along.
    up = a_path([(10.0, 10.0, 2.0), (10.0, 10.0, 12.0), (40.0, 10.0, 12.0)], huge)
    put(up, (10.0, 10.0, 4.0))
    assert pilot.hurried(up, cruise, flying_it(huge, (10.0, 10.0, 4.0))) is None and pilot.unhurried == "straight up or down"


@pytest.mark.parametrize("room, seed, seconds", [("small", 407, 20.0), ("big", 302, 24.0), ("big", 306, 38.0), ("huge", 102, 20.0)])
def test_in_a_hurry_it_keeps_to_its_line(room, seed, seconds):
    """The stick points at the point it is flying at, wherever the nose points, and so it stays on its path."""
    game = Game(seed, 4, True, EASY, 3, "any", None, room=room, kinds=terrain.ALL_STYLES, faster=True)
    game.env.use_camera(False)
    pilot, d = game.autopilot, game.env.dyn
    hurrying = nose_off = 0
    began = None
    for _ in range(int(seconds * 60)):
        c = pilot.controls()
        assert not (began is not None and pilot.unhurried == "off its path"), (d.time, began)  # it never has to break off for that
        if c.speed is None:
            began = None
        else:
            hurrying += 1
            aim, yaw = pilot._hurry[1], game.env.exact_readings().euler[2]
            x, y, _ = game.position(aware=True)
            wanted = math.atan2(aim[1] - y, aim[0] - x)
            asked = yaw + math.atan2(-c.right, c.forward)
            assert abs(math.remainder(asked - wanted, 2.0 * math.pi)) < 1e-6
            nose_off += abs(math.remainder(yaw - wanted, 2.0 * math.pi)) > math.radians(4.0)
            f = pilot.follower
            leg = next(k for k in range(len(f.path) - 1) if f.marks[k + 1] > f.along + 1e-9)
            (ax, ay, _), (bx, by, _) = f.path[leg], f.path[leg + 1]
            beside = abs((bx - ax) * (y - ay) - (by - ay) * (x - ax)) / math.hypot(bx - ax, by - ay)
            began = beside if began is None else began
            assert beside < began + 0.12 * game.scale, (d.time, began, beside)  # it gets no further off than it began
        game.update(c)
        assert game.state not in (CRASHED, GAME_OVER)
    assert hurrying > 25 and nose_off > 5  # (and the nose did point somewhere else, now and then)


def test_on_a_slope_it_flies_no_faster_than_it_can_climb(huge):
    """Up and down it goes at a held key's rate, as ever: it flies no faster than needs four fifths of that."""
    pilot = huge.autopilot
    assert huge.climb_rate == pytest.approx(3.0) and rules.FASTER_CLIMB == pytest.approx(0.8)
    assert not hasattr(rules, "FASTER_RATE") and not hasattr(Controls(), "climb")  # (there is no faster climb to ask for)
    # A stretch 20 m long on the map that rises 12 m (3 in 5): keeping up with it at four fifths of 3 m/s is
    # 4 m/s over the ground, which is less than it cruises at. It does not hurry there, up or down.
    for rise in (12.0, -12.0):
        low = 3.0 if rise > 0.0 else 17.0
        f = a_path([(10.0, 10.0, low), (30.0, 10.0, low + rise), (30.0, 40.0, low + rise)], huge)
        here = (14.0, 10.0, low + rise * 4.0 / 20.0)
        put(f, here)
        assert pilot.hurried(f, pilot.cruise(f), flying_it(huge, here, velocity=(4.5, 0.0, 0.0))) is None
        assert pilot.unhurried == "no faster", rise
    # One that rises 8 m (2 in 5), 2 m, or comes down 8 m.
    for rise, most in ((8.0, 0.8 * 3.0 * 20.0 / 8.0), (2.0, None), (-8.0, 0.8 * 3.0 * 20.0 / 8.0)):
        low = 3.0 if rise > 0.0 else 17.0
        f = a_path([(10.0, 10.0, low), (30.0, 10.0, low + rise), (30.0, 40.0, low + rise)], huge)
        here = (14.0, 10.0, low + rise * 4.0 / 20.0)
        put(f, here)
        cruise = pilot.cruise(f)
        room = math.hypot(20.0, rise) - f.along - f.lookahead - rules.FASTER_LAG * 12.0
        braked = math.sqrt(cruise**2 + 2.0 * rules.FASTER_BRAKE * room)
        hurry = pilot.hurried(f, cruise, flying_it(huge, here, velocity=(12.0, 0.0, 0.0)))
        assert hurry[0] == pytest.approx(braked if most is None else most), rise
        assert most is None or most < braked  # (it is the climbing that holds it back there, not the corner)
        # As high as its carrot, which is further up the slope (or down it), is not being off its path: a drone that
        # has just taken off is carried that far above it. Further from its path than that is.
        lead = f.lookahead * rise / math.hypot(20.0, rise)
        ahead = (14.0, 10.0, here[2] + lead)
        assert pilot.hurried(put(a_path(f.path, huge), ahead), cruise, flying_it(huge, ahead, velocity=(12.0, 0.0, 0.0))) is not None, rise
        behind = (14.0, 10.0, here[2] - math.copysign(1.5, rise) - lead)
        assert pilot.hurried(put(a_path(f.path, huge), behind), cruise, flying_it(huge, behind, velocity=(12.0, 0.0, 0.0))) is None
        assert pilot.unhurried == "off its path", rise


# ---------------------------------------------------------------- the autopilot in a hurry: delivering
def deliver(seed: int, seconds: float, faster: bool, knows: str = AWARE, switch=None, room: str = "huge") -> dict:
    game = Game(seed, 4, True, EASY, 3, "any", None, knows=knows, room=room, kinds=terrain.ALL_STYLES, faster=faster)
    if knows == AWARE:
        game.env.use_camera(False)
    pilot = game.autopilot
    out = {"top": 0.0, "lean": 0.0, "closest": math.inf, "hurried": 0, "climb": 0.0, "track": [], "why": set()}
    for tick in range(int(seconds * 60)):
        if switch is not None and tick in switch:
            game.set_faster(not game.faster)
        c = pilot.controls()
        game.update(c)
        d = game.env.dyn
        assert game.state not in (CRASHED, GAME_OVER), (seed, faster, tick / 60, game.lost_to or game.env.crash)
        if game.state == FLYING:
            out["top"], out["lean"] = max(out["top"], math.hypot(d.vx, d.vy)), max(out["lean"], math.degrees(d.tilt))
            out["climb"] = max(out["climb"], abs(d.vz))
            out["hurried"] += c.speed is not None
            if c.speed is None:
                out["why"].add(pilot.unhurried)
            if not pilot.landing and not pilot._lifting and game.env.readings.below > 1.0 * game.scale / 4.0 and tick % 3 == 0:
                out["closest"] = min(out["closest"], clearance(game.env))
        if tick % 60 == 0:
            out["track"].append(tuple(d.position))
    out["deliveries"], out["game"] = game.deliveries, game
    return out


@pytest.fixture(scope="module")
def delivered():
    """Two courses of the huge room for two minutes each, the usual way and in a hurry."""
    return {(seed, faster): deliver(seed, 120.0, faster) for seed in (101, 105) for faster in (False, True)}


def test_in_a_hurry_the_autopilot_delivers_more_and_loses_no_drones(delivered):
    for seed in (101, 105):
        usual, faster = delivered[seed, False], delivered[seed, True]
        assert faster["deliveries"] >= usual["deliveries"] + 1 >= 7, seed  # (no drone was lost: `deliver` would have said)
        assert usual["top"] < 5.5 and usual["hurried"] == 0  # the usual way cruises at 4.8 m/s...
        assert faster["top"] > 7.5 and faster["hurried"] > 1500  # ...in a hurry it gets to 8 or 9 on a long stretch
        assert usual["lean"] < 36.0 < faster["lean"] < 60.0
        assert usual["climb"] < 3.5 and faster["climb"] < 3.5  # (up and down it goes no faster than it ever does)
    total = {faster: sum(delivered[seed, faster]["deliveries"] for seed in (101, 105)) for faster in (False, True)}
    assert total[True] >= total[False] + 2  # (23 against 21 in these four minutes: over thirty courses of six, a seventh more)


def test_in_a_hurry_it_comes_no_nearer_to_things(delivered):
    """It hurries where its path is straight, and takes every corner, and the pad, as it always did."""
    for seed in (101, 105):
        usual, faster = delivered[seed, False], delivered[seed, True]
        assert faster["closest"] > 0.85 and faster["closest"] > usual["closest"] - 0.1, seed
        # What kept it from hurrying, when it did not: the reasons it is given (and never one it was not).
        assert faster["why"] <= {"a corner", "coming round", "off its path", "wants another path", "no faster", "at the end",
                                 "straight up or down", "not on its way"}  # fmt: skip
        assert {"a corner", "coming round"} <= faster["why"]


@pytest.mark.parametrize("knows", [OWN_MAP, SENSORS])
def test_only_an_autopilot_that_knows_the_whole_room_hurries(knows):
    """On its own map it must not outrun what its camera has seen, and kept to its sensors it has no path: tick for tick as ever."""
    flown = [deliver(104, 40.0, faster, knows=knows) for faster in (False, True)]
    assert flown[0]["track"] == flown[1]["track"] and flown[1]["hurried"] == 0
    assert flown[1]["game"].controller.gains.max_tilt == pytest.approx(math.radians(30.0))


def test_t_in_the_middle_of_a_flight_loses_no_drone():
    """The mode switched on and off every second or two while the autopilot delivers: also in the middle of a hurry."""
    switch = set(range(90, 150 * 60, 97))  # (about every 1.6 s: at every point of a flight, sooner or later)
    flown = deliver(108, 150.0, False, switch=switch)
    assert flown["deliveries"] >= 9 and flown["hurried"] > 500 and flown["closest"] > 0.85
    # Switched off as it hurries, it keeps the further lean until it is back at a usual speed: that is what it brakes with.
    # (Course 105: 16 seconds in, it is on a long stretch at 8 m/s.)
    game = Game(105, 4, True, EASY, 3, "any", None, room="huge", kinds=terrain.ALL_STYLES, faster=True)
    game.env.use_camera(False)
    pilot = game.autopilot
    for _ in range(60 * 60):
        c = pilot.controls()
        game.update(c)
        if c.speed is not None and math.hypot(game.env.dyn.vx, game.env.dyn.vy) > 8.0:
            break
    assert c.speed is not None and game._hurried
    game.set_faster(False)
    leans = []
    for _ in range(40):
        c = pilot.controls()
        assert c.speed is None
        game.update(c)
        leans.append((math.hypot(game.env.dyn.vx, game.env.dyn.vy), game.controller.gains.max_tilt))
    assert leans[0][1] > math.radians(45.0)  # still fast: it may lean far, to slow down
    assert all(lean == pytest.approx(math.radians(30.0)) for speed, lean in leans if speed < 5.5)  # and at a usual speed, as usual
    assert leans[-1][0] < 6.0 and not game._hurried


def test_in_a_hurry_it_stops_before_it_turns_onto_another_path():
    """A path is planned from where the drone is. Sent to charge at 8 m/s, it first lets go of the keys and all but stops."""
    game = Game(102, 4, True, EASY, 3, "any", None, room="huge", kinds=terrain.ALL_STYLES, faster=True)  # (15 s in, it is at 8 m/s)
    game.env.use_camera(False)
    pilot = game.autopilot
    for _ in range(60 * 90):
        c = pilot.controls()
        game.update(c)
        if c.speed is not None and math.hypot(game.env.dyn.vx, game.env.dyn.vy) > 8.0:
            break
    assert math.hypot(game.env.dyn.vx, game.env.dyn.vy) > 8.0 and not pilot.to_charger
    game.env.dyn.charge = 0.25  # the battery is suddenly low: it wants to go and charge
    game.update(pilot.controls())  # (its battery monitor says so a tick later)
    path, waited = pilot.follower, 0
    for _ in range(120):
        c = pilot.controls()
        if pilot.follower is not path:
            break
        assert pilot.to_charger and pilot.stopping and c.speed is None and pilot.unhurried == "wants another path"
        waited += 1
        game.update(c)
    speed = math.hypot(game.env.dyn.vx, game.env.dyn.vy)
    assert pilot.follower is not path and 5 <= waited <= 100  # (it did wait, and not for long)
    assert speed <= pilot.TURN_AT * pilot.cruise(path) + 0.2
    # Strayed from its path it does not stop: it gets back to a usual speed, along the path it has. The usual way
    # never has to: it is never going faster than that.
    usual = Game(102, 4, True, EASY, 3, "any", None, room="huge", kinds=terrain.ALL_STYLES)
    usual.env.use_camera(False)
    for _ in range(60 * 20):
        usual.update(usual.autopilot.controls())
        assert not usual.autopilot.slowing


@pytest.mark.parametrize("room", ["small", "big"])
def test_in_the_smaller_rooms_it_hurries_too_where_there_is_room(room):
    usual, faster = deliver(301, 90.0, False, room=room), deliver(301, 90.0, True, room=room)
    assert faster["deliveries"] >= usual["deliveries"] >= 5
    assert faster["closest"] > usual["closest"] - 0.05
    assert faster["top"] < 2.0 * 2.5 + 0.5  # never more than twice what a held key gives there (2.5 m/s)


# ---------------------------------------------------------------- the key, the screen, the command line and the page
def window(game, **more):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from play_manual import App

    return App(game, window=False, **more)


def test_t_is_the_key_in_the_window_and_on_the_page():
    import play_manual
    import web_game

    app = window(Game(seed=1, obstacles=0, room="huge"))
    shown = []
    real = app.renderer.draw
    app.renderer.draw = lambda **kwargs: shown.append(kwargs) or real(**kwargs)
    app.frame(1)
    assert not app.game.faster and not any("FASTER" in line for line in shown[-1]["hud"])
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t))
    app.frame(1)
    assert app.game.faster and "FASTER MODE (T): the easy keys and the autopilot" in shown[-1]["hud"]
    assert app.game.mode == EASY  # (it is not a way of flying: 1, 2 and 3 are those)
    app.handle(pygame.event.Event(pygame.KEYUP, key=pygame.K_t))
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_f))  # the autopilot takes over: the first line says how it flies
    app.frame(1)
    assert shown[-1]["hud"][0] == "AUTOPILOT: flies the easy way, in a hurry"
    app.handle(pygame.event.Event(pygame.KEYUP, key=pygame.K_f))
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t))
    app.frame(1)
    assert not app.game.faster and shown[-1]["hud"][0] == "AUTOPILOT: flies the easy way"
    assert not any("FASTER" in line for line in shown[-1]["hud"])
    app.close()
    # A demonstration can be switched too: there the computer flies, and T is not a flight key.
    demo = window(Game(seed=1, obstacles=0, room="huge"), demo=True)
    demo.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t))
    demo.frame(1)
    assert demo.game.faster and demo.auto
    demo.close()

    page = web_game.WebGame(seed=5)
    page.key("KeyT", True)
    state = json.loads(page.frame(1))
    assert page.game.faster and "FASTER MODE (T): the easy keys and the autopilot" in state["hud"]
    page.key("KeyT", True)  # (a key that is held down keeps reporting itself: only its first press counts)
    assert page.game.faster
    page.key("KeyT", False)
    page.key("KeyT", True)
    assert not page.game.faster and not any("FASTER" in line for line in json.loads(page.frame(1))["hud"])
    page.key("KeyT", False)
    assert "KeyT" not in web_game.FLIGHT_KEYS  # pressing it does not take the drone off the autopilot
    watched = web_game.WebGame(seed=5, demo=True, faster=True)
    assert watched.game.faster and json.loads(watched.frame(1))["hud"][0] == "AUTOPILOT: flies the easy way, in a hurry"
    # Both lists of keys say so, in the delivery game and in the race. And the page passes the key on.
    for lines in (play_manual.HELP, play_manual.RACE_HELP, web_game.HELP, web_game.RACE_HELP):
        assert any("T faster mode" in line for line in lines)
    assert play_manual.HELP == web_game.HELP and play_manual.RACE_HELP == web_game.RACE_HELP
    script = open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "play", "play.js"), encoding="utf-8").read()
    assert '"KeyT"' in script
    links = open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "play", "index.html"), encoding="utf-8").read()
    assert 'href="?demo=1&amp;faster=1"' in links and 'href="?race=1&amp;demo=1&amp;faster=1"' in links


def test_the_window_starts_in_the_faster_mode_from_the_command_line():
    scores = {}
    for words in ([], ["--faster"]):
        done = subprocess.run(
            [sys.executable, "play_manual.py", "--demo", "--seed", "105", "--max-frames", "2700", *words],
            capture_output=True, text=True, env={**os.environ, "SDL_VIDEODRIVER": "dummy"},
        )  # fmt: skip
        assert done.returncode == 0, done.stderr
        scores[bool(words)] = int(done.stdout.split("deliveries ")[1].split(",")[0])
    assert scores[True] > scores[False] >= 2  # forty-five seconds of course 105: one more pad, in a hurry
    said = subprocess.run([sys.executable, "play_manual.py", "--help"], capture_output=True, text=True).stdout
    assert "--faster" in said and "--hurry" not in said
