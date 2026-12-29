"""Sent somewhere else in mid-air (its battery is low: back to the charging station), the autopilot stops before it turns."""

import math

import pytest

from controllers import PathFollower
from env import terrain
from evaluate import clearance
from game import AWARE, CRASHED, EASY, FLYING, GAME_OVER, LANDED, OWN_MAP, Controls, Game


def a_game(seed: int, faster: bool = False, room: str = "huge", knows: str = AWARE) -> Game:
    game = Game(seed, 4, True, EASY, 3, "any", None, knows=knows, room=room, kinds=terrain.ALL_STYLES, faster=faster)
    if knows == AWARE:
        game.env.use_camera(False)
    return game


def speed_of(game: Game) -> float:
    return math.hypot(game.env.dyn.vx, game.env.dyn.vy, game.env.dyn.vz)


def fly_until(game: Game, seconds: float, charge: float = 1.0) -> None:
    """The autopilot flies on, on a battery that stays as it is."""
    while game.env.steps * game.env.dt < seconds - 1e-9:
        game.env.dyn.charge = charge
        game.update(game.autopilot.controls())
        assert game.state not in (CRASHED, GAME_OVER), game.lost_to or game.env.crash


# Each of these flew a drone into an obstacle, or past one at 36 cm, when the path was planned at full speed.
@pytest.mark.parametrize("seed, faster, sent", [(403, True, [3.72]), (431, False, [3.24, 8.6]), (422, False, [5.48, 10.24, 13.92])])
def test_sent_somewhere_else_in_mid_air_it_stops_and_then_turns(seed, faster, sent):
    game = a_game(seed, faster)
    pilot, charge = game.autopilot, 1.0
    for k, when in enumerate(sent):
        fly_until(game, when, charge)
        assert game.state == FLYING and not pilot.landing
        had, cruise, going = pilot.follower, pilot.cruise(pilot.follower), speed_of(game)
        charge = 0.28 if k % 2 == 0 else 1.0  # flat: go and charge. Full again: back to the pad
        # It lets go of the keys, and keeps the path it has, until it has all but stopped.
        waited, began = 0, None
        nearest, widest = math.inf, 0.0
        for tick in range(4 * 60):
            game.env.dyn.charge = charge
            c = pilot.controls()
            if pilot.stopping:
                assert (c.forward, c.right, c.up, c.turn, c.speed) == (0.0, 0.0, 0.0, 0.0, None)
                assert pilot.follower is had and pilot.unhurried == "wants another path"
                waited += 1
            elif began is None and pilot.follower is not had:
                began = speed_of(game)
            game.update(c)
            assert game.state not in (CRASHED, GAME_OVER), (when, game.lost_to or game.env.crash)
            if game.state == FLYING and not pilot.landing:
                nearest = min(nearest, clearance(game.env))
                widest = max(widest, pilot.follower.off_path if began is not None else 0.0)
        assert pilot.to_charger is (charge < 0.5) and pilot.path[-1][:2] == pytest.approx(pilot.goal)
        assert going > pilot.TURN_AT * cruise and 5 <= waited <= 100  # (it did have to stop, and not for long)
        assert began < pilot.TURN_AT * cruise + 0.3
        assert widest < 1.6 and nearest > 0.8, (when, widest, nearest)  # the path keeps a metre and a half from things


def test_a_path_from_a_standstill_is_not_cut_short_at_its_first_corner():
    """A drone that hangs still a metre from a corner has no speed to carry it there: it would fly straight across."""
    path = [(0.0, 0.0, 5.0), (1.6, 0.0, 5.0), (1.6, 10.0, 5.0), (12.0, 10.0, 5.0)]
    usual = PathFollower(path, lookahead=4.8, corner=2.0)
    assert usual.update((0.0, 0.0, 5.0)) == pytest.approx((1.6, 3.2, 5.0))  # near enough to the corner already: round it
    still = PathFollower(path, lookahead=4.8, corner=2.0, first_corner=0.8)
    assert still.update((0.0, 0.0, 5.0)) == pytest.approx((1.6, 0.0, 5.0))  # to the corner...
    assert still.update((0.7, 0.0, 5.0)) == pytest.approx((1.6, 0.0, 5.0))
    assert still.update((0.9, 0.0, 5.0)) == pytest.approx((1.6, 4.1, 5.0))  # ...and round it from half the way there
    for f in (usual, still):  # the next corner, 11.6 m along, is as any other: the carrot waits there until the drone is 2 m off
        for y in range(1, 8):
            f.update((1.6, float(y), 5.0))
        assert f.update((1.6, 7.9, 5.0)) == pytest.approx((1.6, 10.0, 5.0))
        assert f.update((1.6, 8.1, 5.0)) == pytest.approx((4.5, 10.0, 5.0))


def test_only_a_path_planned_from_a_stop_has_a_nearer_first_corner():
    game = a_game(403)
    pilot = game.autopilot
    fly_until(game, 3.0)
    assert pilot.follower.first_corner == pilot.follower.corner == 2.0  # (planned as it took off, on its way up)
    pilot.plan()
    assert pilot.follower.first_corner == 2.0
    pilot.plan(from_a_stop=True)
    first = math.dist(*pilot.path[:2])
    assert len(pilot.path) > 2 and pilot.follower.first_corner == pytest.approx(min(2.0, 0.5 * first))


def test_a_take_off_is_not_broken_off():
    """Low on battery as it leaves the pad, it is going straight up: it goes on doing that, and plans from up there."""
    game = a_game(101)
    pilot = game.autopilot
    for _ in range(240):
        game.update(pilot.controls())
        if game.state == FLYING:
            break
    assert game.state == FLYING and pilot._lifting
    game.env.dyn.charge = 0.28
    while pilot._lifting:
        c = pilot.controls()
        assert not pilot.stopping and (c.up == 1.0 or not pilot._lifting)
        game.update(c)
    assert pilot.to_charger and pilot.path[-1][:2] == pytest.approx(game.charger)


def test_with_a_person_at_the_keys_the_path_changes_at_once(monkeypatch):
    """The yellow line is only a drawing then: nobody is going to turn onto it, and nothing is read off the simulator."""
    game = a_game(101)
    pilot = game.autopilot
    for _ in range(60):
        game.update(Controls(up=1.0))
        pilot.refresh()
    for _ in range(60):
        game.update(Controls(forward=1.0))
        pilot.refresh()
    assert speed_of(game) > 3.0
    monkeypatch.setattr(type(game.env), "exact_readings", lambda self: pytest.fail("a pilot flies on the instruments"))
    game.env.dyn.charge = 0.28
    game.update(Controls(forward=1.0))
    game.update(Controls(forward=1.0))
    pilot.refresh()
    assert not pilot.stopping and pilot.to_charger and pilot.path[-1][:2] == pytest.approx(game.charger)


@pytest.mark.parametrize("room", ["small", "big"])
def test_in_the_smaller_rooms_too(room):
    game = a_game(301, room=room)
    pilot = game.autopilot
    for _ in range(60 * 20):  # until it is well on its way
        game.update(pilot.controls())
        if game.state == FLYING and not pilot.landing and not pilot._lifting and speed_of(game) > 1.5:
            break
    had, waited = pilot.follower, 0
    game.env.dyn.charge = 0.28
    for _ in range(60 * 20):
        c = pilot.controls()
        waited += pilot.stopping
        game.update(c)
        assert game.state not in (CRASHED, GAME_OVER)
        if game.state == LANDED and game.env.on_charger:
            break
    assert pilot.follower is not had and game.env.on_charger and 5 <= waited <= 60


def test_on_its_own_map_it_stops_first_as_well():
    """And goes by its own instruments to know when it has."""
    game = a_game(1, room="big", knows=OWN_MAP)
    pilot = game.autopilot
    for _ in range(60 * 20):
        game.update(pilot.controls())
        if game.state == FLYING and not pilot.landing and not pilot._lifting and speed_of(game) > 1.0:
            break
    had = pilot.follower
    game.env.dyn.charge = 0.28
    waited = 0
    for _ in range(120):
        c = pilot.controls()
        if pilot.stopping:
            waited += 1
            assert (c.forward, c.right, c.up, c.turn) == (0.0, 0.0, 0.0, 0.0) and pilot.follower is had
        elif waited:
            break
        game.update(c)
    assert pilot.to_charger and 3 <= waited <= 90
    assert math.hypot(*game.env.readings.velocity) <= pilot.TURN_AT * pilot.cruise(had) + 1e-6
