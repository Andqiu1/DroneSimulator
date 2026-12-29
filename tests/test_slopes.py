"""On a path that slopes, the autopilot climbs and comes down in step with getting along, and so stays on it."""

import math

import pytest

from controllers import PathFollower
from env import terrain
from evaluate import clearance
from game import EASY, FLYING, Controls, Game


def put_on(monkeypatch, game: Game, path) -> None:
    """The drone hangs still at the start of this path, and is to follow it. It may not ask for another."""
    pilot, d, k = game.autopilot, game.env.dyn, game.scale
    d.x, d.y, d.z = path[0]
    d.vx = d.vy = d.vz = 0.0
    game._forget()
    pilot.follower = PathFollower(path, lookahead=pilot.LOOKAHEAD * k, corner=0.5 * k, arrive=pilot.arrive)
    pilot._planned_for, pilot._lifting = pilot._wanted(), False
    monkeypatch.setattr(pilot, "plan", lambda **how: pytest.fail(f"it strayed so far that it planned again, at {d.time:.1f} s"))


def on_a_path(monkeypatch, room: str, rise: float, faster: bool = False, from_a_hover: bool = True, along: float = 5.0):
    """An empty room, and a path in it that rises ``rise`` over ``along`` metres (life size) and then goes on level."""
    game = Game(3, 0, True, EASY, 3, "scatter", None, room=room, faster=faster)
    game.env.use_camera(False)
    for _ in range(90):
        game.update(Controls(up=1.0))
    k, world = game.scale, game.env.world
    x, y, middle = 1.5 * k, 0.5 * world.depth, 0.5 * world.height
    low, high = middle - 0.5 * rise * k, middle + 0.5 * rise * k
    path = [(x, y, low), (x + along * k, y, high), (x + (along + 1.0) * k, y, high)]
    if not from_a_hover:  # a level stretch first: it comes to the slope at its cruising speed
        path.insert(0, (x - 0.8 * k, y, low))
    put_on(monkeypatch, game, path)
    return game, (path[-3], path[-2])


def fly_it(game: Game, slope) -> tuple[float, float, float]:
    """Fly to the end of the path: how far below the slope the drone got, how far above, and how long it took."""
    a, b = slope
    pilot, d = game.autopilot, game.env.dyn
    below = above = 0.0
    for tick in range(20 * 60):
        game.update(pilot.controls())
        assert game.state == FLYING
        gone = (d.x - a[0]) / (b[0] - a[0])
        if 0.0 <= gone <= 1.0:
            off = d.z - (a[2] + gone * (b[2] - a[2]))
            below, above = max(below, -off), max(above, off)
        if pilot.follower.arrived:
            return below, above, tick / 60
    raise AssertionError("it never got to the end of its path")


@pytest.mark.parametrize("faster", [False, True])
@pytest.mark.parametrize("from_a_hover", [True, False])
@pytest.mark.parametrize("rise", [-2.0, -1.0, 1.0, 2.0])
@pytest.mark.parametrize("room", ["huge", "small"])
def test_it_stays_on_a_path_that_slopes(monkeypatch, room, rise, from_a_hover, faster):
    """It used to be level with its carrot long before it got there: 1.2 m below its path in the huge room, or above it."""
    game, slope = on_a_path(monkeypatch, room, rise, faster, from_a_hover)
    below, above, _ = fly_it(game, slope)
    ahead, behind = (below, above) if rise < 0.0 else (above, below)  # (ahead of the slope: lower than it on the way down)
    assert ahead < 0.11 * game.scale and behind < 0.24 * game.scale, (below, above)


@pytest.mark.parametrize("rise", [-2.4, 2.4])
def test_where_the_path_is_steeper_than_it_can_climb_it_gets_along_slower(monkeypatch, rise):
    """More than one up for every one along: at the speed it cruises at it could not keep up."""
    game, slope = on_a_path(monkeypatch, "huge", rise, along=2.0)
    below, above, seconds = fly_it(game, slope)
    ahead, behind = (below, above) if rise < 0.0 else (above, below)
    assert ahead < 0.1 and behind < 0.8 and seconds > abs(rise) * game.scale / game.climb_rate, (below, above, seconds)


def test_the_climb_key_goes_with_how_fast_it_gets_along():
    game = Game(3, 0, True, EASY, 3, "scatter", None, room="huge")
    pilot, here = game.autopilot, (10.0, 10.0, 10.0)
    assert game.climb_rate == pytest.approx(3.0) and game.easy_speed == pytest.approx(6.0) and game.scale == pytest.approx(4.0)

    def asked(carrot, velocity, up, forward=0.8, speed=None):
        c = Controls(forward=forward, up=up, speed=speed, auto=True)
        pilot._in_step(c, carrot, here, velocity)
        return c

    down = (14.0, 10.0, 8.0)  # 4 m along and 2 m down: one in two
    assert asked(down, (4.8, 0.0, 0.0), -1.0).up == pytest.approx(-0.5 * 4.8 / 3.0)
    assert asked(down, (2.4, 0.0, -1.0), -1.0).up == pytest.approx(-0.5 * 2.4 / 3.0)
    assert asked(down, (2.4, 3.0, 0.0), -1.0).up == pytest.approx(-0.5 * 2.4 / 3.0)  # (flying across is not getting along)
    # Not getting along yet, or still going the other way: it keeps its height.
    assert asked(down, (0.0, 0.0, 0.0), -1.0).up == 0.0 and asked(down, (-3.0, 0.0, -2.0), -1.0).up == 0.0
    assert asked(down, (4.8, 0.0, 0.0), -0.1).up == -0.1  # it never makes it more than was asked
    up = (14.0, 10.0, 12.0)
    assert asked(up, (4.8, 0.0, 0.0), 1.0).up == pytest.approx(0.5 * 4.8 / 3.0) and asked(up, (0.0, 0.0, 0.0), 1.0).up == 0.0
    # Straight above or below: the full rate, whatever it is doing.
    assert asked((10.9, 10.0, 6.0), (0.0, 0.0, 0.0), -1.0).up == -1.0 and asked((10.0, 10.9, 14.0), (0.0, 0.0, 0.0), 1.0).up == 1.0
    # As steep as it is far, at 4.8 m/s, would take climbing at 4.8 m/s: it flies at 3 m/s along, and as much down.
    steep = asked((14.0, 10.0, 6.0), (3.0, 0.0, 0.0), -1.0)
    assert steep.forward == pytest.approx(0.8 * 3.0 / 4.8) and steep.up == pytest.approx(-1.0)
    assert asked(down, (4.8, 0.0, 0.0), -1.0).forward == 0.8  # (one in two it can keep up with)
    # In a hurry the speed has been worked out already.
    assert asked((14.0, 10.0, 6.0), (3.0, 0.0, 0.0), -1.0, speed=7.0).forward == 0.8


@pytest.mark.parametrize("seed, path", [
    (110, [(28.5, 32.5, 7.5), (19.5, 37.5, 7.5), (15.5, 45.5, 6.5), (8.5, 47.5, 3.5), (7.5, 47.5, 1.5)]),
    (128, [(28.5, 34.5, 3.5), (36.5, 54.5, 6.5), (42.5, 55.5, 4.5), (42.5, 55.5, 1.5)]),
])  # fmt: skip
def test_the_two_places_where_it_used_to_pass_too_near(monkeypatch, seed, path):
    """Coming down past an obstacle it got a metre below its path, twice running, and passed at half a metre and less."""
    game = Game(seed, 4, True, EASY, 3, "any", None, room="huge", kinds=terrain.ALL_STYLES)
    game.env.use_camera(False)
    for _ in range(90):
        game.update(Controls(up=1.0))
    put_on(monkeypatch, game, path)
    pilot, nearest, furthest = game.autopilot, math.inf, 0.0
    for tick in range(25 * 60):
        game.update(pilot.controls())
        assert game.state == FLYING
        nearest, furthest = min(nearest, clearance(game.env)), max(furthest, pilot.follower.off_path)
        if math.dist(game.position(aware=True), path[-1]) < 1.5:
            break
    else:
        pytest.fail("it never got there")
    assert nearest > 1.4 and furthest < 0.75, (nearest, furthest)  # (the path keeps a metre and a half from things)
