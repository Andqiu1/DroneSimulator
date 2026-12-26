"""The flight controller, the working day, the planner's map and the sensors-only finder at their limits.

A reviewer planted small bugs in those files, one at a time, and no test noticed. Each test here fails with one
of them in: a limit taken away, a battery level changed, a patience that never runs out, and so on.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from controllers import FlightController, Navigator
from controllers.navigator import Rounds
from controllers.wayfinder import Senses, Wayfinder
from env import DroneEnv, EnvConfig
from env.airframe import Airframe
from env.camera import Camera
from env.pathfinder import Map
from env.perception_mapper import Mapper
from env.rotations import quat_from_euler, rotate
from env.sensors import HEAD, SensorNoise, SensorReadings
from env.world import World

G = 9.81
DT = 0.02
AIRFRAME = Airframe()
LENS = AIRFRAME.from_com(*AIRFRAME.camera_pos)
TILT = AIRFRAME.camera_tilt
BODY = AIRFRAME.radius
DROP = 0.064  # m: how far the feet hang below the middle of the drone
STILL = dict(
    position=(2.0, 3.0, 1.5), target=(2.0, 3.0, 1.5), velocity=(0.0, 0.0, 0.0),
    omega=(0.0, 0.0, 0.0), euler=(0.0, 0.0, 0.0),
)  # fmt: skip


# ---------------------------------------------------------------- the flight controller
def level_readings(**changes) -> SensorReadings:
    """A drone hovering level and still, facing +x, exactly on its waypoint."""
    still = SensorReadings(
        quat=(1.0, 0.0, 0.0, 0.0), gyro=(0.0, 0.0, 0.0), accel=(0.0, 0.0, G), velocity=(0.0, 0.0, 0.0),
        to_waypoint=(0.0, 0.0, 0.0), motors=(0.5, 0.5, 0.5, 0.5), battery=1.0, voltage=16.8, camera=None,
    )  # fmt: skip
    return replace(still, **changes)


def listening_controller():
    """A controller, and a list of the attitudes it asks for (the layer below still gets them)."""
    controller = FlightController.for_drone(DroneEnv().dyn)
    asked = []
    inner = controller.fly_attitude

    def note(s, wanted, thrust, dt, yaw_rate=0.0):
        asked.append(wanted)
        return inner(s, wanted, thrust, dt, yaw_rate)

    controller.fly_attitude = note
    return controller, asked


def lean_of(wanted) -> float:
    """How far from upright an attitude is, in degrees."""
    return math.degrees(math.acos(min(1.0, rotate(wanted, (0.0, 0.0, 1.0))[2])))


def test_what_the_velocity_integral_can_learn_is_limited():
    """A speed error that never goes away must not wind the lean up for ever."""
    controller, asked = listening_controller()
    off_a_little = level_readings(to_waypoint=(0.1, 0.0, 0.0))  # 10 cm short, and it never gets there
    for _ in range(1500):  # half a minute
        controller.hold_position(off_a_little, DT)
    controller.hold_position(level_readings(), DT)  # there at last: what is left is what was learned
    learned = G * math.tan(math.radians(lean_of(asked[-1])))
    assert 2.5 < learned <= 3.01  # it learned, but no more than 3 m/s^2 of it


def test_the_integral_does_not_charge_up_while_the_lean_is_already_flat_out():
    """Held back and asking for more than the drone can give: nothing is gained by learning."""
    controller, asked = listening_controller()
    far = level_readings(to_waypoint=(10.0, 0.0, 0.0))  # a long way off, and not moving at all
    for _ in range(250):  # five seconds: well past the point where it counts as held back
        controller.hold_position(far, DT)
    assert lean_of(asked[-1]) == pytest.approx(30.0, abs=0.5)
    controller.hold_position(level_readings(), DT)
    assert lean_of(asked[-1]) < 1.0  # no wound-up correction is left behind


def test_it_never_leans_against_more_than_a_strong_wind():
    """A wild accelerometer reading (a knock) must not be answered with everything it has."""
    controller, asked = listening_controller()
    controller.gains.vel_lead = 0.0  # leave out the braking look-ahead, which also reads the accelerometer
    shoved = level_readings(accel=(6.0, 0.0, G))  # 6 m/s^2 of push from the air
    for _ in range(100):
        controller.hold_position(shoved, DT)
    against = G * math.tan(math.radians(lean_of(asked[-1])))
    assert against == pytest.approx(3.0, abs=0.05)


def test_it_turns_the_short_way_round_past_due_west():
    """Heading 170 degrees and wanted -170: that is 20 degrees to the left, not 340 to the right."""
    # (fly_tilt, sticks centred: it holds level and turns to the heading it has been given)
    env = DroneEnv(EnvConfig(noise=SensorNoise.none(), num_obstacles=0))
    env.reset(seed=0, options=dict(STILL, euler=(0.0, 0.0, math.radians(170.0))))
    controller = FlightController.for_drone(env.dyn)
    controller.yaw_target = math.radians(-170.0)
    headings = []
    for _ in range(int(2.0 / env.dt)):
        env.step(np.array(controller.fly_tilt(env.readings, 0.0, 0.0, 0.0, 0.0, env.dt), dtype=np.float32))
        headings.append(math.degrees(env.readings.euler[2]))
    assert min(abs(h) for h in headings) > 160.0  # it never swung round through east
    assert headings[-1] == pytest.approx(-170.0, abs=5.0)


def test_full_forward_and_full_sideways_together_lean_no_further_than_the_limit():
    controller, asked = listening_controller()
    controller.fly_velocity(level_readings(), (5.0, 5.0, 0.0), DT)
    assert lean_of(asked[-1]) == pytest.approx(30.0, abs=0.1)


# ---------------------------------------------------------------- the working day
def at_work(position=(3.0, 3.0, 1.5)):
    """A drone about its rounds. The tests set the gauge and the switches in its feet by hand."""
    env = DroneEnv(EnvConfig(landing=True, num_obstacles=0, noise=SensorNoise.none()))
    env.reset(seed=0, options=dict(STILL, position=position, target=position, obstacles=[]))
    rounds = Rounds(env, Navigator(env), station=(position[0], position[1]))
    return env, rounds


def later(env, seconds):
    env.steps += int(round(seconds / env.dt))


def test_a_working_day_goes_to_charge_at_thirty_per_cent():
    env, rounds = at_work()
    env.readings.battery = 0.32
    assert rounds.update() == "working"
    env.readings.battery = 0.28
    assert rounds.update() == "returning"


def brought_down_on_the_station():
    """Battery low right over the station: two updates and it is landing."""
    env = DroneEnv(EnvConfig(landing=True, num_obstacles=0, noise=SensorNoise.none()))
    rest = env.dyn.rest_height
    above = (3.0, 3.0, rest + 0.6)
    env.reset(seed=0, options=dict(STILL, position=above, target=above, obstacles=[]))
    rounds = Rounds(env, Navigator(env), station=(3.0, 3.0))
    env.readings.battery = 0.2
    assert rounds.update() == "returning"
    assert rounds.update() == "landing"
    return env, rounds


def test_it_stays_on_the_station_until_the_battery_is_full():
    env, rounds = brought_down_on_the_station()
    rounds.update()
    assert rounds.approach.told
    env.readings.feet = 4
    assert rounds.update() == "charging"
    for charge in (0.5, 0.91, 0.98):
        env.readings.battery = charge
        assert rounds.update() == "charging", charge
    env.readings.battery = 1.0
    assert rounds.update() == "working"
    assert rounds.charges == 1


def test_a_landing_that_never_reaches_the_charger_is_tried_again():
    env, rounds = brought_down_on_the_station()
    later(env, 10.0)
    assert rounds.update() == "landing"  # still giving it a chance
    later(env, 6.0)
    assert rounds.update() == "returning"  # it gives up on that one...
    assert env.landing_spot is None
    assert rounds.update() == "landing"  # ...and has another go
    assert rounds.stops[-1]["tries"] == 2


def test_an_explorer_gives_up_waiting_to_see_into_space_it_never_looks_at():
    """A drone that does not turn towards its path would otherwise wait at the edge of the seen for good."""
    env = DroneEnv(EnvConfig(noise=SensorNoise.none(), num_obstacles=0))
    env.reset(seed=0, options=dict(STILL, position=(5.0, 3.0, 1.5), target=(5.0, 3.0, 1.5), obstacles=[]))
    navigator = Navigator(env, mapper=Mapper(env))
    navigator.go_to((1.0, 3.0, 1.5))  # straight behind it
    for _ in range(int(1.0 / env.dt)):
        env.steps += 1
        navigator.update()
    assert navigator.waited == 0  # it is patient for a while
    for _ in range(int(3.0 / env.dt)):
        env.steps += 1
        navigator.update()
    assert navigator.waited >= 1  # and then it goes another way


# ---------------------------------------------------------------- the planner's map
def test_the_path_respects_a_wall_that_blocks_only_part_of_the_way():
    """Even a blockage one cube thick, lying across the path, means planning again."""
    env = DroneEnv(EnvConfig(num_obstacles=0, noise=SensorNoise.none()))
    env.reset(seed=0, options=dict(STILL, position=(1.0, 3.0, 2.0), target=(7.0, 3.0, 2.0), obstacles=[]))
    course = Map(env.world.size)
    navigator = Navigator(env, course=course)
    assert navigator.go_to((7.0, 3.0, 2.0)) and not navigator.blocked_ahead()
    i, j, k = course.cell_of((4.1, 3.0, 2.0))
    course.blocked[i + 1, j - 1 : j + 4, k - 1 : k + 4] = True  # a sheet one cube thick across the path
    assert navigator.blocked_ahead()


def test_after_seeing_something_new_the_planner_reckons_its_costs_afresh():
    """Costs worked out before a box was seen would let paths run right up against it."""
    box = (4.0, 2.5, 0.0, 4.5, 3.5, 2.0)
    env = DroneEnv(EnvConfig(noise=SensorNoise.none()))
    env.reset(seed=0, options=dict(STILL, obstacles=[box]))
    mapper = Mapper(env)
    course = mapper.course
    start, goal = (2.0, 3.0, 1.5), (7.0, 3.0, 1.5)
    course.find_path(start, goal)  # plans in the empty room, and so works out what each cube costs
    mapper.look(env.readings)
    env.step(np.array(FlightController.for_drone(env.dyn).hold_position(env.readings, env.dt), dtype=np.float32))
    for _ in range(12):  # enough further pictures for the box to be believed
        mapper.look(env.readings)
        env.step(np.array(FlightController.for_drone(env.dyn).hold_position(env.readings, env.dt), dtype=np.float32))
    assert mapper.solid.any()
    planned = course.find_path(start, goal)
    costs = list(course._costs())
    course._cost = None  # what a planner starting from this map would reckon
    assert costs == course._costs()
    assert planned == course.find_path(start, goal)


# ---------------------------------------------------------------- the sensors-only finder
class Sensed:
    """A Wayfinder fed one made-up set of instrument readings at a time (no camera)."""

    def __init__(self):
        self.finder = Wayfinder(Camera(), LENS, TILT, drop=DROP, reach=BODY)

    def tick(self, goal, below, above=3.0, feet=0, velocity=(0.0, 0.0, 0.0), dt=0.1):
        size = math.sqrt(sum(c * c for c in goal))
        senses = Senses(
            quat=quat_from_euler(0.0, 0.0, 0.0), velocity=velocity, camera=None, below=below, above=above,
            feet=feet, goal=tuple(c / size for c in goal),
        )  # fmt: skip
        return self.finder.step(senses, dt)


DOWN = (0.0, 0.0, -1.0)  # the pad is straight below


def landed_on_something_over_the_pad() -> Sensed:
    """It comes down, stands, and the pad is still straight below. Then it has climbed well clear again."""
    drone = Sensed()
    assert drone.tick(DOWN, below=1.0).doing == "landing"
    for _ in range(12):
        drone.tick(DOWN, below=0.0, feet=4)
    assert drone.finder.under
    return drone


def climb_to(drone, height):
    """Move it (by its own dead reckoning) to this height above where it first stood."""
    rise = height - float(drone.finder.position[2])
    return drone.tick(DOWN, below=2.0, velocity=(0.0, 0.0, rise / 0.1))


def test_it_does_not_come_down_again_until_it_is_well_below_what_it_landed_on():
    """What it stood on is at feet height 0 - DROP. Just above that is no place to start landing."""
    drone = landed_on_something_over_the_pad()
    assert climb_to(drone, 1.0).doing != "landing"
    assert climb_to(drone, 0.1).doing != "landing"  # feet just above that surface
    assert climb_to(drone, -0.4).doing == "landing"  # well under it: now it may


def test_after_a_minute_it_forgets_that_the_pad_was_underneath():
    drone = landed_on_something_over_the_pad()
    assert climb_to(drone, 1.0).doing != "landing"
    drone.tick(DOWN, below=2.0, dt=50.0)
    assert drone.finder.under
    assert drone.tick(DOWN, below=2.0, dt=11.0).doing == "landing"
    assert not drone.finder.under


def test_it_only_comes_down_once_it_is_nearly_straight_above_the_pad():
    height = 0.5 + DROP

    def approaching(off):
        return Sensed().tick((off, 0.0, -height), below=0.5)

    over = approaching(0.1)
    assert over.land and over.velocity[2] < -0.5
    beside = approaching(0.38)  # well off the middle: line up first
    assert not beside.land and beside.velocity[2] == 0.0


def test_it_keeps_air_over_its_head():
    """Taking off in a low room it stops climbing with room to spare under the ceiling."""
    world = World((8.0, 6.0, 1.5))
    camera = Camera()
    finder = Wayfinder(camera, LENS, TILT, drop=DROP, reach=BODY)
    p, v = np.array([2.0, 3.0, DROP]), np.zeros(3)
    pad = np.array([6.0, 3.0, 0.0])
    air = []
    for _ in range(90):  # three seconds of a drone with no weight, going exactly where it is told
        quat = quat_from_euler(0.0, 0.0, 0.0)
        lens = p + np.asarray(rotate(quat, LENS))
        above = world.size[2] - (p[2] + HEAD)
        toward = (pad - p) / np.linalg.norm(pad - p)
        senses = Senses(
            quat=quat, velocity=tuple(v), camera=camera.render(world, lens, Camera.basis(quat, TILT), tuple(pad)),
            below=p[2] - DROP, above=above, feet=4 if p[2] - DROP < 0.004 else 0, goal=tuple(toward),
        )  # fmt: skip
        steer = finder.step(senses, 1 / 30)
        v = np.asarray(steer.velocity, dtype=float)
        p = p + v / 30
        p[2] = max(p[2], DROP)
        air.append(world.size[2] - (p[2] + HEAD))
    assert max(world.size[2] - HEAD - a for a in air) > 0.5  # it did take off
    assert min(air) > 0.6  # the 45 cm it keeps, and the margin it stops climbing with on top
