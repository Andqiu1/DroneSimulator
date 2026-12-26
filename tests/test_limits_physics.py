"""The room, the physics, the sensors and the camera at their limits.

A reviewer planted small bugs in those files, one at a time, and no test noticed. Each test here fails with one
of them in: the ceiling left out of the walls, motors that run on a flat battery, a floor that pulls, and so on.
"""

import math

import numpy as np
import pytest

from env import DroneEnv, EnvConfig
from env.camera import Camera
from env.dynamics import GRAVITY, AeroParams, DroneDynamics, MotorParams
from env.rotations import quat_from_euler, rotate
from env.sensors import SensorNoise, SensorSuite
from env.world import World

NO_AIR = AeroParams(cd_area=(0.0, 0.0, 0.0), rotor_drag=0.0, angular_damping=(0.0, 0.0, 0.0),
                    angular_damping_quadratic=(0.0, 0.0, 0.0), ground_effect=False)
START = (4.0, 3.0, 2.0)
OFF = (0.0, 0.0, 0.0, 0.0)
FAR_AWAY = (4.0, 3.0, 3.9)
DT = 1 / 60


def read_once(dyn, suite, world, rng):
    return suite.read(dyn, world, FAR_AWAY, DT, rng)


# ---------------------------------------------------------------- the room
def test_the_ceiling_is_a_wall_too():
    """Only the walls and floor used to be checked."""
    world = World((8.0, 6.0, 4.0))
    assert world.collision(np.array([[4.0, 3.0, 3.9]])) is None
    assert world.collision(np.array([[4.0, 3.0, 4.1]])) == "boundary"
    assert world.collision(np.array([[4.0, 3.0, 3.9], [4.0, 3.0, 4.01]])) == "boundary"  # one point is enough


def test_something_is_near_when_the_ceiling_is():
    world = World((8.0, 6.0, 4.0))
    assert not world.anything_within(4.0, 3.0, 2.0, 0.2)
    assert world.anything_within(4.0, 3.0, 3.9, 0.2)


def test_flying_straight_up_ends_in_a_crash_against_the_ceiling():
    env = DroneEnv(EnvConfig(num_obstacles=0))
    env.reset(seed=0, options=dict(position=(4.0, 3.0, 3.0), target=(4.0, 3.0, 3.0), euler=(0.0, 0.0, 0.0),
                                   velocity=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0)))
    for _ in range(120):
        _, _, terminated, _, _ = env.step(np.ones(4, dtype=np.float32))
        if terminated:
            break
    assert terminated and env.crash == "boundary"
    assert env.dyn.z < env.world.height  # it was the ceiling that stopped it, not something hit later


# ---------------------------------------------------------------- physics
def test_on_a_flat_battery_the_motors_are_told_nothing_and_wind_down():
    dyn = DroneDynamics()
    dyn.reset(START, rotor_speed=(0.8,) * 4, charge=0.0)
    for _ in range(60):
        dyn.step((1.0, 1.0, 1.0, 1.0), 1 / 240)
    assert dyn.cmd == [0.0, 0.0, 0.0, 0.0]
    assert all(n < 0.8 * math.exp(-0.25 / dyn.motor.tau_spool_down) + 1e-9 for n in dyn.n)


def test_ground_effect_never_adds_more_than_thirty_percent():
    dyn = DroneDynamics()
    dyn.reset(START)
    high = dyn.thrust[0]
    dyn.reset((4.0, 3.0, -0.05))  # rotors right down at the floor, where the formula would give a third more
    assert dyn.thrust[0] == pytest.approx(1.3 * high, rel=1e-3)


def test_the_floor_can_push_a_foot_but_never_pull_it():
    dyn = DroneDynamics(aero=NO_AIR)
    dyn.ground_contact = True
    # Feet still 2 mm into the floor, but leaving it at 1 m/s: the damper alone would drag them back.
    dyn.reset((4.0, 3.0, dyn.rest_height), velocity=(0.0, 0.0, 1.0), rotor_speed=OFF)
    assert dyn.accel == pytest.approx((0.0, 0.0, -GRAVITY), abs=1e-9)


def total_momentum(dyn):
    """Angular momentum of body and rotors together, seen from the room."""
    rotors = dyn.motor.rotor_inertia * dyn.motor.max_rpm * 2.0 * math.pi / 60.0
    spin = sum(r.spin * n for r, n in zip(dyn.airframe.rotors, dyn.n))
    body = dyn.inertia @ np.array(dyn.omega) + np.array((0.0, 0.0, rotors * spin))
    return np.array(rotate(dyn.quat, tuple(body)))


# Motors with no thrust (and so no drag torque either): all that is left is the momentum of the spinning rotors.
BARE_MOTORS = MotorParams(max_thrust=0.0)


def test_speeding_a_rotor_up_twists_the_body_the_other_way():
    dyn = DroneDynamics(motor=BARE_MOTORS, aero=NO_AIR)
    dyn.reset((0.0, 0.0, 500.0), rotor_speed=OFF)
    for _ in range(240):
        dyn.step((0.8, 0.8, 0.0, 0.0), 1 / 240)  # motors 1 and 2 turn the same way
    assert dyn.wz < -1.0
    assert np.allclose(total_momentum(dyn), 0.0, atol=1e-4)  # what the rotors gained, the body lost


def test_spinning_rotors_make_a_tumbling_drone_precess_like_a_gyroscope():
    """Body plus rotors keep their angular momentum, which fixes the direction of the gyroscopic push."""
    dyn = DroneDynamics(motor=BARE_MOTORS, aero=NO_AIR)
    speeds = (0.8, 0.8, 0.2, 0.2)
    dyn.reset((0.0, 0.0, 500.0), omega=(3.0, -2.0, 1.5), rotor_speed=speeds)
    before = total_momentum(dyn)
    for _ in range(480):
        dyn.step(speeds, 1 / 240)
    assert np.allclose(total_momentum(dyn), before, rtol=1e-5, atol=1e-7)


def test_a_fast_spin_is_braked_much_harder_than_a_slow_one():
    """Yaw damping has a part that grows with the square of the spin."""
    dyn = DroneDynamics()
    braking = []
    for rate in (5.0, 20.0):
        dyn.reset((4.0, 3.0, 2.0), omega=(0.0, 0.0, rate), rotor_speed=OFF)
        braking.append(-dyn.alpha[2])
    assert braking[0] > 0.0
    assert braking[1] > 7.0 * braking[0]  # 4 times the spin: about 10.7 times the braking (4 if it were only linear)


def test_a_box_overhead_is_not_ground_under_the_rotors():
    plain = DroneDynamics()
    plain.reset((4.0, 3.0, 1.0))
    under_a_beam = DroneDynamics()
    under_a_beam.ground_contact = True
    under_a_beam.platforms = ((0.0, 0.0, 8.0, 6.0, 3.0),)  # its top is 2 m above the drone
    under_a_beam.reset((4.0, 3.0, 1.0))
    assert under_a_beam.thrust == pytest.approx(plain.thrust)


# ---------------------------------------------------------------- sensors
def quiet_rig(noise, position=START, **start):
    dyn = DroneDynamics()
    dyn.reset(position, **start)
    suite = SensorSuite(noise)
    suite.camera_on = False  # no pictures needed
    return dyn, suite


def test_the_accelerometer_has_a_small_offset_of_its_own():
    dyn, suite = quiet_rig(SensorNoise(0.0, 0.0, 0.0, 0.0, accel_bias=0.5, ahrs_reference_noise=0.0,
                                       flow_noise=0.0, position_noise=0.0, camera_noise=0.0, range_noise=0.0))
    rng = np.random.default_rng(0)
    offsets = []
    for _ in range(2):
        suite.reset(dyn, rng)
        true = np.array(suite.exact(dyn, World(), FAR_AWAY).accel)
        first = np.array(read_once(dyn, suite, World(), rng).accel) - true
        second = np.array(read_once(dyn, suite, World(), rng).accel) - true
        assert first == pytest.approx(second)  # it stays put for the whole episode
        offsets.append(first)
    # With this seed the two offsets are 0.33 and 1.23 m/s^2 long (both 0 without the bias).
    assert all(np.linalg.norm(o) > 0.2 for o in offsets)
    assert not np.allclose(*offsets)  # a new one each power-up


def test_the_downward_rangefinder_never_reads_less_than_nothing():
    dyn = DroneDynamics()
    dyn.ground_contact = True
    dyn.reset((4.0, 3.0, dyn.rest_height), rotor_speed=OFF)
    suite = SensorSuite(SensorNoise(range_noise=0.01))
    suite.camera_on = False
    rng = np.random.default_rng(0)
    suite.reset(dyn, rng)
    readings = [read_once(dyn, suite, World(), rng).below for _ in range(100)]
    assert min(readings) == 0.0 and max(readings) > 0.005  # noisy, but clipped at the ground


def wander(dt, seconds=5.0, runs=30):
    """Typical size of the gyro's offset after ``seconds``, read in steps of ``dt``."""
    noise = SensorNoise(0.0, 0.0, gyro_bias_walk=0.01, accel_noise=0.0, accel_bias=0.0, ahrs_reference_noise=0.0,
                        flow_noise=0.0, position_noise=0.0, camera_noise=0.0, range_noise=0.0)
    dyn, suite = quiet_rig(noise)
    world, rng, ends = World(), np.random.default_rng(0), []
    for _ in range(runs):
        suite.reset(dyn, rng)
        for _ in range(int(round(seconds / dt))):
            reading = suite.read(dyn, world, FAR_AWAY, dt, rng)
        ends.append(reading.gyro)
    return float(np.sqrt(np.mean(np.square(ends))))


def test_gyro_drift_over_a_given_time_does_not_depend_on_the_step_size():
    expected = 0.01 * math.sqrt(5.0)  # 0.0224: walk * sqrt(time)
    # Measured with these seeds: 0.0218 at 60 Hz and 0.0214 at 240 Hz. With dt in place of
    # sqrt(dt) they would be 0.0028 and 0.0014.
    for dt in (1 / 60, 1 / 240):
        assert 0.7 * expected < wander(dt) < 1.3 * expected


def test_a_foot_pressed_a_little_into_a_roof_is_standing_on_it():
    """Half over the edge, with only the feet (not the middle) over the box."""
    world = World()
    dyn = DroneDynamics()
    dyn.reset((4.0, 3.0, 1.0 + dyn.rest_height), rotor_speed=OFF)  # the legs are squashed about 2 mm
    edge = dyn.x - 0.02
    world.add_obstacle(0.0, 0.0, 0.0, edge, 6.0, 1.0)
    over = [z for x, _, z in dyn.feet_positions() if x <= edge]
    assert over and all(0.99 < z < 1.0 for z in over)
    suite = SensorSuite(SensorNoise.none())
    suite.reset(dyn, np.random.default_rng(0))
    assert suite.exact(dyn, world, FAR_AWAY).below == 0.0


# ---------------------------------------------------------------- camera
def test_out_of_range_stays_pure_black_however_grainy_the_picture():
    world = World((16.0, 12.0, 5.0))  # big enough to see farther than the camera's range
    camera = Camera()
    basis = Camera.basis(quat_from_euler(0.0, 0.0, 0.0), math.radians(30.0))
    lens = np.array((8.0, 6.0, 2.5))
    image = camera.render(world, lens, basis, None, np.random.default_rng(0), 2.0)
    distance, _ = world.raycast(lens, camera.ray_directions(basis))
    beyond = distance.reshape(32, 32) > camera.params.max_range
    assert beyond.sum() > 20
    assert not image[beyond].any()


def test_the_floor_is_a_checkerboard():
    world, camera = World(), Camera()
    half = camera.params.floor_tile  # one tile's width

    def green_at(x, y):
        lens, down = np.array((x, y, 1.0)), np.array([[0.0, 0.0, -1.0]])
        distance, kind = world.raycast(lens, down)
        return int(camera.develop(lens, down, distance, kind)[0, 1])

    x, y = 2.5 * half, 2.5 * half  # the middle of a tile
    here = green_at(x, y)
    assert abs(green_at(x + half, y) - here) > 20  # next door is the other shade
    assert abs(green_at(x, y + half) - here) > 20
    assert green_at(x + half, y + half) == here  # cornerwise is the same again
