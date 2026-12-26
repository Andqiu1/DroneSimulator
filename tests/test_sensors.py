"""Do the sensors report what real ones would?"""

import math
from dataclasses import replace

import numpy as np
import pytest

from env import DroneEnv, EnvConfig
from env.camera import Camera
from env.dynamics import GRAVITY, AeroParams, DroneDynamics
from env.rotations import cross, quat_conjugate, quat_from_euler, quat_multiply
from env.sensors import SensorNoise, SensorSuite
from env.world import FLOOR, OBSTACLE, TARGET, WALL, World

NO_AIR = AeroParams(cd_area=(0.0, 0.0, 0.0), rotor_drag=0.0, angular_damping=(0.0, 0.0, 0.0),
                    angular_damping_quadratic=(0.0, 0.0, 0.0), ground_effect=False)
START = (4.0, 3.0, 2.0)
FAR_AWAY = (4.0, 3.0, 3.9)  # a waypoint the camera cannot see (overhead)
OFF = (0.0, 0.0, 0.0, 0.0)
DT = 1 / 60


def rig(noise=None, aero=None, **start):
    dyn = DroneDynamics(aero=aero) if aero else DroneDynamics()
    dyn.reset(start.pop("position", START), **start)
    suite = SensorSuite(noise or SensorNoise.none())
    rng = np.random.default_rng(0)
    suite.reset(dyn, rng)
    return dyn, suite, World(), rng


def angle_between(q1, q2) -> float:
    """Size of the rotation (rad) that separates two attitudes."""
    w = abs(quat_multiply(quat_conjugate(q1), q2)[0])
    return 2.0 * math.acos(min(1.0, w))


# ---------------------------------------------------------------- accelerometer
def test_accelerometer_reads_one_g_upward_in_a_level_hover():
    dyn, suite, world, rng = rig()
    r = suite.read(dyn, world, FAR_AWAY, DT, rng)
    assert r.accel == pytest.approx((0.0, 0.0, GRAVITY), abs=0.01)


def test_accelerometer_reads_zero_in_free_fall():
    dyn, suite, world, rng = rig(aero=NO_AIR, rotor_speed=OFF)
    r = suite.read(dyn, world, FAR_AWAY, DT, rng)
    assert r.accel == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)


def test_accelerometer_cannot_feel_tilt_in_flight():
    """It feels thrust, not gravity, and thrust always points along the drone's own "up".

    This is why a drone cannot find level from its accelerometer alone: it
    needs the gyro and a filter (the AHRS).
    """
    dyn, suite, world, rng = rig(quat=quat_from_euler(0.5, 0.0, 0.0))
    r = suite.read(dyn, world, FAR_AWAY, DT, rng)
    assert abs(r.accel[0]) < 0.05 and abs(r.accel[1]) < 0.05
    assert r.accel[2] == pytest.approx(GRAVITY, rel=0.02)


def test_accelerometer_feels_spin_because_it_is_off_centre():
    dyn, suite, world, rng = rig(aero=NO_AIR, rotor_speed=OFF, omega=(10.0, 0.0, 0.0))
    r = suite.read(dyn, world, FAR_AWAY, DT, rng)
    arm = dyn.airframe.from_com(*dyn.airframe.imu_pos)
    expected = np.add(cross(dyn.alpha, arm), cross(dyn.omega, cross(dyn.omega, arm)))
    assert r.accel == pytest.approx(tuple(expected), abs=1e-9)
    assert r.accel[2] == pytest.approx(-(10.0**2) * arm[2], abs=0.05)  # centripetal: omega^2 * r, toward the axis
    assert abs(r.accel[2]) > 1.0


# ---------------------------------------------------------------- gyroscope
def test_perfect_gyro_reports_the_body_rates():
    dyn, suite, world, rng = rig(omega=(0.5, -1.0, 2.0))
    r = suite.read(dyn, world, FAR_AWAY, DT, rng)
    assert r.gyro == pytest.approx((0.5, -1.0, 2.0))


def test_real_gyro_has_bias_and_noise():
    noise = SensorNoise()
    dyn, suite, world, rng = rig(noise=noise)
    samples = np.array([suite.read(dyn, world, FAR_AWAY, DT, rng).gyro for _ in range(3000)])
    assert samples.std(axis=0) == pytest.approx([noise.gyro_noise] * 3, rel=0.15)
    bias = samples.mean(axis=0)
    assert np.all(np.abs(bias) < 4 * noise.gyro_bias)
    assert np.any(np.abs(bias) > 0.0005)  # the drone is perfectly still, yet the gyro says it is turning


# ---------------------------------------------------------------- AHRS
def test_ahrs_follows_a_tumbling_drone():
    dyn, suite, world, rng = rig(aero=NO_AIR, rotor_speed=OFF, position=(4.0, 3.0, 3.5), omega=(2.0, -1.5, 1.0))
    for _ in range(40):
        dyn.step(OFF, DT)
        dyn.refresh_accelerations()
        r = suite.read(dyn, world, FAR_AWAY, DT, rng)
    assert dyn.tilt > 0.5
    assert angle_between(r.quat, dyn.quat) < math.radians(1.5)  # small lag: it integrates one sample behind


def test_ahrs_keeps_up_while_the_spin_is_changing_fast():
    """Braking flips the drone from leaning forward to leaning back in a quarter of a second.

    Adding up "gyro reading x time step" overshoots while the spin is speeding
    up and undershoots while it slows down: about a degree of error after a
    hard manoeuvre, which the drone then has to drift to discover. Using the
    average of the last two readings removes it.
    """
    dyn, suite, world, rng = rig()
    hover = math.sqrt(dyn.mass * GRAVITY / (4.0 * dyn.motor.max_thrust))
    worst, fastest = 0.0, 0.0
    for step in range(90):
        nose_down = 0.12 * math.sin(2.0 * math.pi * step / 30.0)  # rock the nose down and up, twice a second
        front, rear = hover - nose_down, hover + nose_down
        dyn.step((front, rear, front, rear), DT / 2)
        dyn.step((front, rear, front, rear), DT / 2)
        dyn.refresh_accelerations()
        r = suite.read(dyn, world, FAR_AWAY, DT, rng)
        worst = max(worst, angle_between(r.quat, dyn.quat))
        fastest = max(fastest, max(abs(w) for w in dyn.omega))
    assert fastest > 0.5  # (rad/s) it really was rocking
    assert worst < math.radians(0.15)


def test_ahrs_does_not_drift_even_though_the_gyro_is_biased():
    """Integrating the biased gyro alone would be about 6 degrees off after 20 s."""
    dyn, suite, world, rng = rig(noise=SensorNoise())
    worst = 0.0
    for _ in range(20 * 60):
        r = suite.read(dyn, world, FAR_AWAY, DT, rng)
        worst = max(worst, angle_between(r.quat, dyn.quat))
    assert worst < math.radians(2.5)
    assert worst > 0.0


def test_readings_report_which_way_is_up():
    dyn, suite, world, rng = rig(quat=quat_from_euler(0.3, 0.0, 1.2))
    r = suite.read(dyn, world, FAR_AWAY, DT, rng)
    assert r.euler == pytest.approx((0.3, 0.0, 1.2), abs=1e-6)
    # Leaning right (+roll): true "up" now leans toward the drone's left (+y).
    assert r.up == pytest.approx((0.0, math.sin(0.3), math.cos(0.3)), abs=1e-6)


# ---------------------------------------------------------------- the rest
def test_velocity_position_motors_and_battery():
    dyn, suite, world, rng = rig(velocity=(1.0, -0.5, 0.25))
    r = suite.read(dyn, world, (5.0, 3.5, 2.0), DT, rng)
    assert r.velocity == pytest.approx((1.0, -0.5, 0.25))
    assert r.to_waypoint == pytest.approx((1.0, 0.5, 0.0))
    assert r.motors == pytest.approx(dyn.hover_trim())
    assert r.battery == pytest.approx(1.0)
    assert 15.5 < r.voltage < 16.8  # a 4-cell pack, sagging a little under hover load


def test_noisy_sensors_are_noisy_but_unbiased_for_velocity():
    noise = SensorNoise()
    dyn, suite, world, rng = rig(noise=noise, velocity=(1.0, 0.0, 0.0))
    samples = np.array([suite.read(dyn, world, FAR_AWAY, DT, rng).velocity for _ in range(2000)])
    assert samples.mean(axis=0) == pytest.approx((1.0, 0.0, 0.0), abs=0.01)
    assert samples.std(axis=0) == pytest.approx([noise.flow_noise] * 3, rel=0.15)


# ---------------------------------------------------------------- camera
def picture(dyn, suite, world, target=FAR_AWAY, rng=None):
    lens, basis = suite.camera_pose(dyn)
    image = suite.camera.render(world, lens, basis, target, rng, 0.0)
    return image, suite.camera.decode(image)


def test_camera_image_has_the_promised_shape():
    dyn, suite, world, rng = rig()
    image, _ = picture(dyn, suite, world)
    assert image.shape == (32, 32, 3) and image.dtype == np.uint8


def test_level_camera_sees_wall_above_and_floor_below():
    dyn, suite, world, rng = rig()
    _, (distance, kind) = picture(dyn, suite, world)
    assert (kind[0] == WALL).all()  # top row of the picture
    assert (kind[-1] == FLOOR).all()  # bottom row
    assert distance[-1].mean() < distance[0].mean()  # the floor below is closer than the far wall


def test_camera_looks_where_the_nose_points():
    """Facing east the far wall is 4 m away; turned to face north it is 3 m away."""
    east, suite, world, _ = rig()
    _, (d_east, _) = picture(east, suite, world)
    north, suite, world, _ = rig(quat=quat_from_euler(0.0, 0.0, math.pi / 2))
    _, (d_north, _) = picture(north, suite, world)
    assert d_north[0].min() < d_east[0].min() - 0.5


def test_pitching_the_nose_down_shows_more_floor():
    level, suite, world, _ = rig()
    _, (_, kind_level) = picture(level, suite, world)
    down, suite, world, _ = rig(quat=quat_from_euler(0.0, 0.4, 0.0))
    _, (_, kind_down) = picture(down, suite, world)
    assert (kind_down == FLOOR).sum() > (kind_level == FLOOR).sum() + 50


def test_obstacles_show_up_and_nearer_means_brighter():
    dyn, suite, world, _ = rig()
    world.add_obstacle(6.0, 2.5, 0.0, 6.5, 3.5, 4.0)  # a pillar 2 m ahead
    far_image, (far_distance, kind) = picture(dyn, suite, world)
    assert (kind == OBSTACLE).sum() > 30
    seen = kind == OBSTACLE
    assert far_distance[seen].min() == pytest.approx(6.0 - 4.108, abs=0.15)

    near_world = World()
    near_world.add_obstacle(5.0, 2.5, 0.0, 5.5, 3.5, 4.0)  # the same pillar 1 m ahead
    near_image, (_, near_kind) = picture(dyn, suite, near_world)
    assert near_image[near_kind == OBSTACLE].max() > far_image[seen].max()
    assert (near_kind == OBSTACLE).sum() > seen.sum()  # and it fills more of the picture


def test_camera_cannot_see_behind_itself_or_through_things():
    dyn, suite, world, _ = rig()
    world.add_obstacle(1.0, 2.5, 0.0, 1.5, 3.5, 4.0)  # behind the drone
    _, (_, kind) = picture(dyn, suite, world)
    assert (kind == OBSTACLE).sum() == 0

    target = (6.0, 3.0, 1.2)  # ahead and below: in view
    _, (_, kind) = picture(dyn, suite, world, target)
    assert (kind == TARGET).sum() >= 1
    world.add_obstacle(4.8, 2.0, 0.0, 5.2, 4.0, 4.0)  # now put a wall in the way
    _, (_, kind) = picture(dyn, suite, world, target)
    assert (kind == TARGET).sum() == 0


def test_decoding_the_picture_recovers_distance_and_surface_type():
    """A map can be rebuilt from the image alone: this is what the mapper will rely on."""
    dyn, suite, world, _ = rig(quat=quat_from_euler(0.1, 0.2, 0.7))
    world.add_obstacle(5.0, 3.5, 0.0, 5.8, 4.3, 2.5)
    lens, basis = suite.camera_pose(dyn)
    target = (5.0, 3.2, 1.5)
    image = suite.camera.render(world, lens, basis, target, None, 0.0)
    distance, kind = suite.camera.decode(image)
    true_distance, true_kind = world.raycast(np.array(lens), suite.camera.ray_directions(basis), target)
    true_distance, true_kind = true_distance.reshape(32, 32), true_kind.reshape(32, 32)
    in_range = true_distance < suite.camera.params.max_range
    assert in_range.mean() > 0.9
    assert np.abs(distance - true_distance)[in_range].max() < 0.05  # limited only by 8-bit brightness steps
    assert (kind == true_kind)[in_range].mean() > 0.99
    assert {OBSTACLE, FLOOR, WALL, TARGET} <= set(np.unique(kind).tolist())


def test_pixels_can_be_placed_back_in_the_world():
    """distance + ray direction + lens position = the 3D point each pixel is looking at."""
    dyn, suite, world, _ = rig(quat=quat_from_euler(0.0, 0.3, -0.4))
    lens, basis = suite.camera_pose(dyn)
    image = suite.camera.render(world, lens, basis, None, None, 0.0)
    distance, kind = suite.camera.decode(image)
    points = np.array(lens) + suite.camera.ray_directions(basis) * distance.reshape(-1, 1)
    floor = (kind == FLOOR).reshape(-1) & np.isfinite(distance).reshape(-1)
    assert floor.sum() > 100
    assert np.abs(points[floor, 2]).max() < 0.05  # every "floor" pixel really lands on the floor (z = 0)


def test_camera_is_slower_than_the_control_loop():
    dyn, suite, world, rng = rig()
    frames = [suite.read(dyn, world, FAR_AWAY, DT, rng).camera for _ in range(4)]
    assert frames[0] is frames[1] and frames[2] is frames[3]  # 30 pictures a second, 60 control steps
    assert frames[1] is not frames[2]


def test_camera_basis_is_tilted_down_by_the_mounting_angle():
    basis = Camera.basis((1.0, 0.0, 0.0, 0.0), math.radians(30.0))
    assert basis[0] == pytest.approx((math.cos(math.radians(30)), 0.0, -0.5))  # forward: ahead and down
    assert basis[1] == pytest.approx((0.0, -1.0, 0.0))  # right
    assert np.allclose(basis @ basis.T, np.eye(3))


# ---------------------------------------------------------------- the switches in its feet
def test_exact_readings_are_the_simulators_own_numbers():
    env = DroneEnv()
    env.reset(seed=4)
    rng = np.random.default_rng(0)
    for _ in range(40):
        env.step(np.clip(0.6 + 0.1 * rng.standard_normal(4), 0.0, 1.0))
    dyn, exact, sensed = env.dyn, env.exact_readings(), env.readings
    assert exact.quat == dyn.quat and exact.gyro == tuple(dyn.omega) and exact.velocity == tuple(dyn.velocity)
    assert exact.to_waypoint == pytest.approx(np.subtract(env.waypoint, dyn.position), abs=1e-15)
    assert exact.motors == sensed.motors and exact.battery == sensed.battery and exact.feet == sensed.feet
    assert exact.camera is sensed.camera  # the picture is the camera's own: there is no exact twin of that
    # The real instruments are near these numbers, and not on them.
    assert 0.0 < math.dist(exact.gyro, sensed.gyro) < 0.1
    assert 0.0 < math.dist(exact.velocity, sensed.velocity) < 0.3
    assert 0.0 < math.dist(exact.to_waypoint, sensed.to_waypoint) < 0.1
    assert 0.0 < math.dist(exact.accel, sensed.accel) < 1.0


def test_an_exact_accelerometer_reads_one_g_straight_up_in_a_steady_hover():
    env = DroneEnv(EnvConfig(noise=SensorNoise.none()))
    env.reset(seed=1, options={"position": (4.0, 3.0, 2.0), "velocity": (0, 0, 0), "omega": (0, 0, 0), "euler": (0, 0, 0)})
    trim = np.array(env.dyn.hover_trim())
    for _ in range(30):
        env.step(trim)
    exact = env.exact_readings()
    assert exact.accel == pytest.approx((0.0, 0.0, 9.81), abs=0.15)
    assert exact.accel == pytest.approx(env.readings.accel, abs=1e-9)  # with perfect sensors the two are the same thing


def test_asking_for_exact_readings_changes_nothing_about_the_flight():
    flown = []
    for ask in (False, True):
        env = DroneEnv()
        env.reset(seed=9)
        rng = np.random.default_rng(1)
        for _ in range(120):
            if ask:
                env.exact_readings()
            env.step(np.clip(0.6 + 0.1 * rng.standard_normal(4), 0.0, 1.0))
        flown.append((env.dyn.position, env.dyn.quat, env.readings.gyro, env.readings.to_waypoint))
    assert flown[0] == flown[1]


def test_the_feet_switches_count_the_feet_on_the_floor():
    dyn, suite, world, rng = rig()
    assert suite.read(dyn, world, FAR_AWAY, DT, rng).feet == 0  # in the air (and with no floor to stand on)
    standing = DroneDynamics()
    standing.ground_contact = True
    standing.reset((4.0, 3.0, standing.rest_height), rotor_speed=(0.0, 0.0, 0.0, 0.0))
    suite.reset(standing, rng)
    for _ in range(30):
        standing.step(OFF, DT)
    assert standing.feet_on_ground == 4 and suite.read(standing, world, FAR_AWAY, DT, rng).feet == 4


# ---------------------------------------------------------------- the rangefinder
def room(boxes=(), noise=False, **options):
    env = DroneEnv(EnvConfig(landing=True, noise=SensorNoise() if noise else SensorNoise.none(), episode_seconds=1e9))
    start = dict(euler=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0), target=(4.0, 3.0, 2.0))
    env.reset(seed=3, options={**start, "obstacles": list(boxes), **options})
    return env


def test_the_rangefinder_says_how_far_the_feet_are_above_the_floor():
    env = room(position=(4.0, 3.0, 1.5))
    assert env.readings.below == pytest.approx(1.5 - env.dyn.foot_drop)
    assert env.exact_readings().below == env.readings.below
    env = room(on_ground=(4.0, 3.0))
    assert env.readings.below == 0.0  # standing: the legs are pressed in a little, and it never reads less than nothing


def test_the_rangefinder_measures_to_the_top_of_whatever_is_underneath():
    block = (3.0, 2.0, 0.0, 5.0, 4.0, 1.0)
    over, beside = room([block], position=(4.0, 3.0, 1.5)), room([block], position=(2.0, 3.0, 1.5))
    assert over.readings.below == pytest.approx(0.5 - over.dyn.foot_drop)
    assert beside.readings.below == pytest.approx(1.5 - beside.dyn.foot_drop)
    # A block overhead is not underneath.
    under = room([(3.0, 2.0, 2.5, 5.0, 4.0, 3.0)], position=(4.0, 3.0, 1.5))
    assert under.readings.below == pytest.approx(1.5 - under.dyn.foot_drop)


def test_the_rangefinder_hears_a_roof_under_any_one_of_the_feet():
    """Its beam is wide. Half over the edge of a roof, it reports the roof and not the floor far below."""
    block = (3.0, 2.0, 0.0, 5.0, 4.0, 1.0)
    env = room([block], position=(2.95, 3.0, 1.5))  # the middle of the drone is 5 cm outside the edge
    assert env.dyn.x < block[0] and env.readings.below == pytest.approx(0.5 - env.dyn.foot_drop)


def test_the_rangefinder_is_a_little_noisy_and_exact_readings_are_not():
    env = room(noise=True, position=(4.0, 3.0, 1.5))
    trim = np.array(env.dyn.hover_trim(), dtype=np.float32)
    errors = []
    for _ in range(300):
        env.step(trim)
        truth = env.exact_readings().below
        assert truth == pytest.approx(env.dyn.z - env.dyn.foot_drop, abs=2e-3)  # (less a hair when it leans)
        errors.append(env.readings.below - truth)
    assert 0.006 < np.std(errors) < 0.014 and abs(np.mean(errors)) < 0.003


def test_the_rangefinder_has_dice_of_its_own():
    """Its noise must not shift any other random number: every flight ever measured would change."""
    flights = []
    for range_noise in (0.01, 0.0, 0.05):
        env = DroneEnv(EnvConfig(noise=replace(SensorNoise(), range_noise=range_noise)))
        env.reset(seed=11)
        trim = np.array(env.dyn.hover_trim(), dtype=np.float32)
        seen = []
        for _ in range(40):
            observation, *_ = env.step(trim)
            r = env.readings
            seen.append((r.quat, r.gyro, r.accel, r.velocity, r.to_waypoint, observation["camera"].tobytes()))
        flights.append(seen)
    assert flights[0] == flights[1] == flights[2]


# ---------------------------------------------------------------- the rangefinder that looks up
def test_the_world_knows_what_is_over_a_spot():
    world = World()
    assert world.underside_over(4.0, 3.0, 1.0) == 4.0  # nothing in the room: the ceiling
    world.add_obstacle(3.0, 2.0, 2.5, 5.0, 4.0, 3.0)  # a slab hanging in the air
    world.add_obstacle(3.5, 2.5, 3.2, 4.5, 3.5, 3.6)  # and a smaller one above it
    assert world.underside_over(4.0, 3.0, 1.0) == 2.5  # the lowest of what is overhead
    assert world.underside_over(4.0, 3.0, 3.1) == 3.2  # from between the two: the one still above
    assert world.underside_over(4.0, 3.0, 3.7) == 4.0  # above them both
    assert world.underside_over(4.0, 3.0, 2.7) == 2.7  # inside the slab: no room at all
    assert world.underside_over(2.9, 3.0, 1.0) == 4.0  # just beside it...
    assert world.underside_over(2.9, 3.0, 1.0, reach=0.2) == 2.5  # ...unless the spot is that wide


def test_the_upward_rangefinder_says_how_much_air_is_over_the_drone():
    from env.sensors import HEAD

    env = room(position=(4.0, 3.0, 1.5))
    assert env.readings.above == pytest.approx(4.0 - 1.5 - HEAD)
    assert env.exact_readings().above == env.readings.above
    slab = (3.0, 2.0, 2.5, 5.0, 4.0, 3.0)
    under, beside = room([slab], position=(4.0, 3.0, 1.5)), room([slab], position=(2.0, 3.0, 1.5))
    assert under.readings.above == pytest.approx(2.5 - 1.5 - HEAD)
    assert beside.readings.above == pytest.approx(4.0 - 1.5 - HEAD)
    # A block underneath is not overhead.
    over = room([(3.0, 2.0, 0.0, 5.0, 4.0, 1.0)], position=(4.0, 3.0, 1.5))
    assert over.readings.above == pytest.approx(4.0 - 1.5 - HEAD)


def test_the_upward_rangefinder_covers_the_whole_drone_not_just_its_middle():
    """A propeller under the edge of a slab would hit it, so the beam is as wide as the drone."""
    from env.sensors import HEAD

    slab = (3.0, 2.0, 2.5, 5.0, 4.0, 3.0)
    reach = room().dyn.airframe.radius
    just_under = room([slab], position=(3.0 - 0.8 * reach, 3.0, 1.5))  # its middle is outside the edge, a propeller is not
    clear = room([slab], position=(3.0 - 1.2 * reach, 3.0, 1.5))
    assert just_under.readings.above == pytest.approx(2.5 - 1.5 - HEAD)
    assert clear.readings.above == pytest.approx(4.0 - 1.5 - HEAD)


def test_the_upward_rangefinder_is_a_little_noisy_with_dice_of_its_own():
    env = room(noise=True, position=(4.0, 3.0, 1.5))
    trim = np.array(env.dyn.hover_trim(), dtype=np.float32)
    up, down = [], []
    for _ in range(300):
        env.step(trim)
        exact = env.exact_readings()
        up.append(env.readings.above - exact.above)
        down.append(env.readings.below - exact.below)
    assert 0.006 < np.std(up) < 0.014 and abs(np.mean(up)) < 0.003
    assert abs(np.corrcoef(up, down)[0, 1]) < 0.2  # the two do not share their noise
    # And the one that looks down still rolls exactly the dice it always did: adding this one changed no flight.
    rng = np.random.default_rng(5)
    old = np.random.default_rng(5).spawn(1)[0].standard_normal(8)
    first, second = rng.spawn(2)
    assert (first.standard_normal(8) == old).all() and not (second.standard_normal(8) == old).any()


def test_under_the_ceiling_the_upward_rangefinder_reads_nothing_and_never_less():
    env = room(position=(4.0, 3.0, 3.94))
    assert 0.0 <= env.readings.above < 0.02


def test_leaving_out_the_boxes_a_camera_cannot_see_changes_nothing_in_its_picture():
    """Boxes out of range, or behind the lens, are dropped before any ray is tried against them: most of the work.
    The picture must be the same to the last pixel, and every distance within range the same to the last decimal."""
    from env import terrain

    camera = Camera()
    reach = camera.params.max_range
    rng = np.random.default_rng(5)
    compared = left_out = 0
    for seed, style in ((1, "city"), (2, "hills"), (3, "everything"), (4, "gates"), (5, "cave")):
        world = World((16.0, 12.0, 5.0))
        terrain.generate(world, seed, style, 6, kinds=terrain.ALL_STYLES)
        boxes = world.obstacles
        assert len(boxes) > 5
        for _ in range(12):
            lens = rng.uniform((0.5, 0.5, 0.3), (15.5, 11.5, 4.7))
            if ((lens > boxes[:, :3]) & (lens < boxes[:, 3:])).all(axis=1).any():
                continue  # (inside something)
            basis = Camera.basis(quat_from_euler(0.0, rng.uniform(-0.6, 0.6), rng.uniform(-math.pi, math.pi)), 0.35)
            directions = camera.ray_directions(basis)
            target = tuple(rng.uniform((1.0, 1.0, 0.5), (15.0, 11.0, 4.0)))
            whole = world.raycast(lens, directions, target)
            fewer = world.raycast(lens, directions, target, within=reach, ahead=basis[0])
            seen = whole[0] <= reach
            assert np.array_equal(seen, fewer[0] <= reach)
            assert np.array_equal(whole[0][seen], fewer[0][seen]) and np.array_equal(whole[1][seen], fewer[1][seen])
            a = camera.develop(lens, directions, *whole, np.random.default_rng(9), 2.0)
            b = camera.develop(lens, directions, *fewer, np.random.default_rng(9), 2.0)
            assert np.array_equal(a, b)
            assert np.array_equal(camera.render(world, lens, basis, target, np.random.default_rng(9), 2.0).reshape(-1, 3), a)
            compared += 1
            low, high = boxes[:, :3] - lens, boxes[:, 3:] - lens
            gap = np.maximum(low, 0.0) + np.maximum(-high, 0.0)
            behind = np.maximum(basis[0] * low, basis[0] * high).sum(axis=1) <= 0.0
            left_out += int((((gap * gap).sum(axis=1) > reach**2) | behind).sum())
    assert compared >= 40 and left_out > 10 * compared  # (and it was worth doing: most boxes really were left out)
