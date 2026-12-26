"""Does the simulated quadcopter obey the physics we say it does?"""

import math
from dataclasses import replace

import numpy as np
import pytest

from env.airframe import DEFAULT_COMPONENTS, Airframe
from env.dynamics import GRAVITY, AeroParams, BatteryParams, DroneDynamics
from env.rotations import quat_from_euler

NO_AIR = AeroParams(cd_area=(0.0, 0.0, 0.0), rotor_drag=0.0, angular_damping=(0.0, 0.0, 0.0),
                    angular_damping_quadratic=(0.0, 0.0, 0.0), ground_effect=False)
START = (4.0, 3.0, 2.0)
OFF = (0.0, 0.0, 0.0, 0.0)


def simulate(dyn, commands, seconds, dt=1 / 240, wind=(0.0, 0.0, 0.0)):
    for _ in range(int(round(seconds / dt))):
        dyn.step(commands, dt, wind)


def nudged(dyn, motors, amount=0.03):
    """Hover trim with the listed motors (1-4) turned up and the others turned down."""
    return [n + (amount if i + 1 in motors else -amount) for i, n in enumerate(dyn.hover_trim())]


# ---------------------------------------------------------------- it is a standard quadcopter
def test_four_rotors_in_an_x_with_alternating_spin():
    af = Airframe()
    assert len(af.rotors) == 4
    assert {(math.copysign(1, r.x), math.copysign(1, r.y)) for r in af.rotors} == {(1, 1), (1, -1), (-1, 1), (-1, -1)}
    assert sum(r.spin for r in af.rotors) == 0  # two each way, so the twists cancel
    for a in af.rotors:  # diagonal partners spin the same way, neighbours spin opposite ways
        for b in af.rotors:
            if a is not b:
                diagonal = a.x == -b.x and a.y == -b.y
                assert (a.spin == b.spin) == diagonal


# ---------------------------------------------------------------- weight distribution
def test_mass_is_the_sum_of_the_parts():
    af = Airframe()
    assert af.mass == pytest.approx(sum(c.mass for c in DEFAULT_COMPONENTS))
    assert af.mass == pytest.approx(0.900)


def test_centre_of_mass_is_the_weighted_average():
    af = Airframe()
    assert af.com[0] == pytest.approx((0.240 * -0.014 + 0.060 * 0.090) / 0.900)
    assert af.com[1] == pytest.approx(0.0, abs=1e-12)  # left-right symmetric
    assert 0.0 < af.com[0] < 0.01  # the nose camera outweighs the battery's aft offset
    assert af.com[2] < 0.0  # battery and skids hang below the frame


def test_inertia_matches_brute_force_integration():
    """Chop every part into tiny point masses and add up m * r^2 about each axis."""
    af = Airframe()
    com = np.array(af.com)
    total = np.zeros((3, 3))
    n = 24
    grid = (np.arange(n) + 0.5) / n - 0.5
    for c in af.components:
        gx, gy, gz = np.meshgrid(grid * c.size[0], grid * c.size[1], grid * c.size[2], indexing="ij")
        ca, sa = math.cos(math.radians(c.yaw)), math.sin(math.radians(c.yaw))
        pts = np.stack([ca * gx - sa * gy, sa * gx + ca * gy, gz], axis=-1).reshape(-1, 3) + np.array(c.pos) - com
        m = c.mass / len(pts)
        total += m * ((pts**2).sum() * np.eye(3) - pts.T @ pts)
    assert np.allclose(af.inertia, total, rtol=5e-3, atol=1e-7)
    roll, pitch, yaw = np.diag(af.inertia)
    assert yaw > pitch > roll > 0  # flat and wide: hardest to spin about the vertical axis


def test_heavier_camera_moves_the_centre_of_mass_forward():
    heavy = tuple(replace(c, mass=0.200) if c.name == "camera" else c for c in DEFAULT_COMPONENTS)
    assert Airframe(heavy).com[0] > Airframe().com[0] + 0.005


# ---------------------------------------------------------------- basic mechanics
def test_free_fall_matches_the_textbook():
    dyn = DroneDynamics(aero=NO_AIR)
    dyn.reset((0.0, 0.0, 100.0), rotor_speed=OFF)
    simulate(dyn, OFF, 2.0)
    assert dyn.vz == pytest.approx(-GRAVITY * 2.0, abs=1e-6)
    assert dyn.z == pytest.approx(100.0 - 0.5 * GRAVITY * 2.0**2, abs=1e-6)
    assert dyn.tilt == pytest.approx(0.0, abs=1e-9)


def test_hover_trim_balances_forces_and_torques():
    dyn = DroneDynamics()
    dyn.reset(START)
    assert np.allclose(dyn.accel, 0.0, atol=2e-3)
    assert np.allclose(dyn.alpha, 0.0, atol=1e-9)
    assert sum(dyn.thrust) == pytest.approx(dyn.mass * GRAVITY, rel=1e-3)


def test_off_centre_mass_needs_uneven_motor_trim():
    dyn = DroneDynamics()
    m1, m2, m3, m4 = dyn.hover_trim()
    assert m1 == pytest.approx(m3) and m2 == pytest.approx(m4)  # left-right symmetric
    assert m1 > m2  # the COM is toward the nose, so the front pair carries more


def test_equal_throttle_slowly_tips_the_real_airframe():
    """Without a controller, the off-centre COM makes equal thrust produce a torque."""
    dyn = DroneDynamics()
    mean = sum(dyn.hover_trim()) / 4
    dyn.reset(START, rotor_speed=(mean,) * 4)
    simulate(dyn, (mean,) * 4, 0.5)
    assert dyn.euler[1] > 0.01  # nose-heavy: the nose drops (positive pitch)


def test_left_motors_up_rolls_right_and_slides_right():
    dyn = DroneDynamics()
    dyn.reset(START)
    simulate(dyn, nudged(dyn, {2, 3}), 0.3)
    assert dyn.wx > 0.5 and dyn.euler[0] > 0
    assert dyn.vy < 0  # +y is left, so this is moving right
    assert abs(dyn.wy) < 0.05 and abs(dyn.wz) < 0.05


def test_rear_motors_up_tips_the_nose_down_and_flies_forward():
    dyn = DroneDynamics()
    dyn.reset(START)
    simulate(dyn, nudged(dyn, {2, 4}), 0.3)
    assert dyn.wy > 0.5 and dyn.euler[1] > 0
    assert dyn.vx > 0


def test_speeding_up_one_spin_direction_yaws_the_other_way():
    """Motors 1 and 2 spin counter-clockwise, so the body is twisted clockwise."""
    dyn = DroneDynamics()
    dyn.reset(START)
    simulate(dyn, nudged(dyn, {1, 2}), 0.3)
    assert dyn.wz < -0.2
    assert abs(dyn.wx) < 0.05 and abs(dyn.wy) < 0.05
    assert dyn.tilt < 0.01  # a pure turn: it stays level


def test_angular_momentum_is_conserved_when_tumbling_freely():
    """No air, no thrust: a tumbling body keeps its angular momentum (in the world frame)."""
    dyn = DroneDynamics(aero=NO_AIR)
    dyn.reset((0.0, 0.0, 500.0), omega=(3.0, -2.0, 1.5), rotor_speed=OFF)

    def momentum():
        from env.rotations import rotate
        return np.array(rotate(dyn.quat, tuple(dyn.inertia @ np.array(dyn.omega))))

    before = momentum()
    energy_before = 0.5 * np.array(dyn.omega) @ dyn.inertia @ np.array(dyn.omega)
    simulate(dyn, OFF, 3.0)
    assert np.allclose(momentum(), before, rtol=1e-6, atol=1e-9)
    assert 0.5 * np.array(dyn.omega) @ dyn.inertia @ np.array(dyn.omega) == pytest.approx(energy_before, rel=1e-6)
    assert not np.allclose(dyn.omega, (3.0, -2.0, 1.5), atol=0.1)  # ...even though the body rates wander


# ---------------------------------------------------------------- motors
def test_motor_reaches_63_percent_after_one_time_constant():
    dyn = DroneDynamics()
    dyn.reset(START, rotor_speed=(0.3,) * 4)
    tau = dyn.motor.tau_spool_up
    simulate(dyn, (0.8,) * 4, tau, dt=tau / 100)
    assert dyn.n[0] == pytest.approx(0.3 + 0.5 * (1 - math.exp(-1)), abs=1e-6)


def test_motors_spool_down_slower_than_up():
    up, down = DroneDynamics(), DroneDynamics()
    up.reset(START, rotor_speed=(0.4,) * 4)
    down.reset(START, rotor_speed=(0.8,) * 4)
    simulate(up, (0.8,) * 4, 0.05)
    simulate(down, (0.4,) * 4, 0.05)
    assert (up.n[0] - 0.4) > (0.8 - down.n[0])


def test_thrust_goes_with_rotor_speed_squared():
    dyn = DroneDynamics(aero=NO_AIR)
    dyn.reset(START, rotor_speed=(0.4,) * 4)
    low = dyn.thrust[0]
    dyn.reset(START, rotor_speed=(0.8,) * 4)
    assert dyn.thrust[0] == pytest.approx(4.0 * low)


def test_thrust_to_weight_ratio_is_sensible():
    dyn = DroneDynamics()
    dyn.reset(START)
    simulate(dyn, (1.0,) * 4, 0.5)
    ratio = sum(dyn.thrust) / (dyn.mass * GRAVITY)
    assert 1.8 < ratio < 2.8


# ---------------------------------------------------------------- aerodynamics
def derivative(dyn, velocity=(0.0, 0.0, 0.0), euler=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0)):
    return dyn._derivative((*velocity, *quat_from_euler(*euler), *omega))


def test_terminal_velocity_is_where_drag_equals_weight():
    dyn = DroneDynamics()
    dyn.reset(START, rotor_speed=OFF)
    v_term = math.sqrt(2 * dyn.mass * GRAVITY / (dyn.aero.air_density * dyn.aero.cd_area[2]))
    assert derivative(dyn, velocity=(0.0, 0.0, -v_term))[2] == pytest.approx(0.0, abs=1e-9)
    assert 10 < v_term < 20


def test_falling_edge_on_is_faster_than_falling_flat():
    dyn = DroneDynamics()
    dyn.reset(START, rotor_speed=OFF)
    flat = derivative(dyn, velocity=(0.0, 0.0, -8.0))[2]
    edge = derivative(dyn, velocity=(0.0, 0.0, -8.0), euler=(math.pi / 2, 0.0, 0.0))[2]
    assert edge < flat  # less drag edge-on, so it is still accelerating downward harder


def test_drag_only_depends_on_air_relative_velocity():
    """Flying at 3 m/s through still air feels the same as hovering in a 3 m/s headwind."""
    dyn = DroneDynamics()
    dyn.reset(START)
    moving = derivative(dyn, velocity=(3.0, 0.0, 0.0))
    dyn._set_thrusts(dyn.n, OFF, (-3.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    headwind = derivative(dyn)
    assert moving == pytest.approx(headwind)


def test_wind_pushes_a_hovering_drone_downwind():
    dyn = DroneDynamics()
    dyn.reset(START)
    simulate(dyn, dyn.hover_trim(), 1.0, wind=(0.0, 4.0, 0.0))
    assert dyn.vy > 0.1


def test_spin_dies_away_in_air():
    dyn = DroneDynamics()
    dyn.reset((4.0, 3.0, 50.0), omega=(0.0, 0.0, 5.0), rotor_speed=OFF)
    simulate(dyn, OFF, 2.0)
    assert 0 < dyn.wz < 4.0


def test_ground_effect_adds_lift_near_the_floor_only():
    dyn = DroneDynamics()
    dyn.reset((4.0, 3.0, 2.0))
    high = dyn.thrust[0]
    dyn.reset((4.0, 3.0, 0.0))
    low = dyn.thrust[0]
    assert high < low <= 1.3 * high
    dyn.reset((4.0, 3.0, 1.0))
    assert dyn.thrust[0] == pytest.approx(high, rel=2e-3)


# ---------------------------------------------------------------- battery
def test_battery_drains_and_sags_under_load():
    dyn = DroneDynamics()
    dyn.reset(START)
    hover_voltage = dyn.voltage
    simulate(dyn, dyn.hover_trim(), 5.0)
    assert 0.99 < dyn.charge < 1.0
    hover_charge_used = 1.0 - dyn.charge

    dyn.reset(START)
    simulate(dyn, (1.0,) * 4, 5.0)
    assert dyn.voltage < hover_voltage - 0.5  # full throttle pulls the voltage down
    assert 1.0 - dyn.charge > 2.0 * hover_charge_used


def test_hover_endurance_is_realistic():
    dyn = DroneDynamics()
    dyn.reset(START)
    minutes = dyn.battery.capacity_ah / dyn.current * 60
    assert 8 < minutes < 25
    assert 80 < dyn.power < 200  # watts


def test_dead_battery_means_no_thrust():
    dyn = DroneDynamics(battery=BatteryParams(drain_scale=5000.0))
    dyn.reset(START)
    simulate(dyn, (1.0,) * 4, 3.0)
    assert dyn.charge == 0.0
    assert sum(dyn.thrust) == pytest.approx(0.0, abs=1e-3)


def test_the_charge_never_reads_less_than_empty():
    """In the step that used the last of it, it used to read a hair under zero."""
    dyn = DroneDynamics(battery=BatteryParams(drain_scale=700.0))
    dyn.reset(START)
    lowest = 1.0
    for _ in range(600):
        dyn.step((1.0,) * 4, 1.0 / 240.0)
        lowest = min(lowest, dyn.charge)
    assert lowest == 0.0 and dyn.charge == 0.0


def test_simulation_is_deterministic():
    a, b = DroneDynamics(), DroneDynamics()
    for dyn in (a, b):
        dyn.reset(START, quat=quat_from_euler(0.2, -0.1, 1.0), omega=(-1.0, 0.5, 0.3), velocity=(0.5, 0.0, 0.0))
        simulate(dyn, (0.7, 0.55, 0.6, 0.65), 1.0)
    assert (a.position, a.quat, a.omega) == (b.position, b.quat, b.omega)


# ---------------------------------------------------------------- landing legs
def on_the_floor(**start):
    dyn = DroneDynamics()
    dyn.ground_contact = True
    start.setdefault("rotor_speed", OFF)
    dyn.reset(start.pop("position", (4.0, 3.0, dyn.rest_height)), **start)
    return dyn


def test_the_floor_is_not_solid_unless_asked():
    dyn = DroneDynamics()  # the default: the floor is only a boundary that the environment watches
    dyn.reset((4.0, 3.0, dyn.rest_height), rotor_speed=OFF)
    simulate(dyn, OFF, 0.5)
    assert dyn.z < -0.5 and dyn.feet_on_ground == 0


def test_stands_still_on_its_legs():
    dyn = on_the_floor()
    simulate(dyn, OFF, 3.0)
    dyn.refresh_accelerations()
    assert dyn.feet_on_ground == 4
    assert dyn.z == pytest.approx(dyn.rest_height, abs=5e-4)
    assert math.hypot(dyn.x - 4.0, dyn.y - 3.0) < 1e-3 and dyn.tilt < math.radians(0.2)
    assert np.allclose(dyn.accel, 0.0, atol=1e-3)  # the floor pushes up exactly as hard as gravity pulls down


def test_the_legs_carry_the_weight_between_them():
    dyn = on_the_floor()
    # The feet are 68 mm below the frame centre. Standing, they are a little
    # closer to the centre of mass than that, because the weight squashes each
    # leg spring by (weight / 4) / stiffness: about 2 mm.
    feet_below_com = 0.068 + dyn.airframe.com[2]
    squash = dyn.mass * GRAVITY / (4 * dyn.legs.stiffness)
    assert feet_below_com - dyn.rest_height == pytest.approx(squash, rel=1e-6)
    assert 0.001 < squash < 0.004


@pytest.mark.parametrize("height", [0.05, 0.15])
def test_a_drop_ends_at_rest_on_the_legs(height):
    dyn = on_the_floor(position=(4.0, 3.0, DroneDynamics().rest_height + height))
    lowest = dyn.z
    for _ in range(480):
        dyn.step(OFF, 1 / 240)
        lowest = min(lowest, dyn.z)
    assert dyn.z == pytest.approx(dyn.rest_height, abs=5e-4) and abs(dyn.vz) < 1e-3
    assert lowest > dyn.rest_height - 0.018  # the legs gave, but the belly (18 mm above the feet) stayed off the floor
    assert dyn.tilt < math.radians(0.2)


def test_lands_level_even_if_dropped_tilted():
    dyn = on_the_floor(position=(4.0, 3.0, 0.15), quat=quat_from_euler(0.2, 0.1, 0.5))
    simulate(dyn, OFF, 2.0)
    assert dyn.feet_on_ground == 4 and dyn.tilt < math.radians(0.2)
    assert dyn.euler[2] == pytest.approx(0.5, abs=0.1)  # still facing roughly the same way


def test_friction_stops_a_slide():
    dyn = on_the_floor(velocity=(1.0, 0.0, 0.0))
    simulate(dyn, OFF, 2.0)
    assert abs(dyn.vx) < 1e-3 and 0.02 < dyn.x - 4.0 < 0.3
    assert dyn.tilt < math.radians(0.5)  # it skidded to a stop without tipping over


def test_thrust_below_the_weight_stays_down_and_above_it_lifts_off():
    dyn = on_the_floor()
    simulate(dyn, [0.9 * n for n in DroneDynamics().hover_trim()], 2.0)
    dyn.refresh_accelerations()
    assert dyn.feet_on_ground == 4 and dyn.z < dyn.rest_height + 0.003
    simulate(dyn, (1.0, 1.0, 1.0, 1.0), 0.6)
    dyn.refresh_accelerations()
    assert dyn.feet_on_ground == 0 and dyn.z > 0.5


def test_standing_on_the_floor_is_stable_at_the_environment_time_step():
    dyn = on_the_floor()
    for _ in range(600):
        dyn.step(OFF, 1 / 120)  # what DroneEnv uses
    assert dyn.z == pytest.approx(dyn.rest_height, abs=5e-4) and dyn.tilt < math.radians(0.2)


def test_with_a_flat_battery_no_rotor_speed_holds_a_hover():
    """Asked for the hover speeds with nothing in the battery, the answer used to be "flat out"."""
    dyn = DroneDynamics()
    dyn.reset((0.0, 0.0, 2.0), charge=0.0)
    assert dyn.hover_trim() == (0.0, 0.0, 0.0, 0.0) and dyn.n == [0.0, 0.0, 0.0, 0.0]
    dyn.reset((0.0, 0.0, 2.0), charge=0.02)  # nearly flat: it still hovers, on more throttle than when full
    nearly = dyn.hover_trim()
    dyn.reset((0.0, 0.0, 2.0))
    assert all(0.0 < full < low < 1.0 for full, low in zip(dyn.hover_trim(), nearly))
