"""Does the Gymnasium environment behave the way a learning agent needs it to?"""

import math
import os
from dataclasses import replace

import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from controllers import FlightController
from env import TELEMETRY_FIELDS, DroneEnv, EnvConfig
from env.factory import hover_throttle, make_env, to_throttle
from env.sensors import SensorNoise

CALM = dict(euler=(0.0, 0.0, 0.0), omega=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0))
ON_TARGET = dict(CALM, target=(4.0, 3.0, 2.0), position=(4.0, 3.0, 2.0))
FIELD = {name: i for i, name in enumerate(TELEMETRY_FIELDS)}
WAYPOINT = slice(FIELD["waypoint_x"], FIELD["waypoint_z"] + 1)


@pytest.fixture()
def env():
    return DroneEnv()


def trim(env):
    return np.array(env.dyn.hover_trim(), dtype=np.float32)


# ---------------------------------------------------------------- the Gymnasium contract
def test_passes_the_stable_baselines_env_checker():
    check_env(DroneEnv(), warn=False)
    check_env(make_env(), warn=False)


def test_spaces_are_as_documented(env):
    assert env.action_space.shape == (4,)  # one throttle per motor
    assert env.action_space.low.min() == 0.0 and env.action_space.high.max() == 1.0
    assert env.observation_space["camera"].shape == (32, 32, 3)
    assert env.observation_space["telemetry"].shape == (len(TELEMETRY_FIELDS),) == (31,)


def test_observations_stay_inside_the_space_even_when_tumbling(env):
    obs, _ = env.reset(seed=0, options=dict(omega=(30.0, -30.0, 20.0), velocity=(9.0, 9.0, -9.0)))
    for _ in range(30):
        assert env.observation_space.contains(obs)
        obs, _, terminated, _, _ = env.step(env.action_space.sample())
        if terminated:
            break


def test_same_seed_gives_the_same_episode():
    a, b = DroneEnv(), DroneEnv()
    obs_a, _ = a.reset(seed=42)
    obs_b, _ = b.reset(seed=42)
    for _ in range(20):
        action = np.full(4, 0.6, dtype=np.float32)
        obs_a, reward_a, *_ = a.step(action)
        obs_b, reward_b, *_ = b.step(action)
    assert np.array_equal(obs_a["telemetry"], obs_b["telemetry"])
    assert np.array_equal(obs_a["camera"], obs_b["camera"])
    assert reward_a == reward_b
    obs_c, _ = b.reset(seed=43)
    assert not np.array_equal(obs_c["telemetry"], a.reset(seed=42)[0]["telemetry"])


def test_out_of_range_actions_are_clipped_not_fatal(env):
    env.reset(seed=0)
    env.step(np.array([2.0, -1.0, 0.5, 9.0], dtype=np.float32))
    assert env.dyn.cmd == [1.0, 0.0, 0.5, 1.0]


# ---------------------------------------------------------------- starting conditions
def test_starts_near_the_target_in_free_space(env):
    cfg = env.config
    for seed in range(25):
        env.reset(seed=seed)
        assert env.distance_to_waypoint() <= cfg.spawn_radius + 1e-9
        assert env.dyn.tilt <= cfg.spawn_tilt + 1e-9
        assert len(env.world.obstacles) == cfg.num_obstacles
        assert env.world.collision(env.hull_points()) is None
        assert not env.world.anything_within(*env.dyn.position, 0.6)


def test_start_state_can_be_pinned(env):
    env.reset(seed=0, options=dict(ON_TARGET, obstacles=[(1, 1, 0, 2, 2, 3)]))
    assert env.dyn.position == (4.0, 3.0, 2.0)
    assert env.dyn.tilt == 0.0
    assert env.world.obstacles.tolist() == [[1, 1, 0, 2, 2, 3]]
    assert env.distance_to_waypoint() == 0.0


def test_day_one_air_is_still(env):
    env.reset(seed=0)
    for _ in range(30):
        env.step(trim(env))
        assert env.wind.velocity == (0.0, 0.0, 0.0)


def test_wind_can_be_switched_on_for_later(env):
    env.set_wind_strength(6.0)
    env.reset(seed=1)
    assert math.hypot(*env.wind.velocity[:2]) > 0.0
    env.set_wind_strength(0.0)
    env.reset(seed=1)
    assert env.wind.velocity == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------- telemetry
def test_telemetry_in_a_level_hover():
    env = DroneEnv(EnvConfig(noise=SensorNoise.none()))
    obs, _ = env.reset(seed=0, options=ON_TARGET)
    t = obs["telemetry"]
    assert t[FIELD["up_x"] : FIELD["up_z"] + 1] == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
    assert t[FIELD["accel_z"]] == pytest.approx(1 / 3, abs=0.01)  # 1 g, on a scale where 1.0 means 3 g
    assert t[FIELD["motor_1"] : FIELD["motor_4"] + 1] == pytest.approx(env.dyn.hover_trim(), abs=1e-6)
    assert t[FIELD["battery"]] == pytest.approx(1.0)
    assert np.abs(t[FIELD["gyro_x"] : FIELD["gyro_z"] + 1]).max() < 1e-6
    assert np.abs(t[FIELD["vel_x"] :]).max() < 1e-6  # not moving, and on the waypoint


def test_waypoint_and_velocity_are_reported_in_the_drones_own_axes():
    """The drone faces north. A waypoint to the east is therefore on its right (-y)."""
    env = DroneEnv(EnvConfig(noise=SensorNoise.none()))
    start = dict(target=(5.0, 3.0, 2.5), position=(4.0, 3.0, 2.0), euler=(0.0, 0.0, math.pi / 2),
                 omega=(0.0, 0.0, 0.0), velocity=(0.0, 1.0, 0.0))
    t = env.reset(seed=0, options=start)[0]["telemetry"]
    assert t[WAYPOINT] == pytest.approx([0.0, -1.0 / 2, 0.5 / 2], abs=1e-6)  # scale: 1.0 = 2 m
    assert t[FIELD["vel_x"] : FIELD["vel_z"] + 1] == pytest.approx([1.0 / 5, 0.0, 0.0], abs=1e-6)  # flying nose-first


def test_far_waypoints_keep_their_direction():
    env = DroneEnv(EnvConfig(noise=SensorNoise.none()))
    t = env.reset(seed=0, options=dict(CALM, target=(7.0, 3.0, 2.0), position=(1.0, 3.0, 2.0)))[0]["telemetry"]
    assert t[WAYPOINT] == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)


def test_agent_sees_sensor_readings_not_the_truth(env):
    obs, info = env.reset(seed=3, options=ON_TARGET)
    assert np.abs(obs["telemetry"][WAYPOINT]).max() > 0.0  # position noise, though truly on target
    assert info["distance"] == 0.0  # the truth is only in `info`


def test_set_waypoint_redirects_the_drone(env):
    env.reset(seed=0, options=ON_TARGET)
    env.set_waypoint(5.0, 3.0, 2.0)
    obs, *_ = env.step(trim(env))
    assert env.distance_to_waypoint() == pytest.approx(1.0, abs=0.01)
    assert obs["telemetry"][FIELD["waypoint_x"]] == pytest.approx(0.5, abs=0.03)


# ---------------------------------------------------------------- episode endings
def run_until_done(env, action, limit=2000):
    for step in range(limit):
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return step + 1, reward, terminated, truncated, info
    raise AssertionError("episode never ended")


def test_cutting_the_motors_ends_in_a_crash(env):
    env.reset(seed=0, options=ON_TARGET)
    steps, reward, terminated, truncated, info = run_until_done(env, np.zeros(4, dtype=np.float32))
    assert terminated and not truncated
    assert info["crash"] == "boundary"  # the floor
    assert reward < -90
    assert 0.5 < steps / 60 < 1.0  # falling 2 m takes about 0.64 s, plus motor spin-down


def test_flying_into_an_obstacle_is_a_crash(env):
    pillar = (5.0, 2.0, 0.0, 5.5, 4.0, 4.0)
    env.reset(seed=0, options=dict(ON_TARGET, velocity=(3.0, 0.0, 0.0), obstacles=[pillar]))
    _, _, terminated, _, info = run_until_done(env, trim(env))
    assert terminated and info["crash"] == "obstacle"
    assert env.dyn.x < 5.0  # stopped at the pillar's face


def test_flipping_over_is_a_crash(env):
    env.reset(seed=0, options=dict(ON_TARGET, omega=(12.0, 0.0, 0.0)))
    _, _, terminated, _, info = run_until_done(env, trim(env))
    assert terminated and info["crash"] == "flip"
    assert env.dyn.tilt > math.pi / 2


def test_time_limit_truncates_without_terminating():
    env = DroneEnv(EnvConfig(episode_seconds=2.0))
    env.reset(seed=0)
    controller = FlightController.for_drone(env.dyn)
    for step in range(1, 121):
        action = np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32)
        _, _, terminated, truncated, _ = env.step(action)
        assert not terminated
        assert truncated == (step == 120)


# ---------------------------------------------------------------- reward
def test_reward_terms_add_up(env):
    env.reset(seed=0)
    _, reward, _, _, info = env.step(env.action_space.sample())
    assert set(info["reward_terms"]) == {
        "progress", "hold", "exact", "tilt", "lean", "height", "spin", "speed", "jerk", "face", "turn", "rest", "touchdown", "crash",
    }  # fmt: skip
    assert info["reward_terms"]["face"] == info["reward_terms"]["turn"] == 0.0  # nobody asked it to face anywhere
    assert info["reward_terms"]["rest"] == info["reward_terms"]["touchdown"] == 0.0  # or to land
    assert reward == pytest.approx(sum(info["reward_terms"].values()))


def test_reward_prefers_a_steady_hover_on_target(env):
    env.reset(seed=0)
    controller = FlightController.for_drone(env.dyn)
    rewards = []
    for _ in range(600):
        action = np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32)
        rewards.append(env.step(action)[1])
    assert np.mean(rewards[300:]) > 1.6  # close to the maximum of 2 per step (1 for near, 1 more for exact)
    assert np.mean(rewards[300:]) > np.mean(rewards[:60])  # and better than the tumbling start


def test_reward_pays_for_getting_closer(env):
    env.reset(seed=0, options=dict(CALM, target=(6.0, 3.0, 2.0), position=(4.0, 3.0, 2.0), velocity=(2.0, 0.0, 0.0)))
    toward = env.step(trim(env))[4]["reward_terms"]["progress"]
    env.reset(seed=0, options=dict(CALM, target=(6.0, 3.0, 2.0), position=(4.0, 3.0, 2.0), velocity=(-2.0, 0.0, 0.0)))
    away = env.step(trim(env))[4]["reward_terms"]["progress"]
    assert toward > 0.1 and away < -0.1


def test_reward_penalises_twitchy_throttle(env):
    env.reset(seed=0, options=ON_TARGET)
    smooth = env.step(trim(env))[4]["reward_terms"]["jerk"]
    twitchy = env.step(trim(env) + np.array([0.3, -0.3, 0.3, -0.3], dtype=np.float32))[4]["reward_terms"]["jerk"]
    assert smooth == pytest.approx(0.0, abs=1e-6)
    assert twitchy < -0.1


# ---------------------------------------------------------------- what the network sees
def test_network_actions_are_centred_on_hover():
    env = make_env()
    env.reset(seed=0, options=ON_TARGET)
    hover = hover_throttle(env.unwrapped.dyn)
    assert hover == pytest.approx(math.sqrt(0.9 * 9.81 / 24.0))
    env.step(np.zeros(4, dtype=np.float32))  # "no correction"
    assert env.unwrapped.dyn.cmd == pytest.approx([hover] * 4)
    assert to_throttle([1.0, -1.0, 0.0, -2.0], hover) == pytest.approx([1.0, hover - 0.5, hover, 0.0])
    assert env.action_space.low.min() == -1.0 and env.action_space.high.max() == 1.0


def test_feature_extractor_fuses_camera_and_telemetry():
    import torch
    from stable_baselines3 import PPO

    from models import DroneFeatureExtractor

    model = PPO("MultiInputPolicy", make_env(), policy_kwargs=dict(features_extractor_class=DroneFeatureExtractor),
                n_steps=32, batch_size=32, n_epochs=1, device="cpu")
    extractor = model.policy.features_extractor
    assert isinstance(extractor, DroneFeatureExtractor)
    obs = {"camera": torch.rand(5, 3, 32, 32), "telemetry": torch.rand(5, len(TELEMETRY_FIELDS))}
    assert extractor(obs).shape == (5, 128)
    # Both branches matter: changing either input changes the features.
    base = extractor(obs)
    assert not torch.allclose(base, extractor({**obs, "camera": torch.rand(5, 3, 32, 32)}))
    assert not torch.allclose(base, extractor({**obs, "telemetry": torch.rand(5, len(TELEMETRY_FIELDS))}))
    model.learn(total_timesteps=64)  # two tiny rounds of training run end to end
    action, _ = model.predict(model.get_env().reset(), deterministic=True)
    assert action.shape == (1, 4)


# ---------------------------------------------------------------- the drift memory
QUIET = dict(num_obstacles=0, noise=SensorNoise.none())
DRIFT = slice(FIELD["drift_x"], FIELD["drift_z"] + 1)


def hold_still(env, steps):
    """Hover where the drone starts (not on the waypoint), using the PID controller.

    The controller is told the waypoint is wherever the drone started, so it
    holds that spot while the environment keeps measuring from the real one.
    """
    if not hasattr(env, "spot"):
        env.spot, env.pilot = env.dyn.position, FlightController.for_drone(env.dyn)
    controller = env.pilot
    for _ in range(steps):
        measured = [w - t for w, t in zip(env.waypoint, env.readings.to_waypoint)]  # where the sensors say it is
        there = replace(env.readings, to_waypoint=tuple(s - m for s, m in zip(env.spot, measured)))
        obs, reward, terminated, _, info = env.step(np.array(controller.hold_position(there, env.dt), dtype=np.float32))
        assert not terminated
    return obs, info


def settle_then_forget(env):
    """Give the controller eight seconds to steady the drone on its spot, then empty the memory."""
    hold_still(env, 480)
    assert np.linalg.norm(np.subtract(env.dyn.position, env.spot)) < 0.01
    env.drift = (0.0, 0.0, 0.0)


def test_the_drift_memory_starts_empty():
    env = DroneEnv(EnvConfig(**QUIET))
    obs, _ = env.reset(seed=0, options=dict(CALM, target=(4.0, 3.0, 2.0), position=(4.0, 2.9, 2.0)))
    assert np.all(obs["telemetry"][DRIFT] == 0.0)


def test_sitting_off_the_waypoint_fills_the_drift_memory():
    """10 cm to the right of the waypoint for 2 s is 0.2 m*s, or 0.4 of the scale, pointing left (+y)."""
    env = DroneEnv(EnvConfig(**QUIET))
    env.reset(seed=0, options=dict(CALM, target=(4.0, 3.0, 2.0), position=(4.0, 2.9, 2.0)))
    settle_then_forget(env)
    obs, _ = hold_still(env, 120)
    assert obs["telemetry"][DRIFT] == pytest.approx([0.0, 0.4, 0.0], abs=0.03)
    assert env.drift == pytest.approx((0.0, 0.2, 0.0), abs=0.015)
    obs, _ = hold_still(env, 120)  # and it keeps growing for as long as the drone sits there
    assert obs["telemetry"][FIELD["drift_y"]] == pytest.approx(0.8, abs=0.05)


def test_the_drift_memory_is_reported_in_the_drones_own_axes():
    env = DroneEnv(EnvConfig(**QUIET))
    facing_north = dict(CALM, euler=(0.0, 0.0, math.pi / 2), target=(4.0, 3.0, 2.0), position=(4.0, 2.9, 2.0))
    env.reset(seed=0, options=facing_north)
    settle_then_forget(env)
    obs, _ = hold_still(env, 120)
    assert obs["telemetry"][DRIFT] == pytest.approx([0.4, 0.0, 0.0], abs=0.03)  # the waypoint is dead ahead


def test_the_drift_memory_is_capped_and_a_big_error_counts_as_a_small_one():
    env = DroneEnv(EnvConfig(**QUIET))
    env.reset(seed=0, options=dict(CALM, target=(4.0, 3.0, 2.0), position=(4.0, 2.0, 2.0)))  # a whole metre off
    obs, _ = hold_still(env, 60)
    assert obs["telemetry"][FIELD["drift_y"]] == pytest.approx(0.5, abs=0.03)  # counted as 25 cm, not 1 m
    obs, _ = hold_still(env, 240)
    assert obs["telemetry"][FIELD["drift_y"]] == pytest.approx(1.0, abs=0.01)  # full
    assert np.linalg.norm(env.drift) == pytest.approx(0.5, abs=1e-9)
    assert np.abs(obs["telemetry"]).max() <= 1.0


def test_flying_to_a_waypoint_does_not_fill_the_drift_memory():
    """Only sitting still off the waypoint counts. Otherwise it would arrive with a head full of nonsense."""
    env = DroneEnv(EnvConfig(**QUIET))
    env.reset(seed=0, options=dict(CALM, target=(6.0, 3.0, 2.0), position=(2.0, 3.0, 2.0), velocity=(1.5, 0.0, 0.0)))
    controller = FlightController.for_drone(env.dyn)
    for _ in range(60):
        env.step(np.array(controller.fly_velocity(env.readings, (1.5, 0.0, 0.0), env.dt), dtype=np.float32))
    assert env.dyn.x > 3.0 and env.drift == (0.0, 0.0, 0.0)


def test_the_drift_memory_is_emptied_by_a_reset_but_not_by_a_new_waypoint():
    env = DroneEnv(EnvConfig(**QUIET))
    env.reset(seed=0, options=dict(CALM, target=(4.0, 3.0, 2.0), position=(4.0, 2.9, 2.0)))
    hold_still(env, 60)
    before = env.drift
    assert before[1] > 0.05
    env.set_waypoint(5.0, 3.0, 2.0)  # a steady wind is still there at the next waypoint
    assert env.drift == before
    env.reset(seed=0)
    assert env.drift == (0.0, 0.0, 0.0)


def test_the_drift_memory_is_emptied_while_a_foot_is_on_the_floor():
    """Standing 30 cm from its waypoint it can do nothing about it; remembering that would only spoil the take-off."""
    env = DroneEnv(EnvConfig(landing=True, num_obstacles=0, noise=SensorNoise.none()))
    hover = (3.0, 2.0, 1.0)
    env.reset(seed=0, options=dict(CALM, position=hover, target=(3.3, 2.0, 1.0)))
    for _ in range(60):  # hovering 30 cm off its waypoint: the memory fills
        env.step(trim(env))
    assert math.hypot(*env.drift) > 0.1
    env.reset(seed=0, options={"on_ground": (3.0, 2.0), "target": (3.3, 2.0, env.dyn.rest_height)})
    for _ in range(120):  # standing 30 cm off it: nothing is remembered
        obs, *_ = env.step(np.zeros(4, dtype=np.float32))
    assert env.drift == (0.0, 0.0, 0.0)
    assert not obs["telemetry"][FIELD["drift_x"] : FIELD["drift_z"] + 1].any()


def test_the_pid_controller_empties_its_own_drift_without_the_memory():
    """On the waypoint the memory stops growing: over ten seconds of holding it barely moves."""
    env = DroneEnv(EnvConfig(num_obstacles=0))
    env.reset(seed=3, options=dict(CALM, target=(4.0, 3.0, 2.0), position=(4.0, 3.0, 2.0)))
    controller = FlightController.for_drone(env.dyn)
    for _ in range(600):
        env.step(np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32))
    assert np.linalg.norm(env.drift) < 0.1


# ---------------------------------------------------------------- reward for being exact
def test_the_exact_reward_is_only_paid_right_on_the_waypoint():
    env = DroneEnv(EnvConfig(**QUIET))
    paid = {}
    for off in (0.0, 0.04, 0.2):
        env.reset(seed=0, options=dict(CALM, target=(4.0, 3.0, 2.0), position=(4.0 + off, 3.0, 2.0)))
        _, _, _, _, info = env.step(trim(env))
        paid[off] = info["reward_terms"]["exact"], info["reward_terms"]["hold"]
    assert paid[0.0][0] == pytest.approx(1.0, abs=0.01)
    assert paid[0.04][0] == pytest.approx(math.exp(-1), abs=0.02)  # 4 cm away: down to 37%
    assert paid[0.2][0] < 0.01  # 20 cm away: nothing...
    assert paid[0.2][1] > 0.6  # ...although the wider "hold" reward is still mostly there


# ---------------------------------------------------------------- how hard it is thrown in
def test_the_throw_can_be_made_wider_and_faster():
    env = DroneEnv()
    assert (env.spawn_radius, env.spawn_speed) == (0.6, 0.6)
    gentle_far, gentle_fast = 0.0, 0.0
    for seed in range(30):
        _, info = env.reset(seed=seed)
        gentle_far = max(gentle_far, info["distance"])
        gentle_fast = max(gentle_fast, np.abs(info["state"]["velocity"]).max())
    env.set_spawn(radius=1.5, speed=2.0)
    far, fast = 0.0, 0.0
    for seed in range(30):
        _, info = env.reset(seed=seed)
        far, fast = max(far, info["distance"]), max(fast, np.abs(info["state"]["velocity"]).max())
        x, y, z = info["state"]["position"]
        assert 0.7 <= x <= 7.3 and 0.7 <= y <= 5.3 and 0.7 <= z <= 3.3  # still well inside the room
        assert env.world.collision(env.hull_points()) is None
    assert gentle_far <= 0.6 and gentle_fast <= 0.6
    assert 1.2 < far <= 1.5 and 1.5 < fast <= 2.0
    env.set_spawn(speed=0.1)  # one at a time works too
    assert (env.spawn_radius, env.spawn_speed) == (1.5, 0.1)


def test_every_wide_fast_throw_can_be_caught():
    """A lesson with starts that nobody could survive teaches nothing. The PID controller catches all of these."""
    env = DroneEnv(EnvConfig(num_obstacles=6))
    env.set_spawn(radius=1.5, speed=2.0)
    controller = FlightController.for_drone(env.dyn)
    for seed in range(40):
        env.reset(seed=seed)
        controller.reset()
        for _ in range(240):
            action = np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32)
            _, _, terminated, _, info = env.step(action)
            assert not terminated, f"seed {seed}: {info['crash']}"
        assert info["distance"] < 0.1


# ---------------------------------------------------------------- landing mode
def landing_env(**kwargs):
    return DroneEnv(EnvConfig(landing=True, num_obstacles=0, noise=SensorNoise.none(), **kwargs))


OFF = np.zeros(4, dtype=np.float32)


def test_without_landing_mode_the_floor_is_still_a_crash(env):
    env.reset(seed=0, options=dict(CALM, target=(4.0, 3.0, 2.0), position=(4.0, 3.0, 0.3), obstacles=[]))
    for _ in range(120):
        _, reward, terminated, _, info = env.step(OFF)
        if terminated:
            break
    assert info["crash"] == "boundary" and reward < -90
    assert not info["landed"]


def test_landing_mode_passes_the_env_checker():
    check_env(landing_env(), warn=False)


def test_can_start_standing_on_the_floor():
    env = landing_env()
    _, info = env.reset(seed=0, options={"on_ground": (2.0, 1.5), "euler": (0.0, 0.0, 1.0)})
    assert info["landed"] and env.dyn.feet_on_ground == 4
    assert env.dyn.position == pytest.approx((2.0, 1.5, env.dyn.rest_height))
    assert env.dyn.euler[2] == pytest.approx(1.0) and max(env.dyn.n) == 0.0  # facing as asked, motors stopped
    for _ in range(120):
        obs, _, terminated, _, info = env.step(OFF)
    assert info["landed"] and not terminated
    assert env.dyn.position == pytest.approx((2.0, 1.5, env.dyn.rest_height), abs=2e-3)
    # Standing still, the accelerometer feels the floor holding it up: 1 g, straight up.
    assert obs["telemetry"][FIELD["accel_z"]] == pytest.approx(1 / 3, abs=0.01)
    assert obs["telemetry"][FIELD["up_z"]] == pytest.approx(1.0, abs=1e-3)


def drop(env, height, euler=(0.0, 0.0, 0.0)):
    start = (4.0, 3.0, env.dyn.rest_height + height)
    env.reset(seed=0, options=dict(CALM, position=start, target=(4.0, 3.0, 2.0), euler=euler))
    env.dyn.n[:] = [0.0] * 4  # motors already stopped
    info = {}
    for _ in range(180):
        _, _, terminated, _, info = env.step(OFF)
        if terminated:
            break
    return info


def test_a_gentle_touchdown_is_a_landing_not_a_crash():
    env = landing_env()
    info = drop(env, 0.05)  # 5 cm: about 1 m/s
    assert info["crash"] is None and info["landed"]
    assert 0.8 < env.touchdown_speed < 1.2


def test_a_hard_touchdown_is_a_crash():
    env = landing_env()
    info = drop(env, 0.8)  # about 4 m/s
    assert info["crash"] == "hard landing" and not info["landed"]
    assert env.touchdown_speed > env.config.hard_landing_speed


def test_only_the_legs_may_touch_the_floor():
    env = landing_env()
    info = drop(env, 0.10, euler=(1.0, 0.0, 0.0))  # rolled 57 degrees: a propeller arrives first
    assert info["crash"] == "ground"


def test_walls_still_count_in_landing_mode():
    env = landing_env()
    env.reset(seed=0, options={"on_ground": (0.5, 3.0)})
    env.dyn.apply_impulse(dv=(-3.0, 0.0, 0.0))  # shoved along the floor into the wall
    info = {}
    for _ in range(60):
        _, _, terminated, _, info = env.step(OFF)
        if terminated:
            break
    assert info["crash"] == "boundary"


def test_moving_the_waypoint_keeps_the_sensor_reading_in_step(env):
    env.reset(seed=1)
    before, old = env.readings.to_waypoint, env.waypoint
    env.set_waypoint(old[0] + 1.0, old[1] - 2.0, old[2] + 0.5)
    assert env.readings.to_waypoint == pytest.approx((before[0] + 1.0, before[1] - 2.0, before[2] + 0.5))


# ---------------------------------------------------------------- rendering
def test_render_returns_a_picture():
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    env = DroneEnv(render_mode="rgb_array")
    env.reset(seed=0)
    env.step(trim(env))
    frame = env.render()
    assert frame.shape == (680, 1240, 3) and frame.dtype == np.uint8
    assert frame.std() > 5  # not a blank screen
    env.close()


@pytest.mark.parametrize("view", ["room", "chase", "fpv"])
def test_every_viewpoint_draws(view):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from env.rendering import Renderer

    env = DroneEnv(EnvConfig(landing=True))
    env.reset(seed=2)
    renderer = Renderer(env, window=False)
    renderer.view_mode = view
    renderer.show_hud = True
    renderer.pads = [(2.0, 2.0, 0.5, (110, 124, 150)), (5.5, 4.0, 0.5, (70, 255, 100))]
    renderer.beacon = (5.5, 4.0)
    for _ in range(3):
        env.step(trim(env))
        renderer.draw(hud=("hud",), status=("SCORE 0",), footer=("keys",), banner="BANNER", note="note")
    picture = np.transpose(__import__("pygame").surfarray.array3d(renderer.screen), (1, 0, 2))
    assert picture.shape == (680, 1240, 3) and picture.std() > 5
    assert picture[:, :880].std() > 5 and picture[:, 880:].std() > 5  # something in the 3D view and on the panel
    renderer.close()


def test_the_third_person_view_is_fixed_to_the_drone():
    """Whichever way the drone points, the viewer is the same distance behind its tail and sees it
    in the same place on the screen: the view turns with the drone at once, with no swinging round."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from env.rendering import Renderer
    from env.rotations import quat_from_euler

    env = DroneEnv(EnvConfig(landing=True))
    env.reset(seed=2)
    renderer = Renderer(env, window=False)
    renderer.view_mode = "chase"
    spot = np.array([4.0, 3.0, 1.5])
    seen = []
    for yaw in (0.0, 1.0, 2.5, -2.0, 3.1, 0.2):  # the heading jumps from one frame to the next
        for lean in (0.0, 0.35):
            env.dyn.reset(tuple(spot), quat=quat_from_euler(lean, -lean, yaw))
            proj = renderer._make_projection()
            nose, left = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            back = np.asarray(proj.eye) - spot
            assert (back @ nose, back @ left, back[2]) == pytest.approx((-1.6, 0.0, 0.75), abs=1e-9)
            seen.append(proj.pixels(proj.camera([spot, spot + nose, spot + left])))
    for pixels in seen[1:]:  # the drone, a point ahead of it and a point to its left never move on the screen
        assert np.allclose(pixels, seen[0], atol=1e-6)
    renderer.close()


def test_drawing_survives_being_pressed_against_a_wall():
    """Huge shapes right in front of the viewer used to be the risky case for the hand-made 3D drawing."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from env.rendering import Renderer

    env = DroneEnv(EnvConfig(landing=True))
    env.reset(seed=2, options=dict(CALM, position=(7.75, 3.0, 0.3), target=(4.0, 3.0, 2.0)))
    renderer = Renderer(env, window=False)
    for view in ("fpv", "chase"):
        for yaw in np.linspace(0.0, 2 * math.pi, 9):
            env.dyn.reset((7.75, 3.0, 0.3), quat=(math.cos(yaw / 2), 0.3 * math.sin(yaw), 0.2, math.sin(yaw / 2)))
            env.readings = env.sensors.read(env.dyn, env.world, env.waypoint, env.dt, env.np_random)
            renderer.view_mode = view
            renderer.draw()
    renderer.close()


def test_leaning_further_than_the_flight_controller_would_costs_extra(env):
    def lean_cost(degrees):
        env.reset(seed=0, options=dict(ON_TARGET, euler=(math.radians(degrees), 0.0, 0.0)))
        return env._reward(trim(env))[1]["lean"]

    assert lean_cost(0.0) == lean_cost(29.0) == 0.0  # up to 30 degrees: only the ordinary small cost of tilting
    assert lean_cost(60.0) == pytest.approx(-6.0 * math.radians(30.0), rel=0.01)  # 6 per radian beyond that, per step
    assert lean_cost(45.0) == pytest.approx(lean_cost(60.0) / 2.0, rel=0.02)


def test_being_off_the_waypoints_height_costs_more_than_being_off_to_the_side(env):
    def terms(offset):
        position = (4.0 + offset[0], 3.0 + offset[1], 2.0 + offset[2])
        env.reset(seed=0, options=dict(CALM, target=(4.0, 3.0, 2.0), position=position))
        return env._reward(trim(env))[1]

    beside, below, above = terms((0.4, 0.0, 0.0)), terms((0.0, 0.0, -0.4)), terms((0.0, 0.0, 0.4))
    assert beside["height"] == 0.0
    assert below["height"] == above["height"] == pytest.approx(-0.8)  # 2 per metre, per step
    assert below["hold"] == pytest.approx(beside["hold"])  # the rest of the reward cannot tell the two apart
    assert sum(below.values()) < sum(beside.values())


def test_the_flight_controller_never_pays_for_leaning_when_thrown_in_hard(env):
    env.set_spawn(1.5, 2.0)
    controller = FlightController.for_drone(env.dyn)
    for seed in range(3):
        env.reset(seed=seed)
        controller.reset()
        for _ in range(300):
            _, _, terminated, _, info = env.step(np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32))
            assert info["reward_terms"]["lean"] > -0.4 and not terminated  # (a degree or two past 30 in passing, at most)


# ---------------------------------------------------------------- being told which way to face
FACE = slice(FIELD["face_x"], FIELD["face_y"] + 1)


def test_face_says_where_the_wanted_heading_is_from_the_nose():
    env = DroneEnv(EnvConfig(noise=SensorNoise.none()))
    obs, _ = env.reset(seed=0, options=dict(ON_TARGET, euler=(0.0, 0.0, 0.5)))  # nose pointing along bearing 0.5 rad
    assert obs["telemetry"][FACE] == pytest.approx([0.0, 0.0])  # nobody has asked for a heading
    for bearing, face in [(0.5, (1, 0)), (0.5 + math.pi / 2, (0, 1)), (0.5 - math.pi / 2, (0, -1)), (0.5 + math.pi, (-1, 0))]:
        env.set_heading(bearing)
        assert env.observe()["telemetry"][FACE] == pytest.approx(face, abs=1e-3)
    env.set_heading(None)
    assert env.observe()["telemetry"][FACE] == pytest.approx([0.0, 0.0])
    obs, _ = env.reset(seed=0, options=dict(ON_TARGET, euler=(0.0, 0.0, 0.5), heading=0.5 + 0.3))
    assert obs["telemetry"][FACE] == pytest.approx([math.cos(0.3), math.sin(0.3)], abs=1e-3)  # a little to the left


def test_turning_toward_the_heading_is_rewarded_and_being_off_it_costs(env):
    def turning(rate, steps=45):
        env.reset(seed=0, options=dict(ON_TARGET, heading=1.0))  # asked to face 1 rad to the left
        controller = FlightController.for_drone(env.dyn)
        face = turn = 0.0
        for _ in range(steps):
            _, _, _, _, info = env.step(np.array(controller.hold_position(env.readings, env.dt, rate), dtype=np.float32))
            face, turn = face + info["reward_terms"]["face"], turn + info["reward_terms"]["turn"]
        return face, turn, env.dyn.euler[2]

    face_still, turn_still, _ = turning(0.0)
    face_toward, turn_toward, yaw = turning(+1.2)
    _, turn_away, _ = turning(-1.2)
    assert 0.6 < yaw < 1.0  # it did turn most of the way there
    assert abs(turn_still) < 1.2 and face_still == pytest.approx(-1.0 * 1.0 * 45, rel=0.05)  # 1 per radian, per step
    assert turn_toward == pytest.approx(40.0 * yaw, rel=0.1)  # 40 per radian turned toward it
    assert turn_away == pytest.approx(-turn_toward, rel=0.2)
    assert face_toward > face_still  # and being closer to the heading costs less


def test_turning_as_asked_pays_better_than_ignoring_the_request():
    """The reward must make turning worth the wobble, for both kinds of request. (An earlier set of numbers did not.)"""
    from evaluate import PidPilot

    def earnings(obey):
        env = DroneEnv()
        env.set_turning_practice()
        pilot, earned = PidPilot(env), {"none": [], "face": [], "round": []}
        for seed in (900, 901):
            observation, _ = env.reset(seed=seed)
            pilot.reset()
            for _ in range(1200):
                asked = env._turn_kind
                pilot.look(env.heading if obey else None)
                observation, reward, terminated, _, _ = env.step(pilot.act(observation, env))
                earned[asked].append(reward)
                assert not terminated
        return {kind: 60.0 * float(np.mean(rewards)) for kind, rewards in earned.items()}  # reward per second

    turning, ignoring = earnings(True), earnings(False)
    assert turning["face"] > ignoring["face"] + 40.0  # asked to face somewhere
    assert turning["round"] > ignoring["round"] + 40.0  # asked to keep turning
    assert abs(turning["none"] - ignoring["none"]) < 10.0  # not asked: nothing in it


def test_with_nobody_asking_there_is_no_heading_and_no_reward_for_one(env):
    env.reset(seed=1)
    controller = FlightController.for_drone(env.dyn)
    for _ in range(120):
        _, _, _, _, info = env.step(np.array(controller.hold_position(env.readings, env.dt, 1.0), dtype=np.float32))
        assert env.heading is None and info["reward_terms"]["face"] == info["reward_terms"]["turn"] == 0.0


def test_turning_practice_keeps_handing_out_things_to_do_with_the_nose():
    from env.drone_env import LOOK_ROUND

    env = DroneEnv(EnvConfig(episode_seconds=60.0))
    env.set_turning_practice()
    controller = FlightController.for_drone(env.dyn)
    kinds, bearings = set(), set()
    for seed in range(3):
        env.reset(seed=seed)
        for _ in range(60 * 60):
            asked = env._turn_kind  # what it was asked to do during this step
            _, _, terminated, truncated, info = env.step(np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32))
            if asked == "round":
                assert info["reward_terms"]["face"] == 0.0  # it is not charged for an error it can never close
            kinds.add(env._turn_kind)
            if env._turn_kind == "none":
                assert env.heading is None
            elif env._turn_kind == "round":  # "keep turning": the heading stays ahead of the nose, whichever way it turns
                ahead = env.heading - env.dyn.euler[2]
                assert abs(math.atan2(math.sin(ahead), math.cos(ahead))) == pytest.approx(LOOK_ROUND)
            else:
                bearings.add(round(env.heading, 3))
            if terminated or truncated:
                break
    assert kinds == {"none", "face", "round"} and len(bearings) > 10
    assert min(bearings) < -2.0 and max(bearings) > 2.0  # all round the compass


def test_turning_practice_can_be_kept_to_a_share_of_the_episodes():
    """The rest are plain episodes, so that a long, undisturbed hover is still practised."""
    env = DroneEnv(EnvConfig(episode_seconds=12.0))
    env.set_turning_practice(share=0.5)
    controller = FlightController.for_drone(env.dyn)
    practised = 0
    for seed in range(40):
        env.reset(seed=seed)
        asked = env.heading is not None
        if seed < 6:  # fly some of them right through
            controller.reset()
            for _ in range(12 * 60):
                env.step(np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32))
                asked = asked or env.heading is not None
            # A practice episode asks at some point in its twelve seconds; a plain one never does, however long it lasts.
            assert asked == env._turning_now
            if not env._turning_now:
                assert not asked and env._turn_kind == "none"
        practised += env._turning_now
    assert 12 <= practised <= 28  # about half of the 40

    env.set_turning_practice(share=1.0)
    assert all(env.reset(seed=seed) and env._turning_now for seed in range(10))
    env.set_turning_practice(share=0.0)
    assert not env.turning_practice
    assert not any(env.reset(seed=seed) and env._turning_now for seed in range(10))


def test_practice_is_off_unless_asked_for_and_the_throw_is_the_same_either_way():
    plain, practising = DroneEnv(), DroneEnv()
    practising.set_turning_practice()
    plain.reset(seed=4)
    practising.reset(seed=4)
    assert plain.heading is None and not plain.turning_practice
    assert plain.dyn.position == practising.dyn.position and plain.dyn.velocity == practising.dyn.velocity
    assert plain.dyn.quat == practising.dyn.quat and plain.target == practising.target
    assert np.array_equal(plain.world.obstacles, practising.world.obstacles)
    sometimes = DroneEnv()
    sometimes.set_turning_practice(share=0.5)
    sometimes.reset(seed=4)
    assert plain.dyn.position == sometimes.dyn.position and plain.dyn.quat == sometimes.dyn.quat



# ------------------------------------------------------- a part-used battery
def test_every_episode_starts_on_a_full_battery_unless_asked():
    env = DroneEnv()
    for seed in range(5):
        env.reset(seed=seed)
        assert env.dyn.charge == 1.0
    env.reset(seed=0, options={"charge": 0.4})
    assert env.dyn.charge == 0.4
    assert env.readings.battery == pytest.approx(0.4, abs=0.05)  # and the drone can see that


def test_battery_practice_starts_episodes_on_a_part_used_battery():
    env = DroneEnv()
    env.set_battery_practice(lowest=0.2)
    charges = []
    for seed in range(60):
        env.reset(seed=seed)
        charges.append(env.dyn.charge)
    assert 0.2 <= min(charges) < 0.3 and 0.9 < max(charges) <= 1.0  # the whole range is used
    assert 0.5 < np.mean(charges) < 0.7
    env.reset(seed=0, options={"charge": 0.9})  # asking for a charge still wins
    assert env.dyn.charge == 0.9
    env.set_battery_practice()  # and it can be switched off again
    env.reset(seed=1)
    assert env.dyn.charge == 1.0


def test_battery_practice_leaves_the_throw_and_the_course_as_they_were():
    """So a part-used battery is the only thing that differs from the same seed without the practice."""
    plain, practice = DroneEnv(), DroneEnv()
    practice.set_battery_practice(lowest=0.2)
    for seed in range(8):
        plain.reset(seed=seed)
        practice.reset(seed=seed)
        assert practice.target == plain.target
        assert practice.dyn.position == plain.dyn.position and practice.dyn.velocity == plain.dyn.velocity
        assert practice.dyn.euler == plain.dyn.euler
        assert np.array_equal(practice.world.obstacles, plain.world.obstacles)


def test_a_part_used_battery_gives_less_lift_for_the_same_throttle():
    """This is what a network that has only flown on a full battery does not know."""
    env = DroneEnv(EnvConfig(num_obstacles=0, noise=SensorNoise.none()))
    env.reset(seed=0, options=dict(ON_TARGET, charge=1.0))
    throttle = trim(env) + 0.02  # a little more than it takes to hover on a full battery
    climb = {}
    for charge in (1.0, 0.6, 0.3):
        env.reset(seed=0, options=dict(ON_TARGET, charge=charge))
        for _ in range(60):
            env.step(throttle)
        climb[charge] = env.dyn.velocity[2]  # m/s after one second
    assert climb[1.0] > 0.3  # climbing
    assert climb[0.6] < -0.5 and climb[0.3] < climb[0.6] - 0.5  # sinking, and faster the emptier it is


def test_the_flight_controller_hovers_on_a_nearly_flat_battery():
    """A lesson must not ask for what cannot be done: the PID holds its place from 20% charge up."""
    env = DroneEnv(EnvConfig(num_obstacles=0))
    controller = FlightController.for_drone(env.dyn)
    for charge in (0.2, 0.5, 1.0):
        env.reset(seed=3, options={"charge": charge})
        controller.reset()
        for _ in range(15 * 60):
            _, _, terminated, _, info = env.step(np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32))
            assert not terminated, f"charge {charge}: {info['crash']}"
        assert info["distance"] < 0.05, f"charge {charge}: {info['distance']:.3f} m off"


# ------------------------------------------------------ the charging station
STATION = (3.0, 2.0)


def standing(charge, spot=STATION, charger=STATION):
    """A drone standing on the floor at ``spot`` with its motors off, in a room with a charging station."""
    env = landing_env()
    env.reset(seed=0, options={"on_ground": spot, "charge": charge, "charger": charger})
    return env


@pytest.mark.parametrize("start", [0.0, 0.2, 0.9])
def test_five_seconds_on_the_charging_station_fill_the_battery(start):
    env = standing(start)
    for _ in range(150):  # two and a half seconds: halfway there
        _, _, _, _, info = env.step(OFF)
    assert env.on_charger and info["charging"]
    assert env.dyn.charge == pytest.approx(start + (1.0 - start) / 2, abs=0.01)
    for _ in range(152):
        _, _, _, _, info = env.step(OFF)
    assert env.dyn.charge == 1.0 and env.on_charger
    assert not info["charging"]  # full: nothing more to do
    assert env.readings.battery == pytest.approx(1.0, abs=0.02)  # and the drone's own gauge says so
    for _ in range(120):  # it stays topped up for as long as it stands there
        env.step(OFF)
    assert env.dyn.charge == 1.0


def test_the_battery_only_charges_on_the_station():
    beside = standing(0.3, spot=(STATION[0] + 0.8, STATION[1]))  # standing next to it
    nowhere = standing(0.3, charger=None)  # no station in this room
    for env in (beside, nowhere):
        for _ in range(180):
            _, _, _, _, info = env.step(OFF)
        assert not env.on_charger and not info["charging"]
        assert env.dyn.charge < 0.3  # the electronics are still drawing a little


def test_hovering_over_the_station_does_not_charge():
    """It has to land: touch down, and stay."""
    env = landing_env()
    over = (*STATION, 0.6)
    env.reset(seed=0, options=dict(CALM, target=over, position=over, charge=0.3, charger=STATION))
    controller = FlightController.for_drone(env.dyn)
    for _ in range(180):
        _, _, terminated, _, info = env.step(np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32))
        assert not terminated and not info["charging"]
    assert math.hypot(env.dyn.x - STATION[0], env.dyn.y - STATION[1]) < 0.1 and env.dyn.z > 0.4
    assert env.dyn.charge < 0.3


def test_leaving_the_station_early_keeps_what_it_has_taken_on():
    env = standing(0.2)
    for _ in range(120):  # two of the five seconds
        env.step(OFF)
    assert env.dyn.charge == pytest.approx(0.52, abs=0.01)
    for _ in range(45):  # take off
        _, _, terminated, _, _ = env.step(np.full(4, 0.85, dtype=np.float32))
        assert not terminated
    assert env.dyn.z > 0.5 and not env.on_charger
    assert 0.51 < env.dyn.charge < 0.55  # (it went on charging for the moment it took to leave the floor)


def test_the_station_stays_where_it_is_put_until_it_is_moved():
    env = standing(0.5)
    env.reset(seed=1, options={"on_ground": STATION, "charge": 0.5})  # a new episode, nothing said about the station
    assert env.charger == STATION
    for _ in range(60):
        env.step(OFF)
    assert env.dyn.charge > 0.55
    env.set_charger(None)
    left = env.dyn.charge
    for _ in range(60):
        env.step(OFF)
    assert not env.on_charger and env.dyn.charge <= left


@pytest.mark.parametrize("style", ["scatter", "pillars", "walls", "hills", "mixed"])
def test_no_course_is_built_on_the_charging_station(style):
    env = DroneEnv(EnvConfig(landing=True, num_obstacles=8))
    for seed in range(6):
        env.reset(seed=seed, options={"charger": STATION, "terrain": style})
        for x0, y0, z0, x1, y1, _ in env.world.obstacles.tolist():
            gap = math.hypot(max(x0 - STATION[0], 0.0, STATION[0] - x1), max(y0 - STATION[1], 0.0, STATION[1] - y1))
            assert gap > 0.6 or z0 > 1.0, f"{style} seed {seed}"


def test_without_landing_legs_the_station_does_nothing(env):
    """The hover network's world has no floor to stand on, so nothing about it changes."""
    env.reset(seed=0, options=dict(ON_TARGET, charge=0.5, charger=(4.0, 3.0)))
    for _ in range(30):
        _, _, _, _, info = env.step(trim(env))
    assert not info["charging"] and env.dyn.charge < 0.5


# ------------------------------------------------------ being told to land
def test_the_telemetry_has_the_order_to_land_and_the_feet_and_ends_with_what_racing_needs():
    assert tuple(TELEMETRY_FIELDS[25:27]) == ("land", "feet")  # (where they have been since the landing lesson)
    assert tuple(TELEMETRY_FIELDS[27:]) == ("fast_x", "fast_y", "fast_z", "pace")  # added last: older networks are not shown them
    env = landing_env()
    obs, _ = env.reset(seed=0, options=dict(ON_TARGET))
    assert obs["telemetry"][FIELD["land"]] == 0.0 and obs["telemetry"][FIELD["feet"]] == 0.0  # free to fly, and flying


def test_being_told_to_land_puts_the_waypoint_on_the_floor():
    env = landing_env()
    env.reset(seed=0, options=dict(ON_TARGET))
    env.set_landing((3.5, 2.5))
    stand = env.dyn.rest_height  # how high its middle is when it stands on its legs
    assert env.landing_spot == (3.5, 2.5) and env.waypoint == pytest.approx((3.5, 2.5, stand))
    assert env.readings.to_waypoint == pytest.approx((-0.5, -0.5, stand - 2.0), abs=1e-6)  # the sensors heard it too
    assert env.observe()["telemetry"][FIELD["land"]] == 1.0
    env.set_landing(None)  # free to fly again; where to is said with set_waypoint
    assert env.landing_spot is None and env.observe()["telemetry"][FIELD["land"]] == 0.0
    assert env.waypoint == pytest.approx((3.5, 2.5, stand))


def test_an_episode_can_start_already_told_to_land():
    env = landing_env()
    over = (4.0, 3.0, 1.5)
    obs, _ = env.reset(seed=0, options=dict(CALM, target=over, position=over, land=(3.5, 2.5)))
    assert env.landing_spot == (3.5, 2.5) and obs["telemetry"][FIELD["land"]] == 1.0
    assert env.waypoint == pytest.approx((3.5, 2.5, env.dyn.rest_height))
    assert obs["telemetry"][WAYPOINT] * 2.0 == pytest.approx((-0.5, -0.5, env.dyn.rest_height - 1.5), abs=1e-5)
    obs, _ = env.reset(seed=1, options=dict(ON_TARGET))  # the order does not outlast the episode
    assert env.landing_spot is None and obs["telemetry"][FIELD["land"]] == 0.0


def test_landing_cannot_be_ordered_where_the_floor_is_a_crash(env):
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.set_landing((4.0, 3.0))
    with pytest.raises(ValueError):
        env.reset(seed=0, options={"land": (4.0, 3.0)})
    env.set_landing(None)  # "fly" can always be said
    assert env.landing_spot is None


def test_the_feet_say_how_many_of_them_are_on_the_floor():
    env = landing_env()
    obs, _ = env.reset(seed=0, options={"on_ground": (2.0, 1.5)})
    assert env.readings.feet == 4 and obs["telemetry"][FIELD["feet"]] == 1.0
    for _ in range(45):  # take off
        obs, _, terminated, _, _ = env.step(np.full(4, 0.85, dtype=np.float32))
        assert not terminated
    assert env.dyn.z > 0.3 and env.readings.feet == 0 and obs["telemetry"][FIELD["feet"]] == 0.0
    # Coming down leaning to one side: the two feet on that side arrive first.
    start = (4.0, 3.0, env.dyn.rest_height + 0.03)
    env.reset(seed=0, options=dict(CALM, euler=(0.1, 0.0, 0.0), position=start, target=(4.0, 3.0, 2.0)))
    env.dyn.n[:] = [0.0] * 4
    counts = []
    for _ in range(20):
        obs, *_ = env.step(OFF)
        counts.append(float(obs["telemetry"][FIELD["feet"]]))
        assert obs["telemetry"][FIELD["feet"]] == env.dyn.feet_on_ground / 4
    assert counts[0] == 0.0 and 0.5 in counts and counts[-1] == 1.0  # none, then two of the four, then all


def told_to_stand(spot=(3.0, 2.0), on=(3.0, 2.0)):
    env = landing_env()
    env.reset(seed=0, options={"on_ground": on, "land": spot})
    return env


def rest_paid(env, throttle: float) -> float:
    return env.step(np.full(4, throttle, dtype=np.float32))[4]["reward_terms"]["rest"]


def test_standing_where_it_was_told_to_land_pays_more_the_less_throttle_it_holds():
    env = told_to_stand()
    pay, hover = env.config.reward.rest, hover_throttle(env.dyn)
    assert pay > 0.0
    assert rest_paid(env, 0.0) == pytest.approx(pay)  # motors off: all of it
    assert rest_paid(env, 0.5 * hover) == pytest.approx(0.5 * pay, rel=1e-3)
    assert rest_paid(env, 0.107) == pytest.approx(pay * (1.0 - 0.107 / hover), rel=1e-3)  # as little as the network can ask for
    assert rest_paid(env, 0.107) > 0.8 * pay


def test_standing_pays_nothing_unless_it_was_told_to_land_there():
    env = told_to_stand()
    assert rest_paid(env, 0.0) > 0.0
    env.set_landing(None)  # standing about when it should be flying
    assert rest_paid(env, 0.0) == 0.0
    env.set_landing((3.8, 2.0))  # told to land somewhere else, 80 cm away
    assert rest_paid(env, 0.0) == 0.0
    env.set_landing((3.3, 2.0))  # 30 cm from where it stands is still "there" (as for the charging station)
    assert rest_paid(env, 0.0) > 0.0


def test_hovering_over_the_spot_is_not_standing_on_it():
    env = landing_env()
    env.reset(seed=0, options=dict(CALM, target=(3.0, 2.0, 0.5), position=(3.0, 2.0, 0.5), land=(3.0, 2.0)))
    info = env.step(trim(env))[4]
    assert not info["landed"] and info["reward_terms"]["rest"] == 0.0


def fall(env, height: float) -> list[dict]:
    """Let the drone fall onto its legs from this far above where it stands. One info per step."""
    start = (4.0, 3.0, env.dyn.rest_height + height)
    env.reset(seed=0, options=dict(CALM, position=start, target=(4.0, 3.0, 2.0)))
    env.dyn.n[:] = [0.0] * 4
    return [env.step(OFF)[4] for _ in range(40)]


def test_meeting_the_floor_fast_costs_once_and_by_how_fast():
    env = landing_env()
    rw = env.config.reward
    steps = fall(env, 0.05)  # 5 cm: about 1 m/s
    hits = [info for info in steps if info["touchdown"] > 0.0]
    assert hits and 0.8 < hits[0]["touchdown"] < 1.2
    assert hits[0]["reward_terms"]["touchdown"] == pytest.approx(-rw.touchdown * (hits[0]["touchdown"] - rw.gentle))
    assert hits[0]["reward_terms"]["touchdown"] < -25.0
    for info in steps:  # nothing on any step in which the legs did not meet the floor
        if info["touchdown"] == 0.0:
            assert info["reward_terms"]["touchdown"] == 0.0
    assert len(hits) <= 3 and steps[-1]["landed"]  # (it may bounce once or twice)


def test_meeting_the_floor_gently_costs_nothing():
    env = landing_env()
    steps = fall(env, 0.003)  # 3 mm: about a quarter of a metre a second
    hits = [info for info in steps if info["touchdown"] > 0.0]
    assert hits and hits[0]["touchdown"] < env.config.reward.gentle
    assert all(info["reward_terms"]["touchdown"] == 0.0 for info in steps)


def test_a_touchdown_at_the_speed_that_breaks_the_legs_costs_about_as_much_as_a_crash():
    rw, cfg = DroneEnv().config.reward, EnvConfig()
    assert rw.touchdown * (cfg.hard_landing_speed - rw.gentle) == pytest.approx(-rw.crash, rel=0.05)


# ------------------------------------------------------ landing practice
def practising(share=1.0, **kwargs):
    env = DroneEnv(EnvConfig(landing=True, **kwargs))
    env.set_landing_practice(share)
    return env


def over_the_spot(env, point) -> bool:
    """Is this somewhere a practice take-off may go: the target, or lower down over the landing spot?"""
    if point == env.target:
        return True
    pad, floor = env._pad, env.dyn.rest_height
    return math.hypot(point[0] - pad[0], point[1] - pad[1]) <= 0.3 + 1e-9 and floor + 0.1 <= point[2] <= env.target[2]


def test_landing_practice_is_off_unless_asked_for_and_changes_nothing_when_off():
    plain, off = DroneEnv(EnvConfig(landing=True)), practising(0.0)
    for seed in range(4):
        a, _ = plain.reset(seed=seed)
        b, _ = off.reset(seed=seed)
        assert np.array_equal(a["telemetry"], b["telemetry"]) and np.array_equal(a["camera"], b["camera"])
        assert plain.landing_spot is None and off.landing_spot is None


def test_there_is_no_landing_practice_without_landing_legs():
    """The hover network's room has no floor to stand on: asking for practice changes nothing there."""
    plain, asked = DroneEnv(), DroneEnv()
    asked.set_landing_practice(1.0)
    for seed in range(4):
        a, _ = plain.reset(seed=seed)
        b, _ = asked.reset(seed=seed)
        assert np.array_equal(a["telemetry"], b["telemetry"])
        for _ in range(30):
            asked.step(trim(asked))
        assert asked.landing_spot is None


def test_a_landing_practice_episode_has_clear_floor_under_the_target_to_land_on():
    env = practising(num_obstacles=8)
    standing = told_to_stay = low_takeoffs = 0
    for seed in range(100):
        obs, info = env.reset(seed=seed)
        pad, target = env._pad, env.target
        width, depth, _ = env.config.arena
        assert 0.7 <= pad[0] <= width - 0.7 and 0.7 <= pad[1] <= depth - 0.7  # room to land
        assert math.hypot(pad[0] - target[0], pad[1] - target[1]) <= 0.3 + 1e-9  # all but straight under the target
        for x0, y0, z0, x1, y1, _ in env.world.obstacles.tolist():
            gap = math.hypot(max(x0 - pad[0], 0.0, pad[0] - x1), max(y0 - pad[1], 0.0, pad[1] - y1))
            assert gap > 0.6 or z0 > 1.0, f"seed {seed}"
        telemetry = obs["telemetry"]
        if info["landed"]:  # this one begins standing on the spot
            standing += 1
            assert max(env.dyn.n) == 0.0 and env.dyn.position == pytest.approx((*pad, env.dyn.rest_height))
            assert telemetry[FIELD["feet"]] == 1.0
            if env.landing_spot is not None:  # told to stay there for now
                told_to_stay += 1
                assert env.landing_spot == pad and telemetry[FIELD["land"]] == 1.0
            else:  # free to fly at once: to its target, or to somewhere lower over the spot
                assert telemetry[FIELD["land"]] == 0.0 and over_the_spot(env, env.waypoint)
                low_takeoffs += env.waypoint != env.target
        else:
            assert env.landing_spot is None and env.waypoint == env.target
            assert telemetry[FIELD["land"]] == 0.0 and telemetry[FIELD["feet"]] == 0.0
    assert 24 <= standing <= 56  # about two in five
    assert 0.25 * standing <= told_to_stay <= 0.75 * standing  # about half of those
    assert low_takeoffs >= 3  # and some of the rest are sent only a little way up


def test_landing_practice_can_be_kept_to_a_share_of_the_episodes():
    env = practising(0.5, num_obstacles=0)
    practised = 0
    for seed in range(60):
        env.reset(seed=seed)
        practised += env._landing_now
    assert 20 <= practised <= 40


def orders(env, seconds: float = 20.0) -> list[bool]:
    """Fly a practice episode with the flight controller. For each step: was the drone told to be down?"""
    controller, told = FlightController.for_drone(env.dyn), []
    for _ in range(int(seconds / env.dt)):
        _, _, terminated, _, _ = env.step(np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32))
        assert not terminated
        told.append(env.landing_spot is not None)
        if told[-1]:
            assert env.waypoint == pytest.approx((*env._pad, env.dyn.rest_height))
        else:
            assert over_the_spot(env, env.waypoint)
    return told


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_landing_practice_sends_it_down_and_up_and_down_again(seed):
    env = practising(num_obstacles=0)
    env.reset(seed=seed)
    began_down = env.landing_spot is not None
    told = orders(env)
    switches = [i for i in range(1, len(told)) if told[i] != told[i - 1]]
    assert len(switches) >= 2 and True in told and False in told
    # The first order comes soon: within 4 s if it began told to stand, within 7 s otherwise.
    assert switches[0] * env.dt <= (4.0 if began_down else 7.0) + 0.05
    for first, second in zip(switches, switches[1:]):
        lasted = (second - first) * env.dt
        low, high = (5.0, 9.0) if told[first] else (3.0, 7.0)  # down for 5 to 9 s, up for 3 to 7 s
        assert low - 0.05 <= lasted <= high + 0.05


def test_points_can_be_kept_clear_of_the_course():
    env = DroneEnv(EnvConfig(num_obstacles=8))
    point = (2.0, 2.0, 1.0)

    def nearest(options) -> float:
        gaps = []
        for seed in range(12):
            env.reset(seed=seed, options={"terrain": "pillars", **options})
            for box in env.world.obstacles.tolist():
                gaps.append(math.dist(point, np.clip(point, box[:3], box[3:])))
        return min(gaps)

    assert nearest({}) < 0.3  # left alone, some course puts a pillar there
    assert nearest({"keep_clear": [point]}) > 1.0


def test_half_of_the_practice_take_offs_go_only_a_little_way_up():
    """Whether it flies or stands has to depend on what it was told, not on how far off the waypoint is."""
    env = practising(num_obstacles=0)
    heights, to_target = [], 0
    for seed in range(40):
        env.reset(seed=seed)
        controller, was_told = FlightController.for_drone(env.dyn), env.landing_spot is not None
        for _ in range(900):
            _, _, terminated, _, _ = env.step(np.array(controller.hold_position(env.readings, env.dt), dtype=np.float32))
            if terminated:
                break
            if was_told and env.landing_spot is None:  # it has just been told to take off: where to?
                assert over_the_spot(env, env.waypoint)
                to_target += env.waypoint == env.target
                heights.append(env.waypoint[2] - env.dyn.rest_height)
                break
            was_told = env.landing_spot is not None
    assert len(heights) >= 30
    assert 0.25 * len(heights) <= to_target <= 0.75 * len(heights)
    hops = len(heights) - to_target
    assert min(heights) < 0.25 and sum(height < 0.6 for height in heights) >= 0.3 * hops  # many hardly off the floor


# ---------------------------------------------------------------- standing on top of things
BLOCK = (3.0, 2.0, 0.0, 5.0, 4.0, 1.0)  # 2 m square and 1 m tall, in the middle of the room
STILL = np.zeros(4, dtype=np.float32)


def room_with_a_block(landing=True, noise=False, **options):
    env = DroneEnv(EnvConfig(landing=landing, noise=SensorNoise() if noise else SensorNoise.none(), episode_seconds=1e9))
    env.reset(seed=1, options={"obstacles": [BLOCK], "target": (4.0, 3.0, 2.0), **options})
    return env


def test_the_legs_can_stand_on_top_of_a_box():
    env = room_with_a_block()
    env.reset(seed=1, options=dict(CALM, obstacles=[BLOCK], target=(4.0, 3.0, 2.0),
                                   position=(4.0, 3.0, 1.0 + env.dyn.rest_height + 0.2)))  # fmt: skip
    for _ in range(120):  # dropped from 20 cm above it, motors off
        _, _, crashed, _, _ = env.step(STILL)
        assert not crashed
    assert env.landed and env.crash is None and env.dyn.feet_on_ground == 4
    assert env.dyn.z == pytest.approx(1.0 + env.dyn.rest_height, abs=2e-3)
    assert env.dyn.support == [1.0] * 4 and env.readings.below == 0.0
    assert math.hypot(*env.dyn.velocity) < 1e-3  # and it stays there


def test_without_landing_legs_the_top_of_a_box_is_a_crash_as_it_always_was():
    env = room_with_a_block(landing=False)
    env.reset(seed=1, options=dict(CALM, obstacles=[BLOCK], target=(4.0, 3.0, 2.0), position=(4.0, 3.0, 1.3)))
    crashed = False
    for _ in range(120):
        _, _, crashed, _, _ = env.step(STILL)
        if crashed:
            break
    assert crashed and env.crash == "obstacle"


def test_an_episode_can_start_standing_on_a_box_or_on_the_floor_under_one():
    env = room_with_a_block(on_ground=(4.0, 3.0))
    assert env.dyn.z == pytest.approx(1.0 + env.dyn.rest_height) and env.landed and env.dyn.feet_on_ground == 4
    for _ in range(60):
        env.step(STILL)
    assert env.crash is None and env.dyn.z == pytest.approx(1.0 + env.dyn.rest_height, abs=1e-3)
    # A slab overhead is not ground: said to be on the floor, that is where it stands.
    slab = (3.0, 2.0, 2.0, 5.0, 4.0, 2.25)
    env.reset(seed=1, options={"obstacles": [slab], "on_ground": (4.0, 3.0, 0.0)})
    assert env.dyn.z == pytest.approx(env.dyn.rest_height)
    env.reset(seed=1, options={"obstacles": [slab], "on_ground": (4.0, 3.0, 2.25)})
    assert env.dyn.z == pytest.approx(2.25 + env.dyn.rest_height)


def test_it_can_take_off_from_a_box_and_land_on_it_again():
    env = room_with_a_block(on_ground=(4.0, 3.0), euler=(0.0, 0.0, 0.0))
    pilot = FlightController.for_drone(env.dyn)
    for _ in range(240):
        env.step(np.array(pilot.hold_position(env.readings, env.dt), dtype=np.float32))
    assert env.crash is None and env.dyn.z == pytest.approx(2.0, abs=0.05) and env.readings.below > 0.8
    for _ in range(600):
        if env.landed:
            break
        env.step(np.array(pilot.fly_velocity(env.readings, (0.0, 0.0, -0.4), env.dt), dtype=np.float32))
    assert env.landed and env.crash is None and env.dyn.z == pytest.approx(1.0 + env.dyn.rest_height, abs=5e-3)
    assert env.touchdown_speed < 0.6


def test_two_feet_over_the_edge_of_a_box_is_not_standing_on_it():
    env = room_with_a_block(on_ground=(4.96, 3.0), euler=(0.0, 0.0, 0.0))
    assert sorted(env.dyn.support) == [0.0, 0.0, 1.0, 1.0]
    crashed = False
    for _ in range(180):
        _, _, crashed, _, _ = env.step(STILL)
        if crashed:
            break
    assert crashed and env.crash == "obstacle"  # it tips over the edge, and its body meets the corner


@pytest.mark.parametrize("low, hits", [(0.05, True), (0.3, True), (0.005, False), (-0.05, False)])
def test_only_coming_down_onto_a_box_is_landing_on_it(low, hits):
    """A foot that arrives over a box from the side, lower than its top, has flown into it."""
    env = room_with_a_block()
    # The front feet are 2 cm inside the edge of the box, and ``low`` below its top.
    env.reset(seed=1, options=dict(CALM, obstacles=[BLOCK], target=(4.0, 3.0, 2.0),
                                   position=(2.93, 3.0, 1.0 + env.dyn.foot_drop - low)))  # fmt: skip
    _, _, crashed, _, _ = env.step(trim(env))
    assert crashed == hits
    assert env.crash == ("obstacle" if hits else None)
    assert sorted(env.dyn.support) == ([0.0] * 4 if hits else [0.0, 0.0, 1.0, 1.0])


def test_a_hard_landing_on_a_box_breaks_the_legs_as_it_does_on_the_floor():
    env = room_with_a_block()
    env.reset(seed=1, options=dict(CALM, obstacles=[BLOCK], target=(4.0, 3.0, 2.0),
                                   position=(4.0, 3.0, 1.0 + env.dyn.rest_height + 0.5)))  # fmt: skip
    env.dyn.vz = -2.5
    crashed = False
    for _ in range(60):
        _, _, crashed, _, _ = env.step(STILL)
        if crashed:
            break
    assert crashed and env.crash == "hard landing"


def test_the_rotors_feel_the_ground_effect_over_a_box():
    thrust = []
    for x in (4.0, 2.0):  # 10 cm above the top of the box, and at the same height beside it
        env = room_with_a_block()
        env.reset(seed=1, options=dict(CALM, obstacles=[BLOCK], target=(4.0, 3.0, 2.0),
                                       position=(x, 3.0, 1.0 + env.dyn.rest_height + 0.10)))  # fmt: skip
        env.step(trim(env))
        thrust.append(sum(env.dyn.thrust))
    assert thrust[0] > 1.005 * thrust[1]


def test_a_charging_station_can_be_put_on_top_of_a_box():
    env = room_with_a_block(on_ground=(4.0, 3.0), charge=0.3, charger=(4.0, 3.0, 1.0))
    for _ in range(330):
        env.step(STILL)
    assert env.on_charger and env.dyn.charge == 1.0 and env.charger == (4.0, 3.0) and env.charger_height == 1.0
    # Standing on the floor beside the box is not standing on the station.
    env = room_with_a_block(on_ground=(5.3, 3.0), charge=0.3, charger=(4.9, 3.0, 1.0))
    for _ in range(120):
        env.step(STILL)
    assert not env.on_charger and env.dyn.charge == pytest.approx(0.3, abs=1e-3)


def test_a_station_on_the_floor_charges_whatever_hangs_over_it():
    """A block overhead is not the ground: this once stopped a station under one from charging."""
    overhead = (3.0, 2.0, 2.5, 5.0, 4.0, 3.0)
    env = DroneEnv(EnvConfig(landing=True, episode_seconds=1e9))
    env.reset(seed=1, options={"obstacles": [overhead], "on_ground": (4.0, 3.0, 0.0), "charge": 0.3, "charger": (4.0, 3.0)})
    for _ in range(330):
        env.step(STILL)
    assert env.on_charger and env.dyn.charge == 1.0 and env.charger_height == 0.0


def test_a_box_out_of_reach_changes_nothing_about_standing_and_flying():
    """The ground under the feet is only looked for among the boxes near the drone."""
    flights = []
    for boxes in ([], [(6.5, 4.5, 0.0, 7.5, 5.5, 1.0)]):
        env = DroneEnv(EnvConfig(landing=True, noise=SensorNoise.none(), episode_seconds=1e9))
        env.reset(seed=2, options={"obstacles": boxes, "on_ground": (2.0, 2.0), "euler": (0.0, 0.0, 0.3), "target": (2.5, 2.0, 1.0)})
        pilot = FlightController.for_drone(env.dyn)
        states = []
        for step in range(300):
            action = STILL if step < 30 else np.array(pilot.hold_position(env.readings, env.dt), dtype=np.float32)
            env.step(action)
            states.append((*env.dyn.position, *env.dyn.velocity, *env.dyn.quat))
        flights.append(states)
    assert flights[0] == flights[1]  # exactly, not just nearly


def test_a_throttle_that_is_not_a_number_is_left_as_it_was(env):
    """A network gone wrong can say "not a number". The reward used to become not-a-number too, for two steps."""
    env.reset(seed=0)
    env.step(np.array([0.6, 0.5, 0.4, 0.3], dtype=np.float32))
    was = list(env.dyn.cmd)
    for action in ([np.nan, 0.2, np.nan, 0.9], [np.nan] * 4, [np.inf, -np.inf, np.nan, 0.5]):
        observation, reward, terminated, truncated, info = env.step(np.array(action, dtype=np.float32))
        wanted = [old if math.isnan(new) else min(1.0, max(0.0, new)) for old, new in zip(was, action)]
        assert env.dyn.cmd == pytest.approx(wanted)
        assert math.isfinite(reward) and all(math.isfinite(v) for v in info["reward_terms"].values())
        assert np.isfinite(observation["telemetry"]).all()
        was = list(env.dyn.cmd)
