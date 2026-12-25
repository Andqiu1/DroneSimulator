"""Watch a trained network fly, or measure how good it is.

    python evaluate.py checkpoints/hover_latest.zip                # watch it fly
    python evaluate.py checkpoints/hover_latest.zip --episodes 30  # no window: score it against the PID controller
    python evaluate.py --pid                                       # watch the classical PID controller instead

Missions: a seeded obstacle course to cross, on a path the planner finds (see env/pathfinder.py):
    python evaluate.py --pid --mission --seed 7                    # watch mission 7 (the same course every time)
    python evaluate.py --pid --mission --terrain walls             # only courses made of walls with doorways
    python evaluate.py checkpoints/hover_latest.zip --mission --episodes 20     # score 20 missions, both pilots
    python evaluate.py --pid --mission --explore --seed 7          # the drone is NOT told the course: it maps it
                                                                   # with its camera and re-plans as it goes

Harder tests, for the later lessons (add them to the scoring line):
    --spawn-radius 1.5 --spawn-speed 2     thrown in from farther away and faster: does it stop dead on the target?
    --wind 4                               a different steady wind of up to 4 m/s, with gusts, in every episode
    --turn                                 told to face a new heading, then to look right round: does it turn on the spot?
    --knock                                knocked hard in mid-hover: how soon is it back on its target?
    --charge 0.5                           the battery starts half used: the same throttle lifts less (hover scoring only)
    --whole-battery                        one hover from a full battery until it is flat, about 15 minutes of flying
                                           (no --episodes needed; --drain 10 uses the battery up ten times as fast)

Keys while watching:
    SPACE  knock the drone (a shove and a spin)     G  gust of wind
    O      drop a surprise obstacle into the room   R  new episode
    P      swap pilots: neural network <-> PID      C  show what the camera can see
    N      (missions) the next course
    V      next view: room, third person, first     Q / E  walk around the room
    ESC    quit
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from controllers import FlightController, new_mission
from env import TELEMETRY_FIELDS, DroneEnv, EnvConfig, terrain
from env.drone_env import LOOK_ROUND
from env.dynamics import BatteryParams
from env.factory import hover_throttle, to_throttle

FACE = TELEMETRY_FIELDS.index("face_x")  # where "which way to face" sits in the telemetry


class NetworkPilot:
    """Flies with a trained PPO network loaded from a .zip file."""

    name = "network"

    def __init__(self, path: str, env: DroneEnv):
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)  # one small picture at a time: extra threads only get in the way
        self.model = PPO.load(path, device="cpu")
        self.hover = hover_throttle(env.dyn)
        # Networks trained before an input existed (the drift memory, then
        # "which way to face") take fewer telemetry numbers. They are simply
        # not shown the newer ones.
        self.inputs = self.model.observation_space["telemetry"].shape[0]
        self.bearing: float | None = None

    @property
    def can_look(self) -> bool:
        """Was this network taught to point its nose (and so its camera) where it is told?"""
        return self.inputs > FACE

    def reset(self) -> None:
        self.bearing = None

    def look(self, bearing: float | None) -> None:
        """Turn the nose to this compass bearing. None: nobody minds. (Only a network that ``can_look`` will.)"""
        self.bearing = bearing

    def act(self, observation: dict, env: DroneEnv) -> np.ndarray:
        telemetry = observation["telemetry"][: self.inputs]
        if self.can_look:  # tell it where to face, the same way the simulator tells it everything else
            env.set_heading(self.bearing)
            telemetry = telemetry.copy()
            telemetry[FACE : FACE + 2] = env.facing(env.readings.euler[2])
        action, _ = self.model.predict({**observation, "telemetry": telemetry}, deterministic=True)  # no exploration noise
        return to_throttle(action, self.hover)


class PidPilot:
    """Flies with the hand-built cascaded PID flight controller (the baseline)."""

    name = "PID"
    can_look = True

    def __init__(self, env: DroneEnv):
        self.controller = FlightController.for_drone(env.dyn)
        self.bearing: float | None = None

    def reset(self) -> None:
        self.controller.reset()
        self.bearing = None

    def look(self, bearing: float | None) -> None:
        """Turn the nose (and with it the camera) to this compass bearing. None: keep the present heading."""
        self.bearing = bearing

    def act(self, observation: dict, env: DroneEnv) -> np.ndarray:
        turn = 0.0
        if self.bearing is not None and self.controller.yaw_target is not None:
            error = self.bearing - self.controller.yaw_target
            error = math.atan2(math.sin(error), math.cos(error))  # the short way round
            turn = max(-2.0, min(2.0, 3.0 * error))
        return np.array(self.controller.hold_position(env.readings, env.dt, turn), dtype=np.float32)


# ---------------------------------------------------------------------- scoring
def fly_episode(env: DroneEnv, pilot, seed: int, charge: float = 1.0) -> dict:
    """Fly one whole episode and report how it went. ``charge``: how full the battery is at the start."""
    observation, info = env.reset(seed=seed, options={"charge": charge})
    pilot.reset()
    target = np.array(env.target)
    approach = target - np.array(env.dyn.position)  # the line it flies in along
    approach /= max(1e-9, float(np.linalg.norm(approach)))
    distance, tilt, total_reward, past = [], [], 0.0, 0.0
    while True:
        observation, reward, terminated, truncated, info = env.step(pilot.act(observation, env))
        total_reward += reward
        distance.append(info["distance"])
        tilt.append(info["state"]["tilt"])
        past = max(past, float((np.array(env.dyn.position) - target) @ approach))
        if terminated or truncated:
            break
    distance, tilt = np.array(distance), np.array(tilt)
    last = int(5.0 / env.dt)  # the final five seconds
    away = np.flatnonzero(distance > 0.15)  # "settled" = within 15 cm of the target for good
    return {
        "crashed": info["crash"] is not None,
        "seconds": len(distance) * env.dt,
        "reward": total_reward,
        "settle": (away[-1] + 1) * env.dt if len(away) else 0.0,
        "error": float(distance[-last:].mean()),
        "past": past,
        "tilt": float(np.degrees(tilt[-last:].mean())),
    }


def score(
    pilots, episodes: int, seed: int, spawn_radius=None, spawn_speed=None, wind: float = 0.0, charge: float = 1.0
) -> None:
    env = DroneEnv()
    env.set_spawn(spawn_radius, spawn_speed)
    env.set_wind_strength(wind)
    print(f"{episodes} episodes of {env.config.episode_seconds:.0f} s each, same starting conditions for every pilot")
    print(f"thrown in from up to {env.spawn_radius:.1f} m away at up to {env.spawn_speed:.1f} m/s, wind up to {wind:.0f} m/s")
    print(f"the battery starts {100 * charge:.0f}% full\n" if charge < 1.0 else "")
    print(
        f"{'pilot':<9}{'crashes':>9}{'reward':>9}{'settles in':>12}{'flies past by':>15}"
        f"{'final error':>13}{'worst':>9}{'final tilt':>12}"
    )
    for pilot in pilots:
        runs = [fly_episode(env, pilot, seed + i, charge) for i in range(episodes)]
        flown = [r for r in runs if not r["crashed"]]
        row = f"{pilot.name:<9}{len(runs) - len(flown):>6}/{episodes:<2}{np.mean([r['reward'] for r in runs]):>9.0f}"
        if flown:
            settled = [r["settle"] for r in flown if r["settle"] < r["seconds"] - 1.0]
            settle = f"{np.median(settled):.1f} s" if len(settled) > len(flown) / 2 else "never"
            row += (
                f"{settle:>12}{100 * np.mean([r['past'] for r in flown]):>12.1f} cm"
                f"{100 * np.mean([r['error'] for r in flown]):>10.1f} cm"
                f"{100 * max(r['error'] for r in flown):>6.1f} cm{np.mean([r['tilt'] for r in flown]):>8.1f} deg"
            )
        print(row)
    print("\nreward: total per episode (higher is better).  settles in: time until it stays within 15 cm.")
    print("flies past by: how far beyond the target it goes before coming back, along the line it flew in on.")
    print("final error / tilt: average over the last 5 s.  worst: the worst episode's final error.")


BATTERY_MARKS = (0.9, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05, 0.02)  # how full the battery is when the distance is noted


def fly_battery(pilot, seed: int, drain: float = 1.0) -> dict:
    """One hover from a full battery until it is flat: how well does the pilot hold its place as the voltage falls?

    ``drain``: use the battery up this many times as fast (1 = the real thing, about 15 minutes in the air).
    """
    env = DroneEnv(EnvConfig(num_obstacles=0, episode_seconds=1e9, battery=BatteryParams(drain_scale=drain)))
    observation, info = env.reset(seed=seed)
    pilot.reset()
    marks, noted = list(BATTERY_MARKS), {}
    steps, recent, furthest = 0, [], 0.0
    last = int(5.0 / env.dt)  # each note is the average of the five seconds before it
    while env.dyn.charge > 0.0:
        observation, _, terminated, truncated, info = env.step(pilot.act(observation, env))
        steps += 1
        recent = (recent + [info["distance"]])[-last:]
        if steps * env.dt > 10.0:  # after it has had time to arrive
            furthest = max(furthest, info["distance"])
        if marks and env.dyn.charge <= marks[0]:
            noted[marks.pop(0)] = float(np.mean(recent))
        if terminated or truncated:
            break
    return {"crashed": info["crash"] is not None, "seconds": steps * env.dt, "noted": noted, "furthest": furthest}


def score_battery(pilots, seed: int, drain: float = 1.0) -> None:
    print("one hover each, from a full battery until it is flat" + (f" (used up {drain:g} times as fast)" if drain != 1.0 else ""))
    runs = [fly_battery(pilot, seed, drain) for pilot in pilots]
    print(f"\n{'battery at':<16}" + "".join(f"{pilot.name:>14}" for pilot in pilots))
    for mark in BATTERY_MARKS:
        row = [f"{100 * run['noted'][mark]:.1f} cm" if mark in run["noted"] else "crashed" for run in runs]
        print(f"{f'{100 * mark:.0f}%':<16}" + "".join(f"{cell:>14}" for cell in row))
    print(f"{'furthest away':<16}" + "".join(f"{f'{100 * run['furthest']:.1f} cm':>14}" for run in runs))
    print(f"{'in the air for':<16}" + "".join(f"{f'{run['seconds'] / 60:.1f} min':>14}" for run in runs))
    print(f"{'crashed':<16}" + "".join(f"{'yes' if run['crashed'] else 'no':>14}" for run in runs))
    print("\nat each battery level: the distance from the target, averaged over the five seconds before it.")
    print("furthest away: the furthest from the target at any moment after the first 10 s.")


KNOCK_AT = 8.0  # s into the episode: long enough for either pilot to be hovering steadily


def fly_knock(env: DroneEnv, pilot, seed: int) -> dict:
    """One episode of hovering, with a hard knock at 8 s: a sudden shove and a sudden spin.

    The shove is up to 1.5 m/s sideways (less up or down) and the spin up to
    4 rad/s about each axis, both drawn from the seed, so every pilot takes
    the same knocks.
    """
    observation, info = env.reset(seed=seed)
    pilot.reset()
    rng = np.random.default_rng(seed)
    shove = rng.uniform(-1.5, 1.5, 3) * (1.0, 1.0, 0.4)
    spin = rng.uniform(-4.0, 4.0, 3)
    at, distance = int(KNOCK_AT / env.dt), []
    for step in range(int(env.config.episode_seconds / env.dt)):
        if step == at:
            env.dyn.apply_impulse(dv=shove, domega=spin)
        observation, _, terminated, truncated, info = env.step(pilot.act(observation, env))
        distance.append(info["distance"])
        if terminated or truncated:
            break
    after = np.array(distance[at:])
    away = np.flatnonzero(after > 0.15)
    return {
        "crashed": info["crash"] is not None,
        "before": float(np.mean(distance[at - int(1.0 / env.dt) : at])) if len(distance) >= at else math.nan,
        "pushed": float(after.max(initial=0.0)),
        "back": (away[-1] + 1) * env.dt if len(away) else 0.0,
        "error": float(np.mean(distance[-int(5.0 / env.dt) :])),
    }


def score_knocks(pilots, episodes: int, seed: int) -> None:
    env = DroneEnv()
    print(f"{episodes} episodes: hover, then at {KNOCK_AT:.0f} s a shove of up to 1.5 m/s and a spin of up to 4 rad/s\n")
    print(f"{'pilot':<9}{'crashes':>9}{'knocked off by':>16}{'worst':>9}{'back within 15 cm after':>25}{'worst':>8}{'final error':>13}")
    for pilot in pilots:
        runs = [fly_knock(env, pilot, seed + i) for i in range(episodes)]
        flown = [r for r in runs if not r["crashed"]]
        row = f"{pilot.name:<9}{len(runs) - len(flown):>6}/{episodes:<2}"
        if flown:
            row += (
                f"{100 * np.mean([r['pushed'] for r in flown]):>13.0f} cm{100 * max(r['pushed'] for r in flown):>6.0f} cm"
                f"{np.median([r['back'] for r in flown]):>23.1f} s{max(r['back'] for r in flown):>6.1f} s"
                f"{100 * np.mean([r['error'] for r in flown]):>10.1f} cm"
            )
        print(row)
    print("\nknocked off by: the furthest the knock carried it from its target.  back within 15 cm after: how long")
    print("until it was back and stayed (the middle episode, and the worst).  final error: average over the last 5 s.")


def fly_turns(env: DroneEnv, pilot, seed: int) -> dict:
    """One episode of turning on the spot: face a new heading, then look right round.

    0 to 4 s    settle on the target, facing any way it likes
    4 to 10 s   "face this compass bearing" (somewhere between 60 and 180 degrees away, either side)
    10 to 16 s  "look right round": the heading asked for stays ahead of the nose however far it turns
    """
    observation, info = env.reset(seed=seed)
    pilot.reset()
    rng = np.random.default_rng(seed)
    swing = float(rng.uniform(math.radians(60.0), math.pi) * rng.choice([-1.0, 1.0]))
    way_round = float(rng.choice([-1.0, 1.0]))
    wanted, off, distance, turned = None, [], [], 0.0
    yaw_before = env.dyn.euler[2]
    for step in range(int(16.0 / env.dt)):
        now = step * env.dt
        yaw = env.dyn.euler[2]
        if step == int(4.0 / env.dt):
            wanted = yaw + swing
        if now >= 10.0:
            turned += way_round * math.atan2(math.sin(yaw - yaw_before), math.cos(yaw - yaw_before))
            pilot.look(env.readings.euler[2] + way_round * LOOK_ROUND)
        elif wanted is not None:
            pilot.look(wanted)
            off.append(abs(math.atan2(math.sin(wanted - yaw), math.cos(wanted - yaw))))
        yaw_before = yaw
        observation, _, terminated, _, info = env.step(pilot.act(observation, env))
        distance.append(info["distance"])
        if terminated:
            break
    off, distance = np.array(off), np.array(distance)
    away = np.flatnonzero(off > math.radians(10.0))  # "facing it" = within 10 degrees for good
    return {
        "crashed": info["crash"] is not None,
        "swing": abs(swing),
        "facing_after": (away[-1] + 1) * env.dt if len(away) else 0.0,
        "faced": len(off) > 0 and (len(away) == 0 or away[-1] < len(off) - int(1.0 / env.dt)),
        "off": float(np.degrees(off[-int(2.0 / env.dt) :].mean())) if len(off) else math.nan,
        "wander_facing": float(distance[int(4.0 / env.dt) : int(10.0 / env.dt)].max(initial=0.0)),
        "round_rate": turned / 6.0,
        "wander_round": float(distance[int(10.0 / env.dt) :].max(initial=0.0)),
    }


def score_turning(pilots, episodes: int, seed: int) -> None:
    env = DroneEnv()
    print(f"{episodes} episodes: hover, then face a new heading (60 to 180 degrees away), then look right round\n")
    print(
        f"{'pilot':<9}{'crashes':>9}{'faced it':>10}{'within 10 deg after':>21}{'heading error':>15}"
        f"{'moved off by':>14}{'looks round at':>16}{'moved off by':>14}"
    )
    for pilot in pilots:
        if not pilot.can_look:
            print(f"{pilot.name:<9}was not taught to turn where it is told")
            continue
        runs = [fly_turns(env, pilot, seed + i) for i in range(episodes)]
        flown = [r for r in runs if not r["crashed"]]
        row = f"{pilot.name:<9}{len(runs) - len(flown):>6}/{episodes:<2}"
        if flown:
            faced = [r for r in flown if r["faced"]]
            after = f"{np.mean([r['facing_after'] for r in faced]):.1f} s" if faced else "never"
            row += (
                f"{len(faced):>7}/{episodes:<2}{after:>21}{np.mean([r['off'] for r in flown]):>11.1f} deg"
                f"{100 * np.mean([r['wander_facing'] for r in flown]):>11.1f} cm"
                f"{np.degrees(np.mean([r['round_rate'] for r in flown])):>10.0f} deg/s"
                f"{100 * np.mean([r['wander_round'] for r in flown]):>11.1f} cm"
            )
        print(row)
    print("\nfaced it: ended up within 10 degrees of the heading asked for.  within 10 deg after: how long that took.")
    print("heading error: average over the last 2 s of facing.  moved off by: the furthest it strayed from its")
    print("target while turning.  looks round at: how fast it turns when asked to keep turning.")


# ---------------------------------------------------------------------- missions
MISSION_SECONDS = 45.0
EXPLORE_SECONDS = 90.0  # finding the way with a camera takes longer than being told it


def clearance(env: DroneEnv) -> float:
    """How far (m) the nearest part of the drone is from the nearest obstacle, wall, floor or ceiling."""
    points = env.hull_points()
    gap = min(float(points.min()), float((np.array(env.world.size) - points).min()))
    for box in env.world.obstacles:
        gap = min(gap, float(np.linalg.norm(points - np.clip(points, box[:3], box[3:]), axis=1).min()))
    return gap


def fly_mission(env: DroneEnv, pilot, seed: int, style: str, explore: bool = False) -> dict:
    """Fly one mission: cross course ``seed`` along the planned path and stop on the goal."""
    navigator = new_mission(env, seed, style, explore)
    pilot.reset()
    goal = np.array(navigator.goal)
    planned = navigator.follower.length  # the first plan (an explorer's is a hopeful guess)
    closest, past, arrived_at, total_reward, flown = math.inf, 0.0, None, 0.0, 0.0
    before = np.array(env.dyn.position)
    while True:
        navigator.update()  # move the carrot along the path (and plan again if the way is blocked)
        if pilot.can_look:
            pilot.look(navigator.heading())  # face the way it is going, so the camera sees what is coming
        _, reward, terminated, truncated, info = env.step(pilot.act(env.observe(), env))
        total_reward += reward
        now = np.array(env.dyn.position)
        flown, before = flown + float(np.linalg.norm(now - before)), now
        closest = min(closest, clearance(env))
        if len(navigator.path) >= 2 and not navigator.partial:  # how far beyond the goal, along the way it came in
            final_leg = goal - np.array(navigator.path[-2])
            past = max(past, float((now - goal) @ final_leg) / max(1e-9, float(np.linalg.norm(final_leg))))
        stopped = np.linalg.norm(env.dyn.velocity) < 0.1
        if arrived_at is None and navigator.arrived and stopped:
            arrived_at = env.steps * env.dt
        # Two seconds after arriving, see whether it stayed.
        if terminated or truncated or (arrived_at is not None and env.steps * env.dt >= arrived_at + 2.0):
            break
        if navigator.gave_up and stopped:
            break
    return {
        "crashed": info["crash"] is not None,
        "arrived": arrived_at is not None and info["crash"] is None,
        "gave_up": navigator.gave_up and info["crash"] is None,
        "seconds": arrived_at,
        "planned": planned,
        "flown": flown,
        "closest": closest,
        "past": past,
        "error": float(np.linalg.norm(np.array(env.dyn.position) - goal)),
        "style": env.terrain_built,
        "reward": total_reward,
        "plans": navigator.plans,
    }


def score_missions(pilots, episodes: int, seed: int, style: str, explore: bool = False, wind: float = 0.0) -> None:
    env = DroneEnv(EnvConfig(episode_seconds=EXPLORE_SECONDS if explore else MISSION_SECONDS))
    env.set_wind_strength(wind)
    print(f"{episodes} missions: cross a seeded course ({style}) on the planned path and stop on the goal")
    if wind > 0.0:
        print(f"in a different steady wind of up to {wind:.0f} m/s, with gusts, on every mission")
    if explore:
        print("the course is NOT known in advance: the map is built from the camera on the way")
    print(f"seeds {seed} to {seed + episodes - 1}, the same courses for every pilot\n")
    print(
        f"{'pilot':<9}{'arrived':>9}{'crashes':>9}{'time':>8}{'path':>8}{'flown':>8}{'speed':>10}"
        f"{'closest':>9}{'flies past by':>15}{'final error':>13}{'plans':>7}" + (f"{'gave up':>9}" if explore else "")
    )
    for pilot in pilots:
        runs = [fly_mission(env, pilot, seed + i, style, explore) for i in range(episodes)]
        done = [r for r in runs if r["arrived"]]
        row = f"{pilot.name:<9}{len(done):>6}/{episodes:<2}{sum(r['crashed'] for r in runs):>6}/{episodes:<2}"
        if done:
            seconds, flown = np.mean([r["seconds"] for r in done]), np.mean([r["flown"] for r in done])
            row += (
                f"{seconds:>6.1f} s{np.mean([r['planned'] for r in done]):>6.1f} m{flown:>6.1f} m{flown / seconds:>6.1f} m/s"
                f"{100 * min(r['closest'] for r in runs):>6.0f} cm{100 * np.mean([r['past'] for r in done]):>12.1f} cm"
                f"{100 * np.mean([r['error'] for r in done]):>10.1f} cm{np.mean([r['plans'] for r in done]):>7.1f}"
            )
            if explore:
                row += f"{sum(r['gave_up'] for r in runs):>6}/{episodes:<2}"
        print(row)
        for i, r in enumerate(runs):
            if not r["arrived"]:
                why = "crashed" if r["crashed"] else "gave up (hovering safely)" if r["gave_up"] else "did not arrive in time"
                print(f"{'':<9}mission {seed + i} ({r['style']}): {why}")
            elif r["closest"] < 0.2:
                print(f"{'':<9}mission {seed + i} ({r['style']}): a close call, {100 * r['closest']:.0f} cm from something")
    print("\ntime, path, flown, speed: averages over the missions that arrived.  path: length of the planned path.")
    print("closest: the nearest any part of the drone came to anything, in any mission.")
    print("flies past by: how far beyond the goal it goes before coming back.  final error: 2 s after arriving.")
    print("plans: how many times the path was planned per mission (more than 1 = it met something unexpected).")
    if explore:
        print("gave up: found no way it could check with its camera, and stopped to hover rather than fly blind.")


# ---------------------------------------------------------------------- watching
def watch(
    pilots, seed: int | None, max_frames: int, screenshot: str, mission: str = "", explore: bool = False, wind: float = 0.0
) -> None:
    import pygame

    from env.rendering import Renderer

    env = DroneEnv(EnvConfig(episode_seconds=(EXPLORE_SECONDS if explore else MISSION_SECONDS) if mission else 30.0))
    env.set_wind_strength(wind)
    rng = np.random.default_rng(seed)
    course = int(rng.integers(100000)) if seed is None else seed  # which mission is being flown
    navigator = new_mission(env, course, mission, explore) if mission else None
    observation, _ = (env.observe(), None) if mission else env.reset(seed=seed)
    renderer = Renderer(env, title="Quadcopter simulator - evaluation")
    if navigator:
        renderer.path, renderer.mapper = navigator.path, navigator.mapper
    current = 0
    pilots[current].reset()
    episode_reward, frames, work = 0.0, 0, 0.0
    ended_at: float | None = None
    arrived_at: float | None = None
    running = True
    while running:
        started = time.perf_counter()
        restart = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    restart = True
                elif event.key == pygame.K_n and mission:
                    restart, course = True, course + 1
                elif event.key == pygame.K_p and len(pilots) > 1:
                    current = (current + 1) % len(pilots)
                    pilots[current].reset()
                elif event.key == pygame.K_SPACE:
                    env.dyn.apply_impulse(dv=rng.uniform(-1.5, 1.5, 3) * (1, 1, 0.4), domega=rng.uniform(-4.0, 4.0, 3))
                elif event.key == pygame.K_g:
                    bearing = rng.uniform(0.0, 2.0 * math.pi)
                    env.wind.kick(8.0 * math.cos(bearing), 8.0 * math.sin(bearing))
                elif event.key == pygame.K_o:
                    box = drop_obstacle(env, rng)
                    # A drone flying a known course is told about the new pillar (and plans round it).
                    # An exploring drone is told nothing: it has to spot the pillar with its camera.
                    if box and navigator and not navigator.mapper:
                        navigator.course.block_box(*box)
                elif event.key == pygame.K_c:
                    renderer.show_frustum = not renderer.show_frustum
                elif event.key == pygame.K_v:
                    renderer.next_view()  # room -> third person -> first person -> room
        keys = pygame.key.get_pressed()
        renderer.orbit(0.03 * (keys[pygame.K_e] - keys[pygame.K_q]))

        # After a crash or the end of an episode, pause for a moment, then start again.
        if ended_at is not None and time.perf_counter() - ended_at > 1.5:
            restart = True
        if restart:
            if mission:
                if ended_at is not None and env.crash is None:
                    course += 1  # that one is done: on to the next course
                navigator = new_mission(env, course, mission, explore)
                renderer.mapper = navigator.mapper
                observation = env.observe()
            else:
                observation, _ = env.reset()
            pilots[current].reset()
            renderer.clear_trail()
            episode_reward, ended_at, arrived_at = 0.0, None, None

        if ended_at is None:
            if navigator:
                navigator.update()  # move the carrot along the path
                renderer.path = navigator.path
                if pilots[current].can_look:
                    pilots[current].look(navigator.heading())
                observation = env.observe()
            observation, reward, terminated, truncated, _ = env.step(pilots[current].act(observation, env))
            episode_reward += reward
            stopped = np.linalg.norm(env.dyn.velocity) < 0.1
            if navigator and arrived_at is None and stopped and (navigator.arrived or navigator.gave_up):
                arrived_at = env.dyn.time  # (or where it gave up)
            if terminated or truncated or (arrived_at is not None and env.dyn.time > arrived_at + 2.0):
                ended_at = time.perf_counter()

        dyn = env.dyn
        wind = math.hypot(*env.wind.velocity[:2])
        to_go = math.dist(dyn.position, env.target)
        hud = [
            f"pilot: {pilots[current].name:<8} t {dyn.time:5.1f} s   {to_go:5.2f} m from target"
            f"   tilt {math.degrees(dyn.tilt):4.1f} deg",
            f"reward so far {episode_reward:7.1f}   wind {wind:4.1f} m/s",
        ]
        if navigator:
            hud.append(
                f"mission {course} ({env.terrain_built}: {terrain.describe(env.world)})   "
                f"path {navigator.follower.length:.1f} m, {navigator.follower.remaining:.1f} m to go"
            )
            if navigator.mapper:
                doing = (
                    "GAVE UP: no way it can check with its camera" if navigator.gave_up
                    else "looking round" if navigator.stuck
                    else "going for a better look" if navigator.partial
                    else "on its way"
                )  # fmt: skip
                hud.append(
                    f"EXPLORING ({doing}): {int(navigator.mapper.solid.sum())} cubes mapped, "
                    f"{100 * navigator.mapper.seen.mean():.0f}% of the room seen, {navigator.plans} plans"
                )
        footer = (
            "SPACE knock   G gust   O obstacle   P swap pilot   R new episode   V view   Q/E orbit   C camera   ESC quit"
            + ("   N next course" if mission else ""),
        )
        banner = None
        if env.crash:
            banner = f"CRASHED ({env.crash})"
        elif ended_at is not None and arrived_at:
            banner = "GAVE UP (no safe way found)" if navigator.gave_up else "ARRIVED"
        renderer.draw(hud=hud, footer=footer, banner=banner)
        work += time.perf_counter() - started
        renderer.present()
        frames += 1
        if max_frames and frames >= max_frames:
            running = False

    if screenshot:
        pygame.image.save(renderer.screen, screenshot)
    print(f"{frames} frames, {1000 * work / max(1, frames):.1f} ms of work per frame (60 fps allows 16.7 ms)")
    renderer.close()


def drop_obstacle(env: DroneEnv, rng: np.random.Generator) -> tuple | None:
    """Add a pillar somewhere that is not right on top of the drone or its target. Returns its box."""
    width, depth, height = env.world.size
    for _ in range(50):
        w, d = rng.uniform(0.4, 1.0, size=2)
        x, y = rng.uniform(0.0, width - w), rng.uniform(0.0, depth - d)
        box = (x, y, 0.0, x + w, y + d, rng.uniform(1.0, height))
        if not any(env.world._sphere_touches(box, *centre, 0.7) for centre in (env.dyn.position, env.waypoint)):
            env.world.add_obstacle(*box)
            return box
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", default="", help="path to a trained .zip (from train.py)")
    parser.add_argument("--pid", action="store_true", help="fly the PID controller instead of a network")
    parser.add_argument("--episodes", type=int, default=0, help="score this many episodes without a window")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--spawn-radius", type=float, default=None, help="scoring: throw it in from up to this far (m)")
    parser.add_argument("--spawn-speed", type=float, default=None, help="scoring: throw it in at up to this speed (m/s)")
    parser.add_argument("--wind", type=float, default=0.0, help="wind of up to this speed (m/s), new every episode")
    parser.add_argument("--charge", type=float, default=1.0, help="scoring a hover: how full the battery starts (0.5 = half)")
    parser.add_argument("--whole-battery", action="store_true", help="scoring: one hover until the battery is flat")
    parser.add_argument("--drain", type=float, default=1.0, help="--whole-battery: use it up this many times as fast")
    parser.add_argument("--turn", action="store_true", help="scoring: face a new heading, then look right round")
    parser.add_argument("--knock", action="store_true", help="scoring: knocked hard in mid-hover, how soon is it back?")
    parser.add_argument("--mission", action="store_true", help="cross a seeded obstacle course on a planned path")
    parser.add_argument("--terrain", default="any", choices=terrain.STYLES + ("any",), help="missions: the kind of course")
    parser.add_argument(
        "--explore", action="store_true",
        help="missions: the course is not known in advance; the drone maps it with its camera as it goes",
    )  # fmt: skip
    parser.add_argument("--max-frames", type=int, default=0, help="quit after this many frames (for testing)")
    parser.add_argument("--screenshot", default="", help="save the last frame to this file")
    args = parser.parse_args()
    if not args.model and not args.pid:
        parser.error("give a trained model (.zip), or --pid to fly the classical controller")

    probe = DroneEnv()  # only used to read the drone's spec sheet
    pilots = [NetworkPilot(args.model, probe)] if args.model and not args.pid else []
    pilots.append(PidPilot(probe))
    if args.explore:
        # Exploring means turning the nose to point the camera at what is coming.
        # A network that was never taught to turn on request cannot explore.
        if not all(pilot.can_look for pilot in pilots):
            print("(exploring needs a pilot that can turn to look where it is told. This network was not taught to,")
            print(" so only the PID controller flies.)\n")
        pilots = [pilot for pilot in pilots if pilot.can_look]
    if args.whole_battery:
        score_battery(pilots, 1000 if args.seed is None else args.seed, args.drain)
    elif args.episodes:
        seed = 1000 if args.seed is None else args.seed
        if args.mission:
            score_missions(pilots, args.episodes, seed, args.terrain, args.explore, args.wind)
        elif args.turn:
            score_turning(pilots, args.episodes, seed)
        elif args.knock:
            score_knocks(pilots, args.episodes, seed)
        else:
            score(pilots, args.episodes, seed, args.spawn_radius, args.spawn_speed, args.wind, args.charge)
    else:
        watch(pilots, args.seed, args.max_frames, args.screenshot, args.terrain if args.mission else "", args.explore, args.wind)  # fmt: skip


if __name__ == "__main__":
    main()
