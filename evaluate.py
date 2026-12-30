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
    python evaluate.py --pid --mission --room big --anywhere       # the big room (16 x 12 x 5 m), with the start and
                                                                   # the goal anywhere in it, not at opposite ends

Harder tests, for the later lessons (add them to the scoring line):
    --spawn-radius 1.5 --spawn-speed 2     thrown in from farther away and faster: does it stop dead on the target?
    --wind 4                               a different steady wind of up to 4 m/s, with gusts, in every episode
    --turn                                 told to face a new heading, then to look right round: does it turn on the spot?
    --knock                                knocked hard in mid-hover: how soon is it back on its target?
    --charge 0.5                           the battery starts half used: the same throttle lifts less
                                           (a hover, scored or watched; and with --land, the charge it lands with:
                                           0.3 if left out)
    --land                                 sent to land on a charging station, stand on it until the battery is full,
                                           and take off again. Without --episodes: watch it (L = land / take off)
    --charging                             a working day: fly from place to place round a seeded course, and go and
                                           charge whenever the battery is low (it runs down 10 times as fast as a real
                                           one: --drain). --episodes 3 --minutes 5 scores three days of five minutes
    --whole-battery                        one hover from a full battery until it is flat, about 15 minutes of flying
                                           (no --episodes needed; --drain 10 uses the battery up ten times as fast)
    --blind                                one more row in the table: the same network with its camera picture
                                           blacked out (nothing in its lessons needs the picture)
    One test at a time: of --mission, --land, --charging, --turn, --knock and --whole-battery, choose one.
    --turn and --knock are scored (--episodes); they and --whole-battery are flown in still air. --charge goes
    with a hover or --land; --spawn-radius and --spawn-speed with scoring a hover.

What the pilot is allowed to know (hovering and missions):
    --aware                                fully aware: perfect instruments (no noise, no bias, no drift), and on a
                                           mission the whole course is known before take-off
    --explore                              its own map: the ordinary noisy instruments, and a mission's course is
                                           not known. It is mapped with the camera, and the path is planned on that map
    Without either: the ordinary noisy instruments, and a mission's course is known.
    These are the game's first two levels (its I key). The third, SENSORS ONLY, has no map and no planner at
    all, only the direction of the pad: that one is flown by the game's autopilot, not here
    (python play_manual.py --demo --knows sensors; see controllers/wayfinder.py).

Keys while watching:
    SPACE  knock the drone (a shove and a spin)     G  gust of wind
    O      drop a surprise obstacle into the room   R  new episode
    P      swap pilots: neural network <-> PID      C  show what the camera can see
    N      the next course (missions, --land,       L  (--land) land / take off again
           --charging)                              X  the camera picture: sharp, or its own 32 x 32
    V      next view: room, third person, first     Q / E  walk around the room
    ESC    quit
"""

from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np

from controllers import FlightController, LandingApproach, Navigator, Rounds, new_mission
from controllers.racer import Racer
from env import TELEMETRY_FIELDS, DroneEnv, EnvConfig, RaceEnv, race_config, terrain
from env.drone_env import CHARGER_RADIUS, LOOK_ROUND, ROOMS
from env.dynamics import BatteryParams
from env.factory import hover_throttle, to_throttle
from env.sensors import SensorNoise
from options import SCALE, number, picture, whole

RACE_LIMIT = 150.0  # s: a race is stopped after this long
FACE = TELEMETRY_FIELDS.index("face_x")  # where "which way to face" sits in the telemetry
LAND = TELEMETRY_FIELDS.index("land")  # and where "land" does
PACE = TELEMETRY_FIELDS.index("pace")  # and "how fast to fly", the last of the racing lesson's four


class NetworkPilot:
    """Flies with a trained PPO network loaded from a .zip file.

    ``blind``: its camera picture is blacked out, and nothing else is changed.
    Nothing in the network's lessons gives it a use for the picture, and it
    hovers more exactly without it (see the README): this is how that is measured.
    """

    name = "network"

    def __init__(self, path: str, env: DroneEnv, blind: bool = False):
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
        self.blind = blind
        if blind:
            self.name = "blind"

    @property
    def can_look(self) -> bool:
        """Was this network taught to point its nose (and so its camera) where it is told?"""
        return self.inputs > FACE

    @property
    def can_land(self) -> bool:
        """Was this network taught to land when it is told? (An earlier one flies down to the floor and hovers on it.)"""
        return self.inputs > LAND

    @property
    def can_race(self) -> bool:
        """Was this network taught to race? (An earlier one is not shown how fast to fly, and takes its own time.)"""
        return self.inputs > PACE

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
        if self.can_land:  # and whether it has just been told to land (the simulator is told with env.set_landing)
            telemetry[LAND] = 0.0 if env.landing_spot is None else 1.0
        shown = {**observation, "telemetry": telemetry}
        if self.blind:
            shown["camera"] = np.zeros_like(observation["camera"])
        action, _ = self.model.predict(shown, deterministic=True)  # no exploration noise
        return to_throttle(action, self.hover)


class PidPilot:
    """Flies with the hand-built cascaded PID flight controller (the baseline)."""

    name = "PID"
    can_look = True
    can_land = True
    can_race = False  # (it flies a race's line at its usual careful speed: the racing pilot is `RacerPilot`)

    def __init__(self, env: DroneEnv):
        self.controller = FlightController.for_drone(env.dyn)
        self.bearing: float | None = None
        self._standing = False  # on the floor with the motors off

    def reset(self) -> None:
        self.controller.reset()
        self.bearing = None
        self._standing = False

    def look(self, bearing: float | None) -> None:
        """Turn the nose (and with it the camera) to this compass bearing. None: keep the present heading."""
        self.bearing = bearing

    def _land(self, s, dt: float) -> np.ndarray:
        """Come down onto the waypoint, slowing as the floor comes up, and stop the motors when a foot meets the floor.

        (Waiting until all the feet are down does not work in a wind: leaning
        into it, the drone touches with two feet and hangs there.)
        """
        if self._standing or s.feet > 0:
            self._standing = True
            return np.zeros(4, dtype=np.float32)
        gain, most = self.controller.gains.pos_p, self.controller.gains.max_speed
        across = [gain * s.to_waypoint[0], gain * s.to_waypoint[1]]
        fast = math.hypot(*across)
        if fast > most:
            across = [c * most / fast for c in across]
        over_it = math.hypot(s.to_waypoint[0], s.to_waypoint[1]) < 0.3  # only come down when it is over the spot
        sink = min(1.5, 0.35 + 1.2 * max(0.0, -s.to_waypoint[2])) if over_it else 0.0
        return np.array(self.controller.fly_velocity(s, (*across, -sink), dt, feel_wind=s.feet == 0), dtype=np.float32)

    def act(self, observation: dict, env: DroneEnv) -> np.ndarray:
        if env.landing_spot is not None:
            return self._land(env.readings, env.dt)
        if self._standing:  # told to fly again: begin as at any take-off, with nothing remembered
            self.controller.reset()
        self._standing = False
        turn = 0.0
        if self.bearing is not None and self.controller.yaw_target is not None:
            error = self.bearing - self.controller.yaw_target
            error = math.atan2(math.sin(error), math.cos(error))  # the short way round
            turn = max(-2.0, min(2.0, 3.0 * error))
        return np.array(self.controller.hold_position(env.readings, env.dt, turn), dtype=np.float32)


class RacerPilot:
    """Flies a race with the racing pilot (controllers/racer.py): the flight controller, leaning up to 55 degrees.

    ``hurry``: the racing pilot in a hurry instead ("hurried" in the tables). It leans as far as its battery
    lets it, up to 70 degrees, and flies the line faster than the line says: the teacher of the faster
    racing lesson (teach.py --lesson faster). ``gains``: the flight controller's settings, when they are
    not the pilot's usual ones.
    """

    name = "racer"
    can_look = True
    can_land = False
    can_race = True

    def __init__(self, env: DroneEnv, hurry: bool = False, gains=None):
        self.racer = Racer(env.dyn, gains, hurry=hurry)
        if hurry:
            self.name = "hurried"

    def reset(self) -> None:
        self.racer.reset()

    def look(self, bearing: float | None) -> None:
        """(It points its nose where it is going by itself.)"""

    def act(self, observation: dict, env: DroneEnv) -> np.ndarray:
        return np.array(self.racer.act(env.readings, env.pace, env.dt), dtype=np.float32)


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


def instruments(aware: bool) -> SensorNoise:
    """The drone's instruments: perfect ones for a fully aware pilot, the ordinary noisy ones otherwise."""
    return SensorNoise.none() if aware else SensorNoise()


def score(
    pilots, episodes: int, seed: int, spawn_radius=None, spawn_speed=None, wind: float = 0.0, charge: float = 1.0,
    aware: bool = False,
) -> None:  # fmt: skip
    env = DroneEnv(EnvConfig(noise=instruments(aware)))
    env.set_spawn(spawn_radius, spawn_speed)
    env.set_wind_strength(wind)
    print(f"{episodes} episodes of {env.config.episode_seconds:.0f} s each, same starting conditions for every pilot")
    if aware:
        print("fully aware: perfect instruments (no noise, no bias, no drift)")
    print(f"thrown in from up to {env.spawn_radius:.1f} m away at up to {env.spawn_speed:.1f} m/s, wind up to {wind:.0f} m/s")
    print(f"the battery starts {100 * charge:.0f}% full\n" if charge < 1.0 else "")
    print(
        f"{'pilot':<9}{'crashes':>9}{'reward':>9}{'settles in':>12}{'settled':>9}{'flies past by':>15}"
        f"{'final error':>13}{'worst':>9}{'final tilt':>12}"
    )
    for pilot in pilots:
        runs = [fly_episode(env, pilot, seed + i, charge) for i in range(episodes)]
        flown = [r for r in runs if not r["crashed"]]
        row = f"{pilot.name:<9}{len(runs) - len(flown):>6}/{episodes:<2}{np.mean([r['reward'] for r in runs]):>9.0f}"
        if flown:
            # An episode that is still wandering in and out of 15 cm at the end has not settled: its time is "never".
            # The middle episode's time is the one given (so "never", if half of them never do).
            times = [r["settle"] if r["settle"] < r["seconds"] - 1.0 else math.inf for r in flown]
            middle = float(np.median(times))
            settle = f"{middle:.1f} s" if math.isfinite(middle) else "never"
            row += (
                f"{settle:>12}{f'{sum(math.isfinite(t) for t in times)}/{len(flown)}':>9}"
                f"{100 * np.mean([r['past'] for r in flown]):>12.1f} cm"
                f"{100 * np.mean([r['error'] for r in flown]):>10.1f} cm"
                f"{100 * max(r['error'] for r in flown):>6.1f} cm{np.mean([r['tilt'] for r in flown]):>8.1f} deg"
            )
        print(row)
    print("\nreward: total per episode (higher is better).  settles in: time until it stays within 15 cm, in the")
    print("middle episode (never: half of them never do).  settled: how many episodes did stay within 15 cm.")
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
    steps, recent, furthest = 0, [], None  # (None: the flight was over before there was anything to measure)
    last = int(5.0 / env.dt)  # each note is the average of the five seconds before it
    while env.dyn.charge > 0.0:
        observation, _, terminated, truncated, info = env.step(pilot.act(observation, env))
        steps += 1
        recent = (recent + [info["distance"]])[-last:]
        if steps * env.dt > 10.0:  # after it has had time to arrive
            furthest = max(furthest or 0.0, info["distance"])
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
    far = ["-" if run["furthest"] is None else f"{100 * run['furthest']:.1f} cm" for run in runs]
    print(f"{'furthest away':<16}" + "".join(f"{cell:>14}" for cell in far))
    print(f"{'in the air for':<16}" + "".join(f"{f'{run['seconds'] / 60:.1f} min':>14}" for run in runs))
    print(f"{'crashed':<16}" + "".join(f"{'yes' if run['crashed'] else 'no':>14}" for run in runs))
    print("\nat each battery level: the distance from the target, averaged over the five seconds before it.")
    print("furthest away: the furthest from the target at any moment after the first 10 s (-: it did not fly that long).")


LAND_AT = 5.0  # s into the episode: told to land
STAY_DOWN = 10.0  # s later: told to take off again (charging takes 5 of them)
WATCH_AFTER = 8.0  # s more: is it back at its target?
LANDING_SECONDS = LAND_AT + STAY_DOWN + WATCH_AFTER


def landing_room() -> DroneEnv:
    """A room where the legs can stand on the floor, for an episode long enough to land, charge and take off."""
    return DroneEnv(EnvConfig(landing=True, episode_seconds=LANDING_SECONDS))


def start_landing(env: DroneEnv, seed: int, charge: float = 0.3) -> tuple[tuple, tuple]:
    """Start a landing episode: a target to hover at and, on clear floor within a metre of it, a charging station.

    Returns the target and the station, both drawn from the seed, so every pilot gets the same ones.
    """
    rng = np.random.default_rng(seed)
    width, depth, height = env.config.arena
    target = (rng.uniform(0.3, 0.7) * width, rng.uniform(0.3, 0.7) * depth, rng.uniform(0.35, 0.65) * height)
    reach, bearing = rng.uniform(0.0, 1.0), rng.uniform(0.0, 2.0 * math.pi)
    station = (target[0] + reach * math.cos(bearing), target[1] + reach * math.sin(bearing))
    way_there = [((station[0] + target[0]) / 2, (station[1] + target[1]) / 2, target[2] / 2), (*station, 1.0)]
    env.reset(seed=seed, options={"target": target, "charger": station, "charge": charge, "keep_clear": way_there})
    return target, station


def fly_landing(env: DroneEnv, pilot, seed: int, charge: float = 0.3) -> dict:
    """One landing: hover, come down onto the charging station, stand there until the battery is full, take off again.

    The battery starts 30% full. At 5 s the pilot is sent to the station:
    first over it, and once it is there it is told to land
    (``LandingApproach``). 10 s after being sent, it is told to take off and
    fly back up to its target. A pilot that was never taught to land is told
    just the same: all it can do is fly to the spot on the floor.
    """
    target, station = start_landing(env, seed, charge)
    pilot.reset()
    land_at, up_at = int(LAND_AT / env.dt), int((LAND_AT + STAY_DOWN) / env.dt)
    down_after, touchdown, off, rotors, battery, standing, back = None, 0.0, None, [], charge, False, []
    approach = None
    for step in range(int(LANDING_SECONDS / env.dt)):
        if step == land_at:
            approach = LandingApproach(env, station)
        elif land_at < step < up_at:
            approach.update()
        if step == up_at:  # how did the landing turn out?
            standing = env.landed and float(np.mean(rotors[-60:])) < 0.3  # on its legs, and it has let go
            off = math.hypot(env.dyn.x - station[0], env.dyn.y - station[1])
            battery = env.dyn.charge
            env.set_landing(None)
            env.set_waypoint(*target)
        _, _, terminated, truncated, info = env.step(pilot.act(env.observe(), env))
        if land_at <= step < up_at:
            touchdown = max(touchdown, info["touchdown"])
            rotors.append(float(np.mean(env.dyn.n)))
            if down_after is None and info["landed"]:
                down_after = (step + 1 - land_at) * env.dt
        elif step >= up_at:
            back.append(info["distance"])
        if terminated or truncated:
            break
    return {
        "crashed": info["crash"] is not None,
        "standing": bool(standing),  # when told to take off: on its legs on the floor, rotors idling or stopped
        "on_station": bool(standing and off is not None and off <= CHARGER_RADIUS),
        "down_after": down_after if standing else None,
        "touchdown": touchdown,
        "off": off,
        "battery": battery,
        "back": float(np.mean(back[-int(3.0 / env.dt) :])) if len(back) >= int(WATCH_AFTER / env.dt) else None,
    }


def score_landings(pilots, episodes: int, seed: int, wind: float = 0.0, charge: float = 0.3) -> None:
    env = landing_room()
    env.set_wind_strength(wind)
    print(f"{episodes} landings: hover with the battery at {100 * charge:.0f}%; at {LAND_AT:.0f} s, sent to land on a charging station")
    print(f"within a metre of the target; {STAY_DOWN:.0f} s later, told to take off and fly back up" + (f"; wind up to {wind:.0f} m/s" if wind else ""))
    print(f"seeds {seed} to {seed + episodes - 1}, the same for every pilot\n")
    print(
        f"{'pilot':<9}{'crashes':>9}{'landed':>9}{'down in':>9}{'touchdown':>11}{'worst':>10}{'off the middle':>16}{'worst':>9}"
        f"{'battery after':>15}{'back up: error':>16}"
    )
    for pilot in pilots:
        runs = [fly_landing(env, pilot, seed + i, charge) for i in range(episodes)]
        flown = [r for r in runs if not r["crashed"]]
        down = [r for r in flown if r["on_station"]]
        row = f"{pilot.name:<9}{len(runs) - len(flown):>6}/{episodes:<2}{len(down):>6}/{episodes:<2}"
        if flown:
            row += f"{np.mean([r['down_after'] for r in down]):>7.1f} s" if down else f"{'never':>9}"
            row += f"{np.mean([r['touchdown'] for r in flown]):>7.2f} m/s{max(r['touchdown'] for r in flown):>6.2f} m/s"
            row += f"{100 * np.mean([r['off'] for r in flown]):>13.1f} cm{100 * max(r['off'] for r in flown):>6.1f} cm"
            row += f"{100 * np.mean([r['battery'] for r in flown]):>14.0f}%"
            row += f"{100 * np.mean([r['back'] for r in flown]):>13.1f} cm"
        print(row)
    print("\nlanded: when told to take off it was standing on the station, on its legs, with its rotors idling or stopped.")
    print("down in: from being sent to the station until it stood on it.  touchdown: how fast the legs met the floor.")
    print("off the middle: how far from the middle of the station (which reaches 0.5 m from it) when told to take off.")
    print("battery after: it started at the level above, and 5 s on the station fill it.  back up: error over the last 3 s.")


ROUNDS_MINUTES = 5.0
ROUNDS_DRAIN = 10.0  # times as fast as a real battery: a full one then lasts about a minute and a half in the air


def rounds_room(drain: float = ROUNDS_DRAIN) -> DroneEnv:
    """A room with a floor to stand on and a battery that runs down fast, for an episode with no time limit."""
    return DroneEnv(EnvConfig(landing=True, episode_seconds=1e9, battery=BatteryParams(drain_scale=drain)))


def start_rounds(env: DroneEnv, seed: int, style: str = "any") -> Rounds:
    """Start a working day: a seeded course with a charging station on its floor, and the drone standing on the station.

    Its battery is full. The seed decides the course, where the station is, and every place the drone is sent to.
    """
    rng = np.random.default_rng(seed)
    width, depth, _ = env.config.arena
    station = (float(rng.uniform(1.0, width - 1.0)), float(rng.uniform(1.0, depth - 1.0)))
    env.reset(seed=seed, options={"on_ground": station, "charger": station, "terrain": style, "keep_clear": [(*station, 1.0)]})
    return Rounds(env, Navigator(env), station, seed)


def fly_rounds(
    pilot, seed: int, minutes: float = ROUNDS_MINUTES, drain: float = ROUNDS_DRAIN, style: str = "any", wind: float = 0.0
) -> dict:
    """One working day: fly from place to place round a seeded course, and go and charge whenever the battery is low.

    The drone starts standing on the charging station with a full battery
    that runs down ``drain`` times as fast as a real one. ``Rounds`` sends it
    to one place after another, and to the station when the gauge reads 30%.
    Nobody helps: if it does not get back, land on the station and stay
    there, the battery goes flat and it falls out of the air.
    """
    env = rounds_room(drain)
    env.set_wind_strength(wind)
    rounds = start_rounds(env, seed, style)
    pilot.reset()
    station, was = rounds.station, rounds.state
    lowest, closest, hardest, offs, info = 1.0, math.inf, {}, [], {"crash": None}
    for _ in range(int(minutes * 60.0 / env.dt)):
        state = rounds.update()
        if state == "charging" and was != "charging":  # it has just stood down: how far from the middle, really?
            offs.append(math.hypot(env.dyn.x - station[0], env.dyn.y - station[1]))
        was = state
        if pilot.can_look:
            pilot.look(rounds.heading())
        _, _, terminated, _, info = env.step(pilot.act(env.observe(), env))
        lowest = min(lowest, env.dyn.charge)
        if rounds.stops and info["touchdown"] > 0.0:  # the hardest the legs met the floor on this trip to the station
            hardest[len(rounds.stops)] = max(hardest.get(len(rounds.stops), 0.0), info["touchdown"])
        if env.dyn.feet_on_ground == 0 and env.dyn.z > 0.5:  # up and about
            closest = min(closest, clearance(env))
        if terminated:
            break
    done = [stop for stop in rounds.stops if stop["charged"]]
    return {
        "crashed": info["crash"] is not None,
        "flat": lowest <= 0.0,  # the battery ran right out
        "seconds": env.steps * env.dt,
        "visits": rounds.visits,
        "stops": len(rounds.stops),
        "charges": len(done),
        "again": sum(max(0, stop["tries"] - 1) for stop in rounds.stops),  # landings called off and begun again
        "lowest": lowest,
        "stop_seconds": [stop["up"] - stop["left"] for stop in done],
        "touchdowns": list(hardest.values()),
        "offs": offs,
        "closest": closest,
        "style": env.terrain_built,
    }


def score_rounds(
    pilots, days: int, seed: int, minutes: float = ROUNDS_MINUTES, drain: float = ROUNDS_DRAIN, style: str = "any",
    wind: float = 0.0,
) -> None:  # fmt: skip
    print(f"{days} working days of {minutes:g} minutes: fly from place to place round a seeded course ({style}),")
    print(f"and go and charge whenever the battery is down to 30%. It runs down {drain:g} times as fast as a real one.")
    if wind > 0.0:
        print(f"in a different steady wind of up to {wind:.0f} m/s, with gusts, every day")
    print(f"seeds {seed} to {seed + days - 1}, the same courses and places for every pilot\n")
    print(
        f"{'pilot':<9}{'crashes':>9}{'in the air':>12}{'places':>8}{'charged':>9}{'landed twice':>14}{'lowest battery':>16}"
        f"{'a stop takes':>14}{'touchdown':>11}{'worst':>10}{'off the middle':>16}{'worst':>9}{'closest':>9}"
    )
    for pilot in pilots:
        runs = [fly_rounds(pilot, seed + i, minutes, drain, style, wind) for i in range(days)]
        stops, charges = sum(r["stops"] for r in runs), sum(r["charges"] for r in runs)
        took = [s for r in runs for s in r["stop_seconds"]]
        touch, offs = [t for r in runs for t in r["touchdowns"]], [o for r in runs for o in r["offs"]]
        row = (
            f"{pilot.name:<9}{sum(r['crashed'] for r in runs):>6}/{days:<2}{sum(r['seconds'] for r in runs) / 60:>8.1f} min"
            f"{sum(r['visits'] for r in runs):>8}{f'{charges}/{stops}':>9}{sum(r['again'] for r in runs):>14}"
            f"{100 * min(r['lowest'] for r in runs):>15.0f}%"
        )
        row += f"{np.mean(took):>12.1f} s" if took else f"{'-':>14}"
        row += f"{np.mean(touch):>7.2f} m/s{max(touch):>6.2f} m/s" if touch else f"{'-':>11}{'-':>10}"
        row += f"{100 * np.mean(offs):>13.1f} cm{100 * max(offs):>6.1f} cm" if offs else f"{'-':>16}{'-':>9}"
        row += f"{100 * min(r['closest'] for r in runs):>6.0f} cm"
        print(row)
        for i, r in enumerate(runs):
            if r["crashed"]:
                why = "the battery went flat" if r["flat"] else "crashed"
                print(f"{'':<9}day {seed + i} ({r['style']}): {why} after {r['seconds'] / 60:.1f} min")
    print("\nplaces: how many places it flew to.  charged: trips to the station that ended with a full battery, of all trips.")
    print("landed twice: landings called off after 15 s without charging, and begun again.")
    print("a stop takes: from leaving work for the station until taking off again with a full battery (5 s of it is charging).")
    print("touchdown: how hard the legs met the floor on each trip.  off the middle: of the station, which reaches 0.5 m.")
    print("closest: the nearest any part of the drone came to anything while it was up and about.")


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


def race_room() -> RaceEnv:
    """The race, with no time limit of its own (``fly_race`` has one)."""
    return RaceEnv(race_config(episode_seconds=1e9))


def fly_race(env: RaceEnv, pilot, seed: int, limit: float = RACE_LIMIT) -> dict:
    """One race on course ``seed``, from the pad: three laps, or until the drone is lost or ``limit`` seconds are up."""
    observation, _ = env.reset(seed=seed, options={"start": "pad"})
    pilot.reset()
    top, closest, off, misses, missing = 0.0, math.inf, 0.0, 0, False
    while True:
        pilot.look(env.heading)  # the guide says where to look: the way it is going
        observation, _, crashed, _, _ = env.step(pilot.act(observation, env))
        race, guide, dyn = env.race, env.guide, env.dyn
        top = max(top, math.sqrt(dyn.vx**2 + dyn.vy**2 + dyn.vz**2))
        if race.clock is not None:  # (from the first gate on: the climb from the pad is not the race)
            off = max(off, guide.off)
            if env.steps % 3 == 0:
                closest = min(closest, clearance(env))
        misses += guide.missed and not missing
        missing = guide.missed
        if crashed or race.finished is not None or env.steps >= limit * env.config.control_hz:
            break
    return {
        "finished": race.finished is not None,
        "crashed": env.crash is not None,
        "crash": env.crash,
        "time": race.finished,
        "laps": race.lap,
        "lap_times": list(race.lap_times),
        "gates": race.passed,
        "top_speed": top,
        "closest": closest,
        "off_line": off,
        "missed": misses,
        "flew_for": env.steps * env.dt,
    }


def score_races(pilots, episodes: int, seed: int) -> None:
    """Race each pilot round the same courses and print a comparison table."""
    env = race_room()
    print(f"{episodes} races of {env.laps} laps, each from the pad on a course of its own (courses {seed} to {seed + episodes - 1}).")
    print(f"A race is stopped after {RACE_LIMIT:.0f} s.\n")
    header = (
        f"{'pilot':<10} {'finished':>8} {'crashed':>8} {'gates':>7} {'missed':>7} {'typical race':>13} {'typical lap':>12} "
        f"{'best lap':>9} {'top speed':>10} {'off the line':>13} {'closest':>8}"
    )
    print(header)
    print("-" * len(header))
    for pilot in pilots:
        runs = [fly_race(env, pilot, seed + k) for k in range(episodes)]
        done = [r for r in runs if r["finished"]]
        laps = [t for r in runs for t in r["lap_times"]]
        closest = [r["closest"] for r in runs if math.isfinite(r["closest"])]
        print(
            f"{pilot.name:<10} {len(done):>8} {sum(r['crashed'] for r in runs):>8} "
            f"{np.mean([r['gates'] for r in runs]):>7.1f} {sum(r['missed'] for r in runs):>7} "
            f"{(f'{np.median([r['time'] for r in done]):.1f} s' if done else '-'):>13} "
            f"{(f'{np.median(laps):.1f} s' if laps else '-'):>12} {(f'{min(laps):.1f} s' if laps else '-'):>9} "
            f"{np.median([r['top_speed'] for r in runs]):>6.1f} m/s {max(r['off_line'] for r in runs):>11.1f} m "
            f"{(f'{min(closest):.2f} m' if closest else '-'):>8}"
        )
    print("\nfinished: all three laps flown. gates: flown through in order, on average (a race is three times round")
    print("the course's seven to ten). missed: times it went past a gate on the outside, and was led back round to")
    print("it. typical: the middle one. off the line: the furthest it got from the racing line, in any race.")
    print("closest: the nearest it came to a gate's frame.")
    slow = [pilot.name for pilot in pilots if not getattr(pilot, "can_race", True)]
    if slow:
        print(f"({', '.join(slow)}: not taught to race. It is not shown how fast to fly, and flies the line as it flies any path.)")
    env.close()


def clearance(env: DroneEnv) -> float:
    """How far (m) the nearest part of the drone is from the nearest obstacle, wall, floor or ceiling."""
    points = env.hull_points()
    gap = min(float(points.min()), float((np.array(env.world.size) - points).min()))
    for box in env.world.obstacles:
        gap = min(gap, float(np.linalg.norm(points - np.clip(points, box[:3], box[3:]), axis=1).min()))
    return gap


def mission_room(explore: bool = False, aware: bool = False, room: str = "small") -> DroneEnv:
    """The room missions are flown in. The big one is twice as far across, so a mission there is given twice as long."""
    seconds = (EXPLORE_SECONDS if explore else MISSION_SECONDS) * (2.0 if room == "big" else 1.0)
    return DroneEnv(EnvConfig(arena=ROOMS[room], episode_seconds=seconds, noise=instruments(aware)))


def fly_mission(env: DroneEnv, pilot, seed: int, style: str, explore: bool = False, anywhere: bool = False) -> dict:
    """Fly one mission: cross course ``seed`` along the planned path and stop on the goal."""
    navigator = new_mission(env, seed, style, explore, anywhere=anywhere)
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


def score_missions(
    pilots, episodes: int, seed: int, style: str, explore: bool = False, wind: float = 0.0, aware: bool = False,
    room: str = "small", anywhere: bool = False,
) -> None:  # fmt: skip
    env = mission_room(explore, aware, room)
    env.set_wind_strength(wind)
    print(f"{episodes} missions: cross a seeded course ({style}) on the planned path and stop on the goal")
    if room != "small" or anywhere:
        width, depth, height = env.world.size
        where = "start and goal anywhere in it" if anywhere else "from one end to the other"
        print(f"in the {room} room ({width:.0f} x {depth:.0f} x {height:.0f} m), {where}")
    if aware:
        print("fully aware: perfect instruments (no noise, no bias, no drift), and the whole course known in advance")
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
        runs = [fly_mission(env, pilot, seed + i, style, explore, anywhere) for i in range(episodes)]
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
    pilots, seed: int | None, max_frames: int, screenshot: str, mission: str = "", explore: bool = False, wind: float = 0.0,
    land: bool = False, charging: bool = False, style: str = "any", drain: float = ROUNDS_DRAIN, aware: bool = False,
    room: str = "small", anywhere: bool = False, scale: float | None = None, charge: float | None = None,
) -> None:  # fmt: skip
    """Watch the pilots fly. ``mission``: a kind of course to cross. ``land``: landings on a charging station.

    ``charge``: how full the battery starts, hovering or landing (left out: full, and 0.3 for a landing).

    ``room`` and ``anywhere``: missions in the big room, and with the start and the goal anywhere in it.

    ``aware``: hovering and missions with perfect instruments.

    ``charging``: a working day round a course of kind ``style``, with trips to the charging station.
    """
    import pygame

    from env.rendering import Renderer

    if charging:
        env = rounds_room(drain)
    elif land:
        env = landing_room()
    elif mission:
        env = mission_room(explore, aware, room)
    else:
        env = DroneEnv(EnvConfig(episode_seconds=30.0, noise=instruments(aware)))
    env.set_wind_strength(wind)
    rng = np.random.default_rng(seed)
    course = int(rng.integers(100000)) if seed is None else seed  # which mission is being flown
    navigator = new_mission(env, course, mission, explore, anywhere=anywhere) if mission else None
    rounds = start_rounds(env, course, style) if charging else None  # the working day, if that is what this is
    target = station = approach = None  # a landing: where it hovers, where it lands, and how far it has got
    lands_with = 0.3 if charge is None else charge  # the battery at the start of a landing...
    hovers_with = None if charge is None else {"charge": charge}  # ...and of a hover
    on_schedule = True  # landings: sent down at 5 s and up again 10 s later, until L is pressed
    if rounds:
        navigator = rounds.navigator
    elif land:
        target, station = start_landing(env, course, lands_with)
    observation, _ = (env.observe(), None) if mission or rounds or land else env.reset(seed=seed, options=hovers_with)
    renderer = Renderer(env, title="Quadcopter simulator - evaluation", scale=scale)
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
        restart, chosen = False, False  # (chosen: N has picked the next course itself)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    restart = True
                elif event.key == pygame.K_n and (mission or rounds or land):
                    restart, chosen, course = True, True, course + 1
                elif event.key == pygame.K_l and land and station is not None:  # land, or take off again
                    on_schedule = False
                    if approach is None:
                        approach = LandingApproach(env, station)
                    else:
                        approach = None
                        env.set_landing(None)
                        env.set_waypoint(*target)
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
                elif event.key == pygame.K_x:  # the panel's camera picture: sharp, or the 32 x 32 the drone is given
                    renderer.sharp_camera = not renderer.sharp_camera
                elif event.key == pygame.K_v:
                    renderer.next_view()  # room -> third person -> first person -> room
        keys = pygame.key.get_pressed()
        renderer.orbit(0.03 * (keys[pygame.K_e] - keys[pygame.K_q]))

        # After a crash or the end of an episode, pause for a moment, then start again.
        if ended_at is not None and time.perf_counter() - ended_at > 1.5:
            restart = True
        if restart:
            if mission:
                if ended_at is not None and env.crash is None and not chosen:
                    course += 1  # that one is done: on to the next course
                navigator = new_mission(env, course, mission, explore, anywhere=anywhere)
                renderer.mapper = navigator.mapper
                observation = env.observe()
            elif rounds:
                rounds = start_rounds(env, course, style)
                navigator = rounds.navigator
                observation = env.observe()
            elif land:
                if ended_at is not None and env.crash is None and not chosen:
                    course += 1  # that landing is done: on to the next
                target, station = start_landing(env, course, lands_with)
                approach, on_schedule = None, True
                observation = env.observe()
            else:
                observation, _ = env.reset(options=hovers_with)
            pilots[current].reset()
            renderer.clear_trail()
            episode_reward, ended_at, arrived_at = 0.0, None, None

        if ended_at is None:
            if rounds:
                rounds.update()  # on to the next place, or off to the charging station
                renderer.path = navigator.path
                if pilots[current].can_look:
                    pilots[current].look(rounds.heading())
                observation = env.observe()
            elif land:
                if on_schedule and env.steps == int(LAND_AT / env.dt):
                    approach = LandingApproach(env, station)
                elif on_schedule and env.steps == int((LAND_AT + STAY_DOWN) / env.dt):
                    approach = None
                    env.set_landing(None)
                    env.set_waypoint(*target)
                if approach:
                    approach.update()  # over the station first; then it is told to land
                observation = env.observe()
            elif navigator:
                navigator.update()  # move the carrot along the path
                renderer.path = navigator.path
                if pilots[current].can_look:
                    pilots[current].look(navigator.heading())
                observation = env.observe()
            observation, reward, terminated, truncated, _ = env.step(pilots[current].act(observation, env))
            episode_reward += reward
            stopped = np.linalg.norm(env.dyn.velocity) < 0.1
            if navigator and not rounds and arrived_at is None and stopped and (navigator.arrived or navigator.gave_up):
                arrived_at = env.dyn.time  # (or where it gave up)
            if terminated or truncated or (arrived_at is not None and env.dyn.time > arrived_at + 2.0):
                ended_at = time.perf_counter()

        dyn = env.dyn
        wind = math.hypot(*env.wind.velocity[:2])
        to_go = math.dist(dyn.position, navigator.goal if rounds else env.target)
        hud = [
            f"pilot: {pilots[current].name:<8} t {dyn.time:5.1f} s   {to_go:5.2f} m from target"
            f"   tilt {math.degrees(dyn.tilt):4.1f} deg",
            # (on a working day the reward means nothing: it is counted from a target the drone is not sent to)
            ("" if rounds else f"reward so far {episode_reward:7.1f}   ") + f"wind {wind:4.1f} m/s",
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
        if rounds or land:
            doing = (
                "CHARGING" if env.charging
                else "standing on the charging station" if env.on_charger
                else "standing on the floor" if env.landed
                else "told to land" if env.landing_spot is not None
                else "flying"
            )  # fmt: skip
            line = f"battery {100 * dyn.charge:3.0f}%   {doing}"
            if rounds:
                line += f"   ({rounds.state}: {rounds.visits} places visited, {rounds.charges} batteries charged)"
            hud.append(line)
            renderer.charger = None if env.charger is None else (*env.charger, CHARGER_RADIUS)
        footer = (
            "SPACE knock   G gust   O obstacle   P swap pilot   R new episode   ESC quit"
            + ("   N next course" if mission or rounds else "")
            + ("   L land / take off   N next" if land else ""),
            "V view   Q/E orbit   C what the camera sees   X the camera's own 32 x 32 picture",
        )
        banner = None
        if env.crash:
            banner = f"CRASHED ({env.crash})"
        elif env.charging:
            banner = "CHARGING"
        elif ended_at is not None and arrived_at:
            banner = "GAVE UP (no safe way found)" if navigator.gave_up else "ARRIVED"
        renderer.draw(hud=hud, footer=footer, banner=banner)
        work += time.perf_counter() - started
        renderer.present()
        frames += 1
        if max_frames and frames >= max_frames:
            running = False

    print(f"{frames} frames, {1000 * work / max(1, frames):.1f} ms of work per frame (60 fps allows 16.7 ms)")
    if screenshot:
        try:
            pygame.image.save(renderer.screen, screenshot)
        except (OSError, pygame.error) as problem:  # a kind of picture pygame cannot write, or a disk that is full
            print(f"could not save {screenshot}: {problem}")
    renderer.close()


def drop_obstacle(env: DroneEnv, rng: np.random.Generator) -> tuple | None:
    """Add a pillar somewhere that is not right on top of the drone, its target or the charging station. Returns its box."""
    width, depth, height = env.world.size
    keep_clear = [env.dyn.position, env.waypoint, env.target]
    if env.charger is not None:
        keep_clear += [(*env.charger, 0.0), (*env.charger, 1.0)]  # the station, and the air it is landed on through
    for _ in range(50):
        w, d = rng.uniform(0.4, 1.0, size=2)
        x, y = rng.uniform(0.0, width - w), rng.uniform(0.0, depth - d)
        box = (x, y, 0.0, x + w, y + d, rng.uniform(1.0, height))
        if not any(env.world._sphere_touches(box, *centre, 0.7) for centre in keep_clear):
            env.world.add_obstacle(*box)
            return box
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", default="", help="path to a trained .zip (from train.py)")
    parser.add_argument("--pid", action="store_true", help="fly the PID controller instead of a network")
    parser.add_argument(
        "--blind", action="store_true",
        help="also fly the network with its camera picture blacked out (a row called 'blind')",
    )  # fmt: skip
    parser.add_argument("--episodes", type=whole(0), default=0, help="score this many episodes without a window")
    parser.add_argument("--seed", type=whole(0), default=None)
    parser.add_argument("--spawn-radius", type=number(least=0.0), default=None, help="scoring: throw it in from up to this far (m)")
    parser.add_argument("--spawn-speed", type=number(least=0.0), default=None, help="scoring: throw it in at up to this speed (m/s)")
    parser.add_argument(
        "--wind", type=number(least=0.0, most=30.0), default=0.0, help="wind of up to this speed (m/s, 30 at most), new every episode"
    )  # fmt: skip
    parser.add_argument(
        "--charge", type=number(above=0.0, most=1.0), default=None,
        help="a hover or --land: how full the battery starts (0.5 = half; left out: full, and 0.3 for --land)",
    )  # fmt: skip
    parser.add_argument("--whole-battery", action="store_true", help="scoring: one hover until the battery is flat")
    parser.add_argument(
        "--drain", type=number(above=0.0), default=None,
        help="--whole-battery, --charging: use the battery up this many times as fast (as it comes: 1, and 10)",
    )  # fmt: skip
    parser.add_argument("--charging", action="store_true", help="a working day round a course, charging when the battery is low")
    parser.add_argument(
        "--minutes", type=number(above=0.0), default=None,
        help=f"--charging with --episodes: how long each working day is (as it comes: {ROUNDS_MINUTES:g})",
    )  # fmt: skip
    parser.add_argument("--turn", action="store_true", help="scoring: face a new heading, then look right round")
    parser.add_argument("--knock", action="store_true", help="scoring: knocked hard in mid-hover, how soon is it back?")
    parser.add_argument("--land", action="store_true", help="land on a charging station, charge, and take off again")
    parser.add_argument(
        "--race", action="store_true",
        help="scoring: three laps of a course of gates, from the pad (the racing pilot flies them too, for comparison)",
    )  # fmt: skip
    parser.add_argument("--mission", action="store_true", help="cross a seeded obstacle course on a planned path")
    parser.add_argument(
        "--terrain", default=None, choices=terrain.EVERY_STYLE + ("any",),
        help="--mission, --charging: the kind of course (as it comes: any, one of the five kinds the network practised on)",
    )  # fmt: skip
    parser.add_argument("--room", default="small", choices=("big", "small"), help="missions: which room (big: 16 x 12 x 5 m)")
    parser.add_argument(
        "--anywhere", action="store_true",
        help="missions: the start and the goal anywhere in the room, a good way apart (not at opposite ends)",
    )  # fmt: skip
    parser.add_argument(
        "--explore", action="store_true",
        help="missions: the course is not known in advance; the drone maps it with its camera as it goes",
    )  # fmt: skip
    parser.add_argument(
        "--aware", action="store_true",
        help="fully aware: perfect instruments, and a mission's course is known in advance (hovering and missions)",
    )  # fmt: skip
    parser.add_argument("--max-frames", type=whole(0), default=0, help="quit after this many frames (for testing)")
    parser.add_argument("--screenshot", type=picture, default=None, help="save the last frame to this file")
    parser.add_argument(
        "--scale", type=SCALE, default=None,
        help="how big to draw the window, 0.5 to 4: pixels per layout unit (1 is 1240 x 680). Left out: the display's own scale",
    )  # fmt: skip
    args = parser.parse_args()
    if not args.model and not args.pid:
        parser.error("give a trained model (.zip), or --pid to fly the classical controller")
    # One test at a time. (Given two, only one of them used to be run, and nothing said which.)
    tests = [name for name in ("whole_battery", "charging", "mission", "turn", "knock", "land", "race") if getattr(args, name)]
    if len(tests) > 1:
        parser.error("choose one of " + ", ".join("--" + name.replace("_", "-") for name in tests))
    if (args.turn or args.knock) and not args.episodes:
        parser.error("--turn and --knock are scored, not watched: add --episodes 20")
    if args.race and not args.episodes:
        parser.error("--race is scored here: add --episodes 20. (To watch a race, or fly one: python play_manual.py --race)")
    if (args.turn or args.knock or args.whole_battery or args.race) and args.wind > 0.0:
        parser.error("--turn, --knock, --whole-battery and --race are flown in still air: leave --wind out")
    if args.spawn_radius is not None or args.spawn_speed is not None:  # (they used to be dropped without a word)
        if tests:
            parser.error(f"--spawn-radius and --spawn-speed are for scoring a hover, not for --{tests[0].replace('_', '-')}")
        if not args.episodes:
            parser.error("--spawn-radius and --spawn-speed are for scoring a hover: add --episodes 30")
    if (args.turn or args.knock or args.whole_battery or args.charging or args.mission or args.race) and args.charge is not None:
        parser.error("--charge is for a hover, and for --land")
    if args.blind and (args.pid or not args.model):
        parser.error("--blind blacks out a network's camera picture: give a trained model (.zip), and no --pid")
    if args.model and not args.pid and not any(os.path.isfile(args.model + ending) for ending in ("", ".zip")):
        parser.error(f"there is no file called {args.model}")
    if args.aware and args.explore:
        parser.error("--aware knows the whole course; --explore does not. Choose one")
    if args.aware and (args.whole_battery or args.charging or args.turn or args.knock or args.land or args.race):
        parser.error("--aware is for hovering and for --mission")
    if (args.room != "small" or args.anywhere) and not args.mission:
        parser.error("--room and --anywhere are for --mission")
    # An option that belongs to one test, given without it, used to be dropped without a word: the hover that was
    # flown instead looked like an answer. (--explore even left the network out of the table.)
    if args.explore and not args.mission:
        parser.error("--explore is for --mission")
    if args.terrain is not None and not (args.mission or args.charging):
        parser.error("--terrain is for --mission and --charging")
    if args.drain is not None and not (args.whole_battery or args.charging):
        parser.error("--drain is for --whole-battery and --charging")
    if args.minutes is not None and not (args.charging and args.episodes):
        parser.error("--minutes is how long a scored working day is: it goes with --charging --episodes 1")
    args.terrain = "any" if args.terrain is None else args.terrain
    args.minutes = ROUNDS_MINUTES if args.minutes is None else args.minutes

    probe = DroneEnv()  # only used to read the drone's spec sheet
    try:
        pilots = [NetworkPilot(args.model, probe)] if args.model and not args.pid else []
    except Exception as problem:  # not a zip file at all, or a zip with something else in it
        parser.error(f"{args.model} is not a network saved by train.py or teach.py ({type(problem).__name__}: {problem})")
    if pilots and args.blind:
        pilots.append(NetworkPilot(args.model, probe, blind=True))
    pilots.append(PidPilot(probe))
    if args.explore:
        # Exploring means turning the nose to point the camera at what is coming.
        # A network that was never taught to turn on request cannot explore.
        if not all(pilot.can_look for pilot in pilots):
            print("(exploring needs a pilot that can turn to look where it is told. This network was not taught to,")
            print(" so only the PID controller flies.)\n")
        pilots = [pilot for pilot in pilots if pilot.can_look]
    if (args.land or args.charging) and not all(pilot.can_land for pilot in pilots):
        print("(this network was never taught to land. Told to, it flies down to the floor and hovers there.)\n")
    drain = args.drain if args.drain is not None else ROUNDS_DRAIN if args.charging else 1.0
    if args.whole_battery:
        score_battery(pilots, 1000 if args.seed is None else args.seed, drain)
    elif args.episodes:
        seed = 1000 if args.seed is None else args.seed
        if args.charging:
            score_rounds(pilots, args.episodes, seed, args.minutes, drain, args.terrain, args.wind)
        elif args.mission:
            score_missions(
                pilots, args.episodes, seed, args.terrain, args.explore, args.wind, args.aware, args.room, args.anywhere
            )
        elif args.turn:
            score_turning(pilots, args.episodes, seed)
        elif args.knock:
            score_knocks(pilots, args.episodes, seed)
        elif args.race:
            score_races([RacerPilot(probe), RacerPilot(probe, hurry=True), *pilots], args.episodes, seed)
        elif args.land:
            score_landings(pilots, args.episodes, seed, args.wind, 0.3 if args.charge is None else args.charge)
        else:
            charge = 1.0 if args.charge is None else args.charge
            score(pilots, args.episodes, seed, args.spawn_radius, args.spawn_speed, args.wind, charge, args.aware)
    else:
        watch(
            pilots, args.seed, args.max_frames, args.screenshot, args.terrain if args.mission else "", args.explore, args.wind,
            land=args.land, charging=args.charging, style=args.terrain, drain=drain, aware=args.aware,
            room=args.room, anywhere=args.anywhere, scale=args.scale, charge=args.charge,
        )  # fmt: skip


if __name__ == "__main__":
    main()
