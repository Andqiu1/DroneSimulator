"""Watch a trained network fly, or measure how good it is.

    python evaluate.py checkpoints/hover_latest.zip                # watch it fly
    python evaluate.py checkpoints/hover_latest.zip --episodes 30  # no window: score it against the PID controller
    python evaluate.py --pid                                       # watch the classical PID controller instead

Keys while watching:
    SPACE  knock the drone (a shove and a spin)     G  gust of wind
    O      drop a surprise obstacle into the room   R  new episode
    P      swap pilots: neural network <-> PID      C  show what the camera can see
    V      next view: room, third person, first     Q / E  walk around the room
    ESC    quit
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from controllers import FlightController
from env import DroneEnv, EnvConfig
from env.factory import hover_throttle, to_throttle


class NetworkPilot:
    """Flies with a trained PPO network loaded from a .zip file."""

    name = "network"

    def __init__(self, path: str, env: DroneEnv):
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)  # one small picture at a time: extra threads only get in the way
        self.model = PPO.load(path, device="cpu")
        self.hover = hover_throttle(env.dyn)

    def reset(self) -> None:
        pass

    def act(self, observation: dict, env: DroneEnv) -> np.ndarray:
        action, _ = self.model.predict(observation, deterministic=True)  # no exploration noise
        return to_throttle(action, self.hover)


class PidPilot:
    """Flies with the hand-built cascaded PID flight controller (the baseline)."""

    name = "PID"

    def __init__(self, env: DroneEnv):
        self.controller = FlightController.for_drone(env.dyn)

    def reset(self) -> None:
        self.controller.reset()

    def act(self, observation: dict, env: DroneEnv) -> np.ndarray:
        return np.array(self.controller.hold_position(env.readings, env.dt), dtype=np.float32)


# ---------------------------------------------------------------------- scoring
def fly_episode(env: DroneEnv, pilot, seed: int) -> dict:
    """Fly one whole episode and report how it went."""
    observation, info = env.reset(seed=seed)
    pilot.reset()
    distance, tilt, total_reward = [], [], 0.0
    while True:
        observation, reward, terminated, truncated, info = env.step(pilot.act(observation, env))
        total_reward += reward
        distance.append(info["distance"])
        tilt.append(info["state"]["tilt"])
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
        "tilt": float(np.degrees(tilt[-last:].mean())),
    }


def score(pilots, episodes: int, seed: int) -> None:
    env = DroneEnv()
    print(f"{episodes} episodes of {env.config.episode_seconds:.0f} s each, same starting conditions for every pilot\n")
    print(f"{'pilot':<9}{'crashes':>9}{'reward':>9}{'settles in':>12}{'final error':>13}{'worst':>9}{'final tilt':>12}")
    for pilot in pilots:
        runs = [fly_episode(env, pilot, seed + i) for i in range(episodes)]
        flown = [r for r in runs if not r["crashed"]]
        row = f"{pilot.name:<9}{len(runs) - len(flown):>6}/{episodes:<2}{np.mean([r['reward'] for r in runs]):>9.0f}"
        if flown:
            settled = [r["settle"] for r in flown if r["settle"] < r["seconds"] - 1.0]
            settle = f"{np.median(settled):.1f} s" if len(settled) > len(flown) / 2 else "never"
            row += (
                f"{settle:>12}{100 * np.mean([r['error'] for r in flown]):>10.1f} cm"
                f"{100 * max(r['error'] for r in flown):>6.1f} cm{np.mean([r['tilt'] for r in flown]):>8.1f} deg"
            )
        print(row)
    print("\nreward: total per episode (higher is better).  settles in: time until it stays within 15 cm.")
    print("final error / tilt: average over the last 5 s.  worst: the worst episode's final error.")


# ---------------------------------------------------------------------- watching
def watch(pilots, seed: int | None, max_frames: int, screenshot: str) -> None:
    import pygame

    from env.rendering import Renderer

    env = DroneEnv(EnvConfig(episode_seconds=30.0))
    observation, _ = env.reset(seed=seed)
    renderer = Renderer(env, title="Quadcopter simulator - evaluation")
    rng = np.random.default_rng(seed)
    current = 0
    pilots[current].reset()
    episode_reward, frames, work = 0.0, 0, 0.0
    ended_at: float | None = None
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
                elif event.key == pygame.K_p and len(pilots) > 1:
                    current = (current + 1) % len(pilots)
                    pilots[current].reset()
                elif event.key == pygame.K_SPACE:
                    env.dyn.apply_impulse(dv=rng.uniform(-1.5, 1.5, 3) * (1, 1, 0.4), domega=rng.uniform(-4.0, 4.0, 3))
                elif event.key == pygame.K_g:
                    bearing = rng.uniform(0.0, 2.0 * math.pi)
                    env.wind.kick(8.0 * math.cos(bearing), 8.0 * math.sin(bearing))
                elif event.key == pygame.K_o:
                    drop_obstacle(env, rng)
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
            observation, _ = env.reset()
            pilots[current].reset()
            renderer.clear_trail()
            episode_reward, ended_at = 0.0, None

        if ended_at is None:
            observation, reward, terminated, truncated, _ = env.step(pilots[current].act(observation, env))
            episode_reward += reward
            if terminated or truncated:
                ended_at = time.perf_counter()

        dyn = env.dyn
        wind = math.hypot(*env.wind.velocity[:2])
        hud = (
            f"pilot: {pilots[current].name:<8} t {dyn.time:5.1f} s   {env.distance_to_waypoint():5.2f} m from target"
            f"   tilt {math.degrees(dyn.tilt):4.1f} deg",
            f"reward so far {episode_reward:7.1f}   wind {wind:4.1f} m/s",
        )
        footer = (
            "SPACE knock   G gust   O obstacle   P swap pilot   R new episode   V view   Q/E orbit   C camera   ESC quit",
        )
        banner = f"CRASHED ({env.crash})" if env.crash else None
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


def drop_obstacle(env: DroneEnv, rng: np.random.Generator) -> None:
    """Add a pillar somewhere that is not right on top of the drone or its target."""
    width, depth, height = env.world.size
    for _ in range(50):
        w, d = rng.uniform(0.4, 1.0, size=2)
        x, y = rng.uniform(0.0, width - w), rng.uniform(0.0, depth - d)
        box = (x, y, 0.0, x + w, y + d, rng.uniform(1.0, height))
        if not any(env.world._sphere_touches(box, *centre, 0.7) for centre in (env.dyn.position, env.waypoint)):
            env.world.add_obstacle(*box)
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", default="", help="path to a trained .zip (from train.py)")
    parser.add_argument("--pid", action="store_true", help="fly the PID controller instead of a network")
    parser.add_argument("--episodes", type=int, default=0, help="score this many episodes without a window")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=0, help="quit after this many frames (for testing)")
    parser.add_argument("--screenshot", default="", help="save the last frame to this file")
    args = parser.parse_args()
    if not args.model and not args.pid:
        parser.error("give a trained model (.zip), or --pid to fly the classical controller")

    probe = DroneEnv()  # only used to read the drone's spec sheet
    pilots = [NetworkPilot(args.model, probe)] if args.model and not args.pid else []
    pilots.append(PidPilot(probe))
    if args.episodes:
        score(pilots, args.episodes, seed=1000 if args.seed is None else args.seed)
    else:
        watch(pilots, args.seed, args.max_frames, args.screenshot)


if __name__ == "__main__":
    main()
