"""Fly the quadcopter yourself: a small delivery game.

    python play_manual.py

You start standing on a landing pad with the motors off. Hold SPACE to take
off, fly to the green pad and land on it: put the landing legs on the floor and
the motors switch themselves off. Landing gently, in the middle of the pad and
quickly scores more. Hit something, flip over or land too hard and you lose a
drone. You have three.

    W / S        fly forward / back
    A / D        slide left / right
    SPACE        climb (this is also how you take off)
    SHIFT        descend (hold it down to land)           Left Ctrl does the same
    MOUSE        turn left / right: move the mouse and the drone turns with it
    Q / E        turn left / right from the keyboard      also the arrow keys
    M            let go of the mouse pointer (click in the window to steer with it again)

    V            switch between third person and first person. In both, the view is fixed
                 to the drone: it turns when the drone turns
    B            room view: stand outside and look in     [ and ] walk around the room
    1 / 2        how the flight controller flies for you (it always keeps the drone level)
                   1  EASY     you pick a direction; let go and the drone brakes and hovers on the spot
                   2  SPORT    you pick how far to lean; let go and it levels out, but it keeps drifting
    R            put the drone back on its pad (after a crash: bring out the next drone)
    N            new game in a new room
    K            knock the drone (a shove and a spin)
    C            show what the camera can see       H  hide / show the key list       ESC  quit

In both modes the flight controller does the stabilising: you never have to
balance the drone yourself. To find out what that is like, start the game with
`--mode manual`. Then the keys drive the four motors directly and nothing keeps
the drone level. That mode cannot be switched on from the keyboard, so you
cannot land in it by accident.

`Game` holds the rules (taking off, landing, scoring) and knows nothing about
the keyboard or the screen, so the same rules can be driven by a test or, later,
by a trained network.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import pygame

from controllers import FlightController
from env import DroneEnv, EnvConfig
from env.rendering import CHASE, FPV, ROOM, TARGET, TEXT, VIEW_NAMES, Renderer
from env.rotations import rotate
from env.sensors import SensorNoise

EASY, SPORT, MANUAL = "EASY", "SPORT", "MANUAL"
MODE_KEYS = {pygame.K_1: EASY, pygame.K_2: SPORT}  # manual is deliberately not on a key: see above
MODE_NOTES = {
    EASY: "EASY: levels itself, holds",  # kept short: the compass is just to the right
    SPORT: "SPORT: levels itself",
    MANUAL: "MANUAL: NO STABILISATION",
}
LANDED, FLYING, CRASHED, GAME_OVER = "LANDED", "FLYING", "CRASHED", "GAME OVER"

EASY_SPEED = 2.5  # m/s at a held key
EASY_ACCEL = 8.0  # m/s^2: how quickly the speed you ask for builds up, so the drone does not lurch
CLIMB_RATE = 1.5  # m/s
DESCENT_RATE = 1.5  # m/s
GENTLE_DESCENT = 0.35  # m/s: in easy mode the descent slows to this as the legs reach the floor
STILL = 0.06  # m/s: slower than this (once the jitter is averaged out) counts as stopped...
SETTLED = 0.4  # m/s^2: ...as long as it is also speeding up or slowing down by less than this...
CALM = 0.2  # s: ...and has been like that for this long
STEADY = 0.1  # s: the measured speed and position are averaged over about this long
COAST = 0.35  # s: a drone still moving at v when it is told to stay rolls on about v * COAST
GIVE_UP = 1.5  # s: if it has not stopped this long after the keys were let go, stay where it is anyway
SPORT_LEAN = math.radians(25.0)  # sport mode: lean angle at a held key
TURN_RATE = math.radians(110.0)  # rad/s, with Q or E held
TURN_ACCEL = math.radians(500.0)  # rad/s^2: how quickly a turn from the keys starts and stops
MOUSE_TURN = 0.15  # degrees of turn per pixel the mouse moves
MAX_LEAD = math.radians(150.0)  # the heading you ask for can be at most this far ahead of where the drone points
MANUAL_IDLE = 0.35  # manual mode: below this throttle a drone on the floor counts as landed

PAD_RADIUS = 0.5  # m
HOME_PAD = (110, 124, 150)
RED = (255, 96, 96)
MOTORS_OFF = np.zeros(4, dtype=np.float32)
CRASH_REASONS = {
    "boundary": "hit a wall",
    "obstacle": "hit an obstacle",
    "flip": "flipped over",
    "ground": "a propeller hit the floor",
    "hard landing": "landed too hard",
}
HELP = (
    "MOUSE turn   W/S forward/back   A/D left/right   SPACE up   SHIFT down   Q/E turn   M free the mouse",
    "V first/third person   B room view   1 easy  2 sport   R back to pad   N new game   K knock   C camera   H hide",
)


@dataclass
class Controls:
    """What the pilot is asking for. Each number runs from -1 to 1; 0 means "key not pressed"."""

    forward: float = 0.0  # +1 forward (W), -1 back (S)
    right: float = 0.0  # +1 right (D), -1 left (A)
    up: float = 0.0  # +1 climb (SPACE), -1 descend (SHIFT)
    turn: float = 0.0  # +1 turn left (Q), -1 turn right (E)
    turn_by: float = 0.0  # an extra turn this tick, in radians (+ = left). This is what moving the mouse gives


class Game:
    def __init__(
        self, seed: int | None = None, obstacles: int = 4, noise: bool = True, mode: str = EASY, drones: int = 3
    ):
        config = EnvConfig(
            num_obstacles=obstacles,
            noise=SensorNoise() if noise else SensorNoise.none(),
            episode_seconds=1e9,  # no time limit when a human is flying
            landing=True,  # the legs can stand on the floor
        )
        self.env = DroneEnv(config)
        self.controller = FlightController.for_drone(self.env.dyn)
        self._forget()
        self.rng = np.random.default_rng(seed)
        self.mode = mode
        self.drones_per_game = drones
        self.best = 0
        self.new_game(seed)

    # ------------------------------------------------------------------ starting and restarting
    def new_game(self, seed: int | None = None) -> None:
        """A new room, a full set of drones, and the score back to zero."""
        self.score = 0
        self.deliveries = 0
        self.drones = self.drones_per_game
        self.env.reset(seed=seed, options={"on_ground": True})
        self.home = (self.env.dyn.x, self.env.dyn.y)  # the pad the drone is standing on
        self._choose_pad()
        self._stand()
        self.say("", "", TEXT, 0.0)

    def respawn(self) -> None:
        """Put the drone back on its home pad, in the same room. After the last crash this starts a new game."""
        if self.state == GAME_OVER:
            self.new_game()
            return
        room = self.env.world.obstacles.tolist()
        self.env.reset(options={"on_ground": self.home, "obstacles": room, "target": (*self.pad, 0.0)})
        self._stand()
        self.say("", "", TEXT, 0.0)

    def set_mode(self, mode: str) -> None:
        if mode == self.mode:
            return
        self.mode = mode
        self.controller.reset()
        self.throttle = sum(self.env.dyn.n) / 4  # manual mode carries on from the power the motors have now
        self._forget(self.env.readings.velocity)

    def _forget(self, speed=(0.0, 0.0, 0.0)) -> None:
        """Clear everything the pilot remembers from one moment to the next."""
        self._speed = list(speed)  # m/s: the speed being asked for, after smoothing
        self._key_turn = 0.0  # rad/s: the turn the keys are asking for, after smoothing
        self._stay_xy: tuple[float, float] | None = None  # the spot on the map to stay over, once stopped
        self._stay_z: float | None = None  # the height to stay at, once stopped
        self._free_xy = self._free_z = 0.0  # s: how long ago the keys were let go
        self._calm_xy = self._calm_z = 0.0  # s: how long the drone has been still since then
        self._seen_v: list[float] | None = None  # measured speed, with the jitter averaged out
        self._seen_p: list[float] | None = None  # measured position, likewise
        self._seen_a: list[float] | None = None  # measured acceleration, likewise

    def say(self, banner: str, note: str, colour, seconds: float) -> None:
        self.message = (banner, note, colour)
        self._message_left = seconds

    # ------------------------------------------------------------------ one tick of the game (1/60 s)
    def update(self, c: Controls) -> None:
        env, dt = self.env, self.env.dt
        self._message_left -= dt
        if self.state in (CRASHED, GAME_OVER):
            return  # nothing moves until the pilot presses R

        if self.state == LANDED:
            if c.up > 0.0:
                self._take_off()
            else:
                env.step(MOTORS_OFF)  # the world carries on, with the drone standing in it
                return

        env.step(np.array(self._pilot(c), dtype=np.float32))
        self.pad_time += dt
        if env.crash is not None:
            self._crashed()
            return
        if env.dyn.feet_on_ground == 0:
            self._flown = True
        if env.touchdown_speed is not None:
            self._touchdown = max(self._touchdown, env.touchdown_speed)

        # Landing: the legs are on the floor, the drone has stopped, and the
        # pilot is not asking to climb. After a moment the motors are cut.
        settling = self.throttle < MANUAL_IDLE if self.mode == MANUAL else c.up <= 0.0
        if env.landed and settling:
            self._on_floor += dt
            if self._on_floor >= 0.2:
                self._touch_down()
        else:
            self._on_floor = 0.0

    def knock(self) -> None:
        """A shove and a spin, to see the flight controller recover."""
        if self.state == FLYING:
            rng = self.rng
            self.env.dyn.apply_impulse(dv=rng.uniform(-1.5, 1.5, 3) * (1, 1, 0.4), domega=rng.uniform(-4.0, 4.0, 3))

    def banner(self) -> tuple[str | None, str | None, tuple[int, int, int]]:
        """The big message for the middle of the screen: (headline, smaller line under it, colour)."""
        reason = CRASH_REASONS.get(self.env.crash, self.env.crash)
        if self.state == CRASHED:
            left = "1 drone left" if self.drones == 1 else f"{self.drones} drones left"
            return f"CRASHED: {reason}", f"press R for the next drone  ({left})", RED
        if self.state == GAME_OVER:
            return f"GAME OVER   score {self.score}", f"{reason}  -  press R or N for a new game", RED
        if self._message_left > 0.0:
            return self.message
        if self.state == LANDED:
            return None, "hold SPACE to take off, then land on the green pad", TEXT
        return None, None, TEXT

    def measured_position(self) -> tuple[float, float, float]:
        """Where the drone's own position sensor says it is."""
        way = self.env.readings.to_waypoint
        return tuple(w - t for w, t in zip(self.env.waypoint, way))

    # ------------------------------------------------------------------ flying
    def _pilot(self, c: Controls):
        """Turn what the pilot is asking for into four motor throttles."""
        env, dt = self.env, self.env.dt
        s = env.readings
        turn = self._turn_rate(c, s.euler[2], dt)
        if self.mode == MANUAL:
            # No flight controller at all. SPACE and SHIFT move the throttle
            # (it stays where you leave it); the other keys speed up some motors
            # and slow down others.
            self.throttle = min(1.0, max(0.0, self.throttle + 0.5 * c.up * dt))
            return [
                self.throttle
                - 0.035 * c.forward * math.copysign(1, rotor.x)  # nose down: front motors slow, rear speed up
                + 0.035 * c.right * math.copysign(1, rotor.y)  # roll right: left motors speed up
                - 0.060 * max(-1.5, min(1.5, turn / TURN_RATE)) * rotor.spin  # turn left: speed up the clockwise pair
                for rotor in env.dyn.airframe.rotors
            ]
        if self.mode == SPORT:
            climb = (CLIMB_RATE if c.up > 0.0 else DESCENT_RATE) * c.up
            return self.controller.fly_tilt(s, SPORT_LEAN * c.right, SPORT_LEAN * c.forward, climb, turn, dt)

        # EASY: the keys ask for a speed, measured from where the nose points.
        push = max(1.0, math.hypot(c.forward, c.right))  # two keys at once must not be faster than one
        ahead, leftward = EASY_SPEED * c.forward / push, -EASY_SPEED * c.right / push
        yaw = s.euler[2]
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)

        # Where the drone is and how fast it is going, by its own sensors. Both
        # readings jitter, so they are averaged over a tenth of a second. An
        # average runs that much behind, which the last line puts back.
        position = self.measured_position()
        felt = rotate(s.quat, s.accel)  # what the accelerometer feels, in world axes...
        gaining = (felt[0], felt[1], felt[2] - env.dyn.gravity)  # ...is the acceleration, once gravity is taken off
        if self._seen_v is None:
            self._seen_v, self._seen_p, self._seen_a = list(s.velocity), list(position), list(gaining)
        blend = dt / STEADY
        self._seen_v = [old + blend * (new - old) for old, new in zip(self._seen_v, s.velocity)]
        self._seen_p = [old + blend * (new - old) for old, new in zip(self._seen_p, position)]
        self._seen_a = [old + blend * (new - old) for old, new in zip(self._seen_a, gaining)]
        speed, gaining = self._seen_v, self._seen_a
        here = [p + STEADY * v for p, v in zip(self._seen_p, speed)]

        if c.up >= 0.0:
            vertical = CLIMB_RATE * c.up
        else:  # slow down near the floor, for a soft touchdown
            height = max(0.0, position[2] - env.dyn.rest_height)
            vertical = c.up * min(DESCENT_RATE, GENTLE_DESCENT + 1.2 * height)
        wanted = (cos_yaw * ahead - sin_yaw * leftward, sin_yaw * ahead + cos_yaw * leftward, vertical)
        # Speed builds up gradually, so the drone does not lurch when a key goes
        # down. Slowing down is passed on at once: when you let go, it brakes now.
        step = EASY_ACCEL * dt
        self._speed = [w if abs(w) < abs(v) or w * v < 0.0 else v + max(-step, min(step, w - v))
                       for v, w in zip(self._speed, wanted)]  # fmt: skip
        command = list(self._speed)

        # Letting go of the keys means "stop, and stay exactly there". That takes
        # two steps. First the drone brakes, steering only by its speed. Only
        # when it has all but stopped is the place to stay chosen: the place it
        # is about to come to rest. (Choosing the place any earlier, while the
        # drone is still rolling on, would mean flying back to it afterwards.)
        # From then on any drift away from that place is flown back.
        # Going along and going up are handled separately, so the drone keeps
        # its height while it flies and brakes, and climbs straight up.
        gain = self.controller.gains.pos_p
        if c.forward or c.right:
            self._stay_xy, self._free_xy, self._calm_xy = None, 0.0, 0.0
        else:
            still = math.hypot(speed[0], speed[1]) < STILL and math.hypot(gaining[0], gaining[1]) < SETTLED
            self._free_xy += dt
            self._calm_xy = self._calm_xy + dt if still else 0.0
            if self._stay_xy is None and (self._calm_xy >= CALM or self._free_xy > GIVE_UP):
                self._stay_xy = (here[0] + COAST * speed[0], here[1] + COAST * speed[1])
        if self._stay_xy is not None:
            command[0] = gain * (self._stay_xy[0] - here[0])
            command[1] = gain * (self._stay_xy[1] - here[1])
        if c.up:
            self._stay_z, self._free_z, self._calm_z = None, 0.0, 0.0
        else:
            still = abs(speed[2]) < STILL and abs(gaining[2]) < SETTLED
            self._free_z += dt
            self._calm_z = self._calm_z + dt if still else 0.0
            if self._stay_z is None and (self._calm_z >= CALM or self._free_z > GIVE_UP):
                self._stay_z = here[2] + COAST * speed[2]
        if self._stay_z is not None:
            command[2] = gain * (self._stay_z - here[2])
        # The controller's slow corrections only learn while the drone is staying
        # put: the speed left over while it brakes is not something to "correct".
        settled = (self._stay_xy is not None, self._stay_z is not None)
        return self.controller.fly_velocity(s, command, dt, turn, learn=settled)

    def _turn_rate(self, c: Controls, yaw: float, dt: float) -> float:
        """How fast the wanted heading should swing round (rad/s), from the turn keys and the mouse."""
        # A turn from the keys builds up and dies away over a fifth of a second,
        # because a real drone cannot start or stop spinning in an instant: if
        # the heading asked for stopped dead, the drone would swing past it.
        step = TURN_ACCEL * dt
        self._key_turn += max(-step, min(step, TURN_RATE * c.turn - self._key_turn))
        rate = self._key_turn + c.turn_by / dt
        wanted = self.controller.yaw_target
        if wanted is None or self.mode == MANUAL:
            return rate
        # The drone cannot spin as fast as a hand can move a mouse. Do not let
        # the wanted heading get more than MAX_LEAD ahead of the drone, or it
        # would be quicker for the drone to go round the other way.
        ahead = math.atan2(math.sin(wanted - yaw), math.cos(wanted - yaw))
        return (max(-MAX_LEAD, min(MAX_LEAD, ahead + rate * dt)) - ahead) / dt

    def _take_off(self) -> None:
        self.state = FLYING
        self.controller.reset()
        self.throttle = MANUAL_IDLE
        self._forget()
        self._flown = False
        self._touchdown = 0.0
        self._on_floor = 0.0
        self.env.touchdown_speed = None
        self.say("", "", TEXT, 0.0)

    def _stand(self) -> None:
        """Motors off, standing on the legs."""
        self.state = LANDED
        self.controller.reset()
        self.throttle = 0.0
        self._forget()
        self._flown = False
        self._touchdown = 0.0
        self._on_floor = 0.0

    def _touch_down(self) -> None:
        dyn = self.env.dyn
        flown, speed = self._flown, self._touchdown
        self._stand()
        if not flown:
            return  # the pilot changed their mind before leaving the floor
        off_centre = math.hypot(dyn.x - self.pad[0], dyn.y - self.pad[1])
        if off_centre > PAD_RADIUS:
            self.say("LANDED", f"the green pad is {off_centre:.1f} m from here", TEXT, 3.0)
            return
        soft = round(50 * _fraction((1.5 - speed) / 1.2))  # full marks at 0.3 m/s or slower
        aim = round(50 * (1.0 - off_centre / PAD_RADIUS))  # full marks dead centre
        quick = round(50 * _fraction((45.0 - self.pad_time) / 35.0))  # full marks within 10 s
        gained = 100 + soft + aim + quick
        self.score += gained
        self.deliveries += 1
        self.best = max(self.best, self.score)
        self.home = self.pad
        self._choose_pad()
        self.say(f"DELIVERED  +{gained}", f"soft landing {soft}    on target {aim}    quick {quick}", TARGET, 4.0)

    def _crashed(self) -> None:
        self.drones -= 1
        self.state = CRASHED if self.drones > 0 else GAME_OVER
        self.best = max(self.best, self.score)

    # ------------------------------------------------------------------ landing pads
    def _choose_pad(self) -> None:
        """Pick the next pad: on clear floor, and a decent flight away from the drone."""
        world, rng = self.env.world, self.rng
        width, depth, _ = world.size
        edge = PAD_RADIUS + 0.4
        spot = (width / 2, depth / 2)
        for attempt in range(600):
            far_enough = 2.5 if attempt < 300 else 1.2  # a crowded room: settle for a shorter hop
            x, y = rng.uniform(edge, width - edge), rng.uniform(edge, depth - edge)
            if math.hypot(x - self.home[0], y - self.home[1]) >= far_enough and not self._blocked(x, y):
                spot = (float(x), float(y))
                break
        self.pad = spot
        self.pad_time = 0.0
        self.env.set_waypoint(*spot, 0.0)  # the drone's "to waypoint" sensor and camera now point at the pad

    def _blocked(self, x: float, y: float, clear: float = PAD_RADIUS + 0.45) -> bool:
        """Is there an obstacle on, or low over, this bit of floor?"""
        for x0, y0, z0, x1, y1, _ in self.env.world.obstacles.tolist():
            gap = math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1))
            if gap < clear and z0 < 1.6:
                return True
        return False


def _fraction(value: float) -> float:
    return min(1.0, max(0.0, value))


def demo_pilot(game: Game) -> Controls:
    """The computer plays, for testing: fly straight to the pad and land. It does not steer round obstacles."""
    dyn, c = game.env.dyn, Controls()
    if game.state in (CRASHED, GAME_OVER):
        return c
    dx, dy = game.pad[0] - dyn.x, game.pad[1] - dyn.y
    yaw = dyn.euler[2]
    ahead = math.cos(yaw) * dx + math.sin(yaw) * dy
    leftward = -math.sin(yaw) * dx + math.cos(yaw) * dy
    off = math.hypot(dx, dy)
    if off < 0.2:
        c.up = -1.0  # over the pad: come down
    elif dyn.z < 1.1:
        c.up = 1.0  # cruise at a bit over a metre
    if dyn.z > 0.5 or off < 0.2:  # do not slide sideways until clear of the floor
        c.forward = max(-1.0, min(1.0, ahead / 0.8))
        c.right = max(-1.0, min(1.0, -leftward / 0.8))
    if off > 1.0:
        c.turn = max(-1.0, min(1.0, math.atan2(leftward, ahead) / 0.5))  # point the nose at the pad
    return c


def read_controls(held, mouse_dx: float = 0.0, mouse_turn: float = MOUSE_TURN) -> Controls:
    """``held`` is the set of keys that are down right now; ``mouse_dx`` is how far the mouse moved (pixels)."""
    def down(*keys) -> bool:
        return any(key in held for key in keys)

    return Controls(
        forward=down(pygame.K_w) - down(pygame.K_s),
        right=down(pygame.K_d) - down(pygame.K_a),
        up=down(pygame.K_SPACE) - down(pygame.K_LSHIFT, pygame.K_RSHIFT, pygame.K_LCTRL),
        turn=down(pygame.K_q, pygame.K_LEFT) - down(pygame.K_e, pygame.K_RIGHT),
        turn_by=-math.radians(mouse_turn * mouse_dx),  # mouse to the right turns right
    )


class App:
    """The window: reads the keyboard and mouse, runs the game, draws it."""

    def __init__(
        self, game: Game, view: str = CHASE, window: bool = True, demo: bool = False, mouse_turn: float = MOUSE_TURN
    ):
        self.game = game
        self.demo = demo  # the computer flies
        self.renderer = Renderer(game.env, window=window, title="Quadcopter simulator - fly it yourself")
        self.renderer.view_mode = view
        self.renderer.show_hud = True
        self.renderer.show_waypoint = False  # the landing pad is the target here, not a ball in the air
        self.renderer.waypoint_name = "LANDING PAD"
        self.held: set[int] = set()  # keys that are down right now
        self.mouse_turn = mouse_turn  # degrees of turn per pixel
        self.mouse_look = False  # has the game caught the mouse pointer, so that moving it steers?
        self.dragging = False  # is the right mouse button down? (steers while the pointer is free)
        self.mouse_dx = 0.0  # how far the mouse has moved since the last frame (pixels)
        self._skip_motion = False
        self.show_help = True
        self.running = True
        self.catch_mouse(not demo)

    def catch_mouse(self, on: bool) -> None:
        """Catch the mouse pointer (hide it, keep it in the window, steer with it) or let it go."""
        self.mouse_look = on
        self.mouse_dx = 0.0
        self._skip_motion = on  # the first movement after catching it is the pointer jumping: ignore it
        if self.renderer.window:
            pygame.event.set_grab(on)
            pygame.mouse.set_visible(not on)

    def handle(self, event) -> None:
        """React to one keyboard, mouse or window event."""
        game, renderer = self.game, self.renderer
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYUP:
            self.held.discard(event.key)
        elif event.type == pygame.WINDOWFOCUSLOST:
            self.held.clear()  # the key-up events will never arrive: let go of everything
            self.dragging = False
            self.catch_mouse(False)  # and hand the pointer back to the rest of the computer
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1 and not self.mouse_look and not self.demo:
                self.catch_mouse(True)
            elif event.button == 3:
                self.dragging = True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 3:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and (self.mouse_look or self.dragging):
            if self._skip_motion:
                self._skip_motion = False
            else:
                self.mouse_dx += max(-150, min(150, event.rel[0]))
        elif event.type == pygame.KEYDOWN:
            self.held.add(event.key)
            if event.key == pygame.K_ESCAPE:
                self.running = False
            elif event.key == pygame.K_m:
                self.catch_mouse(not self.mouse_look)
            elif event.key in MODE_KEYS:
                game.set_mode(MODE_KEYS[event.key])
            elif event.key == pygame.K_v:
                renderer.view_mode = CHASE if renderer.view_mode == FPV else FPV
            elif event.key == pygame.K_b:
                renderer.view_mode = CHASE if renderer.view_mode == ROOM else ROOM
            elif event.key == pygame.K_r:
                game.respawn()
                renderer.clear_trail()
            elif event.key == pygame.K_n:
                game.new_game()
                renderer.clear_trail()
            elif event.key == pygame.K_k:
                game.knock()
            elif event.key == pygame.K_c:
                renderer.show_frustum = not renderer.show_frustum
            elif event.key == pygame.K_h:
                self.show_help = not self.show_help

    def frame(self, ticks: int = 1) -> None:
        """Advance the game by ``ticks`` sixtieths of a second and paint the result."""
        game, renderer = self.game, self.renderer
        renderer.orbit(0.03 * ((pygame.K_RIGHTBRACKET in self.held) - (pygame.K_LEFTBRACKET in self.held)))
        for _ in range(ticks):  # the mouse's movement is shared out between the ticks
            pilot = demo_pilot(game) if self.demo else read_controls(self.held, self.mouse_dx / ticks, self.mouse_turn)
            game.update(pilot)
        self.mouse_dx = 0.0  # the mouse only steers for as long as it keeps moving

        headline, note, colour = game.banner()
        hud = [MODE_NOTES[game.mode], f"{game.state}   {VIEW_NAMES[renderer.view_mode]}"]
        if not self.demo:
            hud.append("mouse steers (M frees it)" if self.mouse_look else "click to steer with the mouse")
        renderer.pads = [(*game.home, PAD_RADIUS, HOME_PAD), (*game.pad, PAD_RADIUS, TARGET)]
        renderer.beacon = game.pad
        renderer.draw(
            hud=hud,
            status=(f"SCORE {game.score}", f"DRONES {game.drones}", f"BEST {game.best}"),
            footer=HELP if self.show_help else ("H  show the keys",),
            banner=headline or None,
            banner_colour=colour,
            note=note or None,
        )

    def close(self) -> None:
        self.catch_mouse(False)
        self.game.env.close()
        self.renderer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--mode", choices=["easy", "sport", "manual"], default="easy",
        help="manual = no flight controller at all; it can only be chosen here, not from the keyboard",
    )  # fmt: skip
    parser.add_argument("--view", choices=["third", "first", "room"], default="third")
    parser.add_argument("--obstacles", type=int, default=4)
    parser.add_argument("--drones", type=int, default=3, help="how many crashes before the game is over")
    parser.add_argument("--no-noise", action="store_true", help="perfect sensors")
    parser.add_argument("--mouse", type=float, default=MOUSE_TURN, help="degrees of turn per pixel of mouse movement")
    parser.add_argument("--demo", action="store_true", help="the computer flies (for testing; it ignores obstacles)")
    parser.add_argument("--max-frames", type=int, default=0, help="quit after this many frames (for testing)")
    parser.add_argument("--screenshot", default="", help="save the last frame to this file")
    args = parser.parse_args()

    game = Game(args.seed, args.obstacles, not args.no_noise, args.mode.upper(), args.drones)
    app = App(game, {"third": CHASE, "first": FPV, "room": ROOM}[args.view], demo=args.demo, mouse_turn=args.mouse)

    tick = game.env.dt  # one tick of the game: 1/60 s
    headless = os.environ.get("SDL_VIDEODRIVER") == "dummy"  # no real window (tests): exactly one tick per frame
    frames, work, slow = 0, 0.0, 0
    owed = 0.0  # time (s) that has passed on the wall clock but has not been simulated yet
    began = last = time.perf_counter()
    while app.running:
        started = time.perf_counter()
        owed = min(0.1, owed + started - last)
        last = started
        for event in pygame.event.get():
            app.handle(event)
        # Normally one tick per frame. If the computer cannot draw 60 frames a
        # second, do two or three ticks per frame, so the drone still flies at
        # real speed instead of in slow motion.
        ticks = 1 if headless else max(1, min(4, int(owed / tick + 0.5)))
        owed = max(-tick, owed - ticks * tick)
        slow += ticks > 1
        app.frame(ticks)
        work += time.perf_counter() - started
        app.renderer.present()

        frames += 1
        if args.max_frames and frames >= args.max_frames:
            app.running = False

    seconds = time.perf_counter() - began
    if args.screenshot:
        pygame.image.save(app.renderer.screen, args.screenshot)
    print(f"{frames} frames in {seconds:.1f} s; {1000 * work / max(1, frames):.1f} ms of work per frame "
          f"(60 fps allows 16.7 ms); {slow} frames had to catch up")  # fmt: skip
    print(f"score {game.score}, deliveries {game.deliveries}, drones left {game.drones}")
    app.close()


if __name__ == "__main__":
    main()
