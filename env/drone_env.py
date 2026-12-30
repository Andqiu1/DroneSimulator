"""Gymnasium environment for the 3D quadcopter.

The task: **fly to the waypoint and hold it**. The drone is dropped in near a
target point, already tilted, spinning and drifting, and has to steady itself
and hold position over the target. Everything else is built on that one
skill: following a path is chasing a waypoint that keeps moving
(controllers/navigator.py).

How hard it is can be turned up: thrown in from further away and faster
(``set_spawn``), among obstacle courses (``set_terrain``), in wind
(``set_wind_strength``).

Each step the agent sends four numbers, one throttle per motor (0..1), and
receives a dictionary observation:

    "camera"     (32, 32, 3) uint8   picture from the forward/downward depth camera
    "telemetry"  (31,) float32       everything else, scaled to -1..1

Telemetry layout (see ``TELEMETRY_FIELDS``). Everything is in the drone's own
axes (x = nose, y = left, z = up), the way the drone itself experiences it:

    0-2    up_x, up_y, up_z        which way is "true up", from the AHRS. (0, 0, 1) when level
    3-5    gyro_x, gyro_y, gyro_z  roll, pitch and yaw rate / 8 rad/s
    6-8    accel_x, accel_y, accel_z   accelerometer / 3 g
    9-12   motor_1 .. motor_4      actual rotor speeds, 0..1
    13     battery                 0..1
    14-16  vel_x, vel_y, vel_z     optical-flow velocity / 5 m/s
    17-19  waypoint_x, _y, _z      vector to the waypoint / 2 m (direction kept when farther)
    20-22  drift_x, _y, _z         how long, and how far, it has been off the waypoint / 0.5 m*s
    23-24  face_x, face_y          which way to point the nose: (1, 0) = as it is, (0, 1) = to the left,
                                   (-1, 0) = right round; (0, 0) = nobody minds
    25     land                    1 = the waypoint is on the floor: come down onto it and stand there
                                   with the motors idling; 0 = fly
    26     feet                    how many of its four feet are on the floor: 0, 0.25, 0.5, 0.75 or 1
    27-29  fast_x, fast_y, fast_z  the same optical-flow velocity / 25 m/s: at racing speeds 14-16 are
                                   pinned at 1 and say only which way
    30     pace                    the speed to fly at, / 25 m/s. 0 = nobody has said: get to the waypoint
                                   and stop there, as ever

Motor order: 1 front-right, 2 rear-left, 3 front-left, 4 rear-right.

``land`` is how the drone is told to land (``set_landing``). It tells the
drone that this waypoint is a place to stand, not a place to hover: when it
gets there it should let its weight down onto its legs. ``feet`` is how it
knows it has got there. Nothing else it senses says how high it is above the
floor, and its idea of where it is jitters by a centimetre or two. So each
foot has a switch that closes when the foot is pressed against the floor.

``face`` is how the drone is told where to look (``set_heading``). Its camera
is fixed to its nose, so looking somewhere means turning the whole drone.

``pace`` is how the drone is told to hurry (``set_pace``). Without it the
waypoint is somewhere to arrive and stop. With it the waypoint is something
to chase: fly towards it at this speed, and do not expect to catch it. A race
is flown that way (env/race_env.py): the waypoint runs round the racing line
ahead of the drone, and the pace is the speed the line is flown at there.

``drift`` is the drone's only *memory*. The network itself forgets
everything between one step and the next, so on its own it could never notice
"I have been sitting 3 cm to the left for the last two seconds" (the sign of a
slightly wrong idea of level, or of a steady wind). ``drift`` is a running
total of the waypoint error, kept while the drone is nearly stopped: 3 cm off
for 2 s reads the same as 6 cm off for 1 s. It is what the "I" in a PID
controller is, handed to the network as one more sensor.

The agent only ever sees sensor readings, noise included. The true state is
available in ``info["state"]`` for plotting and debugging, never for control.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import terrain
from .airframe import Airframe
from .camera import CameraParams
from .dynamics import GRAVITY, AeroParams, BatteryParams, DroneDynamics, LegParams, MotorParams
from .rotations import quat_from_euler, quat_from_rotvec, quat_multiply, quat_to_matrix, rotate_inverse
from .sensors import SensorNoise, SensorReadings, SensorSuite
from .wind import WindConfig, WindModel
from .world import World

TELEMETRY_FIELDS = (
    "up_x", "up_y", "up_z",
    "gyro_x", "gyro_y", "gyro_z",
    "accel_x", "accel_y", "accel_z",
    "motor_1", "motor_2", "motor_3", "motor_4",
    "battery",
    "vel_x", "vel_y", "vel_z",
    "waypoint_x", "waypoint_y", "waypoint_z",
    "drift_x", "drift_y", "drift_z",
    "face_x", "face_y",
    "land", "feet",
    "fast_x", "fast_y", "fast_z",
    "pace",
)  # fmt: skip
GYRO_SCALE = 8.0  # rad/s
ACCEL_SCALE = 3.0 * GRAVITY  # m/s^2
VELOCITY_SCALE = 5.0  # m/s
FAST_SCALE = 25.0  # m/s: the same velocity again, and the pace asked for, on a scale that racing does not run off
DISTANCE_SCALE = 2.0  # m
DRIFT_SCALE = 0.5  # m*s; the drift memory is full at this much
DRIFT_REACH = 0.25  # m; errors bigger than this count as this much
DRIFT_SPEED = 0.4  # m/s; the drift memory only fills while the drone is slower than this
LOOK_ROUND = 0.6  # rad; "keep turning" is asked for as a heading always this far ahead of the nose
NEAR = 0.45  # m: a box this close to the drone on the map (or closer) is one its feet or rotors could be over
# The rooms (metres: east, north, up). The networks were taught and measured in the small one.
# The huge one is for flying fast in: its courses are built four times larger than life (MAGNIFY).
ROOMS = {"small": (8.0, 6.0, 4.0), "big": (16.0, 12.0, 5.0), "huge": (80.0, 60.0, 20.0)}
MAGNIFY = {"huge": 4.0}  # how many times larger than life a room's course is built (1 for a room not named here)
FIRST_STYLES = terrain.STYLES  # (named here because EnvConfig has a field called "terrain" of its own)
SQUASH = 0.08  # m: how far a standing leg may be pressed into what it stands on before that counts as hitting it
CHARGER_RADIUS = 0.5  # m: the charging station is a round pad this big
CHARGE_SECONDS = 5.0  # s standing on the station for a full battery, however empty it was


@dataclass
class RewardConfig:
    progress: float = 5.0  # per metre moved closer to the waypoint
    hold: float = 1.0  # per step, scaled by how close the drone is to the waypoint
    hold_radius: float = 0.5  # m, distance at which the hold reward has dropped to ~37%
    exact: float = 1.0  # per step, for being *exactly* on the waypoint...
    exact_radius: float = 0.04  # m: ...this one has dropped to ~37% only 4 cm away
    tilt: float = 0.3  # per radian of tilt, per step
    lean: float = 6.0  # per radian of tilt beyond lean_free, per step: leaning hard trades height for speed
    lean_free: float = math.radians(30.0)  # the flight controller never leans further than this either
    height: float = 2.0  # per metre above or below the waypoint's height, per step (on top of being off it at all)
    spin: float = 0.05  # per rad/s, per step
    speed: float = 0.1  # per m/s, per step
    jerk: float = 0.1  # per unit of throttle change (summed over motors), per step
    # Turning has to pay better than the few centimetres of wobble it costs (see "exact" above),
    # or the best thing to do with a request to turn is to ignore it.
    face: float = 1.0  # per radian the nose is off the heading it was asked to face, per step
    turn: float = 40.0  # per radian turned toward that heading...
    turn_rate: float = 2.0  # rad/s: ...but turning faster than this earns nothing extra (no need to spin like a top)
    # Landing. Getting to the spot on the floor is paid like getting to any waypoint. What is new is
    # letting go: standing there with the motors idling, instead of hovering with the feet brushing the floor.
    rest: float = 2.0  # per step, for standing where it was told to land; scaled down by the throttle it still holds
    touchdown: float = 60.0  # per m/s that the legs meet the floor faster than `gentle`: at 2 m/s, as much as a crash
    gentle: float = 0.3  # m/s: a touchdown no faster than this costs nothing
    crash: float = -100.0


@dataclass
class EnvConfig:
    # arena (metres): x east, y north, z up
    arena: tuple[float, float, float] = ROOMS["small"]
    num_obstacles: int = 4
    # What the obstacle course is made of (see env/terrain.py): "scatter",
    # "pillars", "walls", "hills", "mixed", or "any" for a different kind each time.
    terrain: str = "scatter"
    # The kinds "any" picks from. The first five unless told otherwise: the later
    # kinds (terrain.MORE_STYLES) are for the game, and must not change the courses
    # the networks were measured on.
    terrain_kinds: tuple[str, ...] = FIRST_STYLES
    # None: every episode gets a new course, decided by reset(seed=...).
    # A number: every episode flies that same course.
    terrain_seed: int | None = None
    # How many times larger than life the course is built (see terrain.generate). 1: as it always was.
    terrain_magnify: float = 1.0
    # timing
    control_hz: int = 60  # how often the agent acts
    physics_substeps: int = 2  # physics runs at control_hz * physics_substeps = 120 Hz
    episode_seconds: float = 20.0
    # how hard the drone is thrown in at the start of an episode
    spawn_radius: float = 0.6  # m from the target
    spawn_tilt: float = 0.35  # rad, in a random direction
    spawn_spin: float = 1.5  # rad/s about each axis
    spawn_speed: float = 0.6  # m/s along each axis
    # Landing. Off: the floor is a wall like any other and touching it is a crash
    # (this is what the hover network is trained with). On: the landing legs can
    # stand on the floor, and on top of an obstacle, so the drone can take off
    # and land. (Anything but the legs touching anything is still a crash.)
    landing: bool = False
    hard_landing_speed: float = 2.0  # m/s; touching down faster than this breaks the legs (a crash)
    # Tipping over. Off (False): leaning past 90 degrees is a crash, and the episode ends there: the
    # networks of lessons 1 to 7 were trained and measured that way. On: the drone may be flown at any
    # angle, upside down and right round (an FPV drone does it for fun), and is lost only when it hits something.
    flips: bool = False
    # models
    wind: WindConfig = field(default_factory=WindConfig)  # still air by default
    noise: SensorNoise = field(default_factory=SensorNoise)
    camera: CameraParams = field(default_factory=CameraParams)
    motor: MotorParams = field(default_factory=MotorParams)
    battery: BatteryParams = field(default_factory=BatteryParams)
    aero: AeroParams = field(default_factory=AeroParams)
    legs: LegParams = field(default_factory=LegParams)
    reward: RewardConfig = field(default_factory=RewardConfig)


class DroneEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None):
        super().__init__()
        self.config = cfg = config or EnvConfig()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unknown render_mode {render_mode!r}")
        self.render_mode = render_mode

        self.dt = 1.0 / cfg.control_hz
        self.max_steps = int(round(cfg.episode_seconds * cfg.control_hz))

        self.world = World(cfg.arena)
        self.dyn = DroneDynamics(Airframe(), cfg.motor, cfg.battery, cfg.aero, legs=cfg.legs)
        self.dyn.ground_contact = cfg.landing
        self.wind = WindModel(cfg.wind)
        self.sensors = SensorSuite(cfg.noise, cfg.camera)

        res = cfg.camera.resolution
        self.observation_space = spaces.Dict(
            {
                "camera": spaces.Box(0, 255, shape=(res, res, 3), dtype=np.uint8),
                "telemetry": spaces.Box(-1.0, 1.0, shape=(len(TELEMETRY_FIELDS),), dtype=np.float32),
            }
        )
        self.action_space = spaces.Box(0.0, 1.0, shape=(4,), dtype=np.float32)

        #: Top wind speed (m/s) drawn at each reset. 0 = still air. The training
        #: script raises this gradually ("wind curriculum").
        self.wind_strength = 0.0

        #: How far from the target (m) and how fast (m/s, along each axis) the
        #: drone is thrown in at each reset. The training script widens these
        #: gradually, to teach arriving at speed and stopping dead.
        self.spawn_radius = cfg.spawn_radius
        self.spawn_speed = cfg.spawn_speed
        #: The kind of course built at each reset, and the kind the present one is.
        self.terrain = cfg.terrain
        self.terrain_built = "scatter"

        self.target = (cfg.arena[0] / 2, cfg.arena[1] / 2, cfg.arena[2] / 2)  # where the drone should end up
        self.waypoint = self.target  # the point it is steering toward right now
        self.drift = (0.0, 0.0, 0.0)  # m*s, world frame: the drift memory (see the top of this file)
        #: The compass bearing (rad) the nose should point along. None: nobody minds.
        self.heading: float | None = None
        #: The speed (m/s) to chase the waypoint at. 0: nobody has said (fly to the waypoint and stop there).
        self.pace = 0.0
        #: Training: keep handing out headings to face and turns to make (see _practise_turning).
        self.turning_practice = False
        self.turning_share = 1.0  # the share of episodes that get the practice
        self.lowest_charge = 1.0  # training: every episode starts with the battery between this and full
        self._turning_now = False  # is this episode one of them?
        self._turn_kind = "none"  # what the present practice is: "none", "face" or "round"
        self._turn_until = 0.0
        self._round = 1.0  # which way round: +1 left (anticlockwise from above), -1 right
        self._prev_yaw = 0.0
        self.readings: SensorReadings | None = None
        self.steps = 0
        self.crash: str | None = None
        #: How fast the drone was sinking (m/s) the last time its legs met the floor; None if it has not landed yet.
        self.touchdown_speed: float | None = None
        self._sink_rate = 0.0
        #: Where the charging station is on the floor, (x, y). None: this room has none. (Needs ``landing``.)
        self.charger: tuple[float, float] | None = None
        self.charger_height = 0.0  # m: how high the station is (0 = on the floor; it can be put on top of something)
        self._on_charger = False  # standing on it right now?
        self._charge_from = 1.0  # how full the battery was when the drone touched down on it
        self._charge_time = 0.0  # s it has stood there since
        #: Where on the floor the drone has been told to land, (x, y). None: it has been told to fly.
        self.landing_spot: tuple[float, float] | None = None
        #: Training: the share of episodes that practise landing and taking off (see _practise_landing).
        self.landing_share = 0.0
        self._landing_now = False  # is this episode one of them?
        self._pad = (0.0, 0.0)  # the spot it lands on in this episode
        self._land_until = 0.0  # when the next "land" or "take off" comes
        self._touched = 0.0  # m/s: how fast the legs met the floor in this step (0 = they did not)
        self._hover = math.sqrt(self.dyn.mass * self.dyn.gravity / (4.0 * self.dyn.motor.max_thrust))  # throttle
        self._prev_action = np.zeros(4)
        self._prev_distance = 0.0
        self._renderer = None

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Start a new episode.

        ``options`` may pin parts of the start state instead of randomising them:
        ``target``, ``position``, ``velocity``, ``omega`` (each ``(x, y, z)``),
        ``euler`` (``(roll, pitch, yaw)`` in radians) and ``obstacles`` (a list
        of ``(xmin, ymin, zmin, xmax, ymax, zmax)``). ``terrain`` (a style) and
        ``terrain_seed`` (a number) choose the course for this episode only;
        the same number always builds the same course. ``heading`` is a compass
        bearing (rad) for the nose to point along. ``charge`` is how full the
        battery is at the start (1 = full, the default). With landing switched on,
        ``on_ground`` (``(x, y)``, or ``True`` for a random spot) starts the
        drone standing on the floor with its motors stopped. ``charger``
        (``(x, y)``, or ``None`` to take it away) puts a charging station on
        the floor there; no course is built on top of it. ``land`` (``(x, y)``)
        starts the episode with the drone already told to land on that spot.
        ``keep_clear`` is a list of points ``(x, y, z)`` that nothing may be
        built near (somewhere it will be told to land later, say).
        """
        super().reset(seed=seed)
        cfg, rng, opt = self.config, self.np_random, options or {}
        ax, ay, az = cfg.arena

        self.target = tuple(
            opt.get("target", (rng.uniform(0.3, 0.7) * ax, rng.uniform(0.3, 0.7) * ay, rng.uniform(0.35, 0.65) * az))
        )
        self.waypoint = self.target

        offset = rng.standard_normal(3)
        offset *= self.spawn_radius * rng.uniform() ** (1 / 3) / np.linalg.norm(offset)  # uniform inside a ball
        start = np.add(self.target, offset)
        velocity = opt.get("velocity", tuple(rng.uniform(-self.spawn_speed, self.spawn_speed, size=3)))
        # A wide, fast throw must stay in the room, with room left to stop in:
        # both the start and the spot it will reach in 0.6 s are kept 0.7 m
        # from every wall, the floor and the ceiling.
        low, high = np.full(3, 0.7), np.array([ax - 0.7, ay - 0.7, az - 0.7])
        coast = 0.6 * np.asarray(velocity)
        start = np.clip(np.clip(start + coast, low, high) - coast, low, high)
        position = opt.get("position", tuple(float(c) for c in start))
        omega = opt.get("omega", tuple(rng.uniform(-cfg.spawn_spin, cfg.spawn_spin, size=3)))
        if "euler" in opt:
            quat = quat_from_euler(*opt["euler"])
        else:  # random heading, then lean over by up to spawn_tilt in a random direction
            lean, lean_dir = rng.uniform(0.0, cfg.spawn_tilt), rng.uniform(0.0, 2.0 * math.pi)
            quat = quat_multiply(
                quat_from_euler(0.0, 0.0, rng.uniform(-math.pi, math.pi)),
                quat_from_rotvec(lean * math.cos(lean_dir), lean * math.sin(lean_dir), 0.0),
            )

        # Landing practice (training only): this episode has a spot on the floor, under the target, to land on.
        self._landing_now = (
            self.landing_share > 0.0 and cfg.landing and "on_ground" not in opt and "land" not in opt
            and rng.uniform() < self.landing_share
        )  # fmt: skip
        starts_down = False
        if self._landing_now:
            reach, bearing = rng.uniform(0.0, 0.3), rng.uniform(0.0, 2.0 * math.pi)  # (it is told to land from above)
            self._pad = (
                float(np.clip(self.target[0] + reach * math.cos(bearing), 0.7, ax - 0.7)),
                float(np.clip(self.target[1] + reach * math.sin(bearing), 0.7, ay - 0.7)),
            )
            starts_down = rng.uniform() < 0.4  # two in five begin standing on the spot, and take off from it

        on_ground = cfg.landing and (self._pad if starts_down else opt.get("on_ground"))
        if on_ground:  # standing on the floor (or, in a room that is given, on top of whatever is there): level, motors stopped
            x, y = (position[0], position[1]) if on_ground is True else on_ground[:2]
            position = (float(x), float(y), self.dyn.rest_height)
            quat = quat_from_euler(0.0, 0.0, opt["euler"][2] if "euler" in opt else rng.uniform(-math.pi, math.pi))

        if "obstacles" in opt:
            self.world.clear()
            for box in opt["obstacles"]:
                self.world.add_obstacle(*box)
            self.terrain_built = "custom"
            if on_ground:  # the spot may be on top of something
                level = on_ground[2] + 0.01 if on_ground is not True and len(on_ground) > 2 else math.inf
                ground = self.world.top_under(position[0], position[1], level)
                position = (position[0], position[1], ground + self.dyn.rest_height)
        else:
            clear = 1.2  # m of free space kept around the drone, the target, and where its speed is carrying it
            ahead = tuple(p + 0.6 * v for p, v in zip(position, velocity))
            keep_out = [(*self.target, clear), (*position, clear), (*ahead, clear)]
            if opt.get("charger") is not None:
                keep_out.append((*opt["charger"][:2], 0.0, clear))
            keep_out.extend((*point, clear) for point in opt.get("keep_clear", ()))
            for spot in (self._pad if self._landing_now else None, opt.get("land")):
                if spot is not None:  # clear floor to land on, and a clear way down to it
                    keep_out.append((*spot, 0.0, clear))
                    keep_out.append(((spot[0] + self.target[0]) / 2, (spot[1] + self.target[1]) / 2, self.target[2] / 2, clear))
            style = opt.get("terrain", self.terrain)
            if on_ground and style in terrain.PLACES:  # nothing hangs over it: an island half a metre up would shut it in
                keep_out.extend((position[0], position[1], z, clear) for z in np.arange(clear, az + clear, clear).tolist())
            course_seed = opt.get("terrain_seed", cfg.terrain_seed)
            self.terrain_built = terrain.generate(
                self.world,
                rng if course_seed is None else course_seed,  # the episode's own randomness, or a named course
                style,
                cfg.num_obstacles,
                keep_out,
                cfg.terrain_kinds,
                cfg.terrain_magnify,
            )

        if "charge" in opt:
            charge = float(opt["charge"])
        elif self.lowest_charge < 1.0:  # practice on a part-used battery
            charge = float(rng.uniform(self.lowest_charge, 1.0))
        else:
            charge = 1.0
        self.dyn.platforms = self.world.tops_near(position[0], position[1], NEAR) if cfg.landing else ()
        if on_ground:
            self.dyn.reset(
                position, (0.0, 0.0, 0.0), quat, (0.0, 0.0, 0.0), rotor_speed=(0.0, 0.0, 0.0, 0.0), charge=charge
            )
        else:
            self.dyn.reset(position, velocity, quat, omega, charge=charge)
        self.touchdown_speed = None
        self._sink_rate = 0.0
        if "charger" in opt:  # (x, y) on the floor, or (x, y, height) on top of something
            spot = opt["charger"]
            self.set_charger(spot, spot[2] if spot is not None and len(spot) > 2 else 0.0)
        self._on_charger = False
        self.landing_spot, self._touched = None, 0.0
        if opt.get("land") is not None:
            self._told_to_land(opt["land"])
        elif starts_down and rng.uniform() < 0.5:  # told to stay where it stands for a moment; then to take off
            self._told_to_land(self._pad)
            self._land_until = rng.uniform(0.5, 4.0)
        elif starts_down:  # standing, and free to fly from the first moment: to its target, or only a little way up
            if rng.uniform() < 0.5:
                self.waypoint = self._hop()
            self._land_until = rng.uniform(3.0, 7.0)
        elif self._landing_now:
            self._land_until = rng.uniform(1.0, 5.0)
        self.wind.reset(self._draw_wind())
        self.sensors.reset(self.dyn, rng)

        self.steps = 0
        self.crash = None
        self.drift = (0.0, 0.0, 0.0)
        self._prev_action = np.array(self.dyn.n)
        self._prev_distance = self.distance_to_waypoint()
        self._prev_yaw = self.dyn.euler[2]
        self.heading = opt.get("heading")
        self.pace = 0.0
        self._turn_kind, self._turn_until = "none", 0.0
        if self._landing_now:  # no turning practice on top; but two times in five there is a heading to keep
            self._turning_now = False
            if "heading" not in opt and rng.uniform() < 0.4:
                self.heading = float(rng.uniform(-math.pi, math.pi))
        else:
            self._turning_now = self.turning_practice and (self.turning_share >= 1.0 or rng.uniform() < self.turning_share)
        if self._turning_now and "heading" not in opt:
            self._practise_turning()
        self.readings = self.sensors.read(self.dyn, self.world, self.waypoint, self.dt, rng)
        if self.render_mode == "human":
            self.render()
        return self._observation(self.readings), self._info({})

    def step(self, action):
        cfg, rng = self.config, self.np_random
        throttle = np.asarray(action, dtype=np.float64).reshape(4)
        if not np.isfinite(throttle).all():  # a throttle that is not a number (a network gone wrong) is left as it was
            throttle = np.where(np.isnan(throttle), self._prev_action, throttle)
        throttle = np.clip(throttle, 0.0, 1.0)

        commands = throttle.tolist()  # plain floats: much faster physics
        sub_dt = self.dt / cfg.physics_substeps
        was_flying = self.dyn.feet_on_ground == 0
        if cfg.landing:  # the legs can stand on things: tell the physics which boxes are near enough to stand on
            self.dyn.platforms = self.world.tops_near(self.dyn.x, self.dyn.y, NEAR)
        for _ in range(cfg.physics_substeps):
            self.wind.step(sub_dt, rng)
            self.dyn.step(commands, sub_dt, self.wind.velocity, self.wind.torque)
        self.dyn.refresh_accelerations()
        self.steps += 1

        self.crash = self._check_crash()
        self._touched = 0.0
        if cfg.landing:
            if was_flying and self.dyn.feet_on_ground > 0:  # the legs have just met the floor
                self.touchdown_speed = self._touched = max(self._sink_rate, -self.dyn.vz, 0.0)
                # Too fast: the legs give way (and usually the belly hits the floor in the same instant).
                if self.touchdown_speed > cfg.hard_landing_speed and self.crash in (None, "ground"):
                    self.crash = "hard landing"
            self._sink_rate = -self.dyn.vz
            self._charge()
        self._lead()
        self.readings = self.sensors.read(self.dyn, self.world, self.waypoint, self.dt, rng)
        self._remember(self.readings)
        reward, terms = self._reward(throttle)
        self._prev_action = throttle
        if self._turning_now:
            self._practise_turning()
        if self._landing_now:
            self._practise_landing()

        terminated = self.crash is not None
        truncated = not terminated and self.steps >= self.max_steps
        if self.render_mode == "human":
            self.render()
        return self._observation(self.readings), reward, terminated, truncated, self._info(terms)

    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from .rendering import Renderer

            self._renderer = Renderer(self, window=self.render_mode == "human")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------------ helpers for viewers / planners
    def set_wind_strength(self, speed: float) -> None:
        """From the next reset on, each episode gets a random wind of up to ``speed`` m/s."""
        self.wind_strength = float(speed)

    def _draw_wind(self) -> WindConfig:
        if self.wind_strength <= 0.0:
            return self.config.wind
        rng = self.np_random
        speed, bearing = rng.uniform(0.0, self.wind_strength), rng.uniform(0.0, 2.0 * math.pi)
        return WindConfig(
            steady=(speed * math.cos(bearing), speed * math.sin(bearing), 0.0),
            turbulence=0.3 * speed,
            torque_turbulence=0.004 * speed,
        )

    def set_spawn(self, radius: float | None = None, speed: float | None = None) -> None:
        """From the next reset on, throw the drone in from up to ``radius`` m away at up to ``speed`` m/s."""
        if radius is not None:
            self.spawn_radius = float(radius)
        if speed is not None:
            self.spawn_speed = float(speed)

    def set_pace(self, speed: float) -> None:
        """The speed (m/s) to chase the waypoint at. 0: fly to the waypoint and stop there, as ever."""
        self.pace = max(0.0, float(speed))

    def _lead(self) -> None:
        """Called in every step once the drone has moved, before its sensors are read.

        Here: nothing. A simulator that moves the waypoint itself as the drone
        flies (a race: env/race_env.py) does it in this.
        """

    def set_heading(self, bearing: float | None) -> None:
        """Ask for the nose (and so the camera) to point along this compass bearing (rad). None: nobody minds."""
        self.heading = None if bearing is None else float(bearing)

    def set_turning_practice(self, on: bool = True, share: float = 1.0) -> None:
        """Training: from the next reset on, keep handing out headings to face and turns to make.

        ``share`` is the share of episodes that get the practice. In the rest
        nobody asks for a heading from start to finish. With a share of 1,
        every episode is interrupted every few seconds, and the network never
        again practises what it learned first: a long, undisturbed hover.
        """
        self.turning_practice = bool(on) and share > 0.0
        self.turning_share = float(share)

    def set_battery_practice(self, lowest: float = 1.0) -> None:
        """Training: from the next reset on, start each episode on a part-used battery.

        The charge is drawn between ``lowest`` and full (1.0 = always full,
        which is how the first five lessons were taught). An episode lasts
        20 s and uses about 2% of the battery, so a network that only ever
        starts full never meets the lower voltage of a half-used one: the
        same throttle then lifts less, and it sinks.
        """
        self.lowest_charge = min(1.0, max(0.05, float(lowest)))

    def set_landing(self, spot: tuple[float, float] | None) -> None:
        """Tell the drone to land on the floor at ``(x, y)`` and stand there. ``None``: it may fly again.

        Landing moves the waypoint onto the floor: to where the middle of the
        drone will be when it stands on the spot. "Fly again" leaves the
        waypoint where it is, so say where to with ``set_waypoint``. Needs
        ``landing`` switched on: otherwise the floor is a crash.
        """
        if spot is None:
            self.landing_spot = None
            return
        if not self.config.landing:
            raise ValueError("this simulator was built with landing switched off: the floor is a crash")
        x, y = float(spot[0]), float(spot[1])
        self.set_waypoint(x, y, self.dyn.rest_height)
        self.landing_spot = (x, y)

    def _told_to_land(self, spot) -> None:
        """The same, at the very start of an episode (before the first sensor reading has been taken)."""
        if not self.config.landing:
            raise ValueError("this simulator was built with landing switched off: the floor is a crash")
        self.landing_spot = (float(spot[0]), float(spot[1]))
        self.waypoint = (*self.landing_spot, self.dyn.rest_height)

    def set_landing_practice(self, share: float = 0.0) -> None:
        """Training: from the next reset on, this share of the episodes practise landing and taking off.

        Such an episode has a spot on clear floor under the target (within
        30 cm of straight under it: "land" means "come straight down", and
        whoever gives the order flies the drone over the spot first). The
        drone is told to land on it, stands there for a few seconds, is told
        to take off, and so on until the episode ends. Half of the take-offs
        are back up to the target and half to somewhere lower over the spot,
        down to 10 cm off the floor and often that low (``_hop``): whether it flies or stands
        must depend on what it was told, not on how far away the waypoint is.
        Two in five of these episodes begin with the drone standing on the
        spot, motors stopped: half of those told to stay there for now, half
        free to fly at once. Needs ``landing`` switched on.
        """
        self.landing_share = min(1.0, max(0.0, float(share)))

    def _practise_landing(self) -> None:
        """Down on the spot for a while, up at the target for a while, and round again."""
        rng, now = self.np_random, self.steps * self.dt
        if now < self._land_until:
            return
        if self.landing_spot is None:
            self.set_landing(self._pad)
            self._land_until = now + rng.uniform(5.0, 9.0)  # coming down takes about three of these seconds
        else:
            self.set_landing(None)
            self.set_waypoint(*(self.target if rng.uniform() < 0.5 else self._hop()))
            self._land_until = now + rng.uniform(3.0, 7.0)

    def _hop(self) -> tuple[float, float, float]:
        """Landing practice: a place to take off to that is over the spot and no higher than the target.

        Half of them are within 40 cm of the lowest (10 cm off the floor):
        those are the ones a network gets wrong longest, standing where it is
        because the waypoint is nearly where it would be for a landing.
        """
        rng = self.np_random
        ax, ay, _ = self.config.arena
        reach, bearing = rng.uniform(0.0, 0.3), rng.uniform(0.0, 2.0 * math.pi)
        lowest = self.dyn.rest_height + 0.1
        highest = max(lowest, self.target[2])
        if rng.uniform() < 0.5:
            highest = min(highest, lowest + 0.4)
        return (
            float(np.clip(self._pad[0] + reach * math.cos(bearing), 0.7, ax - 0.7)),
            float(np.clip(self._pad[1] + reach * math.sin(bearing), 0.7, ay - 0.7)),
            float(rng.uniform(lowest, highest)),
        )

    def _practise_turning(self) -> None:
        """Every few seconds, something new to do with the nose.

        One time in five: nothing (nobody minds where it points). Otherwise
        either "face this compass bearing" (any bearing), or "keep turning this
        way round", which is asked for the way the navigator asks for it when
        it wants to look right round: as a heading that always stays
        ``LOOK_ROUND`` ahead of the nose.
        """
        rng, now = self.np_random, self.steps * self.dt
        if now >= self._turn_until:
            pick = rng.uniform()
            self._turn_kind = "none" if pick < 0.2 else "round" if pick < 0.45 else "face"
            self._turn_until = now + rng.uniform(2.0, 6.0)
            self._round = 1.0 if rng.uniform() < 0.5 else -1.0
            self.heading = None if self._turn_kind == "none" else float(rng.uniform(-math.pi, math.pi))
        if self._turn_kind == "round":
            self.heading = self.dyn.euler[2] + self._round * LOOK_ROUND

    def facing(self, yaw: float) -> tuple[float, float]:
        """Where the wanted heading is, seen from a drone whose nose points along ``yaw``: (ahead, to the left)."""
        if self.heading is None:
            return 0.0, 0.0
        return math.cos(self.heading - yaw), math.sin(self.heading - yaw)

    def set_terrain(self, style: str) -> None:
        """From the next reset on, build courses of this style (see env/terrain.py)."""
        if style != "any" and style not in terrain.EVERY_STYLE:
            raise ValueError(f"Unknown terrain style {style!r}")
        self.terrain = style

    def set_charger(self, spot: tuple[float, float] | None, height: float = 0.0) -> None:
        """Put the charging station at ``(x, y)``, or take it away with ``None``. It stays until moved.

        ``height`` is how high it is: 0 for the floor, or the height of the top of the box it is put on.
        """
        self.charger = None if spot is None else (float(spot[0]), float(spot[1]))
        self.charger_height = float(height)
        self._on_charger = False

    @property
    def on_charger(self) -> bool:
        """Is the drone standing on the charging station?"""
        return self._on_charger

    @property
    def charging(self) -> bool:
        """Standing on the charging station with a battery that is not full yet."""
        return self._on_charger and self.dyn.charge < 1.0

    def _charge(self) -> None:
        """Standing on the charging station refills the battery.

        The drone has to be landed (on its legs, and still) inside the pad.
        From the moment it is, the charge rises steadily and is full after
        CHARGE_SECONDS, however empty it was. Leave early and it keeps what it
        has taken on; come back and the count starts again from there. A
        battery that has run right down can be charged too.
        """
        spot = self.charger
        if (
            spot is None or not self.landed or math.hypot(self.dyn.x - spot[0], self.dyn.y - spot[1]) > CHARGER_RADIUS
            # (a station may be on top of something: standing on the floor under it is not standing on it)
            or abs(self.dyn.z - self.dyn.rest_height - self.charger_height) > 0.1
        ):  # fmt: skip
            self._on_charger = False
            return
        if not self._on_charger:  # just touched down on it
            self._on_charger, self._charge_from, self._charge_time = True, max(0.0, self.dyn.charge), 0.0
        self._charge_time += self.dt
        share = min(1.0, self._charge_time / CHARGE_SECONDS)
        self.dyn.charge = max(self.dyn.charge, self._charge_from + (1.0 - self._charge_from) * share)

    def set_waypoint(self, x: float, y: float, z: float) -> None:
        """Point the drone at a new waypoint (the navigation stack will call this)."""
        new = (float(x), float(y), float(z))
        if self.readings is not None:
            # The latest sensor reading says how far away the waypoint is. Move
            # that along with the waypoint, so the two never disagree.
            old, way = self.waypoint, self.readings.to_waypoint
            self.readings = replace(self.readings, to_waypoint=tuple(way[i] + new[i] - old[i] for i in range(3)))
        self.waypoint = new
        self._prev_distance = self.distance_to_waypoint()

    def observe(self) -> dict:
        """The observation as it is right now (after ``set_waypoint`` has moved the waypoint, say)."""
        return self._observation(self.readings)

    def exact_readings(self) -> SensorReadings:
        """What perfect instruments would read right now (``readings`` is what the real, noisy ones say)."""
        return self.sensors.exact(self.dyn, self.world, self.waypoint)

    def distance_to_waypoint(self) -> float:
        w, d = self.waypoint, self.dyn
        return math.sqrt((w[0] - d.x) ** 2 + (w[1] - d.y) ** 2 + (w[2] - d.z) ** 2)

    @property
    def landed(self) -> bool:
        """True while the drone is standing on its landing legs (needs ``landing`` switched on)."""
        dyn = self.dyn
        return (
            self.crash is None
            and dyn.feet_on_ground >= 3
            and dyn.vx * dyn.vx + dyn.vy * dyn.vy + dyn.vz * dyn.vz < 0.3**2
        )

    def hull_points(self) -> np.ndarray:
        """Outline of the drone in world coordinates (used for collisions)."""
        m = np.array(quat_to_matrix(self.dyn.quat)).reshape(3, 3)
        return self.dyn.airframe.hull_samples @ m.T + np.array(self.dyn.position)

    # ------------------------------------------------------------------ internals
    def _check_crash(self) -> str | None:
        dyn = self.dyn
        if dyn.tilt > math.pi / 2 and not self.config.flips:
            return "flip"
        # Only run the detailed outline test when something is actually close.
        if not self.world.anything_within(dyn.x, dyn.y, dyn.z, dyn.airframe.radius + 0.05):
            return None
        points = self.hull_points()
        if self.config.landing:
            # The legs are meant to touch the floor. Anything else (a propeller,
            # the camera, the belly once the legs are squashed flat) is not.
            legs = dyn.airframe.is_leg
            if points[~legs, 2].min() < 0.0:
                return "ground"
            points[legs, 2] = np.maximum(points[legs, 2], 0.0)
            # The same goes for the top of a box that a foot is standing on: the
            # legs press a few millimetres into it, and that is not a collision.
            for top in set(dyn.support):
                if top > 0.0:
                    pressed = legs & (points[:, 2] < top) & (points[:, 2] > top - SQUASH)
                    points[pressed, 2] = top
        return self.world.collision(points)

    def _remember(self, r: SensorReadings) -> None:
        """Add this step's waypoint error to the drift memory.

        Only sensor readings go in. It fills only while the drone is nearly
        stopped (flying *to* a waypoint is not drifting off it), a big error
        counts as a small one, and the total is capped: three kinds of
        "anti-windup", so that it is still a sensible number on arrival.

        A fourth: it is emptied while a foot is on the floor. A drone standing
        a few centimetres from its waypoint can do nothing about it, and what
        it remembered of that would push it sideways for seconds after it
        took off again.
        """
        if r.feet > 0:
            self.drift = (0.0, 0.0, 0.0)
            return
        v, way = r.velocity, r.to_waypoint
        if v[0] * v[0] + v[1] * v[1] + v[2] * v[2] > DRIFT_SPEED**2:
            return
        off = math.sqrt(way[0] ** 2 + way[1] ** 2 + way[2] ** 2)
        gain = self.dt * min(1.0, DRIFT_REACH / max(off, 1e-9))
        total = [m + gain * w for m, w in zip(self.drift, way)]
        size = math.sqrt(total[0] ** 2 + total[1] ** 2 + total[2] ** 2)
        if size > DRIFT_SCALE:
            total = [m * DRIFT_SCALE / size for m in total]
        self.drift = (total[0], total[1], total[2])

    def _reward(self, throttle: np.ndarray) -> tuple[float, dict]:
        rw, dyn = self.config.reward, self.dyn
        distance = self.distance_to_waypoint()
        terms = {
            "progress": rw.progress * (self._prev_distance - distance),
            "hold": rw.hold * math.exp(-distance / rw.hold_radius),
            "exact": rw.exact * math.exp(-distance / rw.exact_radius),
            "tilt": -rw.tilt * dyn.tilt,
            "lean": -rw.lean * max(0.0, dyn.tilt - rw.lean_free),
            "height": -rw.height * abs(self.waypoint[2] - dyn.z),
            "spin": -rw.spin * math.sqrt(dyn.wx**2 + dyn.wy**2 + dyn.wz**2),
            "speed": -rw.speed * math.sqrt(dyn.vx**2 + dyn.vy**2 + dyn.vz**2),
            "jerk": -rw.jerk * float(np.abs(throttle - self._prev_action).sum()),
            "face": 0.0,
            "turn": 0.0,
            "rest": 0.0,
            "touchdown": -rw.touchdown * max(0.0, self._touched - rw.gentle),
            "crash": rw.crash if self.crash is not None else 0.0,
        }
        # Told to land, and standing within half a metre of the spot: the less throttle it still holds, the better.
        spot = self.landing_spot
        if spot is not None and self.landed and math.hypot(dyn.x - spot[0], dyn.y - spot[1]) <= CHARGER_RADIUS:
            terms["rest"] = rw.rest * max(0.0, 1.0 - float(throttle.mean()) / self._hover)
        self._prev_distance = distance
        # Pointing the nose where it was asked to. Two parts: a steady cost for
        # every moment it is off the heading, and something for each bit of
        # turning toward it. (A drone asked to keep turning, by a heading that
        # stays ahead of its nose however it turns, is paid only for turning.)
        yaw = dyn.euler[2]
        turned = math.atan2(math.sin(yaw - self._prev_yaw), math.cos(yaw - self._prev_yaw))
        self._prev_yaw = yaw
        if self.heading is not None:
            off = math.atan2(math.sin(self.heading - yaw), math.cos(self.heading - yaw))
            keep_turning = self.turning_practice and self._turn_kind == "round"
            terms["face"] = 0.0 if keep_turning else -rw.face * abs(off)
            toward = min(turned * math.copysign(1.0, off), rw.turn_rate * self.dt)
            terms["turn"] = rw.turn * toward if abs(off) > 0.03 else 0.0
        return float(sum(terms.values())), terms

    def _observation(self, r: SensorReadings) -> dict:
        # Turn world-frame estimates into the drone's own axes using its attitude estimate.
        vel = rotate_inverse(r.quat, r.velocity)
        way = rotate_inverse(r.quat, r.to_waypoint)
        drift = rotate_inverse(r.quat, self.drift)
        face = self.facing(r.euler[2])  # worked out from the heading the AHRS reports, like everything else
        scale = max(DISTANCE_SCALE, math.sqrt(way[0] ** 2 + way[1] ** 2 + way[2] ** 2))  # beyond 2 m: direction only
        telemetry = np.array(
            [
                *r.up,
                r.gyro[0] / GYRO_SCALE, r.gyro[1] / GYRO_SCALE, r.gyro[2] / GYRO_SCALE,
                r.accel[0] / ACCEL_SCALE, r.accel[1] / ACCEL_SCALE, r.accel[2] / ACCEL_SCALE,
                *r.motors,
                r.battery,
                vel[0] / VELOCITY_SCALE, vel[1] / VELOCITY_SCALE, vel[2] / VELOCITY_SCALE,
                way[0] / scale, way[1] / scale, way[2] / scale,
                drift[0] / DRIFT_SCALE, drift[1] / DRIFT_SCALE, drift[2] / DRIFT_SCALE,
                face[0], face[1],
                0.0 if self.landing_spot is None else 1.0,
                r.feet / 4.0,
                vel[0] / FAST_SCALE, vel[1] / FAST_SCALE, vel[2] / FAST_SCALE,
                self.pace / FAST_SCALE,
            ],
            dtype=np.float32,
        )  # fmt: skip
        np.clip(telemetry, -1.0, 1.0, out=telemetry)
        camera = r.camera
        if camera is None:  # the camera is turned off (use_camera): a black picture, "nothing in sight"
            camera = np.zeros(self.observation_space["camera"].shape, dtype=np.uint8)
        return {"camera": camera, "telemetry": telemetry}

    def use_camera(self, on: bool) -> None:
        """Turn the drone's camera on or off.

        Taking a picture is half the work of a step. A game in which nothing
        is looking through the camera (no network, no mapper, nobody watching
        its picture) can turn it off, and ``readings.camera`` is then None.
        The flight is the same either way, to the last decimal, and a camera
        turned back on has at once the picture it would have had: a mapper
        that starts looking misses nothing.
        """
        self.sensors.camera_on = bool(on)
        if on and self.readings is not None and self.readings.camera is None:
            self.readings = replace(self.readings, camera=self.sensors.latest_picture(self.world))

    def _info(self, reward_terms: dict) -> dict:
        dyn = self.dyn
        return {
            "state": {  # ground truth: for plots and debugging only
                "position": dyn.position,
                "velocity": dyn.velocity,
                "quat": dyn.quat,
                "omega": dyn.omega,
                "tilt": dyn.tilt,
            },
            "sensors": self.readings,
            "distance": self.distance_to_waypoint(),
            "crash": self.crash,
            "landed": self.landed,
            "touchdown": self._touched,  # m/s: how fast the legs met the floor in this step (0: they did not)
            "charging": self.charging,
            "reward_terms": reward_terms,
        }
