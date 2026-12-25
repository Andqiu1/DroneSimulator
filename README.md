# Autonomous Quadcopter Simulator

A physics-based 3D quadcopter that learns to fly itself with deep reinforcement
learning. It will go on to see with its camera and plan its own path around
obstacles.

**Status**

- The simulator, the drone model and its sensors are built. It is a standard
  four-rotor "X" quadcopter with full 3D physics (roll, pitch and yaw).
- A classical flight controller makes it self-stabilising in still air. This is
  the baseline.
- A neural network has been trained with PPO to hover, from nothing but its
  sensor readings. See [Results](#results).
- You can fly it yourself as a small game: take off, fly to a landing pad and
  set it down on its legs, in first or third person. See
  [Fly it yourself](#fly-it-yourself).

Not built yet: the camera-to-map mapper, A* pathfinding, flying through
waypoints, and wind.

![Flying it yourself, third person](docs/game_third_person.png)

## Setup

```powershell
python -m venv .venv --system-site-packages
```
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt pytest
```

`--system-site-packages` reuses a PyTorch you already have installed instead of
downloading it again. Leave it off if you want a fully separate environment.

`requirements.txt` lists `pygame-ce` rather than `pygame`. It is a drop-in
replacement (you still write `import pygame`). Stable-Baselines3's `[extra]`
installs it anyway, and the two cannot be installed side by side.

## Run it

Fly it yourself (a small game, see [below](#fly-it-yourself)):

```powershell
.\.venv\Scripts\python.exe play_manual.py
```

Watch the trained network hover (press `P` to swap between the network and the
PID controller mid-flight):

```powershell
.\.venv\Scripts\python.exe evaluate.py checkpoints/hover_latest.zip
```

![Watching the network hover](docs/viewer.png)

Score the network against the PID controller, without a window:

```powershell
.\.venv\Scripts\python.exe evaluate.py checkpoints/hover_latest.zip --episodes 30
```

Train a network from scratch (about 45 minutes on a laptop CPU). `--run-name`
keeps it from overwriting the supplied `checkpoints/hover_latest.zip`:

```powershell
.\.venv\Scripts\python.exe train.py --run-name mine
```

Run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Fly it yourself

`play_manual.py` is a small game. The drone starts standing on a pad with its
motors off. Hold `Space` to take off, fly to the green pad and land on it. The
column of light and the green marker on the compass show where the pad is.

| Key | What it does |
| --- | --- |
| `W` / `S` | Fly forward / back |
| `A` / `D` | Slide left / right |
| `Space` | Climb. This is also how you take off |
| `Shift` | Descend. Hold it to land. `Left Ctrl` does the same |
| Mouse | Turn left / right: move the mouse and the drone turns with it |
| `Q` / `E` | Turn left / right from the keyboard. Also the arrow keys |
| `M` | Let go of the mouse pointer. Click in the window to steer with it again |
| `V` | Switch between third person and first person |
| `B` | Room view: stand outside and look in. `[` and `]` walk around the room |
| `1` / `2` | Easy / Sport flying (see below) |
| `R` | Put the drone back on its pad. After a crash: bring out the next drone |
| `N` | New game in a new room |
| `K` | Knock the drone: a shove and a spin |
| `C` | Show what the camera can see |
| `H` | Hide or show the key list |

**The flight controller always does the stabilising.** You never have to
balance the drone yourself.

- **Easy** (the default): the keys ask for a direction. Let go and the drone
  brakes, levels out and holds its position. Knock it (`K`) and it flies back
  to where it was.
- **Sport**: the keys lean the drone, up to 25°. Let go and it levels out, but
  it keeps drifting until the air slows it down.

To feel what the controller is doing for you, start the game with
`--mode manual`. The keys then drive the four motors directly and nothing keeps
the drone level. That mode is deliberately not on a key, so you cannot end up
in it by accident.

**Landing.** Put the landing legs on the floor, come to a stop, and the motors
switch off: you have landed. These are crashes instead:

- touching down faster than 2 m/s. Easy mode eases the descent as the floor
  comes up, so holding `Shift` puts it down at well under 1 m/s;
- anything other than the legs touching the floor, such as a propeller when
  the drone comes down tilted;
- hitting a wall, the ceiling or an obstacle, or tipping past 90°.

**Scoring.** Landing on the green pad scores 100, plus up to 50 each for a soft
touchdown (full marks at 0.3 m/s or slower), for landing in the middle, and for
getting there within 10 seconds. A new pad then appears. The third crash ends
the game.

**Views.** In both views the viewer is fixed to the drone and turns exactly as
the drone turns, so "forward" is always into the screen.

- Third person sits 1.6 m behind the drone's tail and 0.75 m above it. It
  turns with the drone but does not lean with it, so the room stays level and
  you can see the drone lean.
- First person looks out through the drone's nose, so the picture leans when
  the drone leans.

Both have a head-up display: a compass with a green marker for the pad, speed,
height and climb rate.

**The mouse.** The game catches the mouse pointer when it starts. Sliding the
mouse sideways turns the drone by 0.15° per pixel (`--mouse 0.3` doubles
that). The flight controller does the turning, at up to about 140° per second,
so after a fast swing of the mouse the drone takes a moment to catch up, and
the view with it. Press `M`, or switch to another window, to get the pointer
back. With the pointer free, holding the right mouse button still steers.

![First person](docs/game_first_person.png)

**The panel on the right** is the same in every view: the camera feed, the
attitude (an artificial horizon), the power of each rotor (the disc and number
are the rotor's speed as a percentage of full speed, the ring is what was
commanded), the gyroscope, the accelerometer, a map of the room, flight data
and the battery. Almost all of it is what the drone's own sensors report, which
is all the drone itself knows. The exceptions are the obstacle outlines on the
map and the thrust, power and current figures, which come straight from the
simulator.

Options: `--view first`, `--mode sport`, `--mouse 0.3` (mouse sensitivity),
`--obstacles 8`, `--drones 5`, `--no-noise` (perfect sensors), `--seed 3` (the
same room every time), `--demo` (the computer flies).

On Windows, pressing `Shift` five times in a row brings up the "Sticky Keys"
offer. Say no and switch that shortcut off (Settings, Accessibility, Keyboard),
or descend with `Left Ctrl` instead.

`evaluate.py` has its own keys: `Space` knock, `R` new episode, `V` next view,
`Q` / `E` walk around the room, `C` camera, `P` swap pilot, `G` gust of wind,
`O` drop a surprise obstacle.

## Project layout

```
env/
  airframe.py      the drone as a list of parts: mass, centre of mass, inertia
  dynamics.py      3D rigid-body physics: motors, thrust, drag, battery, landing legs
  rotations.py     quaternion helpers (how the drone's attitude is stored)
  wind.py          steady wind + gusts (all zero so far)
  world.py         the room, obstacles, collisions, ray casting
  camera.py        the 32x32 depth camera
  sensors.py       gyro, accelerometer, AHRS, optical flow, battery monitor
  drone_env.py     the Gymnasium environment: observations, reward, episode end
  factory.py       how the network's outputs become throttles
  rendering.py     the 3D viewer (room, third person, first person) and instrument panel
controllers/
  flight_controller.py   classical cascaded PID controller (the baseline)
models/
  custom_drone_net.py    the network's CNN + MLP "front end"
play_manual.py     fly it yourself: the game
train.py           train a network with PPO
evaluate.py        watch or score a trained network
plot_training.py   draw the learning curves from a training run
tests/             165 checks on the physics, sensors, environment, controller and game
```

## The drone

A 900 g quadcopter, 33 cm from motor to motor across the diagonal, with 6-inch
propellers. It is built from 14 parts, and the simulator works out its mass,
centre of mass and inertia from them.

```powershell
.\.venv\Scripts\python.exe -c "from env.airframe import Airframe; print(Airframe().summary())"
```

```
        front (nose, camera)
     3 (CW)      1 (CCW)
         \      /
          \    /
          [body]             x = toward the nose
          /    \             y = toward the drone's left
         /      \            z = up
     2 (CCW)     4 (CW)
```

Neighbouring propellers spin in opposite directions. Each spinning propeller
twists the body the other way, so two spin clockwise and two anticlockwise and
the twists cancel. Four motors give four ways to move:

| To do this | Change the motors like this |
| --- | --- |
| Climb | all four faster |
| Roll right | left pair (2, 3) faster, right pair slower |
| Nose down, fly forward | rear pair (2, 4) faster, front pair slower |
| Turn left | clockwise pair (3, 4) faster, the other pair slower |

Weight distribution matters. The battery sits slightly behind centre and the
camera hangs off the nose, so the centre of mass ends up 2.3 mm ahead of the
frame's centre and 4 mm below it. To hover level the front motors have to run
at 62.7% and the rear at 61.5%. With equal throttle the nose slowly drops.

## The physics

`env/dynamics.py`, stepped at 120 Hz with fourth-order Runge-Kutta.

- **Rigid body in 3D.** Forces move the centre of mass; torques turn the body
  about it, through the full inertia tensor (roll 4.8, pitch 5.6, yaw 9.2 g·m²).
- **Motors take time to respond.** Rotor speed chases the throttle with a
  45 ms lag speeding up and 70 ms slowing down.
- **Thrust goes with rotor speed squared**, up to 6 N per motor. Thrust-to-weight
  ratio at full throttle: 2.3.
- **Yaw comes from propeller torque**: each propeller twists the body by
  0.016 N·m per newton of thrust, plus a kick whenever it changes speed.
- **Spinning propellers act as gyroscopes** and resist being tilted.
- **Battery.** A 4-cell 2200 mAh pack. Voltage sags under load and as it
  drains, and thrust falls with it. Hovering draws 130 W (about 17 minutes).
- **Air.** Body drag that depends on which way the drone is moving (flat-on is
  draggier than edge-on), rotor drag, and damping of spin. All of it uses speed
  relative to the air, so wind will need no physics changes.
- **Ground effect.** A little extra lift within a rotor diameter or so of the
  floor.
- **Landing legs** (only when landing is switched on, as it is in the game).
  The four ends of the two skids are stiff springs with dampers: the floor
  pushes back harder the deeper and the faster a foot goes into it, and
  friction resists sliding. The drone's weight squashes the legs by 2 mm.

## The sensors

`env/sensors.py`. Each has realistic flaws, and the drone gets nothing else.

| Sensor | Measures | Flaws |
| --- | --- | --- |
| Gyroscope | spin rate about three axes | noise, and a bias that slowly wanders |
| Accelerometer | acceleration minus gravity, along three axes | noise, bias, and it is not at the centre of mass so it feels the drone's own spin |
| AHRS | attitude, by fusing the gyro with a noisy absolute reference | about 1° of error |
| Optical flow | velocity | noise |
| Position fix | vector to the waypoint | noise |
| Battery monitor | charge and voltage | |
| Camera | 32×32 colour picture, 30 per second | noise, and it cannot see through things |

The camera is under the nose, pointing 30° below straight ahead, with a 100°
field of view. It is a depth camera: **colour says what a pixel is** (orange
obstacle, pale blue wall, blue floor tiles, green target) and **brightness says
how far away** (bright is near, black is beyond 6 m). `Camera.decode` turns a
picture back into distances, which is what the mapper will build on.

## What the AI sees and does

`env/drone_env.py` is a standard Gymnasium environment and passes
Stable-Baselines3's `check_env`.

**Action:** four throttles, one per motor, each 0 to 1.

**Observation:** a dictionary.

- `camera`: the 32×32×3 picture.
- `telemetry`: 20 numbers scaled to −1..1, all in the drone's own axes:

| Index | Name | Meaning |
| --- | --- | --- |
| 0-2 | `up_x, up_y, up_z` | which way is up. `(0, 0, 1)` when level |
| 3-5 | `gyro_x, gyro_y, gyro_z` | roll, pitch and yaw rate ÷ 8 rad/s |
| 6-8 | `accel_x, accel_y, accel_z` | accelerometer ÷ 3 g |
| 9-12 | `motor_1 .. motor_4` | rotor speeds |
| 13 | `battery` | charge left |
| 14-16 | `vel_x, vel_y, vel_z` | velocity ÷ 5 m/s |
| 17-19 | `waypoint_x, waypoint_y, waypoint_z` | vector to the waypoint ÷ 2 m |

**Each episode** the drone is dropped within 0.6 m of a target, tilted up to
20°, spinning and drifting. It has 20 seconds to steady itself and hold over the
target.

**Reward per step:**

| Term | Value |
| --- | --- |
| Getting closer to the waypoint | +5 per metre |
| Holding near it | up to +1, fading with distance |
| Tilt | −0.3 per radian |
| Spinning | −0.05 per rad/s |
| Moving | −0.1 per m/s |
| Twitchy throttle | −0.1 per unit of change |
| Crash (wall, floor, obstacle, or flipping past 90°) | −100 and the episode ends |

A perfect hover on the target earns about +1 per step: 1200 per episode.

**Landing is off by default**, and the hover network is trained that way: the
floor is a wall like any other. `EnvConfig(landing=True)` makes the floor solid
for the landing legs. Then `reset(options={"on_ground": True})` starts the
drone standing on the floor with its motors stopped, `info["landed"]` says
whether it is standing on its legs, and `env.touchdown_speed` is how fast it
was sinking when the legs last met the floor.

## The flight controller (the baseline)

`controllers/flight_controller.py` is the kind of controller real drones fly
with: PID loops stacked in layers.

```
position error -> wanted velocity -> wanted lean and thrust -> wanted spin rates -> torques -> 4 throttles
```

It only reads the sensors, and only knows the drone's spec sheet. It does not
know the centre of mass is off-centre; its integral terms learn that in flight.

The game flies through the same controller. Easy mode enters at the "wanted
velocity" layer and sport mode at the "wanted lean" layer. Turning works the
same way in both: the keys and the mouse move the heading the controller is
asked to hold, and the turn rate being asked for is also passed straight to the
spin-rate layer, so the drone keeps up with a moving heading instead of
trailing behind it.

## Training the neural network

`train.py` uses PPO from Stable-Baselines3 with 12 simulators in parallel.

The network (`models/custom_drone_net.py`) has two branches that are fused:

```
camera ----> CNN -----\
                       >-- fusion --> 128 features --> actor (4 throttles) and critic
telemetry -> MLP -----/
```

Three choices matter:

1. **The network outputs corrections around hover throttle** (`env/factory.py`).
   An untrained network outputs roughly zero, so the drone starts by floating
   instead of falling, and its first lessons are about staying level.
2. **Rewards are rescaled** to a steady size (`VecNormalize`), so a −100 crash
   does not drown out the small per-step rewards.
3. **Exploration noise is turned down toward the end** (`CalmDown` in
   `train.py`). PPO learns by jittering the throttles at random. On this drone
   the motors speed up faster than they slow down, so jitter adds a little
   lift. A network that learned to hover with the jitter sank about 5 cm when
   it was switched off for real flying. Shrinking the jitter late in training
   lets the network re-learn the exact hover throttle.

Useful options:

| Option | What it does |
| --- | --- |
| `--timesteps 500000` | a shorter (or longer) run |
| `--resume checkpoints/hover_latest.zip` | carry on training a saved network |
| `--max-wind 4` | wind curriculum: still air at first, rising to 4 m/s |
| `--run-name windy` | names the log folder and the checkpoints |

While it trains, `python plot_training.py` draws the learning curves into
`logs/hover/training.png`, and `tensorboard --logdir logs` shows them live.

## Results

The trained network is `checkpoints/hover_latest.zip` (2 million steps, about
48 minutes on a laptop CPU with no GPU).

**Network against the PID controller.** 30 episodes, the same random tumbling
starts for both, noisy sensors, still air (`evaluate.py --episodes 30 --seed 5000`):

| Pilot | Crashes | Reward per episode | Within 15 cm after | Error over the last 5 s | Worst episode | Tilt over the last 5 s |
| --- | --- | --- | --- | --- | --- | --- |
| Neural network | 0 / 30 | 1040 | 1.1 s | 4.6 cm | 9.4 cm | 0.3° |
| PID controller | 0 / 30 | 1113 | 1.0 s | 0.9 cm | 1.5 cm | 0.4° |

The network catches the tumbling drone as fast as the PID and holds it slightly
steadier. It parks about 5 cm from the target, where the PID gets within 1 cm.

Knocked hard in mid-hover (10 trials, a shove of up to 1.5 m/s with a spin of
up to 4 rad/s), neither crashed. The PID was back within 15 cm after 1.1 s, the
network after 1.9 s.

**How it learned.** Every saved checkpoint, flown on the same 12 episodes:

| Training steps | Crashes | Reward | Error over the last 5 s | Tilt |
| --- | --- | --- | --- | --- |
| 0 (untrained) | every episode, within about 1.5 s | −135 | | |
| 250,000 | 0 / 12 | 769 | 20.5 cm | 1.0° |
| 500,000 | 0 / 12 | 955 | 7.9 cm | 0.7° |
| 750,000 | 0 / 12 | 1033 | 5.3 cm | 0.3° |
| 1,000,000 | 0 / 12 | 983 | 7.9 cm | 0.3° |
| 1,500,000 | 0 / 12 | 1029 | 5.3 cm | 0.3° |
| 2,000,000 | 0 / 12 | 1049 | 4.7 cm | 0.3° |

![Learning curves](docs/training_hover.png)

It stopped crashing after about 250,000 steps (6 minutes). Everything after
that was precision. Training saves a checkpoint every 250,000 steps into
`checkpoints/`, so after a run of your own you can watch any stage fly, for
example `evaluate.py checkpoints/mine_249996_steps.zip`. Only the finished
network, `hover_latest.zip`, is kept in the repository.

**Why the PID is still more precise.** The PID has integral terms: a memory
that slowly learns whatever small push is needed to cancel a steady error. The
network has no memory. It sees one instant of sensor readings and reacts. Two
steady errors are left over:

- It hovers 2.6 cm low on average. At 1 million steps, before the exploration
  noise was turned down, it was 5.7 cm low (see "Training the neural network").
- A few centimetres sideways, different each episode. Each flight's gyro has
  its own small bias, which tilts the drone's idea of "level" by a fraction of
  a degree. The PID's integrators cancel that; the network cannot know about it.

Ways to close the gap, for later: give the network a memory (feed it the
running sum of its position error, or use a recurrent policy), or reward
precision more sharply.

**How this model was made, exactly.** Training ran 1.5 million steps with the
exploration noise left alone. The noise schedule was then added and training
was resumed for the final 500,000 steps
(`train.py --resume checkpoints/hover_1499976_steps.zip --timesteps 500000`).
`train.py` now applies the schedule within a single run (from 40% to 90% of the
way through).

**The one-command recipe, checked.** A second network was trained from nothing
with `train.py --run-name single_run` and no other options: 2 million steps in
one go. Scored on the same 30 episodes as above:

| Network | Crashes | Reward per episode | Within 15 cm after | Error over the last 5 s | Worst episode | Tilt over the last 5 s |
| --- | --- | --- | --- | --- | --- | --- |
| `hover_latest.zip` (two stages, supplied) | 0 / 30 | 1040 | 1.1 s | 4.6 cm | 9.4 cm | 0.3° |
| One command, from scratch | 0 / 30 | 1007 | 1.2 s | 6.2 cm | 11.0 cm | 0.3° |

So the single command does produce a network that hovers and never crashed. It
came out a little less precise than the supplied one (6.2 cm against 4.6 cm).
With one run of each, that could be the recipe or just run-to-run luck; it has
not been repeated to find out. It hovers 2.3 cm low, and after the same hard
knocks it was back within 15 cm in 1.5 s on average (2.4 s at worst), without
crashing in any of 10 trials.

**Speed.** One simulator runs about 2,100 steps per second on one core.
Training with 12 simulators managed 650 to 900 steps per second overall with
the laptop to itself; the laptop slows to roughly 60% speed when hot. The
from-scratch run above shared the laptop with other work and averaged 350
steps per second (97 minutes).

The game runs the physics 60 times a second. Flying and drawing one frame takes
about 10 ms without a window. In a real window it measured 14.6 ms in third
person and 17.5 ms in first person, against the 16.7 ms that 60 fps allows:
about 50 frames a second on this laptop, and fewer when it is busy with
something else. When a frame is late, the game runs the physics steps it missed
before drawing the next one, so the drone always flies at real speed. Watching
the network with `evaluate.py` has only been timed on a busy laptop (26 ms per
frame).

## Tests

`pytest` runs 165 checks (two to three minutes on a laptop). Some of what they
pin down:

- Free fall matches the textbook; a tumbling drone conserves angular momentum.
- The inertia tensor matches brute-force integration over every part.
- Each motor pair rolls, pitches or yaws the drone the right way.
- The accelerometer reads 1 g hovering, 0 in free fall, and cannot feel tilt.
- Every floor pixel in a camera picture maps back onto the real floor.
- The PID controller recovers from an 80° tilt, a mid-air knock, and motors
  twice as sluggish as it was tuned for.
- Standing on its legs the drone stays put; dropped from 15 cm it settles
  without its belly touching the floor; friction stops a slide.
- In the game, with no keys pressed, the drone stays level in both flying
  modes, and in easy mode it returns to where it was after a knock.
- Landing on the pad scores and sets a new pad; a hard touchdown, a propeller
  on the floor or a wall costs a drone.
- Moving the mouse 300 pixels turns the drone 45°, on the spot. A wild swing of
  the mouse is followed the same way round and never tips the drone.
- In third person the viewer is the same distance behind the drone whichever
  way it points, including straight after a sudden turn.

## Changes from the original brief

- **3D, not 2D.** A standard X quadcopter with four motors, so the action is
  four throttles and the telemetry has 20 values.
- **`pygame-ce`** instead of `pygame` (see Setup).
- **The camera is a depth camera** with colour-coded surfaces, so that a map
  can be rebuilt from the picture alone.
- **Dense reward** for hover: the +15 sub-waypoint and +100 goal bonuses will
  arrive with waypoint following.
- **`play_manual.py` is a game** (take off, land on pads, score) with first and
  third person views, not only a test flight. Its panel already shows the
  camera feed and a map of the room; the occupancy map and the A* path will be
  drawn on that map once the mapper and pathfinder exist.

## Roadmap

In this order (there is no fixed schedule):

1. `env/perception_mapper.py` (camera pictures → a map of the room) and
   `env/pathfinder.py` (A* on that map, replanning as it learns more).
2. Train the network to follow the planner's waypoints; add wind with the
   curriculum in `train.py`.
3. Full missions through unknown rooms; gusts and surprise obstacles in
   `evaluate.py`.
