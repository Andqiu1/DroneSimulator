# Autonomous Quadcopter Simulator

A physics-based 3D quadcopter that learns to fly itself with deep reinforcement
learning, plans its own path round obstacles, and can find its way through a
room it has been told nothing about, using only its camera.

**Status**

- **The simulator.** A standard four-rotor "X" quadcopter with full 3D physics
  (roll, pitch and yaw) and realistic, noisy sensors.
- **A flight controller** (classical PID) keeps it level, holds it on the spot,
  leans against a wind it can feel, and flies it where it is told. This is the
  baseline, and it is what flies the game.
- **A neural network**, trained in lessons, does the same job from nothing
  but its sensor readings: hover, fly in and stop dead, hold against wind,
  turn its nose where it is told, and do all of it on any battery from full
  down to nearly flat. Told to land, it comes down, stands on its legs with
  its rotors idling, and takes off again when it is told to: so it can keep
  its own battery charged. An eighth lesson taught it to **race**: round a
  course of gates at up to 15 m/s, leaning as far as 55°, nose first. A
  ninth, practice with a reminder of everything it could already do, made it
  3.5% faster: level with the racing pilot that flies the game's own races,
  and hovering, landing and finding its way as it did before. A tenth, from
  a teacher in a hurry, took a sixth off its races: three laps in 33
  seconds where they had taken 40, leaning 70° and reaching 17 m/s. See
  [Results](#results).
- **Obstacle courses grown from a seed number**: pillars, walls with doorways,
  hills. The same number always builds the same course. See
  [Courses from a seed](#courses-from-a-seed).
- **Pathfinding.** A* finds a safe way through a course, and a path follower
  leads the pilot along it. See [Finding a path](#finding-a-path).
- **Exploring.** Dropped into a course it knows nothing about, the drone builds
  its own map from its depth camera as it flies, and plans on that. The PID
  controller can fly it, and so can the trained network. See
  [Exploring](#exploring-a-room-it-was-told-nothing-about).
- **Finding the way with no map at all.** Told only which way the pad is, not
  how far, and with no map and no planner, the game's autopilot feels its way
  there with its camera and two rangefinders. See
  [Finding the way with no map](#finding-the-way-with-no-map).
- **A game.** Fly it yourself: take off, cross the course to a landing pad and
  set it down on its legs, in first or third person. Or press `F` and watch the
  autopilot do it. The room is 80 m long and 20 m high. See
  [Fly it yourself](#fly-it-yourself).
- **FPV flying.** Key `3` flies it the way a racing drone is flown: the keys
  roll and pitch it at up to 400° a second, nothing levels it, and nothing
  stops it going right over. See [FPV](#fpv-flown-like-a-racing-drone).
- **Missions.** Carry fragile parcels, chase rings against the clock,
  photograph marked walls, or find somebody who is lost by the strength of
  their radio. See [Missions](#missions).
- **Places.** A forest, a canyon, a town, a warehouse, ruins and floating
  islands, each different for every seed. See
  [Courses from a seed](#courses-from-a-seed).
- **A race.** Seven to ten gates round the room, three laps against the
  clock, flown by you or by a racing pilot, with pillars, walls, tunnels and
  things that move in between. See [The race](#the-race).
- **A faster mode.** `T`, in either game: a held key flies twice as fast,
  the autopilot hurries along the straight parts of its path, and the
  racing pilot flies its line as fast as its battery lets it. See
  [The faster mode](#the-faster-mode).

**[Play it in your browser](https://andqiu1.github.io/DroneSimulator/play/)**:
nothing to install. It is this simulator, running in the page. See
[Play it in your browser](#play-it-in-your-browser).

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

The quickest way needs no setup at all: the game runs in a web page at
<https://andqiu1.github.io/DroneSimulator/play/> (see
[Play it in your browser](#play-it-in-your-browser)). Everything else is run
from here.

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

Watch a mission: the drone crosses obstacle course number 7 on a path it
planned (leave out `--seed 7` for a different course every time):

```powershell
.\.venv\Scripts\python.exe evaluate.py --pid --mission --seed 7
```

The same course, but this time the drone is not told what is in it. It has to
map the room with its camera as it goes:

```powershell
.\.venv\Scripts\python.exe evaluate.py --pid --mission --explore --seed 7
```

And the same again with the neural network doing the flying (`P` swaps to the
PID controller and back):

```powershell
.\.venv\Scripts\python.exe evaluate.py checkpoints/hover_latest.zip --mission --explore --seed 7
```

![The neural network exploring a course it was told nothing about](docs/network_exploring.png)

Watch the network work a day by itself. It flies from place to place round a
course, and when its battery is down to 30% it flies to the charging station,
lands on it, stands there for the five seconds a full charge takes, takes off
and carries on. (The battery runs down ten times as fast as a real one, so
this happens every minute or so.)

```powershell
.\.venv\Scripts\python.exe evaluate.py checkpoints/hover_latest.zip --charging --seed 7
```

![The neural network standing on the charging station](docs/network_charging.png)

Or watch only the landing: the network hovers with a low battery, is sent to a
charging station nearby, lands, charges and flies back up (`L` sends it down or
up whenever you like):

```powershell
.\.venv\Scripts\python.exe evaluate.py checkpoints/hover_latest.zip --land
```

Train a network from scratch (lesson 1 takes about 80 minutes on a laptop CPU;
see [Training](#training-the-neural-network) for the lessons after it).
`--run-name` keeps it from overwriting the supplied
`checkpoints/hover_latest.zip` (a run that is about to replace a network of
the same name says so as it starts; a copy of the supplied one is kept as
`checkpoints/lessons/7_land.zip`):

```powershell
.\.venv\Scripts\python.exe train.py --run-name mine --timesteps 3000000
```

Look at the drone's 3D model by itself (drag to turn it round):

```powershell
.\.venv\Scripts\python.exe view_model.py
```

Run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Fly it yourself

`play_manual.py` is a small game. The drone starts standing on a pad with its
motors off. Hold `Space` to take off, fly to the green pad and land on it. The
column of light and the green marker on the compass show where the pad is.
Keep an eye on the battery: when it runs low, land on the yellow charging
station for five seconds.

Every room is a numbered obstacle course (the number is at the top left). `N`
moves on to the next one.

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
| `1` / `2` / `3` | Easy / Sport / FPV flying (see below) |
| `T` | [The faster mode](#the-faster-mode), on and off |
| `F` | Autopilot: the computer plans a path, flies it and lands, and goes to charge when the battery is low. Any flight key takes over again, in the mode you had chosen |
| `I` | What the autopilot is allowed to know: everything, only a map it draws for itself, or no map at all and just the direction of the pad (see below). The screen says which for a few seconds, also when the autopilot is off |
| `P` | Show or hide the planned path to the pad (the yellow line) |
| `R` | Put the drone back on its pad, with the battery as it is. After a crash: bring out the next drone, with a full one |
| `N` | New game on the next course |
| `G` | The next place: the same course number as a forest, a canyon, a town, a warehouse, ruins, islands, and back to what it was |
| `J` | The next mission: delivery, courier, rings, inspect, rescue, campaign (see [Missions](#missions)) |
| `O` | In a race: the obstacles between the gates, on and off |
| `K` | Knock the drone: a shove and a spin |
| `C` | Show what the camera can see |
| `X` | The camera picture on the panel: sharp, or the drone's own 32 x 32 pixels |
| `H` | Hide or show the key list |
| `Esc` | Quit |

**The flight controller always does the stabilising.** You never have to
balance the drone yourself.

- **Easy** (the default): the keys ask for a direction. Let go and the drone
  brakes, levels out and stays exactly where it stops. Knock it (`K`) and it
  flies back to where it was. A held key asks for 6 m/s, and against the air
  the drone settles at 5.3 (in the two smaller rooms it asks for 2.5 and
  flies 2.2). `T` doubles that: see [The faster mode](#the-faster-mode).
- **Sport**: the keys lean the drone, up to 50° (25° in the two smaller
  rooms). Let go and it levels out, but it keeps drifting until the air slows
  it down.
- **FPV**: the keys turn the drone, and nothing levels it. See
  [FPV](#fpv-flown-like-a-racing-drone) below.

The autopilot always flies the Easy way, whichever of the three you have
chosen. It steers by asking for a speed; flown the Sport way a key is a lean,
nothing brakes when it eases off, and it used to sail into the first wall
(over six courses: no deliveries and 17 drones lost, against 100 deliveries
and none lost now, in either mode).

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
- hitting a wall, the ceiling or an obstacle.

Going over on its back is not a crash by itself, in any mode: it is one when
something is hit. (In the simulator that the network trains in, tipping past
90° still ends the episode.)

**Anything flat is somewhere to land.** The top of a block, a roof, a table,
a shelf, a bridge: come down on it with the legs and the drone stands there,
just as it would on the floor, and takes off from it again. What still breaks
it is what would break it anywhere: coming down too fast, flying into the
*side* of something, or setting down half over an edge. All four feet have to
be over the same ground before the motors switch off. With one foot past the
edge they stay on and the screen says `a foot is past the edge`: move further
on and it lands, keep pushing down and it tips off and breaks. Where
a course has roofs big enough, about two pads in five are **up on one**. The
screen says so, the column of light stands on the roof, and landing on the
floor underneath does not count: you are told how far above you the pad is.

**The room** is 80 m long, 60 m wide and 20 m high, and the pads turn up all
over it. Its courses are built four times larger than life: a doorway that
was 1.5 m wide is 6 m wide here, so there is room to fly fast. The drone is
the size it always was. `--room big` plays in
the 16 x 12 x 5 m room the game used to have, and `--room small` in the
8 x 6 x 4 m practice room: the one the network was trained in, and the one
most of the measurements further down this page were made in (those made in
the big room say so).

### Missions

The game as it starts is **delivery**: land on the green pad, and the next one
lights up. `J` goes on to something longer. (`--mission rescue` starts with
one, and so does `play/?mission=rescue` in the browser.) A mission is a list
of steps; the line at the top left says which one you are on and what to do.

| Mission | What there is to do |
| --- | --- |
| `courier` | Land on the blue pad to pick up a parcel (two, then three, on later levels) and set each one down on its green pad. One parcel weighs a fifth of what the drone does, three weigh nearly a third, and you can see them hanging under it: it has to push harder, and it climbs and stops worse. And they are fragile: land faster than 1.2 m/s and what is on board is broken |
| `rings` | Fly through a chain of lit rings in order, then land. More rings on every level |
| `inspect` | Photograph the lit squares on the sides of things: come within reach of one with nothing in between, point the nose at it, and hold still for a second and a half. Then land |
| `rescue` | Somebody is lost. Their radio says neither where they are nor which way, only how strong the signal is, and it gets stronger as you get nearer. Find them, land beside them, and bring them home |
| `campaign` | All four, one after another, and harder each time round |

Finishing one pays 100 points times its level, and up to 150 more for being
quick, and starts the next, one level up. The battery still runs down, and
the yellow pad still fills it. What a course asks for comes from its number,
as the course does: `--seed 7 --mission campaign` is the same campaign for
everybody.

**The autopilot flies them all**, by the same rules as you. Where a step is
in the air it flies there, turns its nose to a mark and waits for the picture;
with parcels on board its flight controller is told what the drone now weighs.
For somebody lost it does what you would do. It is told nothing but the
strength of the signal, even in its "fully aware" mode (`game.py` does not
let it look). It notes how strong the signal was in each place it has been,
works out which spots in the room would fit all of that
(`missions.Searcher`), flies to the likeliest, and thinks again as it hears
more.

It does them on its own map, and with its sensors only, as well: with no map
it still finds a lost radio, because all that takes is remembering how far it
has flown.

How that goes, over 192 flights in the six places (each of the four missions,
on two courses of each place; from 45 to 80 s a flight). Every flight finished at
least one mission, and no drone was lost and no parcel broken in any of them:

| What the autopilot knows | Room | Flights | Missions finished | The first one took: courier | rings | inspect | rescue |
| --- | --- | --- | --- | --- | --- | --- | --- |
| everything | huge, 60 s | 48 | 53 | 26 s | 34 s | 34 s | 31 s |
| everything | big, 60 s | 48 | 110 | 14 s | 21 s | 20 s | 18 s |
| everything | small, 45 s | 48 | 117 | 11 s | 16 s | 14 s | 12 s |
| its own map | big, 80 s | 24 | 60 | 18 s | 27 s | 24 s | 20 s |
| its sensors only | big, 80 s | 24 | 42 | 21 s | 34 s | 31 s | 24 s |

(The last two were flown in the forest, the town and the ruins.) A campaign of
four minutes gets through nine or ten missions in the big room and five or six
in the huge one.

### The faster mode

`T` switches it on and off: in the delivery game and in the race, in the
window and on the page, on the ground or in the middle of a flight.
`--faster` starts with it on (`play/?faster=1` on the page), and the screen
says so for as long as it is on. It makes three pilots faster: you, on the
Easy keys; the delivery game's autopilot; and the race's racing pilot.

**Your Easy keys fly twice as fast.** A held key asks for 12 m/s and not 6
(5 and not 2.5 in the two smaller rooms), and the drone may lean 55° to get
there and to stop again, where it usually leans 30° at most. Measured with
one key held for a few seconds and then let go ("stopped" is slower than
0.3 m/s):

| A key held, then let go | Settles at | Most it leans | Stopped after | ...this much further on |
| --- | --- | --- | --- | --- |
| The huge room, as usual | 5.3 m/s | 29° | 1.2 s | 3.5 m |
| The huge room, **faster** | **10.5 m/s** | 52° | 1.2 s | 6.7 m |
| ...on a battery 20% full | 10.3 m/s | 45° | 1.5 s | 7.2 m |
| The smaller rooms, as usual | 2.2 m/s | 26° | 0.7 s | 1.0 m |
| The smaller rooms, **faster** | **4.4 m/s** | 42° | 0.8 s | 2.1 m |

Everything else about the Easy way is as it was: let go and the drone
brakes, levels out and stays where it stops, only from twice the speed, so
it needs about twice the room. A battery that is running down cannot hold
the drone up leaning 55°, so the lean it is allowed comes down with the
voltage (to 47° on a battery a fifth full): it goes a little slower and
keeps its height. Sport and FPV are not changed. A key there is a lean or
a turn, not a speed, and they are already as fast as they are leant.

One thing had to be put right to fly the Easy way this fast. The keys are
measured from the nose: `W` is "the way the nose points". But lean a
quadcopter forward and sideways at once and its nose swings round on the
map, by 27° at a 55° lean, though the drone has not turned at all. At the
usual 30° that is 8° and it does no harm. At 55°, with a diagonal key held,
"forward" swung with the nose, the lean followed it, and the two chased each
other: the speed wandered between 9 and 10.5 m/s and the drone flew up to
37° off the way the keys said. So in the faster mode forward is measured
from the heading the flight controller is holding, which a lean does not
move. With that, every one of seven key combinations settles at 10.5 m/s,
within 2° of where the keys point.

**The autopilot hurries where its path is straight**, when it knows the
whole room (the "fully aware" level). The usual way to follow a path needs
no thought about speed: a point runs along the path 4.8 m ahead of the
drone and waits at every corner, and the drone flies at it, so it cruises
at a little over 4 m/s (it asks for 4.8) and slows for each corner by itself. In a hurry it works out, at
every moment, how fast it may go:

- no faster than can still be braked off, at 4 m/s², in the path there is
  left before that point will stop at the next corner. From there on the
  usual way takes over, so every corner, every landing and the charging
  station are flown the way they always were;
- never more than 12 m/s, and less on a low battery, which may not lean as
  far;
- not until it is flying the stretch it is on: within 0.6 m of it (in the
  huge room), no longer drifting across it, its nose within 20° of the way
  it goes;
- up and down at the rate it always uses (3 m/s in the huge room). A
  stretch there that is steeper than one in two cannot be kept up with
  any faster than usual, so it does not hurry on it;
- and when it has strayed from its path and wants to plan it again, it first
  gets back to its usual speed along the path it has. A path is planned from
  where the drone is, and at 10 m/s it is somewhere else by the time it has
  turned. (Sent to charge it stops altogether, as it does out of a hurry:
  see [The autopilot](#the-autopilot).)

It also looks further ahead: steering at a point 4.8 m in front at 10 m/s is
steering at something half a second away, and it weaves. In a hurry it
aims a whole second ahead along the stretch.

Flown with the autopilot at the controls from the first tick, the usual
way and in a hurry, on the same courses (a drone is lost when it crashes;
"nearest" is the closest any part of it came to a wall or an obstacle,
leaving out landings and take-offs, and whatever was less than a metre
under it):

| | Deliveries | Drones lost | Charges | Top speed | Nearest to anything |
| --- | --- | --- | --- | --- | --- |
| The huge room, courses 101 to 130, six minutes each: as usual | 695 | 0 | 90 | 4.3 m/s | 0.87 m |
| ...**in a hurry** | **800** | 0 | 93 | 9.6 m/s | 0.89 m |
| ...with `T` pressed at odd moments | 746 | 0 | 91 | 9.2 m/s | 0.88 m |
| The huge room, courses 201 to 224, four minutes each, the battery running down six times as fast: as usual | 349 | 0 | 99 | 4.2 m/s | 0.97 m |
| ...**in a hurry** | **395** | 0 | 129 | 9.6 m/s | 0.99 m |
| ...with `T` pressed at odd moments | 374 | 0 | 116 | 8.9 m/s | 0.98 m |
| The big room (`--room big`), courses 301 to 320, two and a half minutes each: as usual | 334 | 0 | 60 | 1.8 m/s | 0.25 m |
| ...**in a hurry** | **369** | 0 | 60 | 4.4 m/s | 0.23 m |
| ...with `T` pressed at odd moments | 350 | 0 | 60 | 4.4 m/s | 0.25 m |
| The small room (`--room small`), the same: as usual | 497 | 0 | 60 | 1.8 m/s | 0.35 m |
| ...**in a hurry** | **502** | 0 | 60 | 3.1 m/s | 0.32 m |
| ...with `T` pressed at odd moments | 502 | 0 | 60 | 3.0 m/s | 0.32 m |

("At odd moments": the first press between half a second and five seconds
in, and each one after that between 0.2 and 6 seconds after the last.)

In the huge room that is 15% more deliveries, and 13% more with the
battery running down fast: more on 29 of the first thirty courses, and the
same number on the other one. It hurried for three tenths of the time it
was flying. The rest is corners, landings, take-offs and steep stretches,
which take as long as they ever did, and that is why twice the speed on the
straights is a seventh more deliveries and not twice as many. Few stretches
are long enough to get to 12 m/s and brake again: 7 to 9 m/s is usual, and
9.6 m/s was the most. In the big room it gains 10% and in the small one 1%.
The stretches there are short, and it hurried for 15% and 3% of its flying.

**No drone was lost** in any of these flights: twelve and a half hours of
the game, in a hurry or with `T` being pressed, and six more as usual. In the
huge room it comes no nearer to things in a hurry than it does as usual, and
in the smaller ones 2 or 3 cm nearer. Three faults had to be put right before
that was so:

- **It turned back to charge on the move**, in either mode, and in a hurry
  that took it to 0.12 m from an obstacle on course 130. Now it
  [stops first](#the-autopilot).
- **It did not fly quite where it aimed.** The autopilot flies by pressing
  the same keys as you do, so far forward and so far sideways, and neither
  can be pressed further than all the way. In a hurry it aims at a point too
  far off for that, "forward" was cut off at full and "sideways" was not,
  and so a point 10° off its nose was flown at as if it were more than 20°
  off. In the big room that pushed it up to half a metre off its path as it
  gathered speed, and in the small one (course 407, sent to charge and back
  over and over) 27 cm, to within 8 cm of an obstacle. It now
  presses the two in proportion. On courses 301 to 312, a minute each, the
  furthest it got to the side of a stretch it hurried along went from 51 cm
  to 15 cm in the big room, and it broke off a hurry for having strayed 23
  times before and never since. That is most of what it gains there: it made
  7% more deliveries than the usual way before, and makes 10% more now. In
  the huge room, where its nose is nearly always on its line by the time it
  hurries, it makes next to no difference.
- **It got below a path that comes down**, in either mode, and planned a new
  one from there while it was still sinking. On course 110 that took it to
  0.48 m from an obstacle whichever way it flew, and on course 128 to 0.30 m
  on the flight with `T` being pressed, at a moment when it was off. Now it
  comes down [in step with getting along](#the-autopilot), and passes at
  1.9 m in both places.

One thing was taken out on what an earlier set of these flights showed. In a
hurry the autopilot was at first allowed to climb and come down twice as fast
as well. With `T` pressed at odd moments, a drone going up at 4.6 m/s was
given a new path that turned out to be level, went 2 m past it and passed
0.36 m from an obstacle. Going up and down as it always does cost 1% of the
deliveries (808 where it had made 816).

**On its own map, or kept to its sensors, the autopilot never hurries**,
and the screen says so (`FASTER MODE (T): the easy keys, not this
autopilot`). On its own map it must not outrun what its camera has seen,
and kept to its sensors it has no path to hurry along. Both fly tick for
tick as they do with the mode off.

**In the race, `T` gives the `F` key to the racing pilot in a hurry**: the
same pilot on the same line, leaning up to 70° and flying each bend as fast
as that lean can take it (see [Racing](#racing) for what that gains). It
can be switched in the middle of a lap. Over courses 201 to 230 the racing
pilot took 40.5 s for three laps on average, in a hurry 32.9 s, and with
`T` pressed at odd moments all the way round (383 presses in the thirty
races) 36.2 s. All thirty races were finished each way, and it was never
nearer than 1.0 m to a gate's frame (1.14 m, 1.00 m and 1.04 m). Your own
Easy keys are twice as fast in a race as well. A network at the `F` key
(`--network`) flies the way it was taught, whatever `T` says: the one
supplied for racing was taught by the pilot in a hurry.

### FPV: flown like a racing drone

Key `3` (or `--mode fpv`). The other two modes ask the flight controller for
a direction or a lean. This one asks it for a *rate of turning*, about the
drone's own three axes, which is how a racing drone is flown:

| Key | In FPV |
| --- | --- |
| `W` / `S` | Nose down / nose up, at up to 400° a second |
| `A` / `D` | Roll left / right, at up to 400° a second |
| `Q` / `E`, mouse sideways | Turn, at up to 220° a second |
| Mouse forward / back | Nose down / up as well, 0.15° per pixel |
| `Space` | More power, along the drone's own "up", wherever that points |
| `Shift` | Less power |

Let go of a key and the drone stops turning and **stays at the angle it has
reached**. Nothing levels it and there is no limit on the angle, so it will
loop and roll: hold `W` for a second and it has gone right round. A tap is a
nudge: the spin takes a little over a tenth of a second to build up, and as
long to die away.

Two things are done for a pilot who has keys and not a throttle stick. With
neither `Space` nor `Shift` held, the rotors push just hard enough to carry
the drone's weight at the lean it has, up to 60° (past that it sinks), so
flying level does not take a finger on `Space`. And as it goes over on its
back the push fades to almost nothing, since upside down every newton drives
it at the floor. Upside down and in trouble, press `1` or `2`: Easy and Sport
right it from any angle.

In first person the view looks 25° up from the nose, as a racing drone's
camera does: flying forward means leaning forward, and a camera that looked
along the nose would show the floor. In third person the viewer follows the
way the nose points on the map, but not through a loop: half-way round, the
nose points back the way it came, and a viewer that followed it would swing
round the drone twice in every loop.

It is still the flight controller that flies it. What you ask for is a rate,
and the same inner loop that holds the drone level in the other modes holds
it to that rate, so it does not wobble or drift off by itself. Only
`--mode manual` hands you the four motors.

### The race

```powershell
.\.venv\Scripts\python.exe play_manual.py --race
```

Seven to ten gates stand in a ring round the huge room, each a frame with an
opening 5 m wide and 5 m high, at different heights. The next gate is lit
green and has arrows through it showing which way to go; the one after is
yellow. Fly through them in order, three times round. The clock starts as
you go through the first gate and stops at the end of the third lap; the
screen keeps your best lap and your best race on this course.

- A race starts in FPV mode, on the pad. `1` and `2` fly it the Easy or the
  Sport way if you would rather (`--mode easy`).
- Go past a gate on the outside and it stays lit: turn round and go through
  it. Through it backwards does not count.
- Hit a gate's frame or a wall, or come down hard, and that drone is done:
  `R` starts the race again. There are no lives to lose and the game never
  ends.
- **Things stand in the way** between the gates (see below). `O` takes them
  away and brings them back, and so does `--clear-track` from the start.
- `N` is the next course (courses are numbered, like the delivery game's:
  `--seed 7`). `--laps 5` for a longer race.
- The battery runs down as a real one does, so it lasts the race.
- `F` hands the drone to the **racing pilot**, and `P` shows the line it
  flies. Any flight key takes it back.
- `T` is [the faster mode](#the-faster-mode): the racing pilot in a hurry,
  and your own Easy keys twice as fast. `--faster` starts with it on.

`--race --demo` watches the racing pilot fly course after course, and
`--race --demo --faster` watches it in a hurry.

`--race --network` gives the `F` key to the **neural network** instead (add
`--demo` to watch it from the start):

```powershell
.\.venv\Scripts\python.exe play_manual.py --race --demo --network
```

It is told what the racing pilot is told, a point to fly at and a speed, and
what it does with the four motors is its own: nothing of the flight
controller is in between. `--network` alone is the network that races best,
`checkpoints/lessons/10_faster.zip`; any other can be named after it
(`--network checkpoints/lessons/9_practice.zip`). One from before the
racing lessons can be given the key as well. It gets round, in its own
time: it was never told how fast to fly. (`T` does nothing to a network:
lesson 10's hurries whether it is asked to or not, and the others never
learned to.)

**The obstacles** stand on the straightest way from one gate to the next,
where they are most in the way. The course number says which and where:

| | |
| --- | --- |
| Pylon | a pillar: left or right of it |
| Slalom | two of them, one after the other: left of one and right of the next |
| Hurdle | a wall across the way: over it |
| Curtain | a slab hanging from the ceiling: under it |
| Window | a wall with a hole in it, not quite where you would like it: through it |
| Tunnel | a long square tube: through it, and straight |
| Sweeper | a block that slides from side to side across the way: over or under it |
| Piston | a tall block going up and down: round it |

The last two really move: the drone's camera sees them where they are, and
being hit by one is a crash like any other. A course has six or so (over
courses 0 to 119, two at the least and eight at the most), and none stands
within 5 m of a gate or before the first one. An obstacle is only put up if there is a way past it that the racing
pilot can fly (`env/hurdles.py`): the racing line is drawn round it, and has
to stay 2 m clear of everything, and of everywhere a moving one ever gets to.
So the racing pilot itself had to learn nothing new. It follows its line, and
the line knows.

Courses 0 to 49 were raced with obstacles both ways, a hundred races: the
racing pilot finished every one and hit nothing. It takes about 53 s over a race,
and about 45 s in a hurry. The nearest it came to anything, a gate's frame
included, was 90 cm, and 44 cm in a hurry. Lesson 10's network
(`--network`), which never saw an obstacle in its lessons, was tried on
courses 0 to 11 and finished all twelve, in 45 s on average, no nearer than
84 cm to anything: it chases the same point along the same line.

![A race with obstacles](docs/game_race.png)

**The racing line** is a smooth closed curve through the middle of every
gate, straight through each one, and a speed for every metre of it: as fast
as 20 m/s on the straights, slower where the line bends, so that the drone
never needs to turn harder than it can, with the braking before each corner
worked back from the corner.

**The racing pilot** is the flight controller, allowed to lean 55° instead
of 30°. A guide walks a point along the line a little way ahead of the drone
and tells the pilot the speed the line is flown at there; the pilot flies at
that point at that speed and keeps its nose the way it is going. It knows
nothing about gates. It goes through them because the line does.

**The racing pilot in a hurry** (`T`) is the same pilot, allowed to lean
70° on a full battery and quicker about changing its lean. Leaning
further it can turn harder, so it flies the same line up to 1.4 times as
fast as the line says. As the battery runs down it has less thrust to lean
with, and hurries less. Lesson 10's network was taught by it: see
[Racing](#racing) for both of their times.

**Scoring.** Landing on the green pad scores 100, plus up to 50 each for a soft
touchdown (full marks at 0.3 m/s or slower), for landing in the middle, and for
getting there within 10 seconds. A new pad then appears. The third crash ends
the game.

**The battery.** The game's drone carries a small battery: a full one lasts
about two and a half minutes of flying. (The real one would last a quarter of
an hour, which is a long time to wait for something to happen.) The level is
shown at the top right, and at the bottom of the panel with the voltage. Below
25% the screen tells you to go and charge.

Every course has one **charging station**: the yellow pad with the lightning
bolt, drawn in yellow on the map too. Land on it and stay there. The battery
fills at a steady rate and is full five seconds after you touch down, however
empty it was. The screen counts up and says when it is full.

- Landing on the station scores nothing and costs nothing.
- Take off early and you keep what the battery has taken on.
- Hovering over the station does nothing. The legs have to be on the pad.
- If the battery runs out in the air, the motors stop, the drone falls, and
  that drone is lost. A drone standing on the floor with a flat battery is
  lost too, unless it is standing on the station.

As a battery empties its voltage falls and the motors get weaker. The flight
controller makes up for that by itself, so the drone handles the same, with
less power to spare: at full throttle a full battery lifts 2.3 times the
drone's weight, and a nearly flat one about 1.5 times.

![Charging](docs/game_charging.png)

**Views.** In both views the viewer is fixed to the drone and turns exactly as
the drone turns, so "forward" is always into the screen.

- Third person sits 1.6 m behind the drone's tail and 0.75 m above it. It
  turns with the drone but does not lean with it, so the room stays level and
  you can see the drone lean.
- First person looks out through the drone's nose, so the picture leans when
  the drone leans.

Both have a head-up display: a compass with a green marker for the pad, speed,
height and climb rate.

**The picture.** Three things keep it sharp:

- The window is drawn at the display's own pixels. On a laptop set to 150%,
  Windows would otherwise draw the window small and stretch it, which turns
  every pixel into a smudge. The window is the size it always was; what has
  changed is that all of its pixels are drawn. `--scale 2` draws everything
  twice as big, and `--scale 1` is a 1240 x 680 window.
- Every edge is smoothed (anti-aliased), so slanted lines are not staircases.
  Far boxes are a little hazier than near ones, which helps to tell how far
  away each is.
- The drone is a real 3D model, read from a file: see [The drone](#the-drone).
  The room view has a close-up of it in the corner.

In the window there is no graphics card behind any of this. Every pixel is
worked out by the processor, in Python, which is why three more things are there to keep it at
60 pictures a second: a second Python process paints the drone and takes the
sharp camera picture on another core while the game carries on; in the room
view the room and its boxes are painted once and kept; and if frames still
come late, the faint grid lines lose their smoothing until there is time to
spare again. What that comes to is measured at the end of
[How it learned](#how-it-learned).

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
simulator, and the camera picture: it is drawn at 128 x 128 pixels so that you
can make out what the camera is looking at. That is for your eyes only. The
drone gets a 32 x 32 picture, as it always has, and `X` shows you that one.

### The autopilot

The autopilot (`F`) uses the planner described under
[Finding a path](#finding-a-path): it takes off, follows the yellow line round
the obstacles and lands on the pad, steering with the same forward, sideways,
climb and turn controls as your keys. When the battery falls below 30% it
breaks off, flies to the charging station, lands there, waits the five seconds
for a full battery and goes back to work. How it does over twenty games is in
the table further down.

**Sent somewhere else in mid-air**, as it is when the battery gets down to
30% on the way to a pad, it first lets go of the keys, which is the quickest
way to stop, and plans its new path when it has all but stopped (at a quarter
of its cruising speed: 1.2 m/s in the huge room). The same goes for `I`,
which has it plan again on what it knows from then on. It used to plan from
where it was and turn on the move, and by the time it had turned it was
somewhere else: two to three metres wide of a path that keeps a metre and a
half from things. In the nineteen hours of ordinary play that
[the faster mode](#the-faster-mode) was tried over, that led to near passes
and no crash, but it happens at most once a battery. So it was made to happen
all the time: on 36 courses of the huge room (401 to 436, a minute each) the
battery was switched between low and full every two to six seconds, which
sends the drone to the station and off to the pad again, over and over.

| | Turns | Drones lost | Nearest to anything | Passes nearer than 80 cm | Furthest off its new path |
| --- | --- | --- | --- | --- | --- |
| Turning on the move, the usual way | 481 | 1 | 0.03 m | 4 | 3.5 m |
| ...in [a hurry](#the-faster-mode) | 478 | 3 | 0.02 m | 9 | 4.3 m |
| **Stopping first**, the usual way | 477 | **0** | **0.99 m** | 0 | 0.7 m |
| ...in a hurry | 480 | **0** | **0.99 m** | 0 | 0.7 m |

On its own map it stops first too (courses 401 to 412: nearest 0.68 m before
and 1.00 m now, and no drone lost either way). Kept to its sensors it has no
path to turn onto, and nothing changed. In the big room, on the same twelve
courses, the furthest off its path went from 1.28 m to 0.23 m and the nearest
pass from 14 cm to 28 cm; in the small room from 0.72 m to 0.17 m, and from
10 cm to 29 cm. (Part of all this is thanks to two later changes: in a hurry
it [flies where it aims](#the-faster-mode), and it stays on a path that
slopes, which is next. Stopping first left it 1.4 m off its new path in the
huge room until then.)

**On a path that slopes** it climbs and comes down in step with getting
along. It used to climb or sink at the full rate until it was as high as the
point it was flying at, up to 4.8 m further on, and it was that long before
it got there: below a path that comes down, and above one that climbs. More
than 0.8 m off its path it plans again from where it is, and there it was
still sinking, and went as far below the new path. Now it flies straight at
the point: it goes up or down only as fast as takes it there in height when
it is there on the map, and where that is faster than the climb key gives it
gets along slower. Fourteen courses in each room (101 to 114 in the huge
one, two and a half minutes each; 301 to 314 in the others, a minute and a
half), flown the usual way before and after:

| | Furthest below its path | Furthest above | Planned again for having strayed |
| --- | --- | --- | --- |
| The huge room, before | 1.31 m | 1.55 m | 116 times |
| ...**now** | **0.77 m** | **0.88 m** | **never** |
| The big room, before | 0.29 m | 0.35 m | never |
| ...**now** | **0.11 m** | **0.17 m** | never |
| The small room, before | 0.26 m | 0.34 m | never |
| ...**now** | **0.12 m** | **0.16 m** | never |

What is left is not the slopes: on them it is typically 7 cm off its path in
the huge room, where it had been 35 cm below or 41 cm above. It is corners,
which it rounds in height as it does on the map, and the take-off, whose
climb carries it on up for a moment. On thirty courses of the huge room the
nearest it comes to anything went from 0.48 m to 0.87 m, and on twenty of the
small one from 28 cm to 35 cm. In most of these tests it costs 1 to 2% of the
deliveries (707 before and 695 now on those thirty courses), probably
because it no longer gets a head start on its climbs.

One more thing came out of stopping first. A drone on its way round a corner
may turn a little early, because its own speed carries it on toward the corner. One that
has just stopped has no speed, and with a corner close by it flew straight
across it. So a path planned from a stop is followed at least half the way to
its first corner before it turns.

The planner keeps half a metre from everything, and a pilot can fly through
a gap narrower than that. Given the controls in a place the planner has no
way out of, the autopilot looks for a way that keeps 35 cm instead and flies
it at half speed (`a tight way: taking it slowly`), going back to the roomier
kind as soon as there is one. With no way at all it says so, asks again
every four seconds, and after twelve seconds comes down where it is to wait:
standing uses no battery, and hovering until it was flat would lose the
drone.

![The autopilot setting off on course 10. The yellow line is its plan to the pad](docs/game_autopilot.png)

**What the autopilot knows** (`I`). It can be asked to fly at three levels,
and `I` steps through them, in mid-flight if you like:

| | Fully aware | Own map | Sensors only |
| --- | --- | --- | --- |
| The room | the whole map, before it takes off | nothing to begin with. It maps what its camera sees as it flies, and keeps that map while it stays in the room | no map to plan on. It keeps a rough sketch of what it has seen, only so as not to fly into it |
| Finding the way | the planner, on the whole map | the planner, on its own map. It plans again whenever something turns up in the way | no planner. It heads for the pad and feels its way round whatever it meets |
| Where it is, how fast, which way up | the simulator's own numbers | its instruments: position fix, optical flow, gyroscope and AHRS, each a little noisy | the same instruments without the position fix. It adds up its own speed to keep track of how far it has moved |
| The pad and the charging station | where they are (each has a radio beacon) | the same | only which way each one is: a direction, not a distance |
| The battery | the drone's own gauge | the same | the same |

Fully aware is how it starts. On its own map it flies as the explorer under
[Exploring a room it was told nothing about](#exploring-a-room-it-was-told-nothing-about)
does: it only flies into space it has looked at, points its camera where it
is going, and plans again whenever something turns up in the way. The map on
the panel then shows what it has found so far, with grey for the parts it has
not looked at.

Kept to its sensors it has no plan at all, and the yellow line is only the
next stretch it has chosen. How it gets to the pad is under
[Finding the way with no map](#finding-the-way-with-no-map). The map on the
panel shows its sketch, and the panel's "to landing pad" instrument reads only
what the autopilot is told: a compass bearing and an angle up or down, with no
distance. It also goes to charge sooner, at 50% instead of 30%: the first
trip to the charging station from a new part of the room can take a minute.

Only the autopilot changes: a pilot at the keys is always flown on the
instruments.

Over 20 four-minute games in the big room, on courses of every kind (courses
100 to 119, the same twenty for all three):

| | Deliveries | of them up on a roof | Trips to charge | Lowest the battery got | Drones lost |
| --- | --- | --- | --- | --- | --- |
| Fully aware | 551 | 59 | 40 | 21% | 0 |
| Own map | 482 | 54 | 39 | 22% | 0 |
| Sensors only | 300 | 36 | 40 | 29% | 0 |

Drawing its own map costs it 13% of its deliveries. Having no map and no
planner, and not knowing how far away the pad is, costs it 46%: it
makes 54% of the deliveries the fully aware autopilot makes. Each of them
went to charge twice in every game (the one on its own map, in one of its
games, only once). The 29% is one game, course 112, where a
beam right beside the charging station holds the sensors-only autopilot up; in
the other nineteen its battery never fell below 37%. On course 117, a room of
walls, it had been on its way to one pad for nearly three minutes when the
game ended; the longest wait that did end in a delivery was 75 seconds.

(The first two were flown again after the last change to the autopilot, which
is that it stays on [a path that slopes](#the-autopilot). Before it they made
558 and 492 deliveries on these courses, and 194 and 167 on those of the next
table. The third has no path, and three of its games flown again came out the
same.)

**In the huge room** the same test, on courses 100 to 111 (twelve
four-minute games each; the room is five times as long as the big one, so a
delivery is a longer flight):

| | Deliveries | Fewest in a game | Most | Drones lost |
| --- | --- | --- | --- | --- |
| Fully aware | 192 | 10 | 20 | 0 |
| Own map | 164 | 6 | 17 | 0 |
| Sensors only | 105 | 2 | 12 | 0 |

It did not start out like that. When the room was first built, only the
fully aware autopilot was safe in it: on its own map the autopilot lost a
drone on two of the three courses tried at length, kept to its sensors on
two of twelve, and the sensors-only autopilot made 42 deliveries on these
twelve courses where it now makes 105. Six things were wrong, five of them
lengths that were right for the smaller rooms and had not been made larger
with this one:

- **Where pads are put.** A pad kept the smaller rooms' distance from walls
  and from the edge of a roof. In the huge room the two careful autopilots
  keep three to four times as far from things as they do there, so a pad could stand
  nearer to a wall than they would go, and they came down on it anyway and
  hit the wall. Pads now keep four times as far from things in this room.
- **How near the edge of a roof is too near.** The sensors-only autopilot
  asked its sketch for level ground as wide as the drone. Shown the room
  four times smaller, the drone is 6 cm wide and the sketch's cubes are
  20 cm: it now asks for a cube at least.
- **How hard it is pulled to the middle of the pad** on the way down. The
  stick eased off over the last 0.8 m in every room, and in this one it is
  flown at 6 m/s instead of 2.5: it swung over the pad at 2 m/s, leaning 33°.
  The pull is now the same in every room.
- **Where a planned way begins.** A drone standing closer to something than
  the planner will go is first led to the nearest free cube. That cube could
  be one the camera had never looked at, inside a block. It is now one that
  has been looked at, when there is one in reach.
- **Taking off from a roof.** A way planned while standing on a roof begins
  inside the planner's margin round that roof, and in this room, with cubes
  a metre across, the nearest free cube could be the one *under* the roof.
  On course 111 the drone pushed down at the roof it stood on, was sent up
  again for being too near it, and bobbed there for two and a half minutes
  until its battery sent it away: 2 deliveries in four minutes. Taking off,
  the autopilot now climbs straight up until it is clear of what it stood on
  (a quarter of a metre in the smaller rooms, a metre here) and plans again
  from up there: 14 deliveries.
- **How near is "there".** Over the pad was 15 cm from the end of the path
  in every room. With the longer reach its stick eases off over here, a
  small steady push sideways held the drone 25 cm from the end of its path
  over the charging station, never "there", with its battery running down
  for as long as the game went on. It is now 36 cm in this room.

The first four made the two careful autopilots safe (own map: 152
deliveries, none lost), and the last two took the own-map autopilot from 152
to 168: course 111 from 2 to 14, course 108 from 8 to 14. The courses where
it still makes few are slow for everyone: on course 110, a room of walls,
the fully aware autopilot makes 10.

Options: `--view first`, `--mode sport` or `--mode fpv`, `--mouse 0.3` (mouse sensitivity: degrees of turn per pixel, 0 for a mouse that does not steer),
`--seed 7` (start on course 7), `--terrain hills` (what the courses are made
of: any of the kinds and places listed under [Courses from a seed](#courses-from-a-seed),
or `any`, the default: one of the first ten), `--mission courier` (see
[Missions](#missions)), `--room big` or `--room small` (the two smaller rooms), `--obstacles 8` (how much to build, from 0, an empty room, to 40), `--drones 5`,
`--drain 3` (how many times faster than a real battery the game's runs down:
left out, 3 in the huge room, which is five minutes of flying, and 6 in the
other two; 1 for a real one), `--no-noise` (perfect sensors), `--race`,
`--laps 5` and `--clear-track` (see [The race](#the-race)),
`--demo` (the autopilot flies from the start), `--faster` (starts in
[the faster mode](#the-faster-mode)), `--knows map` or
`--knows sensors` (the autopilot starts out on its own map, or kept to its
sensors and the pad's direction), `--scale 2` (how big to draw the window,
from 0.5 to 4: 1 is 1240 x 680; left out, the display's own scale). An option
that makes no sense (`--drones 0`, `--mouse nan`, a `--screenshot` in a folder
that is not there) is turned down in one line before anything starts, and so
it is by `evaluate.py`, `train.py`, `teach.py` and `plot_training.py`.

On Windows, pressing `Shift` five times in a row brings up the "Sticky Keys"
offer. Say no and switch that shortcut off (Settings, Accessibility, Keyboard),
or descend with `Left Ctrl` instead.

`evaluate.py` has its own keys: `Space` knock, `R` new episode, `N` next
course, `L` land or take off again (with `--land`), `V` next view, `Q` / `E`
walk around the room, `C` camera, `X` the camera's own 32 x 32 picture, `P`
swap pilot, `G` gust of wind, `O` drop a surprise obstacle, `Esc` quit. It
takes `--scale` too.

## Play it in your browser

<https://andqiu1.github.io/DroneSimulator/play/> is the game, in a web page.
You need a keyboard and a mouse, and a browser from the last few years. The
first visit fetches about 12 MB (Python itself), which the browser then keeps.

It is not a second version of the game written for the web. The page loads
Python, compiled to run inside a browser ([Pyodide](https://pyodide.org)),
fetches this repository's own files (`game.py`, `env/`, `controllers/`) and
runs them. So the physics, the sensors, the flight controller, the courses
and the autopilot are the very ones described in this file, and course 7 in
the browser is course 7 on your computer, box for box. The tests fly the two
side by side, key for key, and require the same flight to the last decimal.

Only the picture is made differently. The window's picture is painted by
Python, which would be far too slow in a browser, so the page draws the room
with the graphics card ([three.js](https://threejs.org)), from the same model
file (`assets/quadcopter.obj`) and the same colours (`env/palette.py`). The
instruments are drawn from the same numbers.

The keys are the ones in the table above, with three differences: click the
picture to steer with the mouse (`M` or `Esc` frees it), descend with `Shift`
only (in a browser `Ctrl`+`W` closes the page), and there is no raw-motor
mode. The address chooses the game:

| Address ends with | What you get |
| --- | --- |
| `play/` | a new course every time, you fly |
| `play/?demo=1` | the autopilot flies, and cannot be interrupted. If it loses a drone it brings out the next by itself a few seconds later, and after the last one it starts the next course |
| `play/?seed=7` | course 7 |
| `play/?mission=rescue` | one of the [missions](#missions): `courier`, `rings`, `inspect`, `rescue` or `campaign`. With `&demo=1` the autopilot does it |
| `play/?race=1` | [the race](#the-race): gates, obstacles, three laps, a clock. `&laps=5` for five, `&clear=1` for a track with no obstacles, `&demo=1` to watch the racing pilot |
| `play/?faster=1` | starts in [the faster mode](#the-faster-mode) (the `T` key), in either game: `play/?demo=1&faster=1` watches the autopilot in a hurry, `play/?race=1&demo=1&faster=1` the racing pilot |
| `play/?room=big` or `small` | the 16 x 12 m room the game used to have, or the 8 x 6 m practice room |
| `play/?terrain=forest` | one kind of course, or one of the places (the names are under [Courses from a seed](#courses-from-a-seed)) |
| `play/?knows=map` or `sensors` | what the autopilot starts out knowing (`I` changes it) |
| `play/?view=first` or `room` | the view to start in |
| `play/?mode=sport` or `fpv` | sport mode, or [FPV](#fpv-flown-like-a-racing-drone) |
| `play/?bench=1` | measures how fast this computer flies a tick, and says so under the picture |

They can be joined with `&`: `play/?seed=7&demo=1&knows=map`. An address the
game cannot make sense of (`?seed=abc`, `?room=moon`) gets a line saying what
is wrong with it, not some other game.

**How fast it is.** The game needs 60 ticks a second, so Python has 16.7 ms
for each. On the laptop this was written on (integrated graphics, no graphics
card), with nothing else running, `?bench=1` measures 1.8 ms a tick with you
or the fully aware autopilot flying, and about 9 ms with the autopilot drawing
its own map or feeling its way with its sensors. While you watch, those two
show around 50 frames a second at the drone's real speed; flying yourself,
60. (Those were measured in the big room. In the huge room, on the published
page, the sensors-only autopilot measured 6.3 ms a tick, and it and the
own-map autopilot showed 60 frames a second once the game was under way: for
the first half minute of one game on its own map the page said 22 ms a tick
and 61% of real speed.) On a slower computer the page flies up to four ticks a
frame, so that the drone keeps its real speed at a lower frame rate; if even
that is not enough the game runs in slow motion, and the line under the
picture says by how much. On a phone the picture fits the screen, but there is nothing to fly it
with: watch the autopilot (`?demo=1`). Two things were done for speed:
the drone's own camera is switched off while nothing is looking through it
(taking its picture was half the work of a tick), and boxes the camera cannot
see, behind it or out of its range, are left out before any ray is cast. Both
leave every number of a flight exactly as it was, and the desktop game has
them too.

The page needs the internet for two libraries, three.js and Pyodide, which it
takes from a public file server (jsDelivr) at fixed versions. Nothing is sent
anywhere: the game runs entirely in your browser.

To try a change to the page on your own computer, serve the repository's
folder and open `play/`:

```powershell
.\.venv\Scripts\python.exe -m http.server 8000
```

then <http://localhost:8000/play/>. (Opening `play/index.html` as a file does
not work: a browser will not let a page read other files that way.)

## Courses from a seed

`env/terrain.py` grows a whole obstacle course from one number, the **seed**.

```python
from env import terrain
terrain.generate(world, seed=7, style="hills")
```

A seed starts a random number generator, and from then on every "random"
choice is really the next number in a fixed sequence. Same seed, same sequence,
same course: on any computer, on any day. So a course has a name ("seed 7,
hills"). It can be flown again, shared with someone else, or used to compare
two pilots fairly.

| Style | What it builds |
| --- | --- |
| `scatter` | a few loose boxes: pillars, blocks hanging from the ceiling, floating blocks |
| `pillars` | a forest of floor-to-ceiling columns, never too close together for the drone to pass between (here and there too close for the planner, which keeps half a metre from everything) |
| `walls` | walls right across the room, each with one doorway or window to find |
| `hills` | blocky rolling ground, like a landscape made of bricks |
| `mixed` | a wall, some hills, a couple of columns and a hanging block |
| `city` | buildings of one to three storeys (each storey set back from the one below), bridges, cranes, tunnels |
| `platforms` | tables, slabs floating in mid-air, shelves sticking out of the walls, steps, pyramids, slabs hung on rods |
| `gates` | gates and windows to fly through, beams to go over, under or between, tunnels |
| `cave` | spikes and curtains hanging from the ceiling, columns, floating slabs |
| `everything` | a wall or two, some hills, and as many of the pieces above as there is room for (about three in the small room, about nine in the big one) |
| `any` | one of these ten, picked by the seed |

Those are mixtures of loose pieces. A **place** is one whole scene, with
colours, a floor and a sky of its own (`G` in the game goes round them):

| Place | What it is |
| --- | --- |
| `forest` | broad trees and pines, boulders, stumps, a fallen trunk or two: fly between the trunks, or over the tops |
| `canyon` | a winding gorge between cliffs of layered rock that step back as they rise, with arches across it |
| `downtown` | streets in a grid, towers of glass, brick and concrete, bridges between them, a square with a tree |
| `warehouse` | aisles between racks with crates on their shelves, stacks on the floor, and a load hanging from a crane |
| `ruins` | rows of columns with beams across the ones that still stand, broken walls with an archway in them, square towers with battlements, an altar |
| `islands` | islands of rock hanging in the air with grass and trees on top, and stepping stones between them |

![The six places](docs/game_places.png)

A place is picked by name only, never by `any`, so every course that had a
number before is still exactly what it was.

Everything is built from boxes, because boxes are what the rest of the
simulator understands (collisions, the camera, the pictures). The later kinds
are put together from **pieces**: a bridge is two piers and a deck, a table is
a top on one leg, a crane is a mast with an arm. A piece is placed whole or
not at all, and a good many of them do not stand on the floor: they hang from
the ceiling, stick out of a wall, or float. The space around the drone's start
and around its target is always left empty, and in every course there is a
way through for the planner (the tests check 160 of them). In the game a pad,
and the charging station, only go where the planner can find a way to them
from the pad before.

The first five kinds are the ones the network practised on, and they build
exactly what they always built. So `any` means "one of the first five" for
training and for `evaluate.py`; the game's `any` picks from all ten. A bigger
room gets more of everything, in proportion to its floor.

What a box is made of (rock, glass, leaves, crates) is only paint: a colour
for the pictures you see, kept beside the boxes in `World.looks`. The
physics, the sensors and the planner know nothing of it.

Where seeds are used:

- the game: `play_manual.py --seed 7 --terrain canyon`
- missions: `evaluate.py --pid --mission --seed 7 --terrain walls`
- training: `train.py --terrain any` (a new course every episode)
- your own code: `EnvConfig(terrain="walls", terrain_seed=7)` flies that one
  course every episode; with `terrain_seed=None`, `reset(seed=...)` decides.

## Finding a path

`env/pathfinder.py` plans the route and `controllers/navigator.py` flies it.

**1. The map.** The room is cut into cubes 25 cm across ("cells"), and each is
marked blocked or free. A cell is blocked if it is within 50 cm of any obstacle,
wall, floor or ceiling. The drone is not a point (its propellers reach 25 cm
from its centre) and it never flies a line perfectly, so everything is treated
as fatter than it is. After that the drone can be treated as a point: wherever
a free cell is, the whole drone fits.

**2. The search (A\*).** Starting from the drone's cell, keep extending the
most promising route found so far, where "promising" means: distance flown so
far + straight-line distance still to go. Because the straight-line distance
never overestimates, the first route that reaches the goal is the shortest one
there is. Routes that brush past obstacles cost a little extra, so the path
keeps its distance where it can.

**3. Shortening.** A\* goes cell by cell, in a staircase. Afterwards the path
is cut down to the few corners that matter, by skipping ahead to the farthest
point that can be reached in a clear straight line.

**4. Following it: the carrot.** The pilots know one trick: fly to a waypoint
and stop there. To make one follow a whole path, the waypoint becomes a
*carrot*: a point that moves along the path, always a little ahead of the
drone. The pilot chases it and never quite catches it, until the carrot reaches
the end of the path and waits. Then the pilot does its usual trick and stops
dead on it. The carrot waits at each corner until the drone is nearly there;
otherwise the drone would cut the corner, straight through whatever the path
was avoiding.

```python
from controllers import new_mission
navigator = new_mission(env, seed=7, style="walls")   # builds the course, plans the path
# then, every step:
navigator.update()                                     # moves the waypoint along the path
```

If the map changes in flight, the path is planned again. Try it: in
`evaluate.py --pid --mission`, press `O` to drop a pillar in front of the
drone.

## Exploring a room it was told nothing about

With `--explore` the drone starts with an empty map. `env/perception_mapper.py`
builds the map from the depth camera's pictures, 30 times a second, and the
path is planned again whenever the map changes.

![Exploring: the map on the right is what the drone has worked out so far](docs/exploring.png)

In the picture, the map panel on the right is the drone's own: grey is space
it has not looked at yet, orange is what it has found.

Every cube of the room is in one of three states:

| State | Meaning |
| --- | --- |
| solid | the camera has seen a surface here (twice, so that one noisy pixel is not believed) |
| seen | a camera ray has passed through: empty |
| unseen | nobody has looked yet: could be anything |

**The camera's blind spots decide everything.** It points forwards and 30°
down, so it sees from almost straight down to only 20° above level. It cannot
see what is above the drone or behind it. A first version ignored that. It
planned hopefully through space it had not looked at, and when a wall appeared
in front of it, it planned a way "over" the top, into space the camera had
never seen. It crashed in 7 of 180 courses, every time while climbing.

The rules that fixed it:

- **Only go where the camera can check first.** The planner may enter unseen
  space only by a move the camera watches: level, or forwards and down. Never
  upwards. To climb, the drone must use space it has already seen to be empty.
- **Look where you are going.** The nose turns to point along the path, and the
  carrot waits one cube short of unseen space until the camera has looked
  into it.
- **Mind your head.** The top of a doorway can sit just above the camera's
  view while the space under it counts as seen. So the planner never climbs
  right up against unseen space, and prefers to fly a cube or two below it.
- **Mind your sides.** The drone is wider than one cube of the map, and while
  it rises the camera looks ahead and down, never at what it is rising past.
  So it climbs into a cube only if all eight cubes round that one, on the
  same level, have been looked at.
- **No way through? Look round.** The drone flies as near to the goal as it
  can, then turns on the spot to look at everything.
- **Still no way? Go up.** From higher up, the camera sees higher. It climbs
  (through space it has seen) and looks round again from the top.
- **Can't get higher? Look from somewhere else.** The air just above the
  drone is the one thing it can never see from where it is, and from across
  the room the same air is in plain view. So it works out which unseen cubes
  are keeping it down, flies to the spot it can reach from which the camera
  would see most of them, and looks round from there. It may do that eight
  times on the way to one goal.
- **Nowhere to look from? Go back the way you came.** It may have flown in
  through a gap that the map, knowing more by now, calls too narrow. Its own
  track is a way back that it knows is clear, whatever the map says. It
  flies back along it to the last place the map no longer lets it plan a way
  to, and looks round from there.
- **Give up safely.** If nothing helps, it says so and hovers where it is,
  rather than fly somewhere it cannot see.

Exploring needs a pilot that can turn its nose where it is told, because the
camera looks where the nose points. The PID controller can. The network could
not until lesson 4 taught it (the networks from lessons 1 to 3 still cannot,
and `evaluate.py` says so if you ask one of them to explore).

Results are under [Results](#results).

## Finding the way with no map

The game's autopilot has a third level, **sensors only** (the `I` key, or
`play_manual.py --demo --knows sensors`), and `controllers/wayfinder.py` is
what flies it. It has no map to plan on and no planner. What it is told about
the pad is a direction: "the pad is that way". Not how far, and not where the
drone itself is. (Think of a radio beacon and a direction-finding aerial.)
Everything else comes from the drone's own instruments: the camera, the two
rangefinders, the AHRS and the optical flow. So it has to feel its way, the
way you would cross a dark room towards a ringing phone.

![Sensors only: the map on the right is the drone's own sketch, and the yellow line is only the next stretch it has chosen](docs/game_sensors_only.png)

1. **Remember what has been seen.** Each picture shows where there is
   something (a ray ended there) and where there is nothing (the ray passed
   through). The drone keeps a sketch of both, drawn around the place it took
   off from. It places things in the sketch by *dead reckoning*: adding up its
   own speed to keep track of how far it has moved. After four minutes of
   flying that sum was 20 cm out.
2. **Only fly where it has looked.** A move is allowed only through air it
   has seen to be empty, and not close to anything it has seen to be solid.
   It flies nose first, so the camera sees a place before the drone gets
   there. To go up it uses the rangefinder on its back, because the camera
   cannot look up. Whatever that rangefinder touches goes into the sketch too.
3. **Pick a direction, a little at a time.** Ten times a second it weighs up
   flying level in every direction, at its own height and at heights above and
   below: how far that points from the pad, how far it could fly that way,
   whether it has been that way already. It takes the best. There is no path,
   only the next stretch.
4. **Go round things with one hand on the wall.** If it can see an opening a
   little to one side, with something on both sides of it (a doorway, a
   window), it simply flies through. Otherwise, when the way to the pad is
   shut, it turns aside, puts a hand on the thing that is in the way and keeps
   it on that hand, sliding along it and round its corners however far from
   the pad's direction that takes it. (This is how you get out of a maze.
   Without it the drone dithers in front of a long wall, because turning back
   always looks a little better than going on.) It lets go when a way towards
   the pad opens up *and* taking it would get the drone further on than it has
   yet been. Five more things keep that from taking all day:
   - **A dead end.** Led into a corner, it turns back and tries the other end
     of the wall before it follows the next wall all the way round the room.
   - **Doors and windows.** Feeling along a wall, it also feels the wall a
     metre higher and a metre lower. If it has seen that the wall opens sooner
     there (a doorway under it, a window over it), it changes height and
     carries on from there.
   - **A hand on nothing.** If it has turned a full circle without going
     anywhere, its hand was never on anything. It lets go and looks again,
     instead of writing that height off.
   - **It remembers where it got past.** The next time something is in the
     way near a place where it found a way through, that is the way round it
     tries first. So its second trip through a doorway is quicker than its
     first.
   - **It remembers the way back to the charging station.** From the moment
     it stands on the station it lays a trail of its own positions, and
     forgets any loop it flies in. When the battery runs low it follows the
     trail back, cutting every corner it can see across, instead of finding
     the way all over again. (This is still dead reckoning: its own positions,
     not a map of the room.)
5. **Fly at door height, and come in from above.** Left to itself it travels
   a metre and a half above the ground. But it likes to see the pad a little
   below the horizon, so it climbs for a pad up on a roof, and when the pad is
   almost straight below, it comes down on it.
6. **Notice a mistake.** If it lands and the pad is still straight below, the
   pad is *underneath* what it landed on: it takes off, flies clear, comes
   down beside the thing and goes in underneath. It works the same thing out
   without touching down if it finds itself over the edge of a roof with the
   pad straight below: an edge is no place to put four feet. Or if something
   just under its propellers (a beam beside the pad) has kept it from going
   down for three seconds. And if the pad is
   well above it with something over its head, the pad is *on top* of that
   thing: it flies straight on until there is open sky over it, climbs, and
   comes back in over the top.
7. **Put down.** The last hand's breadth of a landing is a commitment. That
   close to the pad its direction swings a long way for a small drift, so the
   drone does not hang there lining up again. It puts its feet down.

It is slower than the planner, and it does not always find the short way,
because it cannot know about a doorway it has not seen. A wrong guess at a
long wall costs it twenty or thirty seconds. A room cut up by several
ceiling-high walls with one door in each is the hardest thing for it: it
nearly always gets there, but slowly, and now and then very slowly. (On
course 117, a room of walls, it was once seen to take nearly five minutes over
a single pad, and that has not been put right. On course 112 it used to
reach the charging station with 6% left in the battery, kept off it by a beam
beside the station. Now it takes the station to be underneath the beam and
goes in from the side, with 29% left.) Its own trials, on courses it had
never flown:

| Room | Courses | Deliveries | Drones lost |
| --- | --- | --- | --- |
| Small (8 x 6 x 4 m), the five kinds the network practised on | 10 of 90 s | 93 | 0 |
| Small, all ten kinds | 12 of 120 s | 142 | 0 |
| Big (16 x 12 x 5 m), all ten kinds | 12 of 150 s | 108 | 0 |

The comparison with the two levels that plan is under
[Fly it yourself](#fly-it-yourself).

## Project layout

```
env/
  airframe.py      the drone as a list of parts: mass, centre of mass, inertia
  dynamics.py      3D rigid-body physics: motors, thrust, drag, battery, landing legs
  rotations.py     quaternion helpers (how the drone's attitude is stored)
  wind.py          steady wind + gusts
  world.py         the room, obstacles (also ones that move), collisions, ray casting
  terrain.py       seeded obstacle courses: pillars, walls, hills; and places: forest, canyon, downtown ...
  pathfinder.py    the map of blocked and free cells, and the A* search
  perception_mapper.py   builds that map from the camera's pictures
  camera.py        the 32x32 depth camera
  sensors.py       gyro, accelerometer, AHRS, optical flow, rangefinders, battery monitor
  drone_env.py     the Gymnasium environment: observations, reward, episode end
  race.py          the race: gates, a course of them from a seed, the racing line, the rules, the guide
  hurdles.py       what stands and moves between the gates of a race, and the way past it
  race_env.py      the race as a Gymnasium environment: for the game, and for the network to practise in
  factory.py       how the network's outputs become throttles
  model.py         reads the drone's 3D model file, and works out which face is in front of which
  palette.py       the colours everything is drawn in
  rendering.py     the 3D viewer (room, third person, first person) and instrument panel
controllers/
  flight_controller.py   classical cascaded PID controller (the baseline)
  navigator.py           follows a planned path (the "carrot"), replans, explores;
                         brings the drone over a spot to land on; sends it to charge
  wayfinder.py           finds the pad with no map and no planner: only its senses
                         and the pad's direction (the game's "sensors only" level)
  racer.py               the racing pilot: the flight controller, leaning up to 55 degrees
                         (and in a hurry: up to 70, as far as its battery can hold it)
models/
  custom_drone_net.py    the network's CNN + MLP "front end"
assets/
  quadcopter.obj   the drone's 3D model: what you see flying (a Wavefront OBJ file) ...
  quadcopter.mtl   ... and its materials: colours, shine, glow, see-through
game.py            the game's rules: pads, score, battery, crashes, and the autopilot (no window)
missions.py        the missions: courier, rings, inspect, rescue; and how the autopilot finds a lost radio
race_game.py       the race's rules: gates, laps, the clock, and the racing pilot at the F key (no window)
play_manual.py     fly it yourself: the game's window, keys and mouse
web_game.py        the same game for a web page: keys in, what to draw out
play/              the web page: index.html, play.js (draws it with three.js), logic.js (its own small
                   decisions: the address, its clock, the map's fog), play.css, and gymnasium.py (a
                   stand-in for Gymnasium, which a browser's Python has not got)
_config.yml        tells GitHub Pages to serve the Python files the page fetches
view_model.py      look at the 3D model by itself, or at one of your own
train.py           train a network by practice (PPO, reinforcement learning)
teach.py           teach a network by showing it what a teacher does (imitation learning)
evaluate.py        watch or score a pilot: hovering, missions, exploring, landing, working days, races
options.py         checks on what is typed on the command line (a negative seed, no drones), shared by all the programs
plot_training.py   draw the learning curves from a training run
checkpoints/       the supplied network (hover_latest.zip), and lessons/ with the network after each lesson
tests/             checks on the physics, sensors, controller, game, terrain, planner, mapper, model, picture and web page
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

**What you see is a 3D model.** The drone on the screen is not drawn by the
program out of boxes and circles. It is a model in a file,
`assets/quadcopter.obj`, in the Wavefront OBJ format that every 3D program
reads: 1,684 flat faces in 30 named parts (a canopy with a visor, four arms,
four motors, propellers, a camera with its lens, a battery, landing skids,
aerials, a GPS puck, lamps). `env/model.py` reads the file, and the viewer
paints whatever is in it: lit from above, with smooth edges, a blur where a
propeller is spinning, and a glow on the lamps (white at the front, red at the
back, so you can tell which way it is facing).

![The model: four views from view_model.py](docs/quadcopter_model.png)

```powershell
.\.venv\Scripts\python.exe view_model.py
```

shows it by itself: drag to turn it, roll the wheel to come closer, `Space`
stops the propellers, `T` stops it turning by itself, `R` puts the view back.

The model is only what the drone looks like. What it weighs, where its motors
are and how it flies all come from `env/airframe.py`, and the tests check that
the two agree: the model's propellers sit on the airframe's rotors and are the
right size, its feet are where the landing legs touch down, and its lens is
where the camera looks out from, at the same 30° downward tilt.

**Changing it, or using your own.** Open `assets/quadcopter.obj` in Blender
(File, Import, Wavefront; set Forward to Y and Up to Z, which is how the file
is laid out: x toward the nose, y to the drone's left, z up, in metres, with
the middle of the frame at the origin). Change what you like and export it
the same way, over the old file. Or point the viewer at any other OBJ file
first: `view_model.py my_drone.obj`. Three things the game looks for:

- Parts named `propeller_1` to `propeller_4` turn with the motors (the
  numbers are the rotor numbers in the diagram above). Parts named
  `propeller_blur_1` to `_4`, if there are any, are shown instead while a
  propeller is spinning. A model with neither still works: nothing turns.
- A material's colour is `Kd` in the `.mtl` file, its shine `Ks` and `Ns`.
  `Ke` makes it glow whatever the light (a lamp), and `d` below 1 makes it
  see-through (the blur).
- Faces should be flat (they can have any number of corners). Ticking
  "Triangulated Mesh" when you export from Blender makes sure of it.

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
  drains, and thrust falls with it. Hovering draws 130 W, which empties a full
  battery in just under 15 minutes.
- **Air.** Body drag that depends on which way the drone is moving (flat-on is
  draggier than edge-on), rotor drag, and damping of spin. All of it uses speed
  relative to the air, so wind is simply air that moves.
- **Wind** (`env/wind.py`). A steady breeze plus gusts. Gusts are random but
  smooth: each lasts about a second and a half, and their typical size is 30%
  of the steady wind along each axis (north-south, east-west, up-down: about
  half the steady wind, all three together). A "4 m/s wind" episode draws a steady wind of anything
  up to 4 m/s from a random direction. Holding still in a 4 m/s wind takes a
  lean of about 9°.
- **Ground effect.** A little extra lift within a rotor diameter or so of the
  floor.
- **Landing legs** (only when landing is switched on, as it is in the game).
  The four ends of the two skids are stiff springs with dampers: the floor
  pushes back harder the deeper and the faster a foot goes into it, and
  friction resists sliding. The drone's weight squashes the legs by 2 mm.
- **Charging station** (`env/drone_env.py`; only where one has been put, as
  in the game). A round pad on the floor, half a metre in radius. While the
  drone stands on it, the battery fills at a steady rate and is full after
  five seconds, however empty it was. A real battery takes most of an hour.
  This is the game's short cut.

## The sensors

`env/sensors.py`. Each has realistic flaws, and the drone gets nothing else.

| Sensor | Measures | Flaws |
| --- | --- | --- |
| Gyroscope | spin rate about three axes | noise, and a bias that slowly wanders |
| Accelerometer | acceleration minus gravity, along three axes | noise, bias, and it is not at the centre of mass so it feels the drone's own spin |
| AHRS | attitude, by fusing the gyro with a noisy absolute reference | about 1° of error |
| Optical flow | velocity | noise |
| Position fix | vector to the waypoint | noise |
| Rangefinder, down | how far the feet are above whatever is under them: the floor, a roof, a table | noise. Its beam is as wide as the legs, and it hears the nearest thing in it |
| Rangefinder, up | how much clear air there is over the drone, to the ceiling or the underside of something | noise. Its beam is as wide as the drone |
| Battery monitor | charge and voltage | |
| Foot switches | how many of the four feet are pressed against the floor | |
| Camera | 32×32 colour picture, 30 per second | noise, and it cannot see through things |

The camera is under the nose, pointing 30° below straight ahead, with a 100°
field of view. It is a depth camera: **colour says what a pixel is** (orange
obstacle, pale blue wall, blue floor tiles, green target) and **brightness says
how far away** (bright is near, black is beyond 6 m). `Camera.decode` turns a
picture back into distances, which is what the mapper builds on.

## What the AI sees and does

`env/drone_env.py` is a standard Gymnasium environment and passes
Stable-Baselines3's `check_env`.

**Action:** four throttles, one per motor, each 0 to 1.

**Observation:** a dictionary.

- `camera`: the 32×32×3 picture.
- `telemetry`: 31 numbers scaled to −1..1, all in the drone's own axes:

| Index | Name | Meaning |
| --- | --- | --- |
| 0-2 | `up_x, up_y, up_z` | which way is up. `(0, 0, 1)` when level |
| 3-5 | `gyro_x, gyro_y, gyro_z` | roll, pitch and yaw rate ÷ 8 rad/s |
| 6-8 | `accel_x, accel_y, accel_z` | accelerometer ÷ 3 g |
| 9-12 | `motor_1 .. motor_4` | rotor speeds |
| 13 | `battery` | charge left |
| 14-16 | `vel_x, vel_y, vel_z` | velocity ÷ 5 m/s |
| 17-19 | `waypoint_x, waypoint_y, waypoint_z` | vector to the waypoint ÷ 2 m |
| 20-22 | `drift_x, drift_y, drift_z` | the drift memory (below) ÷ 0.5 m·s |
| 23-24 | `face_x, face_y` | which way to point the nose (below) |
| 25 | `land` | 1 = land on the waypoint and stand there; 0 = fly (below) |
| 26 | `feet` | how many of its four feet are on the floor: 0, ¼, ½, ¾ or 1 |
| 27-29 | `fast_x, fast_y, fast_z` | velocity again, ÷ 25 m/s (below) |
| 30 | `pace` | how fast to fly, ÷ 25 m/s. 0 = in its own time (below) |

**The drift memory** is the network's only memory. The network itself forgets
everything between one step and the next, so on its own it could never notice
"I have been sitting 3 cm to the left for the last two seconds", which is the
sign of a slightly wrong idea of level, or of a steady wind. `drift` is a
running total of the waypoint error, kept while the drone is nearly stopped:
3 cm off for 2 s reads the same as 6 cm off for 1 s. It is what the "I" in a
PID controller is, handed to the network as one more sensor. It is worked out
from sensor readings only. It is emptied while a foot is on the floor: a drone
standing a few centimetres from its waypoint can do nothing about it, and what
it remembered of that would push it sideways after it took off.

**Which way to face.** The camera is fixed to the nose, so looking somewhere
means turning the whole drone. `face` says where the wanted heading is, seen
from the drone: `(1, 0)` is dead ahead (it is already facing the right way),
`(0, 1)` is to the left, `(−1, 0)` is right behind, and `(0, 0)` means nobody
minds. `env.set_heading(bearing)` asks for a heading. A network trained
before this input existed is simply not shown it, and keeps whatever heading
it starts with.

**Being told to land.** `env.set_landing((x, y))` puts the waypoint on the
floor at that spot and sets `land` to 1. That tells the drone that this
waypoint is a place to stand, not a place to hover: when it gets there it
should let its weight down onto its legs and leave its rotors idling. `feet`
is how it knows it has got there. Nothing else it senses says how high it is
above the floor, and its idea of where it is jitters by a centimetre or two,
so each foot has a switch that closes when the foot is pressed against the
floor. `env.set_landing(None)` says it may fly again (and `set_waypoint` says
where to). A network trained before these inputs existed is not shown them.

**How fast to fly.** Everything up to here was built for flying a few metres
at a walking pace: `vel` runs off its scale at 5 m/s, and nothing says how
fast to go, so the network takes its own time (about 1.5 m/s along a path).
A race is flown at 15 m/s. So the velocity is given a second time on a scale
that reaches 25 m/s, and `pace` is the speed being asked for. It is 0
everywhere but in a race, and a network trained before these inputs existed
is not shown them.

"Land" means "come straight down". Getting over the spot first is somebody
else's job: `LandingApproach` in `controllers/navigator.py` puts the waypoint
60 cm above the spot, waits until the drone is there and has all but stopped,
and only then gives the order.

**Each episode** the drone is dropped within 0.6 m of a target, tilted up to
20°, spinning and drifting. It has 20 seconds to steady itself and hold over the
target. (Later lessons throw it in from further away and faster, among
obstacles, and add wind: see [Training](#training-the-neural-network).)

**Reward per step:**

| Term | Value |
| --- | --- |
| Getting closer to the waypoint | +5 per metre |
| Holding near it | up to +1, fading with distance (37% left at 50 cm) |
| Being exactly on it | up to +1 more, fading fast (37% left at 4 cm) |
| Tilt | −0.3 per radian |
| Leaning more than 30° | −6 per radian beyond 30° |
| Above or below the waypoint's height | −2 per metre |
| Spinning | −0.05 per rad/s |
| Moving | −0.1 per m/s |
| Twitchy throttle | −0.1 per unit of change |
| Nose off the heading it was asked to face | −1 per radian |
| Turning toward that heading | +40 per radian (nothing extra for turning faster than 2 rad/s) |
| Standing where it was told to land | up to +2: all of it with the motors off, none at hover throttle |
| The legs meeting the floor faster than 0.3 m/s | −60 per m/s over that, once |
| Crash (wall, floor, obstacle, or flipping past 90°) | −100 and the episode ends |

A perfect hover on the target earns about +2 per step: 2400 per episode.

The "exactly on it" reward is what makes the last few centimetres matter.
Without it, hovering 5 cm from the target earned 90% of the reward for hovering
on it, and the network settled for that.

The costs for leaning hard and for losing height were added before lesson 4,
after watching the lesson-3 network fly a path: chasing the next point on the
path it leaned over by more than 60° and sank 70 to 80 cm below the path,
twice into a hill. A drone that leans that far is spending its lift on speed.
(The PID controller never leans more than 30°.)

The two landing rewards say what a good landing is. Flown by the teacher of
lesson 7, a 20-second episode of landing and taking off earns 1260. The same
flying with the motors let go 15 cm above the floor (a touchdown at 1.5 m/s)
earns 990, hovering on the floor instead of standing on it earns 374, and
letting go 40 cm up is a crash: −73.

**Landing is off by default**, and lessons 1 to 6 were trained that way: the
floor is a wall like any other. `EnvConfig(landing=True)` makes the floor solid
for the landing legs. Then `reset(options={"on_ground": True})` starts the
drone standing on the floor with its motors stopped, `info["landed"]` says
whether it is standing on its legs, and `info["touchdown"]` is how fast the
legs met the floor in that step (`env.touchdown_speed` keeps the last one).
`env.set_landing_practice(0.5)` makes half of the episodes landing practice:
a clear spot under the target, an order to land on it, a few seconds standing
there, an order to take off, and round again.

## The flight controller (the baseline)

`controllers/flight_controller.py` is the kind of controller real drones fly
with: PID loops stacked in layers.

```
position error -> wanted velocity -> wanted lean and thrust -> wanted spin rates -> torques -> 4 throttles
```

It only reads the sensors, and only knows the drone's spec sheet. It does not
know the centre of mass is off-centre; its integral terms learn that in flight.

**Stopping dead.** Letting go of the keys in the game means "stop, and stay
exactly there". That takes two steps. First the drone brakes, steering only by
its speed. Only when it has all but stopped is the place to stay chosen: the
place it is about to come to rest. From then on, any drift away from that
place is flown back. Choosing the place any earlier, while the drone is still
rolling on, would mean flying back to it afterwards, which is the "goes
forward, stops, then comes back a bit" that an earlier version did.

**Feeling the wind.** The rotors can only push along the drone's own "up". So
anything the accelerometer feels along the nose, or out to the side, was not
the rotors: it was the air. Part of that is the drone's own doing (flying
through still air, it meets a headwind), and the controller knows from the
spec sheet how big that part should be. Whatever is left over is wind, and the
controller leans against it at once, a tenth of a second after the push
begins, instead of waiting to be blown off course and then flying back.

| PID controller | Could not feel the wind | Feels it |
| --- | --- | --- |
| Hovering in wind up to 2 m/s: error over the last 5 s | 5.2 cm | 3.6 cm |
| Hovering in wind up to 4 m/s: error over the last 5 s (worst episode) | 12.3 cm (30.1 cm) | 7.2 cm (16.8 cm) |
| 20 path missions in wind up to 4 m/s | 19 arrived, 1 crashed, 11.0 s each | 20 arrived, 6.1 s each, never closer than 23 cm to anything |
| Still air (hovering, hard throws, path missions) | | the same: every figure in the tables below is unchanged, and two test flights with and without it stayed within 5 mm of each other |

Two cautions. A push smaller than 0.2 m/s² (a breeze of about half a metre a
second) is ignored, because sensor error looks the same; the slow integral
terms deal with that. And only position hold does this, and only in the air:
a drone standing on the floor would feel the floor pushing and call it wind.
The game, which takes off and lands, does not use it (there is no wind in the
game).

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

**Ten lessons.** The network is taught in stages, each carrying on from the
network the stage before produced. This is called a *curriculum*: learn the
easy version first, then make it harder.

| Lesson | What is new | Command |
| --- | --- | --- |
| 1. `exact` | Hover exactly on the target, from a gentle throw | `train.py --run-name exact --timesteps 3000000` |
| 2. `brake` | Thrown in from up to 1.5 m away at up to 2 m/s, among every kind of obstacle course: fly in and stop dead | `train.py --run-name brake --resume checkpoints/exact_latest.zip --start-noise 0.08 --lr 0.000165 --spawn-radius 1.5 --spawn-speed 2.0 --terrain any --timesteps 3000000` |
| 3. `windy` | The same, in wind that rises to 4 m/s with gusts | `train.py --run-name windy --resume checkpoints/brake_latest.zip --start-noise 0.08 --lr 0.000138 --spawn-radius 1.5 --spawn-speed 2.0 --terrain any --max-wind 4 --timesteps 4000000` |
| 4. `look` | The same, and every few seconds a new heading to face, or a request to keep turning. Leaning hard and losing height now cost extra | `train.py --run-name look --resume checkpoints/windy_latest.zip --start-noise 0.08 --lr 0.0002 --turning --spawn-radius 1.5 --spawn-speed 2.0 --terrain any --max-wind 4 --timesteps 4000000` |
| 5. `steady` | Lesson 4 again, but with turning practice in only half of the episodes. The other half are left alone, so that a long, undisturbed hover is practised again | `train.py --run-name steady --resume checkpoints/look_latest.zip --start-noise 0.05 --lr 0.0001 --turning 0.5 --spawn-radius 1.5 --spawn-speed 2.0 --terrain any --max-wind 4 --timesteps 2500000` |
| 6. `taught` | Everything so far, on any battery from full down to 5%. This lesson is not practice: a teacher shows the network what to do (see below) | `teach.py --student checkpoints/steady_latest.zip --run-name taught` |
| 7. `land` | Told to land, it comes down, stands on its legs with the rotors idling, and takes off again when it is told to. Taught by a teacher, like lesson 6 | `teach.py --lesson landing --student checkpoints/taught2_latest.zip --run-name land --rounds 6`, and two more runs (see below) |
| 8. `fast` | Racing: round a course of gates in the huge room at up to 15 m/s, leaning as far as 55°, nose first. Taught by a teacher, like lessons 6 and 7, but this teacher is the racing pilot | `teach.py --lesson fast --student checkpoints/lessons/7_land.zip --run-name fast --rounds 12 --low-battery 0.3` |
| 9. `practice` | Racing, faster than its teacher: practice again, for the race's reward, with a reminder after each round of how lesson 8's network flew everything else | `train.py --run-name race --resume checkpoints/lessons/8_fast.zip --racing 0.67 --critic-first 1000000 …`, the reminder, and `train.py … --racing 0.67 --remind 2 --remind-of checkpoints/lessons/8_fast.zip …` (see below) |
| 10. `faster` | Racing in a hurry: the same line, flown up to 1.4 times as fast as the line says, leaning as far as 70° on a full battery and less on one that is running down. Taught, by the racing pilot in a hurry | `teach.py --lesson faster --student checkpoints/lessons/9_practice.zip --run-name faster --rounds 12 --low-battery 0.3` |

Within a lesson the difficulty is also turned up gradually: the throws widen
over the first quarter of the run, and the wind stays at zero for the first
30% and reaches full strength at 80%.

A network that has finished a lesson flies with a very steady hand. To learn
something new it has to start experimenting again, so `--start-noise` turns
its exploration noise back up at the start of the next lesson.

Lesson 4 gives the network two inputs it did not have before (which way to
face), lesson 7 two more (the order to land, and the switches in its
feet), and lesson 8 four (how fast to fly, and its own speed along its three
axes on a scale that does not run out at 5 m/s). The saved network is widened
to take them, with the new inputs'
weights at zero. So it starts the lesson flying exactly as it did, ignoring
the new inputs, and learns to use them from there.

Lesson 5 exists because lesson 4 had a flaw: while it taught the network to
turn, it let it forget how to hover exactly. What went wrong, and why half
the practice works better than all of it, is told under
[How it learned](#how-it-learned).

**Lesson 6 is a different kind of lesson.** Lessons 1 to 5 are practice: the
network tries things, and whatever earns reward is kept. Practice turned out
to be a very slow way to learn one thing: to push the throttles up as the
battery runs down. Millions of steps of it helped a little on low batteries
and made a full one worse (the story is under
[How it learned](#how-it-learned)). So `teach.py` shows the network instead.
A *teacher* flies, and the network (the *student*) learns to give the
teacher's answers. This is called *imitation learning*. It is supervised
learning: for every moment there is a right answer to copy.

The teacher is the network itself as lesson 5 left it, which flies well on a
full battery and on nothing else, with two bits of help:

- it is shown a full battery whatever the real one says, and its rotors
  turning as fast as they would have to on a full battery;
- its throttles are then topped up by as much as the real battery calls for:
  10% more at 60% charge, 22% more at 20%, 27% more at 5%
  (`battery_boost` in `env/factory.py`).

So the teacher flies on any battery just as lesson 5's network flies on a
full one. The student is shown the real readings, and has to come up with the
teacher's throttles by itself.

The lesson goes in rounds of 120,000 steps. In the first round the teacher
flies. In the others the student flies, a little clumsily on purpose, and the
teacher only says what it would have done at each moment. So the student also
learns what to do in places the teacher would never have got itself into.
After each round the network is nudged towards the teacher's answers for
everything seen so far.

Lesson 6 was six rounds, in two runs of `teach.py`: the three rounds in the
table (the teacher flies the first of them), then three more with smaller
steps, to copy the teacher more exactly. A run that is given a `--teacher` is
carrying on a lesson, so in it the student flies every round
(`teach.py --student checkpoints/taught_latest.zip --teacher checkpoints/steady_latest.zip --run-name taught2 --rounds 3 --epochs 6 --lr 0.00005 --seed 1`).
Together they took 42 minutes.
`teach.py --student checkpoints/steady_latest.zip --try-teacher 20` scores
the teacher by itself.

**Lesson 7 is taught the same way**, with a different teacher
(`teach.py --lesson landing`). Told to fly to a spot on the floor, lesson 6's
network already does most of a landing: it comes down, touches the floor at
5 cm a second, 2 cm from the spot. And then it hovers there, at full hover
throttle, with its feet brushing the floor. Nothing had ever told it that it
may stand. So its teacher is the network itself with two bits of help:

- told to land, it is shown the waypoint 4 cm lower than it really is: just
  under the floor. So it keeps coming down until its feet meet the floor, even
  when a wind is holding it a few centimetres off where it means to be;
- told to land, and with a foot on the floor, its throttles are let go to
  idle, and stay there for as long as it is told to stay down.

Half of the episodes are landing practice (`--landing 0.5`): down onto a spot
under the target, a few seconds standing, up again, and round again; two in
five of them begin standing on the spot. Half of the take-offs are back up to
the target and half to somewhere lower over the spot, often only 10 to 50 cm
off the floor (why is in [How it learned](#how-it-learned)). The other half of
the episodes are flown as in lesson 6, and there the teacher is exactly the
network as it was, so nothing it could already do is taught any differently.

Lesson 7 was 13 rounds, in three runs of `teach.py`: the six in the table,
then four and three more in which the student flies every round
(`teach.py --lesson landing --student checkpoints/land_latest.zip --teacher checkpoints/lessons/6_taught.zip --run-name land2 --rounds 4 --seed 1`,
and the same from `land2_latest.zip` with `--run-name land3 --rounds 3 --seed 2`).
Together they took 77 minutes. The low take-offs were added to the practice
between the runs, so running the three commands again today gives the first
six rounds a practice they did not have the first time; it has not been
tried whether fewer rounds would then do.
`teach.py --lesson landing --student checkpoints/lessons/6_taught.zip --try-teacher 20`
scores the teacher by itself on the landing test.

**Lesson 8 has a teacher that is not a network.** It is the racing pilot of
[The race](#the-race): the flight controller, allowed to lean 55°, chasing a
point round the racing line at the line's speed. In every racing simulator a
copy of that pilot works out, at each step, what it would do with the four
motors, and that is the answer the student is to give. The student is told
what the pilot is told, through its telemetry: where the point is, which way
to face, and how fast to fly. It also gets its own speed a second time, on a
scale that goes up to 25 m/s. The old one runs out at 5, and a race is flown
at 15.

Two simulators in three race, in the huge room: one episode in four from the
pad, the rest from somewhere on the racing line, already at speed. The other
third fly the earlier lessons (hovering, wind, turning, a low battery,
landing), and there the teacher is the network itself as lesson 7 left it.
What it could already do is kept by going on doing it.

This teacher keeps nothing in its head from one moment to the next: no
heading of its own, and none of the flight controller's running totals. The
lesson had to be run three times to find out that it must not (see
[How it learned](#how-it-learned)).

Lesson 8 was twelve rounds of 120,000 steps, in one run of 100 minutes. On
twelve courses it had never flown, its network finished twelve races out of
twelve from the pad, at 14.1 seconds a lap where its teacher does 14.0, with
its nose typically 12° off the way it was going (its teacher: 12°). On the
same small samples the earlier lessons held: it hovers 1.2 cm from its target
(lesson 7's network: 1.3 cm), lands on the charging station twelve times in
twelve, 6 cm from the middle (5 cm), and arrives on twelve missions out of
twelve.

**Lesson 9 is practice on top of lesson 8**: PPO again, from the taught
network (`train.py --racing`), with two simulators in three racing for
reward (5 a metre round the line, 10 a gate, less for being off the line or
looking somewhere else, −100 for a crash) and the rest going on with the
earlier lessons. The teacher is a pilot that plays safe, and the reward pays
about 8% more for flying its line a tenth faster than it does, so there was
something for practice to find. It took three steps:

```powershell
# 1. Practice. For the first million steps only the critic learns (the taught network has never been paid
#    for racing: until its critic can tell a good moment from a bad one, the actor's changes would be guesses).
#    Stopped after 4 million steps; its checkpoint from then is what the next step starts from.
.\.venv\Scripts\python.exe train.py --run-name race --resume checkpoints/lessons/8_fast.zip --racing 0.67 --critic-first 1000000 --landing 0.5 --turning 0.5 --spawn-radius 1.5 --spawn-speed 2.0 --terrain any --max-wind 4 --low-battery 0.3 --battery-ramp 0 --lr 0.00005 --final-lr 0.00001 --clip 0.1 --timesteps 12000000 --checkpoint-every 1000000

# 2. Ten rounds of the reminder alone, with no practice in between: it flies, and is reminded of lesson 8 on
#    what the earlier lessons' simulators saw while being held to itself on what the racing ones saw.
#    (train.Reminder, driven by a few lines of script that are not part of the project. The same reminder runs
#    after every round of step 3, so starting step 3 from step 1's checkpoint should do as well; that was not tried.)

# 3. Practice again, reminded, from step 2's network (race3_start.zip here; it is not kept in the repository).
#    Its checkpoint after 1 million steps is lesson 9.
.\.venv\Scripts\python.exe train.py --run-name race3 --resume checkpoints/race3_start.zip --racing 0.67 --remind 2 --remind-of checkpoints/lessons/8_fast.zip --landing 0.5 --turning 0.5 --spawn-radius 1.5 --spawn-speed 2.0 --terrain any --max-wind 4 --low-battery 0.3 --battery-ramp 0 --lr 0.00004 --final-lr 0.00001 --clip 0.1 --timesteps 5000000 --checkpoint-every 1000000
```

Step 1 alone made the network faster round a race and less exact at
everything else: after three million steps of the whole network practising,
the drone hovered 4 cm from its target instead of 1.2. `--remind` is what
was built to stop that. A copy of lesson
8's network is kept. After a round of practice that has moved what the
network does in the earlier lessons by more than a quarter of a percent of
full throttle, the network is shown what the simulators saw in that round,
twice over: where an earlier lesson was being flown it is nudged back to
what the copy does there, and where a race was being flown it is held to
what it has itself just learned. The first version only did the first half,
and wore the racing away instead. Both stories, with their numbers, are
under [How it learned](#how-it-learned), and what lesson 9's network can do
is under [Racing](#racing).

**Lesson 10 is taught again, by the racing pilot in a hurry**
(`Racer(dyn, hurry=True)` in `controllers/racer.py`). It is given the same
point on the same line and the same pace, and beats the pace. A bend can be
taken faster by leaning further into it, so this pilot may lean 70° where
the racing pilot leans 55°, and at 70° it flies 1.44 times as fast as the
line says. How far it leans it works out from its battery. Leaning 70°, a
drone needs 2.9 times its weight in thrust to stay up. A full battery gives
this one 2.3 times, and a battery a fifth full 1.6 times. So it reads the
voltage, leans as far as the thrust it has could all but hold (a bend does
not last long, and the next straight gives back the height it cost), and
hurries by as much as that lean is good for: on a battery a fifth full it
leans 55 to 61° and is about a tenth faster than the line. Up and down it
cannot hurry, so where the line climbs or drops steeply it flies no faster
than keeps its climb or its sink to 4 m/s.

The student is lesson 9's network, and it is told nothing new: the same
point, the same pace. What it has to learn is that the pace is there to be
beaten, and by how much, which depends on a battery it can see for itself
(the charge is one of its inputs). Two simulators in three race, on
batteries from 30% to full; the rest fly the earlier lessons, taught by
lesson 9's network itself, as in lesson 8.

```powershell
.\.venv\Scripts\python.exe teach.py --lesson faster --student checkpoints/lessons/9_practice.zip --run-name faster --rounds 12 --low-battery 0.3
```

Twelve rounds of 120,000 steps took just under three hours, on a laptop
that was measuring other things for part of that time.
`teach.py --lesson faster --student checkpoints/lessons/9_practice.zip --try-teacher 20`
races the teacher by itself. Practice on top of the taught network, as in
lesson 9, was tried and found nothing more, so lesson 10 is the network as
it was taught. How the teacher came to be what it is, and what practice
did, is under [How it learned](#how-it-learned).

The network each lesson ended with is kept in `checkpoints/lessons/`, together
with the reward statistics `--resume` needs. So any lesson can be run again
from the one before it, for example lesson 4 with
`--resume checkpoints/lessons/3_windy.zip`.

The *learning rate* is how big a change each round of training may make to the
network. It slides from `--lr` at the start of a run down to `--final-lr`
(0.00003) at the end: big steps first, careful ones last. A lesson that carries
on from an earlier one starts with a smaller `--lr` than the first, because it
is adjusting a network that already flies.

Useful options:

| Option | What it does |
| --- | --- |
| `--timesteps 500000` | a shorter (or longer) run |
| `--resume checkpoints/exact_latest.zip` | carry on training a saved network |
| `--spawn-radius 1.5 --spawn-speed 2.0` | throw the drone in from further away, and faster, by the end |
| `--terrain any` | what the practice courses are made of (see [Courses from a seed](#courses-from-a-seed)) |
| `--max-wind 4` | wind curriculum: still air at first, rising to 4 m/s |
| `--start-noise 0.08` | exploration noise to start with, when resuming for a new lesson |
| `--lr 0.00015` | learning rate at the start of the run (0.0003 unless told otherwise) |
| `--turning` | practise pointing the nose where it is told: every few seconds a new heading to face, or "keep turning". `--turning 0.5` does this in half of the episodes and leaves the rest as plain hovering |
| `--landing 0.5` | practise landing and taking off in half of the episodes, in a room with a floor the drone can stand on (lesson 7 was taught, not practised; this is there for experiments) |
| `--racing 0.67` | two simulators in three race (see lesson 8); the rest go on with the earlier lessons. Needs `--resume` with a network that has been taught to race |
| `--critic-first 500000` | for this many steps only the critic learns (what a moment is worth); the flying is left alone until then |
| `--clip 0.1` | how far one round of training may move the network's choices (PPO's clip range; 0.2 unless told otherwise) |
| `--remind 2` | with `--racing`: after a round of practice that has moved what the network does in the earlier lessons, go twice over what the simulators saw in that round, nudging it back to what it did in the earlier lessons when the run began, and holding what it has just learned to do in a race. Without it, practising the race wears the earlier lessons away |
| `--remind-of checkpoints/lessons/8_fast.zip` | with `--remind`: be reminded of what this network does instead (to carry a run on from one of its own checkpoints) |
| `--low-battery 0.05` | practise on a part-used battery: episodes start somewhere between 5% charge and full. Without it every episode starts full. The lowest charge slides down from full over the first half of the run; `--battery-ramp 0` starts on every level at once |
| `--run-name windy` | names the log folder and the checkpoints |

While it trains, `.\.venv\Scripts\python.exe plot_training.py --run-name mine`
draws the learning curves of the run called `mine` into
`logs/mine/training.png` (left out, `--run-name` is `hover`), and
`.\.venv\Scripts\tensorboard.exe --logdir logs` shows them live.

## Results

All of these can be run again with the commands shown. The numbers are from
one run of each, on noisy sensors, with the same episodes for every pilot.

The network as it was at the end of each lesson is kept in
`checkpoints/lessons/` (`1_exact.zip`, `2_brake.zip`, `3_windy.zip`,
`4_look.zip`, `5_steady.zip`, `6_taught.zip`, `7_land.zip`, `8_fast.zip`,
`9_practice.zip`, `10_faster.zip`), so every row below can be flown again:
put that file in place of `checkpoints/hover_latest.zip` in the command.
The supplied network, `checkpoints/hover_latest.zip`, is the one from
lesson 7, and every table here is about it unless it says otherwise.
Lesson 8's network is lesson 7's taught to race, lesson 9's is lesson 8's
after practice at it, and lesson 10's is lesson 9's taught to race in a
hurry: all three are under [Racing](#racing), with how they do on
everything else.

**In short.** Each lesson added a skill. Lesson 4 paid for its new skill with
precision, lesson 5 won most of that back, lesson 6 made all of it work on
a battery that is not full, and lesson 7 added landing without taking
anything away:

| | Lesson 1 | Lesson 2 | Lesson 3 | Lesson 4 | Lesson 5 | Lesson 6 | Lesson 7 | PID |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hovering, still air: distance from the target | 1.8 cm | 1.3 cm | **0.9 cm** | 3.0 cm | 1.4 cm | 1.4 cm | 1.6 cm | 1.1 cm |
| The same, on a battery that is 60% full | 37 cm | 32 cm | 24 cm | 27 cm | 32 cm | 1.4 cm | 1.3 cm | **1.1 cm** |
| Hovering in a 4 m/s wind | 17.4 cm | 18.9 cm | 12.1 cm | 10.5 cm | 12.3 cm | 12.1 cm | 12.5 cm | **7.2 cm** |
| Path missions crossed, of 20 | 20 | 20 | 18 (2 crashes) | 20 | 20 | 20 | 20 | 20 |
| The nearest it came to anything on them | 15 cm | 27 cm | hit something | 10 cm | 6 cm | 3 cm | 2 cm | **32 cm** |
| Turns its nose where it is told | no | no | no | yes | yes | yes | yes | yes |
| Unknown courses explored, of 20 | cannot | cannot | cannot | 20 | 20 | 20 | 20 | 20 |
| Lands on a charging station when told, of 30 | not tried | not tried | not tried | not tried | not tried | 0 | 30 | 30 |
| Places visited in five working days, charging by itself | | | | | | 148 | **384** | 365 |

Lesson 7's network is the one supplied, because it can do everything: hover
within a centimetre or two, hold against wind, turn where it is told, follow
a path, explore, do all of that from a full battery down to a nearly flat
one, and land, stand and take off again when it is told to, which is what
lets it keep its own battery charged
(see [Landing, and charging by itself](#landing-and-charging-by-itself)). It
is lesson 6's network taught to land, and in the air the two fly almost
alike. It is not the best at each thing. Lesson 3's is still the most exact
hoverer, a little better than the PID in still air. Lesson 2's keeps furthest
from obstacles on a known path. Lesson 4's holds best in a strong wind. And
no network keeps its distance from obstacles the way the PID does: on the
full set of 205 courses lesson 7's network never crashed in still air, but it
came within 5 cm of something (2 cm on one of the 20 path missions), and
following a known path in a 4 m/s wind it crashed on three of the 205 (see
[Flying a planned path](#flying-a-planned-path) and [Exploring](#exploring)).

### The network against the PID controller

**Hovering.** 30 episodes, the same random tumbling starts for every pilot,
still air (`evaluate.py checkpoints/hover_latest.zip --episodes 30 --seed 5000`):

| Pilot | Crashes | Reward per episode | Within 15 cm after | Flies past by | Error over the last 5 s | Worst episode | Tilt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Network after lesson 1 | 0 / 30 | 1741 | 0.9 s | 2.9 cm | 1.8 cm | 7.4 cm | 0.5° |
| Network after lesson 2 | 0 / 30 | 1784 | 0.9 s | 3.0 cm | 1.3 cm | 2.4 cm | 0.5° |
| Network after lesson 3 | 0 / 30 | 1856 | 0.9 s | 3.6 cm | 0.9 cm | 1.6 cm | 0.5° |
| Network after lesson 4 | 0 / 30 | 1613 | 0.9 s | 4.1 cm | 3.0 cm | 13.0 cm | 0.6° |
| Network after lesson 5 | 0 / 30 | 1756 | 0.9 s | 2.8 cm | 1.4 cm | 3.8 cm | 0.6° |
| Network after lesson 6 | 0 / 30 | 1752 | 0.9 s | 2.8 cm | 1.4 cm | 3.6 cm | 0.6° |
| Network after lesson 7 | 0 / 30 | 1726 | 0.9 s | 3.0 cm | 1.6 cm | 9.2 cm | 0.6° |
| PID controller | 0 / 30 | 1876 | 1.1 s | 3.6 cm | 1.1 cm | 1.6 cm | 0.3° |

"Flies past by" is how far beyond the target the drone goes before coming
back, along the line it flew in on.

Lesson 7 did not set out to change any of this, and in 29 of the 30 episodes
it did not: it flies them as lesson 6's network does. In one it parks 9 cm
from its target. That turned out not to be new, and not to be lesson 7's
doing: over 100 other episodes lesson 6's network does the same in four, and
it is the camera picture that does it (see
[One hover in twenty](#one-hover-in-twenty-is-pushed-off-target-by-the-camera)).

**Thrown in hard**: from up to 1.5 m away at up to 2 m/s (add
`--spawn-radius 1.5 --spawn-speed 2`):

| Pilot | Crashes | Reward per episode | Within 15 cm after | Flies past by | Error over the last 5 s | Worst episode | Tilt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Network after lesson 1 | 0 / 30 | 1678 | 1.3 s | 4.5 cm | 1.7 cm | 6.8 cm | 0.5° |
| Network after lesson 2 | 0 / 30 | 1661 | 1.3 s | 4.6 cm | 1.4 cm | 6.4 cm | 0.6° |
| Network after lesson 3 | 0 / 30 | 1757 | 1.4 s | 3.8 cm | 1.0 cm | 4.1 cm | 0.5° |
| Network after lesson 4 | 0 / 30 | 1600 | 1.5 s | 5.1 cm | 1.9 cm | 5.4 cm | 0.6° |
| Network after lesson 5 | 0 / 30 | 1656 | 1.4 s | 4.0 cm | 1.4 cm | 4.4 cm | 0.5° |
| Network after lesson 6 | 0 / 30 | 1652 | 1.4 s | 4.4 cm | 1.3 cm | 2.6 cm | 0.5° |
| Network after lesson 7 | 0 / 30 | 1657 | 1.4 s | 4.2 cm | 1.3 cm | 2.5 cm | 0.5° |
| PID controller | 0 / 30 | 1803 | 1.6 s | 7.9 cm | 1.1 cm | 1.6 cm | 0.3° |

Thrown in hard, every network stops sooner than the PID and flies past the
target by less. Lesson 3's network also ends up closer to the target than the
PID. The PID still earns a little more reward, for flying more smoothly (less
spin, steadier throttles).

**Why lesson 4 hovers less exactly.** The average hides two different kinds
of episode. In about three out of four the lesson-4 network holds within 2 cm,
measured across the floor (the middle episode of the 30 is 1.6 cm from the
target), much like lesson 2.
The rest go wrong in one of two ways. In these tests nobody asks for a
heading; the PID then keeps the heading it has, but this network sometimes
goes on turning slowly, at up to 28° a second, and it wobbles while it turns.
Or it parks 5 to 8 cm to one side and stays there. Telling it to hold its
heading did not help (still 3.0 cm on average). The checkpoints show when the
precision went: halfway through lesson 4, with turning already learned, it
still hovered 1.4 cm from the target. It slipped as the wind was turned up.

**What lesson 5 did about it.** The cause turned out to be the practice
itself (the story is under [How it learned](#how-it-learned)): in lesson 4
every episode was interrupted every few seconds with something new to do with
the nose, so the network never again practised a long, undisturbed hover, and
slowly lost it. Lesson 5 gives turning practice in only half of the episodes.
After it, 28 of the 30 episodes end within 2 cm of the target (the middle one
is 1.1 cm off), nothing parks to one side any more, and the worst episode is
3.8 cm off where lesson 4's was 13 cm. In three episodes it still turns slowly
when nobody has asked it to, and two of those are its two worst.

**In wind.** A different steady wind in every episode, with gusts (add
`--wind 4`, or `--wind 2`; 20 episodes):

| Pilot | Crashes | Stays within 15 cm | From (the middle episode) | Error over the last 5 s, 4 m/s wind | Worst episode | Error, 2 m/s wind | Worst episode |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Network after lesson 1 | 0 / 20 | 9 of 20 | never | 17.4 cm | 42.1 cm | 7.9 cm | 19.4 cm |
| Network after lesson 2 | 0 / 20 | 8 of 20 | never | 18.9 cm | 48.1 cm | 7.4 cm | 21.7 cm |
| Network after lesson 3 | 0 / 20 | 13 of 20 | 17.0 s | 12.1 cm | 29.1 cm | 5.0 cm | 12.9 cm |
| Network after lesson 4 | 0 / 20 | 15 of 20 | 9.1 s | 10.5 cm | 27.5 cm | 4.9 cm | 10.0 cm |
| Network after lesson 5 | 0 / 20 | 12 of 20 | 18.1 s | 12.3 cm | 33.3 cm | 3.9 cm | 8.5 cm |
| Network after lesson 6 | 0 / 20 | 11 of 20 | 17.9 s | 12.1 cm | 33.0 cm | 4.0 cm | 8.5 cm |
| Network after lesson 7 | 0 / 20 | 11 of 20 | 18.5 s | 12.5 cm | 34.1 cm | 4.0 cm | 8.9 cm |
| PID controller | 0 / 20 | 17 of 20 | 14.2 s | 7.2 cm | 16.8 cm | 3.6 cm | 8.8 cm |

The two "within 15 cm" columns are for the 4 m/s wind: in how many of the 20
episodes the drone was inside 15 cm and stayed there to the end, and from
when, in the middle episode of the 20 (an episode still wandering in and out
at the end counts as "never"). The times are long for everybody, because a
gust now and then pushes a drone past that mark late in an episode, and the
clock starts again. (An earlier version of this table gave the middle one of
only the episodes that did stay, which made the networks look many times
quicker than the PID. They are not: the PID holds 15 cm in more episodes than
any network.)

Nobody crashed, but lessons 1 and 2 had never met wind and were pushed almost
half a metre off in the worst episodes. Lesson 3 is where the wind was taught,
and it shows. Lesson 5 gave back some of lesson 4's hold in the strongest
wind, and is the best network in a 2 m/s wind. The PID ends closest of all
because it can feel the wind (see
[Feeling the wind](#the-flight-controller-the-baseline)).

**Knocked hard in mid-hover.** At 8 s, a sudden shove of up to 1.5 m/s and a
spin of up to 4 rad/s (`--knock --episodes 20 --seed 2000`):

| Pilot | Crashes | Knocked off by | Worst | Back within 15 cm after | Worst | Error over the last 5 s |
| --- | --- | --- | --- | --- | --- | --- |
| Network after lesson 1 | 0 / 20 | 32 cm | 56 cm | 1.0 s | 1.6 s | 1.8 cm |
| Network after lesson 2 | 0 / 20 | 32 cm | 47 cm | 1.0 s | 2.8 s | 2.1 cm |
| Network after lesson 3 | 0 / 20 | 30 cm | 47 cm | 0.8 s | 1.0 s | 1.5 cm |
| Network after lesson 4 | 0 / 20 | 32 cm | 51 cm | 0.9 s | 1.4 s | 2.5 cm |
| Network after lesson 5 | 0 / 20 | 31 cm | 44 cm | 0.9 s | 1.4 s | 1.9 cm |
| Network after lesson 6 | 0 / 20 | 31 cm | 52 cm | 0.9 s | 1.4 s | 1.7 cm |
| Network after lesson 7 | 0 / 20 | 31 cm | 52 cm | 0.9 s | 1.4 s | 1.7 cm |
| PID controller | 0 / 20 | 39 cm | 63 cm | 1.3 s | 1.5 s | 1.1 cm |

Every network is knocked less far than the PID, and in the middle episode it
is back sooner. (The slowest single recovery in the table is lesson 2's, at
2.8 s.)

**Turning on the spot.** Hover, then face a heading 60° to 180° away, then
"look right round" for six seconds (`--turn --episodes 20 --seed 5000`):

| Pilot | Crashes | Faced it (within 10°, for good) | After | Heading error | Moved off its target by | Looks round at | Moved off by |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Networks after lessons 1 to 3 | were not taught to turn | | | | | | |
| Network after lesson 4 | 0 / 20 | 12 / 20 | 1.5 s | 6.5° | 9.0 cm | 72° per second | 13.3 cm |
| Network after lesson 5 | 0 / 20 | 19 / 20 | 1.6 s | 4.5° | 9.5 cm | 92° per second | 9.4 cm |
| Network after lesson 6 | 0 / 20 | 18 / 20 | 1.2 s | 4.5° | 8.8 cm | 92° per second | 8.8 cm |
| Network after lesson 7 | 0 / 20 | 18 / 20 | 1.3 s | 4.6° | 9.0 cm | 92° per second | 8.7 cm |
| PID controller | 0 / 20 | 20 / 20 | 1.0 s | 0.5° | 2.9 cm | 107° per second | 3.2 cm |

After lesson 4 the network turned the right way every time and got close,
6.5° off on average, but in 8 of the 20 trials it did not stay within 10° for
good. After lesson 5 it stays in 19 of the 20, is 4.5° off, and looks round
almost as fast as the PID. Lessons 6 and 7 did not set out to change the
turning, and hardly did (18 of the 20 each). All four drift about three times
as far as the PID while they turn. That is good enough to point a camera with a 100°
view, which is what the skill is for, and it is not as good as the PID.

**On a part-used battery.** Every test above starts on a full battery. As a
battery empties its voltage falls, and the same throttle lifts less: a hover
takes 62% throttle on a full battery, 68% at 60% charge, 76% at 20% and 79%
at 5%. The same hover test with the battery already part used (add
`--charge 0.6` and so on; 20 episodes, final error):

| Battery at the start | Network after lesson 5 | Network after lesson 6 | Network after lesson 7 | PID controller |
| --- | --- | --- | --- | --- |
| 100% | 1.5 cm | 1.4 cm | 1.3 cm | 1.1 cm |
| 80% | 8.7 cm | 1.4 cm | 1.3 cm | 1.1 cm |
| 60% | 32.1 cm | 1.4 cm | 1.3 cm | 1.1 cm |
| 40% | 76.1 cm | 1.3 cm | 1.4 cm | 1.1 cm |
| 20% | 135.0 cm | 1.3 cm | 1.4 cm | 1.1 cm |
| 5% | 188 cm, and 10 of the 20 crashed | 1.3 cm | 1.3 cm | 1.0 cm |

Before lesson 6, no network had ever started an episode on anything but a
full battery, and an episode uses about 2% of one. The network is told the
battery level; it had never had a reason to use it. So every one of them
hangs below its target once the battery has run down a little: at 60% charge
the networks from lessons 1 to 4 end 37, 32, 24 and 27 cm from the target.
The drift memory lets them push back a little, and that is used up by about
80% charge. The PID does not mind, because its height control adds up the
error for as long as it takes. Lesson 6 taught the network to read its
battery gauge. How is under
[Training the neural network](#training-the-neural-network), and why practice
alone could not is under [How it learned](#how-it-learned).

**A whole battery in one flight.** One hover, from a full battery until it is
flat 14.7 minutes later
(`evaluate.py checkpoints/hover_latest.zip --whole-battery --seed 5000`). The
distance from the target, averaged over the five seconds before each mark:

| Battery | Time in the air | Network after lesson 5 | Network after lesson 6 | Network after lesson 7 | PID controller |
| --- | --- | --- | --- | --- | --- |
| 90% | 1.6 min | 1.3 cm | 1.3 cm | 2.3 cm | 1.5 cm |
| 80% | 3.2 min | 7.0 cm | 0.8 cm | 0.8 cm | 0.9 cm |
| 60% | 6.3 min | 23.0 cm | 1.3 cm | 1.4 cm | 1.0 cm |
| 40% | 9.3 min | 67.0 cm | 1.2 cm | 1.4 cm | 1.1 cm |
| 20% | 12.1 min | 125.7 cm | 0.7 cm | 0.6 cm | 1.3 cm |
| 10% | 13.4 min | 159.4 cm | 1.0 cm | 1.1 cm | 1.2 cm |
| 5% | 14.1 min | 175.8 cm | 1.6 cm | 1.4 cm | 1.5 cm |
| 2% | 14.5 min | 193.3 cm | 2.0 cm | 1.9 cm | 1.0 cm |

A flight like this is how the problem was found in the first place: a hover
of five minutes instead of 20 seconds. Lesson 5's network ends this one almost
two metres below its target (the target happened to be high enough for it not
to reach the floor). Lesson 6's network was never more than 4.6 cm from its
target in the whole flight, lesson 7's never more than 4.2 cm, and the PID
never more than 3.1 cm. All three were still holding when the motors stopped.

### Closing the gap to the PID

The first network trained for this project hovered 4.6 cm from the target,
where the PID managed 0.9 cm. The reason was memory. The PID has integral
terms: a memory that slowly learns whatever small push is needed to cancel a
steady error. The network had none. It saw one instant of sensor readings and
reacted, so it could not know that it had been sitting a few centimetres to
one side for the last two seconds.

Two changes closed the gap, to 1.8 cm after lesson 1 and 0.9 cm after
lesson 3:

1. **The drift memory** (see [What the AI sees and does](#what-the-ai-sees-and-does)):
   three extra inputs that add up the error over time. This is the PID's
   integral term, handed to the network as a sensor.
2. **A reward for being exactly on target**, which fades within a few
   centimetres. Before, being 5 cm off cost almost nothing.

### One hover in twenty is pushed off target by the camera

Thirty episodes are few enough to be lucky. In the hovering table at the top,
lesson 6's worst episode ends 3.6 cm from its target and lesson 7's 9.2 cm:
it parks 8 to 11 cm to one side and stays there, with its drift memory nearly
full. So both networks were flown on 100 other episodes
(`--episodes 100 --seed 6000`):

| Pilot | Error over the last 5 s | The middle episode | Episodes that end more than 4 cm off | Worst episode |
| --- | --- | --- | --- | --- |
| Network after lesson 6 | 1.63 cm | 1.33 cm | 4 | 10.4 cm |
| Network after lesson 7 | 1.68 cm | 1.30 cm | 6 | 8.0 cm |

So it is not lesson 7's doing. Lesson 6's network parks to one side in four
episodes of the hundred, lesson 7's in the same four and two more, and the 30
episodes of the standard test happened to hold none of lesson 6's and one of
lesson 7's.

**It is the camera picture that does it.** Fly the same episodes again with
the picture blacked out and nothing else changed, and every one of them ends
0.6 to 1.7 cm from its target, for both networks. `--blind` adds that pilot
to any table. Over the first 60 of the hundred
(`evaluate.py checkpoints/hover_latest.zip --episodes 60 --seed 6000 --blind`):

| Pilot | Reward | Flies past by | Error over the last 5 s | Worst episode |
| --- | --- | --- | --- | --- |
| Lesson 7, with its camera | 1670 | 4.0 cm | 1.9 cm | 8.0 cm |
| Lesson 7, picture blacked out | **1867** | **2.5 cm** | **1.0 cm** | 2.5 cm |
| Lesson 6, with its camera | 1678 | 3.9 cm | 1.7 cm | 10.4 cm |
| Lesson 6, picture blacked out | 1867 | 2.5 cm | 1.0 cm | 2.3 cm |
| PID controller | 1881 | 3.3 cm | 1.1 cm | 1.6 cm |

Blind, the network hovers as exactly as the PID, and overshoots less.
Nothing in any lesson gives it a reason to look at the picture: the planner keeps it away
from obstacles, and the waypoint tells it where to go. But the picture is
still an input, and what the network makes of it leaks into the throttles. In
the parked episode above, changing only the picture moves one motor's
throttle by 7% of full throttle. The drift memory cancels most of that, and
now and then there is more than it can cancel.

This has only been measured, and only for hovering. Nothing has been changed
because of it: the supplied network flies with its camera, and every other
number in this file is with the camera. What to do about it is on the
[Roadmap](#roadmap).

### Flying a planned path

20 seeded courses of every kind, the course known in advance
(`evaluate.py checkpoints/hover_latest.zip --mission --episodes 20 --seed 0`).
No network was ever trained to follow a path. Each was trained to fly to a
waypoint and stop, and the path follower moves the waypoint:

| Pilot | Arrived | Crashes | Time | Closest it came to anything | Flies past the goal by | Error at the goal |
| --- | --- | --- | --- | --- | --- | --- |
| Network after lesson 1 | 20 / 20 | 0 | 5.3 s | 15 cm | 5.0 cm | 2.9 cm |
| Network after lesson 2 | 20 / 20 | 0 | 4.7 s | 27 cm | 1.9 cm | 3.8 cm |
| Network after lesson 3 | 18 / 20 | 2 | 5.0 s | hit something | 1.9 cm | 2.4 cm |
| Network after lesson 4 | 20 / 20 | 0 | 5.5 s | 10 cm | 3.5 cm | 4.0 cm |
| Network after lesson 5 | 20 / 20 | 0 | 5.0 s | 6 cm | 5.2 cm | 5.2 cm |
| Network after lesson 6 | 20 / 20 | 0 | 4.8 s | 3 cm | 4.9 cm | 5.6 cm |
| Network after lesson 7 | 20 / 20 | 0 | 4.8 s | 2 cm | 5.5 cm | 5.5 cm |
| PID controller | 20 / 20 | 0 | 5.2 s | 32 cm | 5.4 cm | 2.5 cm |

Lesson 2 practised among obstacles of every kind, and it shows here: the
closest approach went from 15 cm to 27 cm.

**Lesson 3 went backwards, and only this test showed it.** On every hovering
test it was the best network so far. On these courses it crashed twice, both
times among hills. Watching it fly explained why. To hold its place against a
4 m/s wind it had learned to lean hard and fast. Chasing a moving waypoint it
did the same: it leaned up to 63° (the PID leans 27°), and a drone leaning
that far has little lift left to hold it up. It sank as much as 80 cm below
its path, into the hills.

Nothing in the reward had been against that. So two costs were added before
lesson 4: one for leaning more than 30°, and one for being above or below the
waypoint's height (see [the reward table](#what-the-ai-sees-and-does)). On
seven of the courses, the two crashes among them, the lesson-4 network leans
at most 32° and sinks at most 22 cm, and it crosses all 20. Lesson 5 is the
same (33° and 24 cm). Both still pass closer to things than lesson 2 did.

**The same courses in a 4 m/s wind** (add `--wind 4`):

| Pilot | Arrived | Crashes | Ran out of time | Time | Closest it came to anything | Error at the goal |
| --- | --- | --- | --- | --- | --- | --- |
| Network after lesson 1 | 19 / 20 | 1 | 0 | 12.9 s | hit something | 19.8 cm |
| Network after lesson 2 | 16 / 20 | 1 | 3 | 14.0 s | hit something | 14.9 cm |
| Network after lesson 3 | 18 / 20 | 2 | 0 | 9.3 s | hit something | 13.0 cm |
| Network after lesson 4 | 18 / 20 | 2 | 0 | 8.8 s | hit something | 11.4 cm |
| Network after lesson 5 | 19 / 20 | 1 | 0 | 7.5 s | hit something | 14.0 cm |
| Network after lesson 6 | 18 / 20 | 2 | 0 | 7.3 s | hit something | 13.9 cm |
| Network after lesson 7 | 18 / 20 | 2 | 0 | 7.9 s | hit something | 12.6 cm |
| PID controller | 20 / 20 | 0 | 0 | 6.1 s | 23 cm | 11.0 cm |

No network is safe on a path in strong wind. They learned to hover in wind,
not to keep to a path in it, and the planned path may pass as little as 25 cm
clear of the obstacles: a gust at the wrong moment is enough. The PID gets
through because it feels the wind and leans against it before it has been
blown far.

On the full set of 205 courses in the same wind, the PID arrived on all 205
without a crash. Its closest call was 7 cm, on a course of walls. The lesson-5
network arrived on 201. It crashed on three (two courses of walls and one of
pillars), and on two more it passed within 1 cm of something without touching
it. On the last one it reached the goal in 5 s and then could not hold still
enough to count: the wind kept it roughly 20 to 60 cm away for the rest of the
45 s, and "arrived" means within 15 cm. The PID, on the same course in the same
wind, was inside 15 cm after 7 s.

Lesson 6 changed none of this, and was not meant to. Its network arrived on
200 of the 205. It crashed on four: the same two courses of walls, one of
pillars, and one of scatter, which is one of the two that lesson 5's network
had passed within 1 cm of. One more it did not finish in its 45 s.

Nor did lesson 7. Its network arrived on 201. It crashed on three of lesson
6's four (the two courses of walls and the one of scatter), passed 2 cm clear
on the fourth, and did not finish one course of pillars in time.

### The big room, and goals anywhere in it

`--room big` flies missions in the game's room (16 x 12 x 5 m, four times the
floor of the practice room), and `--anywhere` puts the start and the goal
anywhere in it, at least 9 m apart, and not at opposite ends. The networks
never practised in a room this size. The supplied network and the PID
controller, on the same courses
(`evaluate.py checkpoints/hover_latest.zip --mission --room big --anywhere --episodes 40 --seed 500`,
then 20 with `--terrain everything`, then 20 with `--explore`):

| Courses | Pilot | Arrived | Crashes | Time | Path | Closest it came to anything |
| --- | --- | --- | --- | --- | --- | --- |
| 40 of the five kinds it practised on, map known | Network after lesson 7 | 39 / 40 | 1 | 8.5 s | 12.7 m | hit something |
| | PID controller | 40 / 40 | 0 | 8.9 s | 12.7 m | 24 cm |
| 20 of `everything`, map known | Network after lesson 7 | 20 / 20 | 0 | 9.2 s | 13.5 m | 15 cm |
| | PID controller | 20 / 20 | 0 | 9.6 s | 13.5 m | 31 cm |
| 20 of the five kinds, exploring | Network after lesson 7 | 20 / 20 | 0 | 13.1 s | 14.3 m flown | 25 cm |
| | PID controller | 20 / 20 | 0 | 14.6 s | 13.9 m flown | 29 cm |

The network crashed on mission 502 (pillars) with the map known, and that
crash has not been looked into. It cuts its corners as closely here as it
does in the small room, and here the paths are more than twice as long.
(Exploring, it used to crash on mission 514, among hills. Since the
explorer was made more careful about climbing, after the first audit, it
crosses that course, and with that one rule switched off again it crashes
there again: see [Exploring](#exploring).)

### Exploring

205 seeded courses the drone was told nothing about, flown by the PID
controller (`evaluate.py --pid --mission --explore --episodes 80 --seed 100`,
and 25 of each kind with `--terrain walls --seed 300` and so on). For
comparison, the same courses flown with the map known in advance:

| Courses | Arrived | Crashes | Gave up | Time (map known) | Time (exploring) | Closest (map known) | Closest (exploring) | Plans per course |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 80 of any kind | 80 / 80 | 0 | 0 | 5.2 s | 7.7 s | 25 cm | 22 cm | 3.1 |
| 25 walls | 25 / 25 | 0 | 0 | 6.1 s | 9.0 s | 24 cm | 29 cm | 6.2 |
| 25 mixed | 25 / 25 | 0 | 0 | 5.3 s | 8.1 s | 27 cm | 28 cm | 3.6 |
| 25 pillars | 25 / 25 | 0 | 0 | 5.1 s | 7.3 s | 34 cm | 33 cm | 2.4 |
| 25 hills | 25 / 25 | 0 | 0 | 4.7 s | 7.9 s | 49 cm | 29 cm | 3.6 |
| 25 scatter | 25 / 25 | 0 | 0 | 4.8 s | 7.3 s | 39 cm | 38 cm | 1.3 |

Exploring takes about half as long again, because the drone flies more slowly
and has to stop and look. It kept about as far from the obstacles as the drone
that knew the course. On one course of hills (308) it flew down into a hollow
that it could see no way out of, went back the way it had come and found
another way. That one flight took 24 s, which is why the hills take longer
than the rest. More about it under the table of the explorer's versions,
below.

**The network exploring.** From lesson 4 on the network can point its camera
where the explorer asks, so it can fly these too
(`evaluate.py checkpoints/hover_latest.zip --mission --explore --episodes 20 --seed 0`,
and with `--wind 4`):

| Pilot | Air | Arrived | Crashes | Gave up | Time | Closest it came to anything | Error at the goal | Plans per course |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Network after lesson 4 | still | 20 / 20 | 0 | 0 | 7.5 s | 18 cm | 4.8 cm | 3.1 |
| Network after lesson 5 | still | 20 / 20 | 0 | 0 | 7.4 s | 22 cm | 5.8 cm | 3.0 |
| Network after lesson 6 | still | 20 / 20 | 0 | 0 | 7.1 s | 5 cm | 5.1 cm | 2.6 |
| Network after lesson 7 | still | 20 / 20 | 0 | 0 | 7.2 s | 7 cm | 5.4 cm | 3.0 |
| PID controller | still | 20 / 20 | 0 | 0 | 7.7 s | 33 cm | 2.4 cm | 3.1 |
| Network after lesson 4 | 4 m/s wind | 19 / 20 | 1 | 0 | 9.9 s | hit something | 11.7 cm | 2.4 |
| Network after lesson 5 | 4 m/s wind | 20 / 20 | 0 | 0 | 10.5 s | 10 cm | 11.4 cm | 2.4 |
| Network after lesson 6 | 4 m/s wind | 20 / 20 | 0 | 0 | 11.0 s | 9 cm | 10.6 cm | 2.5 |
| Network after lesson 7 | 4 m/s wind | 20 / 20 | 0 | 0 | 9.1 s | 10 cm | 12.6 cm | 2.5 |
| PID controller | 4 m/s wind | 20 / 20 | 0 | 0 | 11.2 s | 6 cm | 13.1 cm | 2.5 |

This is the whole project working together: a neural network turning sensor
readings into four throttles, a map it builds from its own camera, and a
planner that only sends it where the camera has looked. In still air the
networks are a little quicker than the PID, and they pass closer to the
obstacles.

**On all 205 courses.** Twenty courses are not many, so the three networks
that can turn flew the full set as well, exploring and with the map known.
Each cell is how many courses it crossed, and the nearest it came to anything.

Exploring:

| Courses | Lesson 4 | Lesson 5 | Lesson 6 | Lesson 7 | PID |
| --- | --- | --- | --- | --- | --- |
| 80 of any kind | 79, one crash | 80, 10 cm | 80, 14 cm | 80, 8 cm | 80, 22 cm |
| 25 walls | 25, 15 cm | 25, 14 cm | 25, 11 cm | 25, 22 cm | 25, 29 cm |
| 25 mixed | 25, 19 cm | 25, 18 cm | 25, 15 cm | 25, 16 cm | 25, 28 cm |
| 25 pillars | 25, 7 cm | 25, 16 cm | 25, 19 cm | 25, 19 cm | 25, 33 cm |
| 25 hills | 25, 39 cm | 25, 31 cm | 25, 33 cm | 25, 34 cm | 25, 29 cm |
| 25 scatter | 25, 16 cm | 25, 12 cm | 25, 17 cm | 25, 15 cm | 25, 38 cm |

With the map known:

| Courses | Lesson 4 | Lesson 5 | Lesson 6 | Lesson 7 | PID |
| --- | --- | --- | --- | --- | --- |
| 80 of any kind | 80, 1 cm | 80, 5 cm | 80, 7 cm | 80, 7 cm | 80, 25 cm |
| 25 walls | 25, 2 cm | 25, 3 cm | 25, 6 cm | 25, 5 cm | 25, 24 cm |
| 25 mixed | 25, 9 cm | 25, 12 cm | 25, 15 cm | 25, 12 cm | 25, 27 cm |
| 25 pillars | 25, 8 cm | 25, 12 cm | 25, 13 cm | 25, 11 cm | 25, 34 cm |
| 25 hills | 25, 33 cm | 25, 29 cm | 25, 36 cm | 25, 37 cm | 25, 49 cm |
| 25 scatter | 25, 5 cm | 25, 8 cm | 25, 11 cm | 25, 8 cm | 25, 39 cm |

After lesson 5, and again after lessons 6 and 7, the network made all 410
flights without a crash: 205 courses explored, and the same 205 with the map
known. Lesson 4's crashed once, exploring among pillars. No flight ended
with the drone giving up. Two came close to it, and took far longer than
any other: the lesson-5 network on a course of pillars (113, 34 s) and the
PID on a course of hills (308, 24 s). What they did instead is under the
table of the explorer's versions, below. Exploring, the lesson-7 network takes
6.4 to 8.3 s a course where the PID takes 7.3 to
9.0 s.

No network keeps its distance the way the PID does. The PID is never closer
than 22 cm to anything. The lesson-5 network came within 3 cm, the lesson-6
network within 6 cm and the lesson-7 network within 5 cm. They come closest
with the map known, when they fly faster (1.3 to 1.5 m/s against 1.0 m/s). The planner leaves 25 cm of
clear air round the drone, and the networks stray from the planned line by up
to 34 cm (lesson 5) and 40 cm (lesson 4), measured on seven of the courses.

**Exploring in wind is not safe yet.** On the full 205 courses in a 4 m/s
wind, the PID arrived on 204 and crashed once (among hills). On a course of
walls it passed 1 cm from something; nothing else came closer than 16 cm.
The lesson-5 network arrived on 203. It did not crash: two courses, one of
hills and one mixed, it did not finish in time, and on three others it
passed within 3, 3 and 4 cm of something. The lesson-6 network arrived on
204. It crashed once, on a course of walls, and passed within 1 cm and 3 cm
of something on two others. The lesson-7 network arrived on all 205. It
did not crash, but on a mixed course it passed less than half a centimetre
from something, and on a course of walls 2 cm. On the twenty courses of
the table above, the lesson-4 network crashed once and the PID passed 6 cm
from a wall. The explorer's rules keep it out of space it has not looked
at. They leave no extra room for being blown about.

All three networks did better exploring in wind (no crash, one and none) than
on a known path in the same wind (three, four and three). Exploring, they fly at 0.6 to
0.8 m/s. On a known path they fly at 0.9 to 1.1 m/s. (The lesson-4 network has
only flown the 20-course set in wind.)

How the explorer got to where it is, on the same 180 to 205 courses in still
air:

| Version | Crashes | Did not arrive | Closest call |
| --- | --- | --- | --- |
| 1. Plan hopefully through unseen space; plan again when blocked | 7 of 180 | not known (see below) | 2 cm |
| 2. Only go where the camera can check first; look round; give up safely | 0 of 205 | 7 | 12 cm |
| 3. Map surfaces where they were measured, not by whole cubes | 0 of 205 | 0 | 1 cm |
| 4. Mind your head: stay below space nobody has looked at | 0 of 205 | 0 | 22 cm |
| The same, with today's flight controller (it feels the wind) and navigator | 0 of 205 | 0 | 28 cm |
| 5. Never climb past space beside the drone that nobody has looked at | 0 of 205 | 1 | 22 cm |
| 6. Before giving up: look from somewhere else, or go back the way it came | 0 of 205 | 0 | 22 cm |

Version 1 also had a bug in its own scoring: a drone that was stuck in front
of a wall counted as "arrived". Version 2 stopped the crashes but lost its way
7 times (4 ran out of time, 3 gave up): its map made every obstacle up to
25 cm fatter than it was, which closed real gaps. Version 3 fixed the map and
found every way through, and then showed one more blind spot: it once passed
1 cm under the top of a doorway that had been just above the camera's view.
Version 5 was added after the first audit. The drone is wider than one cube
of the map, and rising, it looks ahead and down, never at what it is rising
past. So it may only climb where every cube round it has been looked at.
That rule cost one course in 205. On a course of hills (308) the drone flew
down into a hollow a metre across, through a gap that the map, once it had
seen the hills on both sides, called too narrow to fly back through. To get
out it had to climb, and it may only climb into air it has looked at, with
the air round it and the air above it. From inside a hollow that small the
camera, which sees no higher than 20° above level, never gets that far up.
So the drone gave up and hovered there. Versions 1 to 4 crossed that
course. (The lesson-5 network stopped the same way on one course of
pillars, 113, in a corner a metre and a half across. With rule 5 switched
off, both crossed their course again, and the lesson-7 network crashed
again on the big-room course that the rule gets it across.)

Version 6 is what a person would do: step back for a better look. Before
it gives up, the drone works out which unseen cubes are keeping it down and
whether any spot it can reach has them in view. To see a cube half a metre
higher than itself, the camera has to be a metre and a half away. On
course 113 the far corner of the pocket is that far: the lesson-5 network
flies there, turns round, sees the way up and crosses the course in 34 s.
In the hollow of course 308 no spot is. Then the drone goes back the way it
came, along its own track, which it knows is clear whatever the map says.
The PID flies back out through the gap, looks round from where it was
before, climbs there, and crosses the course in 24 s, never closer than
32 cm to anything. Every other flight in these tables is the same as it was
under version 5, to the last digit: the new rule only comes into it where
the drone would otherwise have given up.

The PID then explored 2,820 courses that nobody had looked at before: 300 of
any kind and 300 of each of the five kinds (courses 1000 to 1299), 900 more
of hills (2000 to 2899), and 120 of any kind in the big room. It arrived on
2,815, did not crash, and gave up on 5. All five are courses of hills where
the drone starts at the bottom of a hollow about a metre across. Version 6
got it out of one hollow that was a little wider (course 1228: it looked
from the far side and saw the way). In those five there is no far side to
look from, and no way it came in by. See the limits, below.

Some hand-built rooms, to see what it does when it gets hard (PID controller):

| Room | What happened |
| --- | --- |
| A wall right across, no way through | Looked round, climbed for a better look, looked round again, then gave up and hovered (26 s) |
| The same wall with a door at one side | Found the door: 7 s |
| A window high in the wall (2.0 to 3.6 m up) | Climbed where it had looked, found the window: 15 s |
| A 2 m wall with a gap over the top | Over the top: 15 s |
| Empty room, goal 2.4 m higher than the start and almost straight above it | Climbed through space it had seen: 13 s |
| Shut in a pen with walls 2 m tall, 2.75 by 2.5 m inside | Looked round, flew to the far side to look back at the air over the pen, climbed out: 30 s. (Version 5 gave up after 17 s.) |
| The same pen with walls 2.5 m tall | To and fro three times, a little higher each time, and out over the top: 59 s |
| The 2 m pen with a lid on it | Went for a look twice, saw the lid, gave up and hovered (17 s) |
| A pen 2 m tall and only 2 by 2 m inside | Nowhere far enough back to look from: gave up and hovered (7 s) |

**Limits.** These are worth knowing:

- Every course in this table fits in one 8 × 6 × 4 m room. In the game's
  room, four times that size, this same explorer is the autopilot's "own map"
  level: how it does there is under [Fly it yourself](#fly-it-yourself).
- The "mind your head" rule is a preference, not a guarantee. Where the only
  way on runs right under unseen space, the drone takes it.
- A drone that starts at the bottom of a hollow less than about a metre and
  a half across cannot get out of it, though the way out is straight up. The
  camera cannot look up, nowhere in the hollow is far enough back to see the
  air above it, and there is no way it came in by to go back along. It gives
  up and hovers: on 5 of the 2,820 new courses above, all five of them among
  the 1,200 courses of hills. The drone has a rangefinder on its back that
  looks straight up, which the pilot with no map already climbs by. The
  explorer does not use it yet.
- Going for a look takes time: up to eight trips for one goal, each with a
  full turn at the end of it. In a room with truly no way through, the drone
  can spend that long before it gives up.
- The map never forgets, so an obstacle that moved away would stay on it.
- In strong wind it can be blown into something (see above).
- The networks pass much closer to obstacles than the PID does. In still
  air, lesson 4's crashed once in 205 unknown courses. Lesson 5's, 6's and
  7's did not, and their closest calls while exploring were 10 cm, 11 cm and
  8 cm (on the twenty courses of the first table, 22 cm, 5 cm and 7 cm). In a 4 m/s wind lesson 5's passed 3 cm from something
  twice, lesson 6's hit a wall, and lesson 7's passed less than half a
  centimetre from something without touching it.

### Fully aware, or its own map

`evaluate.py` has the first two of the game autopilot's three levels.
`--aware` gives the pilot perfect instruments (no noise, no bias, no drift)
and, on a mission, the whole course in advance. `--explore` gives it the
ordinary instruments and a course it has to map with its camera, which is the
test under [Exploring](#exploring). Without either, the instruments are the
ordinary ones and the course is known: that is every other table in this
file. The third level, sensors only, has no path for these pilots to follow:
it is flown by the game's autopilot
([Finding the way with no map](#finding-the-way-with-no-map)).

Hovering, the same 30 episodes as the first table
(`evaluate.py checkpoints/hover_latest.zip --episodes 30 --seed 5000 --aware`):

| Pilot | Instruments | Reward | Flies past by | Error over the last 5 s | Worst episode |
| --- | --- | --- | --- | --- | --- |
| Network after lesson 7 | ordinary | 1726 | 3.0 cm | 1.6 cm | 9.2 cm |
| Network after lesson 7 | perfect | 1777 | 2.4 cm | 1.1 cm | 6.1 cm |
| Network after lesson 7 | perfect, and the camera picture blacked out (`--blind`) | 1969 | 2.1 cm | 0.4 cm | 0.5 cm |
| PID controller | ordinary | 1876 | 3.6 cm | 1.1 cm | 1.6 cm |
| PID controller | perfect | 2119 | 3.0 cm | 0.0 cm | 0.0 cm |

With perfect instruments the PID's error is gone: all of its 1.1 cm was
sensor noise. The network keeps 1.1 cm of its 1.6 cm, and its bad episode is
still there. Better instruments do not cure that part, because it comes from
the camera picture
([shown above](#one-hover-in-twenty-is-pushed-off-target-by-the-camera)):
black the picture out as well and the network is 0.4 cm from its target, and
never more than 0.5 cm.

The same 20 missions as under [Flying a planned path](#flying-a-planned-path)
(`... --mission --episodes 20 --seed 0 --aware`):

| Pilot | Instruments | Arrived | Time | Closest it came to anything | Flies past the goal by | Error at the goal |
| --- | --- | --- | --- | --- | --- | --- |
| Network after lesson 7 | ordinary | 20 / 20 | 4.8 s | 2 cm | 5.5 cm | 5.5 cm |
| Network after lesson 7 | perfect | 20 / 20 | 4.9 s | 2 cm | 4.7 cm | 5.3 cm |
| PID controller | ordinary | 20 / 20 | 5.2 s | 32 cm | 5.4 cm | 2.5 cm |
| PID controller | perfect | 20 / 20 | 5.2 s | 34 cm | 5.6 cm | 1.7 cm |

On a path, perfect instruments change almost nothing for either pilot. How
close the network cuts its corners is how it flies, and not what it is told.

### Landing, and charging by itself

**The landing test**
(`evaluate.py checkpoints/hover_latest.zip --land --episodes 30 --seed 3000`).
The drone hovers with its battery at 30%. A charging station is on clear
floor within a metre of it. After 5 s it is sent there: first to a point
60 cm above the station, and once it is over it (within 10 cm and slow, or
after 6 s whatever happens) it is told to land. Ten seconds after being sent
it is told to take off and go back up to its target. Standing on the station
for five seconds fills the battery.

| Pilot | Air | Landed on the station | Standing after | Touchdown | Hardest | Off the middle of the station | Worst | Battery afterwards | Error back at the target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Network after lesson 6 | still | 0 / 30 | never | 0.07 m/s | 0.20 m/s | 6.9 cm | 10.7 cm | 52% | 2.7 cm |
| Network after lesson 7 | still | 30 / 30 | 3.1 s | 0.18 m/s | 0.32 m/s | 6.2 cm | 15.7 cm | 100% | 2.9 cm |
| PID controller | still | 30 / 30 | 2.8 s | 0.56 m/s | 0.59 m/s | 2.0 cm | 4.3 cm | 100% | 1.2 cm |
| Network after lesson 6 | 4 m/s wind | 0 / 30 | never | 0.09 m/s | 0.24 m/s | 19.3 cm | 48.5 cm | 33% | 13.3 cm |
| Network after lesson 7 | 4 m/s wind | 29 / 30 | 4.0 s | 0.17 m/s | 0.34 m/s | 12.5 cm | 31.9 cm | 93% | 10.3 cm |
| PID controller | 4 m/s wind | 30 / 30 | 3.3 s | 0.57 m/s | 0.65 m/s | 6.6 cm | 16.1 cm | 99% | 6.8 cm |
| Network after lesson 7 | still, battery at 5% (`--charge 0.05`) | 30 / 30 | 3.1 s | 0.18 m/s | 0.30 m/s | 6.0 cm | 14.8 cm | 100% | 2.8 cm |
| PID controller | still, battery at 5% | 30 / 30 | 2.8 s | 0.56 m/s | 0.59 m/s | 1.9 cm | 4.1 cm | 100% | 1.2 cm |

Lesson 6's network does most of a landing and not the end of it. Told to land
(it cannot be told: it has no input for that, so it is simply sent to the
spot on the floor), it comes down, touches at 7 cm a second, and hovers there
at full hover throttle with its feet brushing the floor. The station charges
a drone only while it stands on its legs, so its battery is at 52% after ten
seconds, where one that stands still has 100% after five.

Lesson 7's network stands on the station in every still-air landing, three
seconds after being sent, with its rotors idling at a sixth of hover
throttle. It touches down three times as softly as the PID (0.18 m/s against
0.56 m/s) and less exactly (6 cm from the middle against 2 cm; the station
reaches 50 cm). The one landing it missed in the wind: gusts held it 30 to
46 cm from the spot for the six seconds it is given to get over it, it was
sent down anyway, and it was still 11 cm off the floor when its ten seconds
were up. Nobody crashed in any of these.

**Working days**
(`evaluate.py checkpoints/hover_latest.zip --charging --episodes 5 --minutes 5 --seed 7`).
This is what landing is for. The drone starts standing on a charging station
in a seeded course and works for five minutes: it flies along a planned path
to a place picked at random, then to the next, and so on. When its battery
gauge is down to 30% it leaves for the station, is flown over it, is told to
land, stands there until the gauge says full, and goes back to work
(`Rounds` in `controllers/navigator.py`; it goes by the drone's own sensors
only). The battery runs down ten times as fast as a real one, so that is a
trip to the station about once a minute. Five days, on courses 7 to 11:

| Pilot | Air | Days that ended in a crash | Places visited | Trips to the station that ended with a full battery | Landings given up and begun again | Lowest the battery got | A stop takes | Touchdown | Off the middle of the station |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Network after lesson 6 | still | 1 of 5: the battery ran flat | 148 | 4 of 6 | 45 | 0% | 130 s | 0.59 m/s | 5.8 cm |
| Network after lesson 7 | still | 0 of 5 | 384 | 20 of 20 | 0 | 22% | 9.2 s | 0.14 m/s | 6.3 cm |
| PID controller | still | 0 of 5 | 365 | 20 of 20 | 0 | 21% | 9.2 s | 0.56 m/s | 8.7 cm |
| Network after lesson 6 | 4 m/s wind | 5 of 5: the battery ran flat | 67 | 0 of 5 | 4 | 0% | | | |
| Network after lesson 7 | 4 m/s wind | 2 of 5 | 231 | 12 of 13 | 0 | 14% | 9.9 s | 0.14 m/s | 10.4 cm |
| PID controller | 4 m/s wind | 1 of 5 | 273 | 17 of 17 | 0 | 18% | 10.7 s | 0.57 m/s | 8.1 cm |

In still air the network keeps itself going for as long as it is left to:
twenty trips to the station, twenty full batteries, never below 22%, and a
stop costs it nine seconds, five of them charging. It gets round more places
than the PID in the same time (384 against 365), because it flies a path
faster, and for the same reason it passes closer to things (10 cm at the
nearest, against the PID's 23 cm).

Lesson 6's network shows what the lesson was for. It gets to the station,
and then scrapes about on it: a landing is given up after 15 s without a
charge and begun again, 45 times in five days. Four of its six trips did end
with a full battery, when its feet happened to stay down for long enough. On
one day they never did: the battery went flat after a minute and a half, and
the drone fell (the 0.59 m/s in the table is mostly that fall). A stop took
over two minutes on average, so it visited 148 places where lesson 7's
visited 384. In a wind it never charged at all, and every day
ended with a flat battery and a fall, after a minute and a half.

**In a 4 m/s wind the network is not safe on a working day**, for the reason
it is not safe on any path in that wind (see
[Flying a planned path](#flying-a-planned-path)): both of its crashes were
into walls on the way from one place to the next, on the two courses of walls
among the five. On one of those two the PID crashed as well. The landings
themselves went well in the wind: 12 of 13 trips ended with a full battery,
and the thirteenth was still under way when that day's five minutes ran out.

### Racing

Three laps from the pad, in the huge room, on courses nobody was trained on
(`evaluate.py checkpoints/lessons/10_faster.zip --race --episodes 30 --seed 1`
flies the racing pilot, the racing pilot in a hurry, the network and the
PID controller round the same thirty):

| | Finished, of 30 | A typical race | Typical lap | Best lap | Typical top speed | Furthest off the line | Nearest to a gate's frame |
| --- | --- | --- | --- | --- | --- | --- | --- |
| The game's racing pilot | 30 | 40.6 s | 13.5 s | 12.2 s | 14.3 m/s | 1.1 m | 1.18 m |
| Lesson 8's network (taught by it) | 30 | 41.7 s | 13.9 s | 12.5 s | 13.7 m/s | 1.3 m | 0.96 m |
| Lesson 9's network (practised) | 30 | 39.9 s | 13.3 s | 12.2 s | 13.9 m/s | 1.5 m | 1.14 m |
| The racing pilot in a hurry (`T`) | 30 | 32.9 s | 11.0 s | 10.0 s | 17.1 m/s | 1.2 m | 1.07 m |
| **Lesson 10's network** (taught by it) | 30 | **33.1 s** | 11.0 s | 10.1 s | 17.1 m/s | 1.3 m | 0.97 m |
| PID controller | 0 inside the 150 s a race is given | | 65.4 s | 57.0 s | 2.4 m/s | 1.0 m | 1.01 m |

Nobody crashed and nobody missed a gate. The PID controller is not shown
how fast to fly and flies the line as it flies any path; lesson 7's network,
never taught to race, does much the same (on three courses: laps of 69 s,
at 3.1 m/s). Lesson 8's teacher, the racing pilot keeping nothing between
steps (see [How it learned](#how-it-learned)), laps in 14.0 s over sixty
courses, and lesson 8's network flies as that teacher does. Flying the
first twelve of these courses, lesson 9's network had its nose typically 13°
off the way it was going, and less than 22° for nine tenths of the time
(lesson 8's: 12° and 21°).

**Lesson 10's network flies as its own teacher does**, the racing pilot in
a hurry: 0.2 s behind it over a race, and 6.8 s ahead of lesson 9's
network, a sixth of the race. It is not as tidy about it, and nor is its
teacher. The four of them round the first twelve courses:

| Courses 1 to 12 | Nose off the way it is going: typically; under, nine tenths of the time | Lean: typically; over, a tenth of the time; most | Speed: typically; most |
| --- | --- | --- | --- |
| The game's racing pilot | 13°; 22° | 46°; 54°; 59° | 10.6 m/s; 15.5 m/s |
| Lesson 9's network | 13°; 22° | 45°; 54°; 66° | 10.7 m/s; 14.6 m/s |
| The racing pilot in a hurry | 18°; 36° | 54°; 69°; 80° | 12.9 m/s; 18.0 m/s |
| Lesson 10's network | 18°; 34° | 54°; 69°; 82° | 12.9 m/s; 18.1 m/s |

(The pilot in a hurry is allowed 70°; it goes past that for a moment as it
throws itself from one bend into the next, and so does the network.)

**Is lesson 9 really faster?** It was picked from its run's checkpoints by
its times on courses 1 to 12, which are among those thirty. So the racing
pilot and the two networks were raced again on thirty courses that had been
used for nothing, 101 to 130:

| Courses 101 to 130 | Finished | A race, on average | Typical lap | Best lap |
| --- | --- | --- | --- | --- |
| The game's racing pilot | 30 | 40.4 s | 13.4 s | 12.0 s |
| Lesson 8's network | 30 | 41.6 s | 13.8 s | 12.4 s |
| **Lesson 9's network** | 30 | **40.2 s** | 13.3 s | 12.4 s |

Practice took 1.4 s off a race on average, 3.5%. Not off every race:
lesson 9's network was faster than lesson 8's on 26 of the 30 courses, by up
to 2.7 s, and slower on four, by 1.3 s on course 106 and by less than 0.2 s
on the other three. Against the game's racing pilot, lesson 8's network was
behind on every one of the thirty, and lesson 9's is level: ahead on 17,
behind on 13, between 1.6 s ahead and 2.3 s behind, 0.2 s ahead on average.
What the teacher gave up to be something a network can copy (half a second
a lap), practice won back.

That is as far as this practice went: a second million steps with the same
settings made the network slower again (see
[How it learned](#how-it-learned)).

**And lesson 10?** There was only the one network to pick, but its teacher's
settings were chosen by racing it (on courses 201 to 330), so it was raced
on the same thirty unused courses:

| Courses 101 to 130 | Finished | A typical race | Typical lap | Best lap | Typical top speed | Furthest off the line | Nearest to a gate's frame |
| --- | --- | --- | --- | --- | --- | --- | --- |
| The game's racing pilot | 30 | 40.2 s | 13.4 s | 12.0 s | 14.3 m/s | 1.3 m | 1.18 m |
| The racing pilot in a hurry | 30 | 32.9 s | 11.0 s | 9.7 s | 16.9 m/s | 1.3 m | 0.90 m |
| **Lesson 10's network** | 30 | **33.0 s** | 11.0 s | 9.7 s | 16.9 m/s | 1.7 m | 0.88 m |

On average a race took lesson 10's network 33.1 s there and lesson 9's
40.2 s. It was the faster of the two on every one of the thirty, by
between 5.3 and 9.1 s. It gives a little room for that: at its nearest it
passed 0.88 m from a gate's frame, where lesson 9's network passed 0.98 m
(the opening is 5 m across).

**On a battery that is running down** the hurry goes out of it, as it
should: there is less thrust to lean with. From the pad on fifteen more
courses (401 to 415), lesson 10's network finished fifteen races of fifteen
from a battery 30% full, in 40.0 s on average, and fifteen of fifteen from
one 20% full, lower than anything in its lesson, in 41.5 s; it was never
nearer than 1.17 m to a frame in either. Its teacher is less sure of
itself down there than the network turned out to be: on thirty courses
(301 to 330) it finished every race from 30% (41.2 s), from 20% (43.0 s,
where the plain racing pilot of lesson 8 takes 46.2 s) and from 15%
(44.0 s), but passed 0.58 m from a frame at 20% and 0.42 m at 15%. From 5%
nobody gets round, in a hurry or not: the battery is flat before the race
is over.

**And everything else.** A network that has learned to race is only worth
having if it still does what it did. The networks from lessons 7 to 10 on
the tests of the sections above, and the PID controller beside them.
(Lessons 7, 8 and 9 were measured together, with the code as it was after
lesson 9. Lesson 10 was measured after its own lesson, with the same
commands and the same seeds.)

| | Lesson 7 | Lesson 8 | Lesson 9 | Lesson 10 | PID |
| --- | --- | --- | --- | --- | --- |
| Hover, 30 throws: reward | 1726 | 1705 | 1696 | 1688 | 1876 |
| the same: error over the last 5 s (worst episode) | 1.6 cm (9.2 cm) | 1.5 cm (8.8 cm) | 1.6 cm (8.1 cm) | 1.5 cm (8.8 cm) | 1.1 cm (1.6 cm) |
| Hover on a battery at 60% / 20% / 5% | 1.3 cm / 1.4 cm / 1.3 cm | 1.5 cm / 1.4 cm / 1.9 cm | 1.3 cm / 1.4 cm / 1.7 cm | 1.6 cm / 1.3 cm / 1.5 cm | 1.1 cm / 1.1 cm / 1.0 cm |
| Hover in a 4 m/s wind: stays within 15 cm; error | 11 of 20; 12.5 cm | 13 of 20; 10.9 cm | 13 of 20; 11.2 cm | 14 of 20; 11.0 cm | 17 of 20; 7.2 cm |
| Turning: faced it; heading error | 18 of 20; 4.6° | 19 of 20; 3.4° | 19 of 20; 3.5° | 20 of 20; 2.6° | 20 of 20; 0.5° |
| Knocked: back within 15 cm after (worst) | 0.9 s (1.4 s) | 0.8 s (1.4 s) | 0.8 s (1.4 s) | 0.9 s (1.6 s) | 1.3 s (1.5 s) |
| Landing, 30: on the station; off its middle; back-up error | 30 of 30; 6.2 cm; 2.9 cm | 30 of 30; 8.4 cm; 3.2 cm | 30 of 30; 8.6 cm; 3.5 cm | 30 of 30; 7.4 cm; 3.4 cm | 30 of 30; 2.0 cm; 1.2 cm |
| Missions, 20: arrived; error at the goal | 20 of 20; 5.5 cm | 20 of 20; 5.8 cm | 20 of 20; 6.4 cm | 20 of 20; 5.7 cm | 20 of 20; 2.5 cm |
| the same: the nearest it came to anything | 2 cm | 25 cm | 24 cm | 22 cm | 32 cm |
| Missions in a 4 m/s wind, 20: arrived; nearest | 18 of 20; 2 crashed | 20 of 20; 13 cm | 20 of 20; 13 cm | 20 of 20; 12 cm | 20 of 20; 23 cm |
| Big room, 40 missions from anywhere to anywhere: arrived; nearest | 39 of 40; 1 crashed | 40 of 40; 23 cm | 40 of 40; 23 cm | 40 of 40; 20 cm | 40 of 40; 24 cm |
| Exploring, 20: arrived; nearest to anything | 20 of 20; 7 cm | 20 of 20; 25 cm | 20 of 20; 30 cm | 20 of 20; 25 cm | 20 of 20; 33 cm |
| Five working days: places; charged; days ending in a crash | 384; 20 of 20; 0 | 394; 20 of 20; 0 | 398; 20 of 20; 0 | 398; 20 of 20; 0 | 365; 20 of 20; 0 |
| A whole battery: furthest from its target | 4.2 cm | 4.2 cm | 4.6 cm | 5.2 cm | 3.1 cm |
| The 205 courses, map known | 205 of 205, nearest 5 cm | 205 of 205, nearest 19 cm | 205 of 205, nearest 19 cm | 205 of 205, nearest 19 cm | 205 of 205, nearest 24 cm |
| The 205 courses, exploring | 205 of 205, nearest 8 cm | 205 of 205, nearest 13 cm | 205 of 205, nearest 17 cm | 205 of 205, nearest 13 cm | 205 of 205, nearest 22 cm |

(Each row is the test of that name in the sections above, with the same
command and the same seeds; only the network's file changes. The 205 courses
are the eighty of any kind and twenty-five of each of the five kinds. The
PID controller flew every test four times over, once beside each network,
and its numbers came out the same each time, as they should.)

Lesson 8 kept what lesson 7 could do, lesson 9 kept what lesson 8 could,
and in still air lesson 10 kept what lesson 9 could. Where they differ
from lesson 7's network it is mostly by the odd episode: two or three more
hovers that settle in the wind, one or two more headings faced. Two
differences are more than that. They land a little further from the
middle of the station, 7.4 to 8.6 cm instead of 6.2 (the station reaches
50 cm from its middle). And they keep their distance, which nobody had
asked of them: on the twenty path missions lesson 7's network passes 2 cm
from something and these three 22 to 25 cm; in a 4 m/s wind it crashes on
two of the twenty and they on none; in the big room it crashes once in forty
missions and they never; over the 205 known courses the nearest it comes to
anything is 5 cm, and for them 19 cm. Racing is the first lesson in which
the network is shown how to follow a moving point closely along a line, and
a planned path is flown by following a moving point. That is the likeliest
reason, and it has not been tested.

**In a 4 m/s wind** that distance is gone again. The same tests with
`--wind 4`, for the networks of lessons 7, 9 and 10:

| In a 4 m/s wind | Lesson 7 | Lesson 9 | Lesson 10 | PID |
| --- | --- | --- | --- | --- |
| The 205 courses, map known | 201 arrived, 3 crashed, 1 not in time | 203 arrived, 2 crashed | 202 arrived, 3 crashed | 205 arrived, nearest 7 cm |
| The 205 courses, exploring | 205 arrived, nearest under 1 cm | 203 arrived, 1 crashed, 1 not in time | 203 arrived, 1 crashed, 1 not in time | 204 arrived, 1 crashed |
| Big room, 40 missions from anywhere to anywhere | 39 arrived, 1 crashed | 40 arrived, nearest 4 cm | 37 arrived, 3 crashed | 40 arrived, nearest 13 cm |
| Landing, 30: on the station | 29 | 30 | 30 | 30 |
| Five working days: days ending in a crash; places; charged | 2; 231; 12 of 13 | 2; 235; 12 of 12 | 3; 236; 12 of 13 | 1; 273; 17 of 17 |

There is nothing to choose between lesson 7's network and lesson 9's here:
each crashes on two or three of the 205 known courses and on two working
days in five, and lesson 9's crashed once while exploring (on a course of
walls), where lesson 7's passed within a centimetre of something. (Lesson
7's column is the one in the sections above, flown again; it came out the
same.) What the racing lessons taught about staying on a line is a
still-air skill. Roadmap items 3 and 4 hold for these networks as they do
for lesson 7's.

Lesson 10's network is no better in wind, and in two places it is worse
than lesson 9's: in the big room it crashed on three missions of forty,
where lesson 9's network crashed on none, and three of its five working
days ended in a crash, not two. One more crash in five days could be
chance. Three in forty missions against none is less likely to be, and
there was no wind in the faster lesson's races, only in the third of its
simulators that went on with the earlier lessons. So the fair reading is
that lesson 10 bought its speed in a race with a little of what the
network could do in wind; how much has not been measured on more than
these courses.

The supplied network, `checkpoints/hover_latest.zip`, is still lesson 7's,
and every other table in this README is about it. Lesson 9's does in still
air what lesson 7's does, keeps further from things there, and can race;
in wind it is no safer. Lesson 10's does the same in still air and races a
sixth faster, and in wind it is a little less safe than lesson 9's. Neither
has been flown with perfect instruments or with its camera blacked out,
and putting one in lesson 7's place would mean measuring every table here
again, so that has been left.

### How it learned

![Learning curves over the lessons](docs/training_lessons.png)

The dotted lines mark where each lesson begins. The reward dips at the start
of a lesson because the task has just been made harder, and because the
exploration noise has been turned back up. Lessons 6, 7 and 8 are not in the
picture: they were taught, not practised, so they have no reward to plot.
Lesson 9 was practised, but for the race's reward, which cannot be put on
the same scale: its story is told in words and tables further down.

Most of the downhill in this picture is the task getting harder, not the
network getting worse. The reward slides down through lesson 3 because the
wind is being turned up, and holding still in a 4 m/s wind earns less than
holding still in calm air. The drop at the start of lesson 4 is the reward
itself changing (leaning and losing height now cost something) and the task
changing (every few seconds the drone is asked to turn). It jumps back up at
lesson 5 for the opposite reason: half of that lesson's episodes ask for no
turning at all. The curve shows the reward the network was being trained on
at the time, so it cannot be compared from one lesson to the next. The table
below can: every row is flown on the same 12 episodes (standard throws, still
air, nobody asking for a heading) and scored with today's reward.

| Training steps | Lesson | Crashes | Reward | Error over the last 5 s | Tilt |
| --- | --- | --- | --- | --- | --- |
| 0 (untrained) | | every episode, within about 1.2 s | | | |
| 250,000 | 1 | 0 / 12 | −512 | 54.8 cm | 0.8° |
| 500,000 | 1 | 0 / 12 | 1116 | 6.0 cm | 0.4° |
| 1,000,000 | 1 | 0 / 12 | 1118 | 8.8 cm | 0.8° |
| 1,500,000 | 1 | 0 / 12 | 1429 | 5.2 cm | 0.7° |
| 2,000,000 | 1 | 0 / 12 | 1249 | 7.6 cm | 0.5° |
| 2,500,000 | 1 | 0 / 12 | 1736 | 2.3 cm | 0.6° |
| 3,000,000 | 1 | 0 / 12 | 1764 | 1.8 cm | 0.4° |
| 4,000,000 | 2 | 0 / 12 | 1784 | 1.2 cm | 0.5° |
| 5,000,000 | 2 | 0 / 12 | 1771 | 1.7 cm | 0.5° |
| 6,000,000 | 2 | 0 / 12 | 1779 | 1.4 cm | 0.5° |
| 7,000,000 | 3 | 0 / 12 | 1774 | 1.2 cm | 0.5° |
| 8,000,000 | 3 | 0 / 12 | 1903 | 0.9 cm | 0.5° |
| 9,000,000 | 3 | 0 / 12 | 1796 | 1.2 cm | 0.5° |
| 10,000,000 | 3 | 0 / 12 | 1860 | 0.9 cm | 0.5° |
| 11,000,000 | 4 | 0 / 12 | 1781 | 1.3 cm | 0.5° |
| 12,000,000 | 4 | 0 / 12 | 1777 | 1.4 cm | 0.6° |
| 13,000,000 | 4 | 0 / 12 | 1760 | 1.7 cm | 0.6° |
| 14,000,000 | 4 | 0 / 12 | 1637 | 3.0 cm | 0.7° |
| 15,000,000 | 5 | 0 / 12 | 1667 | 2.3 cm | 0.8° |
| 16,000,000 | 5 | 0 / 12 | 1727 | 1.6 cm | 0.6° |
| 16,500,000 | 5 | 0 / 12 | 1734 | 1.7 cm | 0.7° |

It had stopped crashing after about 300,000 steps (8 minutes), while still
parking half a metre from the target, which is why that row's reward is below
zero: being that far off costs more than staying in the air earns. By 500,000
steps it was within 6 cm. The last few centimetres took longest: they arrived
between 2 and 3 million steps, as the exploration noise was turned down.
Lesson 3 took it below 1 cm. Lesson 4 gave some of that back in its last
million steps, as described [above](#the-network-against-the-pid-controller),
and lesson 5 won most of it back.

How the turning arrived during lesson 4 (6 trials at each checkpoint):

| Steps into lesson 4 | Heading error | Looks round at | Leans at most, on 5 path missions |
| --- | --- | --- | --- |
| 250,000 | 52° | not at all | 56° |
| 500,000 | 43° | 2° per second | 52° |
| 1,000,000 | 13° | 6° per second | 43° |
| 2,000,000 | 7° | 40° per second | 35° |
| 3,500,000 | 5° | 67° per second | 33° |

Training saves a checkpoint every 250,000 steps into `checkpoints/`, so after
a run of your own you can watch any stage fly, for example
`evaluate.py checkpoints/mine_249996_steps.zip`. The repository keeps the
network from the end of each lesson (`checkpoints/lessons/`) and the supplied
one, `hover_latest.zip`.

**Three false starts.** Lesson 4 was started four times, and the first three
were stopped early. The first had been given a time limit by mistake. The
second showed the leaning problem described above. In the third, half a million steps in,
the network still was not turning. The reason was in the reward: holding
still paid so well that turning, which costs a few centimetres of wobble, was
not worth it. A check with the PID controller made this plain: a PID that
looked round when asked earned only 6 reward a second more than one that
ignored the request. The turning reward was raised until doing as asked
clearly paid (63 a second), and the fourth run learned to turn. That check is
now a test, so the reward cannot slip back.

**A lesson that made things worse, and what it showed.** The obvious step
after lesson 4 was more of the same practice. That run was stopped at 2.4 of
its 3 million steps, because the hovering was getting steadily worse: 2.3 cm
from the target after a quarter of a million steps, then 4.9 cm, then 6.5 cm,
and 8.3 cm at two million. More practice was undoing the first thing the
network had ever learned.

The reason was the practice. With turning practice on, every episode was
interrupted every 2 to 6 seconds: face this way, now keep turning, now that
way. No episode was left alone for its 20 seconds any more. A long,
undisturbed hover is where the last centimetre is won (most likely because
the drift memory needs a few quiet seconds to settle), and a network loses
what it stops practising. Lesson 4 had begun the forgetting. The extra run
carried on with it.

So lesson 5 starts again from lesson 4's network and gives turning practice in
half of the episodes (`--turning 0.5`), leaving the other half plain. The same
test went the other way: 2.3 cm after half a million steps, then 2.3 cm,
1.7 cm, 1.6 cm, and 1.7 cm at the end. The turning did not suffer for having
half the practice. It got better. (The two
runs also differed a little in learning rate and noise, so this is good
evidence for the explanation, not proof of it.)

**Lesson 6: what practice could not do.** After lesson 5 the network sagged
below its target on any battery that was not full (see
[On a part-used battery](#the-network-against-the-pid-controller)), because
no lesson had ever started an episode on one. The obvious cure was more
practice, with part-used batteries in it (`train.py --low-battery`). It was
tried twice, both times starting from lesson 5's network.

- *First try*: 1.5 million steps, every episode starting anywhere between 20%
  charge and full.
- *Second try*: a gentler start. Full batteries only at first, with the
  lowest starting charge sliding down to 5% over 2.5 million steps, then
  every level. It was meant to run for 5 million steps and was stopped after
  3.7 million.

The same hover test as before (20 episodes, final error), for both tries:

| Battery at the start | Lesson 5 | First try | Second try, after 3.5 million steps | PID controller |
| --- | --- | --- | --- | --- |
| 100% | 1.5 cm | 3.8 cm | 4.8 cm | 1.1 cm |
| 80% | 8.7 cm | 3.6 cm | 2.3 cm | 1.1 cm |
| 60% | 32.1 cm | 13.0 cm | 3.3 cm | 1.1 cm |
| 40% | 76.1 cm | 48.7 cm | 16.4 cm | 1.1 cm |
| 20% | 135.0 cm | 111.4 cm | 38.9 cm | 1.1 cm |
| 5% | 188 cm, half of them crashed | not tried | 65.9 cm | 1.0 cm |

Both were getting better on low batteries, slowly, and both were paying for
it on a full one: the second try's worst full-battery episode ended 24 cm
from its target, and while turning on the spot it drifted twice as far as
lesson 5's network (19 cm against 9.5 cm).

One measurement showed what was going on. Take the network hovering on its
target, change nothing but the battery reading it is shown, and see how much
throttle it gives. A hover needs 62% throttle on a full battery, 68% at 60%
charge and 76% at 20%:

| Network | Throttle on a full battery | Extra it gives at 60% charge | Extra it gives at 20% charge |
| --- | --- | --- | --- |
| What a hover needs | 62.1% | +6.2% | +13.7% |
| Lesson 5 | 62.2% | +0.6% | −0.3% |
| Second try, after 1.25 million steps | 65.0% | +1.7% | +1.6% |
| Second try, after 2.5 million steps | 64.2% | +1.7% | +2.1% |
| Second try, after 3.5 million steps | 67.8% | +1.2% | +1.7% |

The network was hardly reading the battery gauge at all, and it was not
getting better at it: about a quarter of the extra throttle needed at 60%
charge and an eighth at 20%, and no more after 3.5 million steps than after
1.25 million. What it had learned instead was to push harder on *every* battery,
a full one included (67.8% where 62.1% is needed), and to lean on its drift
memory to take the difference back. That is why a full battery got worse as
low ones got better.

The reason is in how PPO explores. It jitters each of the four throttles at
random, sixty times a second, by a few percent. What a low battery calls for
is the opposite kind of change: the same extra push on all four motors, held
for the whole flight. Jitter hardly ever does that by chance, and when it
comes close, the pay-off is a centimetre gained some seconds later, in an
episode that is also being thrown about by wind. On a full battery the
network never had to find its hover throttle like this. It was given it: its
outputs are corrections around hover throttle (the first of the three choices
under [Training the neural network](#training-the-neural-network)), and that
hover throttle is the one for a full battery.

So lesson 6 shows it the answer instead (`teach.py`; how the teacher is made
is described under [Training the neural network](#training-the-neural-network)).
The teacher is lesson 5's network with its throttles topped up for the
battery. It hovers 1.3 or 1.4 cm from its target at every charge from full
down to 5%, which is as well as lesson 5's network hovers on a full battery.
Before the lesson the student's throttles were typically 10.2% of full
throttle away from the teacher's. After the first round they were 1.3% away,
and after the third 0.8%. Flying by itself, with nothing topping anything
up, that network already hovered 1.2 to 1.5 cm from its target at every
battery level. But on the 20 path missions it clipped a wall, on the course
where lesson 5's network had passed 6 cm clear. So it was given three more
rounds with smaller steps, which brought the copying to 0.6%. That network
crossed all 20, and it is the one kept. Its scores are under
[Results](#results).

**Practice after the teaching did not help.** Now that the network knew what
the battery gauge was for, practice was given one more chance: 2.5 million
steps on every battery level from the first step, starting from the network
after its first three rounds of teaching
(`train.py --run-name battery2 --resume checkpoints/taught_latest.zip --low-battery 0.05 --battery-ramp 0`
with the other options of lesson 5; 101 minutes). It did not forget the
battery. It hovered the same at every charge from full down to 5%. But it
hovered less exactly at all of them:

| | Lesson 6 as taught | With 2.5 million steps of practice on top |
| --- | --- | --- |
| Hovering, at six battery levels from 100% to 5% | 1.3 to 1.4 cm | 2.1 to 2.7 cm |
| The worst of the 20 episodes at each level | 2.8 to 3.8 cm | 6 to 19 cm |
| Turning trials where it stayed turned, of 20 | 18 | 20 |
| Hovering in a 4 m/s wind | 12.1 cm | 11.4 cm |
| The nearest it came to anything on the 20 path missions | 3 cm | 21 cm |
| The 205 known courses | all crossed, nearest 6 cm | 204, and one crash into a wall |

So practice bought a little in turning and in wind, and paid for it with the
exactness that this project asks for first, and with a crash. That network
is not kept. The run was probed along the way: after a quarter of a million
steps it still hovered at 1.3 to 1.7 cm, and after a million it was at 2.2 to
2.7 cm and stayed there. Why practice on mixed batteries costs exactness is
not known yet.

**Lesson 7: most of a landing was there already.** Lesson 6's network, sent
to a spot on the floor, comes down and touches it gently. What it lacked was
knowing that it may let go. So the lesson is small: two new inputs (`land`,
the order, and `feet`, the foot switches), and a teacher that is the network
itself, pulled down the last few centimetres and with its throttles let go
once a foot is on the floor (see
[Training the neural network](#training-the-neural-network)). Before any
teaching the reward was checked both ways, as it should be before every
lesson: the teacher's landing earns more than dropping the last 15 cm, which
earns more than hovering on the floor (the numbers are under the reward table
in [What the AI sees and does](#what-the-ai-sees-and-does)).

Getting the teacher right took four tries, and each was found by flying it:

- *When to let go.* The height reading jitters by more than the last
  centimetre, so it cannot say when the legs have the weight. The foot
  switches can.
- *How far to pull it down.* Shown the waypoint where it really is, the
  teacher takes its time over the last centimetre, in a wind most of all, and
  earns less for it (a reward of 1094 where 1224 can be had, and 551 against
  637 in a 4 m/s wind). Shown it 15 cm under the floor it arrives at half a
  metre a second and up to 30 cm off. 4 cm under the floor gets the feet down
  at 0.2 m/s.
- *Where to land from.* Told to land from a metre to one side, the teacher
  came down on a slant, and in a 4 m/s wind two landings in ten missed the
  spot (34 cm off on average). So "land" now means "come straight down":
  whoever gives the order flies the drone over the spot first
  (`LandingApproach`), and in practice the spot is within 30 cm of straight
  under the target. The teacher then landed 20 times out of 20, in still air
  and in the wind.
- *The drift memory wound up on the ground.* A probe of the student after
  three rounds: it landed every time, but back in the air it hovered 6 cm from
  its target where lesson 6's network hovers 3 cm. Standing a few centimetres
  from where it was told to stand, it could do nothing about the error, and
  its drift memory went on adding it up, to 40% of its range. After take-off
  that pushed the drone the wrong way: 17 cm from its target two to four
  seconds after leaving the floor, against 8 cm with an empty memory. So the
  memory is now emptied while a foot is on the floor (flight controllers do
  the same with their integral terms; it is called anti-windup), and the
  lesson was started again from the beginning.

Six rounds then brought the student's throttles from 26.5% of full throttle
away from the teacher's to 1.9% after the first round, then 1.1%, 0.7%, 0.5%,
0.4% and 0.34%. Probed after three rounds it hovered, turned, crossed the
path missions and landed 20 times out of 20.

**And then it would not take off again.** On its first working day that
network flew to the station, landed, charged, and stood there until the day
was over. The next place to visit was 56 cm above its feet. A probe showed
the pattern: standing on the floor and free to fly, it took off for a
waypoint 1.5 m up or more, and stayed put for one a metre up or less. In
practice it had only ever been told to take off back to its target, well
above it. So what it had learned was "feet on the floor and the waypoint
near: stand", where the teacher's rule is "told to land: stand". The two
agree on every moment of the practice it had been given, and nowhere else.

The fix was to practise what tells the two rules apart: half of the practice
take-offs now go to somewhere lower, down to 10 cm off the floor, and half
of the episodes that begin standing begin free to fly. Four more rounds got
it off the floor for anything 60 cm up after the first round, 30 cm up after
the fourth, and still not 15 cm. Measuring where the student differed from
the teacher showed why it was slow: "standing, free to fly, waypoint less
than half a metre up" was 2.3% of the steps of its landing practice and 74%
of all its difference from the teacher there, and the lowest take-offs were
only a small part of that 2.3%. With half of the low take-offs kept within 10 to 50 cm of the
floor, three more rounds were enough: it takes off for a waypoint 15 cm up,
and for every height above that. That is 13 rounds and 1.56 million steps in
all, where six were planned.

Two things the lesson taught the rest of the project:

- The PID pilot used to stop its motors only when all of its feet were down.
  In a 4 m/s wind it leans, touches with two feet, and hung there: 24
  landings in 30. Letting go at the first foot, as the teacher does, it lands
  30 in 30.
- A working day used to send the drone to any free place. One was hard
  against a wall, and lesson 6's network, arriving at speed, ran on into it
  six seconds into a day. Places now have 40 cm of clear space on every side.

Practice on top of the teaching (`train.py --landing`) has not been tried for
landing. After lesson 6 it cost exactness and bought nothing.

**Lesson 8: a teacher with something on its mind.** The racing lesson was
run three times, and the first two taught the network something nobody had
meant to teach it.

The first run looked like a success. After three rounds the network finished
six races out of six, with laps of 13 to 15 seconds at up to 15 m/s; before
the lesson it had flown the same courses at 3 m/s, 69 seconds a lap. But its
throttles would not come any closer to its teacher's: 10.0% of full throttle
away after round 3, then 10.3%, 10.3%, 10.5%, 10.6%, 10.5%. And in round 7 it
crashed in two races out of twelve.

Splitting that difference up showed where it was. Almost none of it was in
the four throttles together (how hard to push). Nearly all of it was between
them, in the pattern that turns the nose, and there the student's answers had
nothing to do with the teacher's: a correlation of 0.03. Watching where the
nose pointed settled it. The racing pilot keeps its nose within about 13° of
the way it is going. The network's was typically 108° off: it raced
sideways and backwards as readily as forwards. It got round because a
quadcopter flies as well in any direction, and nothing in what it had been
taught made it care.

The teacher had been answering a different question. The flight controller
keeps a heading of its own, which it moves on by whatever turn it is asked
for, and steers the nose to that. While the teacher flies, that heading and
the nose are the same thing. From the second round on the student flies and
the teacher is only asked what it would do, and its private heading wanders
off on its own. Its answer for turning was then about a heading the drone
had never been on. Nothing the student could see explained it, so the
student learned the average of it, which is nothing.

The racing pilot now turns from where its nose is. That is better for the
pilot as well: its nose is typically 11° off where it was 13°, for less
twisting, because in a hard corner the nose no longer has a heading to catch
up with afterwards.

The second run kept its nose where it was going from the second round on.
But the teacher's answer for turning, with the student flying, still
averaged 10% of full throttle to one side. This time it was the running
total in the loop that holds the turn rate (the "I" of its PI controller).
With the pilot flying, that total stays near nothing: 0.7 rad/s² out of a
limit of 20. With a student flying, one that turns a little slower than the
pilot would, it fills to the limit and stays there. Taking it out changes
nothing for the pilot: the same laps to the hundredth of a second over six
courses.

So the third run's teacher keeps nothing at all from one moment to the next
(`shown_gains` in `controllers/racer.py`): what it says follows from what
the drone senses at that moment, whoever has been flying. That costs the
teacher its other two running totals, for rolling and pitching, which are
worth 3% of a lap to it: 13.97 seconds where the game's racing pilot does
13.53, and 60 races finished out of 60 either way. In return the student can
learn exactly what it is shown. Its throttles came to within 6.8% of the
teacher's after the second round, 4.3% after the sixth and 2.9% after
the twelfth, where the first run had stuck at 10%.

A network that remembers nothing can only be taught by a teacher whose
answers need no memory. Lessons 6 and 7 had that without trying: their
teacher was the network itself.

**Lesson 9: practice that forgot, and a reminder that took too much back.**
Lesson 8's network raced as its teacher does. Practice was to make it faster
than its teacher, and the reward said there was room: it pays about 8% more
for flying the teacher's line a tenth faster than the teacher flies it. Two
simulators in three raced for that reward and the third went on with the
earlier lessons for theirs, so that those would be kept up. Each checkpoint
was flown round twelve courses (three laps each, from the pad) and through
twelve hovers, twelve landings and twelve missions:

| Practice so far | Typical lap | Hovers this far from its target | Lands on the station | Missions arrived |
| --- | --- | --- | --- | --- |
| None (lesson 8) | 14.06 s | 1.2 cm | 12 of 12 | 12 of 12 |
| 1 million steps, the critic only | 14.06 s | 1.2 cm | 12 of 12 | 12 of 12 |
| 1 million more, the whole network | 13.93 s | 1.3 cm | 12 of 12 | 12 of 12 |
| 2 million | 13.74 s | 4.0 cm | 12 of 12 | 12 of 12 |
| 3 million | 13.50 s | 4.0 cm | 12 of 12 | 12 of 12 |

(The first row and the second are the same network as far as flying goes:
while only the critic learns, nothing the drone does changes. That is what
`--critic-first` is for, and the two rows agree to the last digit.)

So practice did what it was for, 1.7 seconds off a three-lap race, and the
drone now hovered 4 cm from where it was told to. It had not forgotten how:
it still landed and still arrived. What had moved was what the network does
with what it sees. Shown what lesson 8's network sees as it flies, and
asked what it would do:

| | Earlier lessons: throttles differ from lesson 8's by | In a race |
| --- | --- | --- |
| After 1 million steps of practice | 1.3% of full throttle | 1.2% |
| After 2 million | 2.2% | 1.8% |
| After 3 million | 2.1% | 2.7% |
| The same, after ten rounds of the two-sided reminder (below) | 0.4% | 2.7% |
| Lesson 9 | 0.2% | 4.8% |

The first three rows are practice changing the racing, which it was meant
to, and everything else by as much, which it was not. Nor was that change
at random: after three million steps the two rotors on the right were being
given 1.3% and 2.1% of full throttle more than lesson 8's network gives
them, and the two on the left a little less, which is a push to one side.
The third of the simulators that flew the earlier lessons all along, for the
same reward as ever, had not held them.

The first cure was a reminder (`--remind`): a copy of lesson 8's network is
kept, and after each round of practice the network is shown what the earlier
lessons' simulators saw in that round and nudged back to what the copy does
there. It worked on the earlier lessons at once: by the run's own log, within
0.2% of lesson 8's throttles after twenty rounds. And the racing went the
way the hovering had gone before. In the practice races the network had been
flying through 34 gates a minute; after 700,000 steps of being reminded it
flew through 31.5, fewer than lesson 8's network did before any practice at
all (32.8). The reminder moves the whole network just as practice does, and
it is a much steadier push: practice gropes for what pays, a reminder is
told the answer.

So the reminder now looks after both. In the same passes the network is
shown what the racing simulators saw, and held to what it has itself just
learned to do there. Run on its own, with no practice in between, on the
network that hovered 4 cm off, ten rounds of that gave the fourth row of the
table: the earlier lessons back where they were, the racing left where
practice had put it. Flown: laps of 13.50 s, as before; hovering 1.2 cm from
its target, as lesson 8's does; twelve landings and twelve missions out of
twelve.

Practice then went on from there, reminded in this way after every round in
which the earlier lessons had moved by more than a quarter of a percent
(about half the rounds). After a million steps: laps of 13.32 s, hovering
1.2 cm off. After two million: 13.76 s, and 1.1 cm. The earlier lessons
never moved again, which is what the reminder is for; the racing got better
and then worse. The wind in practice began to rise between those two
checkpoints (a run keeps the air still for its first 30%), which may be why
and has not been tested. The run was stopped there, 2.3 million steps into
the 5 million it was given. The
network after the first million steps is the one kept as lesson 9: lesson
8's network after one million steps for its critic, three million of
practice, ten rounds of reminding, and one million more of practice with the
reminder.

Practising something new for reward does not keep up the old things by
itself, even when a third of the practice is the old things. And putting
the old things back by showing the answers undoes the new, unless the new is
held at the same time.

**Lesson 10: a teacher in a hurry, and practice that found nothing.** Lesson
9 had shown what practice adds to a taught racer: 3.5%, and then nothing.
Its network flies its teacher's line at about its teacher's speeds, and
those speeds come from the line: every bend is flown as fast as a sideways
pull of 13 m/s² allows, which is what a drone leaning 55° has to spare. A
faster network needed a faster teacher first.

The first thing tried was to ask the same pilot for more: lesson 8's
teacher, told to fly the line some share faster than the line says, on
thirty courses (201 to 230), on a full battery:

| Flies the line's speeds times | May lean | A race, on average | Furthest off the line | Nearest to a gate's frame | Crashed, of 30 |
| --- | --- | --- | --- | --- | --- |
| 1.0 | 55° | 41.9 s | 1.2 m | 1.13 m | 0 |
| 1.2 | 55° | 38.4 s | 2.3 m | 0.98 m | 0 |
| 1.3 | 55° | 38.3 s | 2.8 m | 0.25 m | 0 |
| 1.4 | 55° | 38.5 s | 4.2 m | 0.06 m | 1 |
| 1.3 | 65° | 35.3 s | 2.8 m | 0.73 m | 0 |
| 1.4 | 65° | 34.8 s | 3.6 m | 0.28 m | 0 |
| 1.4 | 70° | 34.3 s | 3.1 m | 0.36 m | 0 |

At 55° there is nothing to be had past 1.2: asked for more, the drone cannot
turn hard enough, runs wide, and is no quicker for it. Leaning further is
what buys speed. But from a battery 30% full, the pilot that leans 65° and
flies 1.3 times the line's speeds crashed in three races of thirty, and one
that leans 60° and flies 1.2 times crashed in one. Leaning 65° takes 2.4
times the drone's weight in thrust just to stay up, and at 30% the rotors
have about 1.7 times.

So the lean comes from the battery. The pilot reads its voltage, works out
the thrust that leaves it, and leans as far as 1.1 times that thrust could
hold, 70° at the very most; how much faster than the line it flies follows
from the lean. Three more things then had to be put right, each found by
looking at where it had gone widest:

- **It was slow to lean.** With the sensors' noise switched on, the
  battery-reading pilot came within 0.48 m of a frame (35.3 s a race). The
  flight controller's usual settings bring a lean in gently, and at these
  speeds the bend is half over by then. Asking for the lean nearly twice as
  hard, and letting the drone roll and pitch faster to get there, kept it
  1.12 m clear and took two seconds off the race (33.3 s).
- **It was short of thrust.** On thirty fresh courses (301 to 330) it slid
  3.0 m wide of the line on one, and passed 0.44 m from a frame. Leaning
  costs lift, and the flight controller turns the thrust up to make up for
  it: up to twice over, which covers a lean of 60°. Nothing had ever leant
  further on purpose. At 70° it takes 2.9 times, so in its hardest bends
  this pilot was flying a third short of the thrust it had asked for. Told
  how far it leans (`Gains.lean_thrust`), it stayed within 2.0 m.
- **It cannot fall faster than it falls.** Flown 1.4 times as fast, a
  stretch of line that drops four metres in a second and a half drops them
  in one, and all a drone can do to come down is let go of its thrust. On
  one course it came to the next gate 2 m above the line and passed 0.2 m
  under the frame's top bar. Now it hurries into a climb or a drop only as
  far as keeps it to 4 m/s up or down.

With all three, on those thirty fresh courses and with noisy sensors: thirty
races of thirty, 33.6 s each on average (the game's racing pilot: 40.8 s),
never more than 1.5 m off the line and never nearer than 1.05 m to a
frame. From a battery 30% full it took 41.2 s (nearest 0.99 m); from 20%,
43.0 s and one pass at 0.58 m; from 15%, one at 0.42 m. The lesson was given
batteries from 30% up.

Before any teaching, each pilot was flown through practice episodes as
`train.py` runs them, to see what the race's reward makes of it: the reward
paid lesson 8's teacher 34.4 a second and the pilot in a hurry 41.5 (38.6
when it hurried a tenth less, 42.1 when it hurried a twentieth more). So
practice after the lesson would be pulling the same way as the teacher, and
there would be little left for it to find.

The lesson was twelve rounds, from lesson 9's network. After the first, in
which the teacher flies and the network watches, the network's throttles
were 3.1% of full throttle from its teacher's on what it had been shown;
after the second, in which it flies itself, it was racing at its teacher's
speed (four races, 33.1 s each). The other ten rounds brought the
difference down to 2.5%. On twelve courses used for nothing else (501 to
512) the network after six, nine and twelve rounds raced in 33.4, 33.5 and
33.5 s. Probed after rounds six and twelve, it hovered, landed and flew its
missions as lesson 9's network does (after round twelve: 1.4 cm from its
target, twelve landings and twelve missions out of twelve).

Then practice, exactly as in lesson 9: two simulators in three racing for
the reward, a million steps for the critic first, and the reminder after
every round, this time of the taught network itself. Its checkpoints on the
same twelve courses:

| Practice by the whole network | A race, on average | Nearest to a gate's frame |
| --- | --- | --- |
| None (lesson 10) | 33.53 s | 1.13 m |
| 0.5 million steps | 33.62 s | 1.22 m |
| 1.0 million | 33.51 s | 1.19 m |
| 1.5 million | 33.61 s | 1.17 m |

A tenth of a second either way in a 33-second race is nothing, and the run
was stopped there. Lesson 8's teacher played safe and left practice 3.5% to
find. This one already flies at what the drone's thrust allows, and the
reward had said beforehand how little lay beyond it.

**Speed.** One simulator runs about 2,100 steps per second on one core.
Training with 12 simulators managed 650 to 900 steps per second overall with
the laptop to itself; the laptop slows to roughly 60% speed when hot. The five
practice lessons (3, 3, 4, 4 and 2.5 million steps) took 81, 72, 94, 101 and
57 minutes on a laptop that was also busy with other work: six and
three-quarter hours in all. Lesson 6, the taught one, took 42 minutes for its
720,000 steps, and lesson 7 took 77 minutes for its 1.56 million.

The game runs the physics 60 times a second, and 60 pictures a second allows
16.7 ms for each. In a real window on this laptop (a 2560 x 1600 display set
to 150%, so the window is 1860 x 1020 pixels), on the big room's course 301
with the autopilot flying, and with the laptop rested and doing nothing else,
flying and drawing one frame takes:

| | Third person | First person | Room view |
| --- | --- | --- | --- |
| The sharp picture (now) | 9.6 ms | 7.8 ms | 8.9 ms |
| The picture before it: blocky, drawn at 1240 x 680 and stretched | 7.1 ms | | 7.5 ms |

That is 60 pictures a second in all three views. (The first row is the middle
frame of 570; one frame in ten took longer than 11 to 13 ms.) The laptop
slows down a good deal when it is warm or busy, and the same measurement in
third person has then come out at 13 to 21 ms, which is 40 to 55 pictures a
second. When a frame is late, the game runs the physics steps it missed
before drawing the next one, so the drone always flies at real speed. If it
bothers you, `--scale 1` draws less than half as many pixels.

**The huge room is more to draw**: nearly five times as many grid lines,
and about twice as many boxes in view. Measured in a real window on the same
laptop after a night of training, not rested (the big room's course 301
then took 11 to 15 ms a frame, 54 to 58 pictures a second), the huge room's
course 301 took 22 ms a frame in third person and its course 104 18 ms: 43
and 50 pictures a second, with a second physics step in about one frame in
three, so the drone kept its real speed. `--room big` is the old room. The
[browser version](#play-it-in-your-browser) draws with the graphics card
and shows 60 pictures a second in the huge room.

Without a window (the tests, and `--screenshot` with no display) there is no
second process and nothing is kept from frame to frame, so that the same
picture comes out every time, and a frame takes longer: 12 ms in the game in
third person and 20 ms in the room view, and with `evaluate.py` flying the
network 15 ms when it hovers, 18 ms on a planned path and 21 ms when it
explores (the mapper and the planner run too). Training draws nothing at all.

## Tests

`pytest` runs 1659 checks (roughly forty minutes on a laptop with nothing
else to do). Some of what they pin down:

- Free fall matches the textbook; a tumbling drone conserves angular momentum.
- A part-used battery lifts less for the same throttle, and the PID controller
  still holds its place on one that is 20% full.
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
- Let go of the keys and the drone stops without coming back (less than
  4 cm), in every direction. Five seconds later it is still within 4 cm of
  where it stopped.
- The same seed builds the same course, box for box; a different seed builds a
  different one. Every wall has an opening big enough to fly through. The
  space around the start and the target stays empty.
- The planner goes round a wall the short way, over a low wall, and through a
  window. With no way through, it says so.
- A pilot following the carrot across seeded courses never comes within 15 cm
  of anything, strays less than 30 cm from the path, and stops within 5 cm of
  the goal.
- From camera pictures alone, a box is mapped to within one cube of where it
  really is, and noisy pictures do not make it fatter.
- An exploring drone never moves the carrot into space it has not looked at.
  Faced with a wall with no way through, it gives up and hovers.
- A way planned from closer to something than the planner will go begins at
  a free cube that has been looked at, when one is in reach: never with a
  hop into a cube nobody has seen. With none in reach it begins at the
  nearest free cube, as before.
- Shut in a pen 2 m tall, an exploring drone flies to the far side for a look
  at the air over it and climbs out (without the rule it gives up); in a
  taller pen it does so a flight at a time; with a lid on the pen it looks
  and then gives up. On course 308 it goes back the way it came.
- A 4 m/s wind that starts all at once: the controller feels it, leans in, and
  is blown less than 45 cm off, back within 4 cm in a few seconds. A
  controller that cannot feel it is blown 60 cm off, and over the next four
  seconds is on average more than twice as far from its place. In still air,
  feeling for wind changes the flight by less than 2 cm.
- A path mission through a doorway in a 4 m/s wind is flown without a crash.
- The drone on the screen comes out of the model file and nowhere else: hand
  the painter a file with a red pyramid in it and a red pyramid is what flies.
  Every face in the file is flat. The model's propellers, feet and lens are
  where the airframe's rotors, legs and camera are.
- From five viewpoints, the face of the model nearest the viewer along any
  line of sight is the one painted last.
- The picture is drawn at the size asked for, not stretched to it. The sharp
  camera picture on the panel is, to the last pixel, the picture the drone's
  camera would take with sixteen times as many pixels, and the drone is never
  given it.
- The second process makes, byte for byte, the pictures the game would have
  made itself. It stops when the window closes, and when the game is killed.
  If it cannot be started, or dies, the game paints everything itself. The
  game never waits for it, however big the job it is handed.
- The room view kept as a picture looks like the room view painted afresh
  (they differ only at the odd pixel on a smoothed edge), and a new room is
  never drawn from the old room's picture.
- Looking round is counted by how far the drone has really turned. A drone
  that is asked to look round and does not turn is not credited with a look.
- Turning when asked earns more reward than ignoring the request, by a clear
  margin, both for "face this way" and for "keep turning".
- A saved network that is given new inputs flies exactly as it did before.
- The network kept from each lesson still loads and hovers. The supplied
  network turns to face where it is told, crosses known courses (two of them
  the ones an earlier network crashed on) and explores courses it was told
  nothing about.
- Five seconds standing on the charging station fill the battery from any
  level, a flat one included. Hovering over the station, standing beside it,
  or a room without one: no charge. No course is ever built on top of it.
- In the game every course has a charging station on clear floor, in the same
  place every time, and no pad is ever put on it. Landing on it scores
  nothing. Running out of battery in the air costs a drone.
- The autopilot, started with a low battery, charges first and then goes back
  to delivering. Over five minutes of play, which is two batteries' worth, it
  never lets the battery fall below 15%.
- Battery practice in training starts on full batteries and reaches the lowest
  charge halfway through the run.
- The teacher of lesson 6 gives the network's own answers on a full battery.
  On a low one it pushes the throttles up by just what the missing voltage
  takes away, and it holds its place at 30% and at 5% charge, where the
  network alone sags half a metre or more.
- A student that copies the teacher ends up closer to its answers than it
  began, and the teacher is not changed by being copied.
- The supplied network holds its place within 5 cm on a battery that is 60%,
  20% and 5% full, and within 8 cm through a whole battery from full to flat.
  Lesson 5's network ends that flight more than half a metre low.
- Told to land, the drone is shown a waypoint on the floor. Standing on the
  spot with idling rotors earns more than hovering on it, a hard touchdown
  costs, and the drift memory is emptied while a foot is on the floor.
- Landing practice puts its spot on clear floor under the target, sends half
  of the take-offs only a little way up, and cannot be switched on for a
  drone without legs.
- The teacher of lesson 7 gives the network's own answers until it is told
  to land. Then it comes down onto the spot and lets go of the throttles when
  a foot meets the floor.
- The PID pilot lands on a charging station, charges and flies back up, in
  still air and in a 4 m/s wind. So does the supplied network, on four
  stations and in the wind. Lesson 6's network only hovers on the floor.
- On a working day the PID pilot and the supplied network both go and charge
  whenever the battery is low. A drone that is never sent to charge falls out
  of the air after a minute and a half. Every place of a working day has room
  to stop in.
- With its camera picture blacked out the supplied network gives the same
  throttles whatever is in front of it, and hovers within 3 cm in an episode
  where the picture parks it more than twice as far off.
- In the game the autopilot delivers whichever flying mode the pilot has
  chosen, flies exactly the same in all of them, and hands the pilot their
  own mode back when they take over.
- The autopilot delivers on four kinds of course both fully aware and on
  its own map. On its own map it starts with an empty one, everything it
  comes to believe solid really is there, it keeps the map for the next
  delivery and throws it away in a new room, and it still goes and charges.
  With the pad walled in it keeps looking and hits nothing.
- Kept to its sensors, the autopilot delivers on five kinds of course while
  every part of the planner, the mapper and the path follower is rigged to
  fail the test if it is touched. It is told the pad's direction and never
  its distance, has no position fix, and holds its place by dead reckoning
  to within 30 cm. It lands on a pad that is up on a roof, and still goes
  and charges. While it flies, the panel shows the pad's bearing and no
  distance.
- A ghost drone (no weight, real camera and rangefinders) steered by the
  Wayfinder crosses an empty room, goes round a wall nobody told it about,
  finds the doorway in a wall right across the room, lands on a roof, and
  finds a pad that is underneath a roof and one that is on the roof over its
  head. At a dead end it turns back. The second time through a gap it goes
  straight there. It flies straight through a window it can see and finds it
  again from the other side. With its hand on nothing it lets go. Over the
  edge of a roof with the pad straight down it does not touch down to find
  out. Sent back where it came from, it follows its own trail, which has no
  loops in it. It never flies into air it has not looked at. A drone smaller
  than the cubes of its sketch (the huge room, shown to it four times
  smaller) still keeps a whole cube from the edge of a roof.
- The rangefinder on the drone's back reads the air up to the ceiling or to
  the underside of a slab, with a beam as wide as the drone.
- Missions in the big room put the start and the goal anywhere in it, at
  least 9 m apart, the same every time for the same number. Nothing in
  `evaluate.py` that plans on a map is called "sensors only".
- A fully aware autopilot is flown on the simulator's own numbers every
  tick, and a pilot at the keys never is. Asking for those numbers changes
  nothing about the flight.

Checks added after the first audit (seven reviewers went through the game,
the autopilot, `evaluate.py`, the physics, the planner, the picture and this
file; what they found is fixed, and each fix has a check):

- Every pad, and the charging station, is somewhere the planner can find a
  way to. In the middle of a game a pad goes back to where one has been
  before sooner than have anything cleared away for it. (Where there is no
  such place either, a site is still levelled: the third audit saw it in
  three crowded small rooms out of 3,880 games.) A room built full of walls
  still has a charging station.
- Mapping the room for itself, the autopilot never climbs past space it has
  not looked at: it is wider than a cube of its map.
- Kept to its sensors, the autopilot still knows where it is after somebody
  else has flown, and does not show the sketch of the last room in the next.
- `R` is not a charging station: the same drone comes back with the battery
  it had. The yellow line starts from the pad again.
- Only keys that fly take the controls back from the autopilot.
- There is no path to a goal inside something solid.
- An episode that never settles counts as "never" in the settling time, and
  is not left out of it.
- In the viewer, `N` goes to the next course and not the one after, `L` does
  nothing on a working day, and filling the room with pillars (`O`) leaves the
  drone waiting, and the charging station clear.
- Options that make no sense (`--seed -1`, `--drones 0`, `--drain 0`, two
  tests at once, a file that is not a network) are turned down in one line.
- A throttle that is not a number is left as it was. Upside down, the flight
  controller asks for no thrust until it is the right way up. A flat battery
  has no hover speed.
- `--seed` is the seed of a run that carries on from a saved network too, and
  each taught lesson saves under a name of its own.
- Closing one picture leaves the others working. The big message is never
  written over the lines at the top left, and a long line is carried on below
  instead of running under the close-up. A picture the second process cannot
  make is painted by the window itself, and a second process closed before it
  has started leaves nothing behind.
- A model file saved by Notepad, or with a line carried on, still reads. A
  face that names a point that is not there is reported with its line. A
  model with no body can still be looked at, and a big rounded one is put in
  paint order in one go.
- The tests find the saved networks whichever folder pytest is started from.

Checks added after the second audit (seven more reviewers: the documents
against the code, the web page, training, the first audit's fixes, random
keys and long games, the sensors-only autopilot, and these tests
themselves):

- In a crowded room a path still leads to the pad and to the charging
  station. A place that was cleared for one and then given up is put back as
  it was.
- The yellow path follows a pilot who takes the controls on the way down.
- An autopilot that knows the whole room and finds no way says so, and asks
  again every few seconds. (That was not enough: it got the same answer
  each time and still hovered until the battery was flat. See the third
  audit, below.)
- `I` says what it has been set to, even with the autopilot off.
- The battery never reads less than empty.
- The programs turn down what makes no sense in one line: a training seed
  too big, a run called `../x`, a network that is not there, `--scale 50`,
  `--mouse nan`, `--obstacles 41`, a `--screenshot` with no folder to go in.
  A training run says so before it replaces a saved network, and plotting a
  run that has not started says that it has not.
- A watched landing, and a watched hover, start with the charge asked for.
- A delivery's three extra scores (soft, on target, quick) are each worth
  exactly what [Fly it yourself](#fly-it-yourself) says. `R` on a drone standing on its
  pad does not fill the battery. The autopilot goes to charge at 30% (50%
  when it has to feel its way), and stays until the battery is full.
- Kept to its senses, a drone held off the pad by a beam beside it takes the
  pad to be underneath after three seconds, and goes in from the side. (On
  course 112 the charging station is 7 cm from such a beam. The drone used
  to hang over it for forty seconds and touch down with 6% left. In thirty
  four-minute games, twenty in the big room and ten in the small, the change
  left 28 exactly as they were and one changed by a hair. On course 112 the
  lowest battery is now 29%, with 14 deliveries instead of 12.)
- On the page: one jerk of the mouse counts for no more than 150 pixels, a
  browser flying four ticks a frame turns no further for the same move, either
  Shift key comes down, and the page is told when the room has changed and
  when the autopilot only knows which way the pad is.

The reviewer of the tests planted small bugs in the code, one at a time, to
see whether any check noticed: 80 of them were tried, and 42 went unnoticed.
One of those turned out to change nothing at all. Each of the other 41 now
makes a check fail. Most of those checks are in `tests/test_limits_physics.py`
and `tests/test_limits_controllers.py`:

- The ceiling is a wall like the others. On a flat battery the motors are
  told nothing and run down. Ground effect never adds more than 30%. The
  floor can push a foot but never pull it. A box overhead is not ground.
- Speeding a rotor up twists the body the other way, and a tumbling drone
  with its rotors spinning keeps its angular momentum. A fast spin is braked
  much harder than a slow one.
- The accelerometer has an offset that is new each power-up. The rangefinder
  never reads less than nothing. How far the gyro drifts in five seconds does
  not depend on how often it is read. Out of the camera's range is pure
  black however grainy the picture, and the floor is a checkerboard.
- The flight controller's limits: how much it can learn about a steady push,
  nothing learned while it is already leaning flat out, no more lean against
  a wind than a strong wind needs, the short way round to a heading, and full
  forward with full sideways still within the tilt limit.
- A working day goes to charge at 30%, stays until the battery is full, and
  tries a landing again that never reached the charger. An explorer gives up
  waiting to see into space it never looks at. A blockage one cube thick
  across the path means planning again, and what the planner reckons each
  cube costs is worked out afresh when something new is seen.
- Kept to its senses, the drone does not come down again until it is well
  below what it landed on by mistake, forgets that after a minute, only comes
  down once it is nearly straight above the pad, and keeps air over its head.

Checks added after the third audit (seven reviewers again: what the second
audit's fixes had broken, the web page, this file and the options against
the code, every combination of the game's switches, long games, the numbers
on this page measured again, and more planted bugs), and after a bug report
from a player:

- **"When you land on an obstacle you clip through it."** Three feet on the
  top of a wall and one past its edge counted as a landing. The motors were
  cut, the drone tipped over the edge and hung inside the wall upside down,
  and the screen went on saying LANDED: nothing looked at a standing drone
  again. Now a touchdown counts only with all four feet over the same
  ground, the screen says why it does not, and a standing drone that is
  knocked over is lost like any other. Flown down onto the top of a wall a
  quarter of a metre thick, 0 to 12 cm off its middle, the drone is never
  called landed while it is toppling.
- A room built as full as it can be (course 76, the big room, 40 obstacles:
  447 boxes of wall) has a way to every pad and to the charging station.
  Where the places the dice pick keep turning out to be walled in, the pad
  goes under a spot the planner is known to reach. In 3,000 rooms, with six
  pads in each, there was a way to every pad and every station.
- With no way that keeps half a metre from everything, the fully aware
  autopilot takes one that keeps 35 cm, slowly, and goes back to the roomier
  kind as soon as there is one. Walled in on every side it says so, asks
  again, comes down to wait, and flies on when a wall is taken away.
- "No way found" is not said of a drone that has crashed, or of an autopilot
  that has only just been told the whole room again.
- A trip to the charging station is not carried into a new game, a new
  drone, or past a full battery.
- Kept to its sensors, the yellow line goes when the pilot takes the
  controls.
- `evaluate.py` turns down `--explore`, `--terrain`, `--drain` and
  `--minutes` given without the test they belong to (each used to fly a
  plain hover as if it were not there), and a wind of more than 30 m/s.
- A run cannot be called `v1.5` (its network was saved without `.zip`, and
  not found again under the name printed). A file that is not a zip file is
  not taken for a network. A round of teaching too short to keep anything
  back to check with keeps its last step.
- Kept to its sensors, a drone standing on the charging station again takes
  its height to be what it was the first time it stood there. (It adds its
  height up from the flow sensor, and the sum crept: in a 30-minute game on
  course 1 in the big room it was 45 cm out after 23 minutes. The floor it
  remembered from earlier then seemed to be something just under it, right
  over the station. It was kept off, and the battery ran out after 24
  minutes and 98 deliveries. The same game now runs the whole half hour:
  130 deliveries, and no drone lost. In the twenty four-minute games of the
  table under [Fly it yourself](#fly-it-yourself), three changed by one
  delivery each, 300 in all where there were 299, and nothing else moved.)
- Asking whether a bit of floor is clear looks only at the boxes near it,
  and answers as it always did: asked about 446,094 spots in 96 rooms the
  old way and the new, the answer was the same every time. (Every box in
  the room used to be looked at, a few hundred times for each new pad. In
  a room built as full as it can be, with over four hundred boxes, the game
  stood still at every delivery: 0.44 s on this laptop, and now 0.11 s.)
- The tables under [Results](#results) were measured again, on the finished
  code, for the supplied network and the PID. Most came out as printed, to
  the last figure: hovering (in still air, in wind, thrown in hard, on a
  battery 60% full, with perfect sensors), knocks, turns, the path
  missions in both rooms and in wind, the PID on the 205 courses with the
  map known, the landing test, the PID's working days in still air, the
  hand-built rooms and the three sensors-only trials. Not measured again:
  the earlier lessons' networks outside the exploring tables and the
  landing test, the networks on the 205 courses with the map known, the
  other battery levels, the whole-battery flight, and the `--blind` and
  5%-battery rows. Two things had moved, and are now as measured. The
  tables under [Exploring](#exploring) had not been measured since the
  first audit made the explorer more careful about climbing: that rule
  cost the PID one course of hills in 205 and the lesson-5 network one
  course of pillars (each stopped and hovered; the explorer's sixth rule
  has since got both across), and it saves the network a crash in the big
  room. And the working days had moved a little when the
  drone's legs were taught to stand on the tops of things: the supplied
  network visits 384 places in five days, not 386, and lesson 6's network,
  which cannot land, now loses one of its five days to a flat battery.

Each of this round's fixes was then taken out again, one at a time, 31
times in all, to see that a check fails without it. Two checks did not,
and were made stricter until they did.

The reviewer of the tests planted bugs again: the 43 from the second audit
that had not been run, and a hundred new ones in files that audit had not
reached (the window's picture, the reader of the model file, the page's
own code, the game in the page, the command line, the game's rules, the
terrain, the planner and the mapper). It found no bug in the game itself.
73 of the planted bugs now each make a check fail, 72 of them a check in
`tests/test_limits_game.py`, and every one of the 73 was planted once more
in the finished code to make sure. Three change nothing that can be seen.
Two were in a line this round's fixes rewrote. One is left without a
check: forgetting to plan again when the number of boxes in the room
changes. That makes no difference in a game, where boxes are only ever
taken away, and a way planned round a box that has gone is still a way.
The same reviewer found that the check on `train.py`'s options would have
started a whole training run, and never finished, had an option ever been
let through. It now asks for the shortest run there is.

Checks added with the explorer's sixth rule (look from somewhere else, or go
back the way it came, before giving up):

- Shut in a pen with walls 2 m tall, the drone flies to the far side, looks
  back at the air over the pen and climbs out. With the rule switched off,
  the same drone gives up inside it. In a pen 2.5 m tall it gets out a
  flight at a time, and passes over the wall more than 3 m up.
- With a lid on the pen it goes for a look, at most three times, and then
  gives up and hovers inside. In a pen too narrow to look across it gives
  up. (Both are what it should do. The second is the limit described under
  [Exploring](#exploring).)
- On course 308 the drone goes back the way it came, through cubes its map
  calls too close to something, and arrives, never closer than 20 cm to
  anything.
- What the camera would see from a spot is worked out as the camera sees:
  nothing higher than 20° above level, nothing further than 5 m, nothing
  behind a cube it knows to be solid. Of the spots that see most, it takes
  the nearest, and never one within half a metre of where it has already
  looked round.
- In a big room it chooses among spots on every level it can reach. (The
  first version took every 21st of them, which in that room were all on the
  lowest level, too low to see anything from. Timing the rule in the big
  room found it.)
- The cubes that keep it down are the ones it would rise into, the ones
  beside them and the ones above them, and nothing else: a cube it has not
  looked at but can fly into level is not one of them.
- The way back is its own track, in order, to the last place it was that
  the map no longer lets it plan a way to. A track that never left the part
  of the room it can still get about in leads nowhere, and so does asking
  after a search that found its way.
- At the place it went to look from, it stops and turns right round before
  anything else. After that it tries getting nearer the goal, then climbing.
  On its way back along its track it takes a way to the goal if one turns
  up, and nothing less.
- The track starts again with each goal, and when the drone is put
  somewhere else.
- A search that finds no way says which cubes it could get to. One that
  finds its way says nothing, and outside the room is never one of them.

Each part of the rule was then taken out or changed, 46 times in all, to
see that a check fails without it. Three did not at first: checks were
added until they did.

The game in the browser (`tests/test_web.py`; no browser is run, but the
game is loaded the way the page loads it):

- The game loads with numpy and nothing else: no pygame, no Gymnasium. The
  page fetches exactly the files that loading it needs, no more and no fewer.
- With the stand-in for Gymnasium, a course number builds the same room and
  the same flight is flown as with the real one.
- The page and the window fly the same game: with the same keys pressed at
  the same ticks, through a take-off, a knock, the autopilot on and off, a
  change of what it knows and a reset, the drone is in the same place at
  every tick and the same words are on the screen.
- The autopilot delivers on the page as it does in the window at all three
  levels of knowing, tick for tick.
- The camera is only on while something looks through it (taking a picture
  is half the work of a tick), and a flight is the same, to the last
  decimal, with it off. Turned back on in mid-flight for an autopilot that
  maps the room, it has at once the picture it would have had: the map and
  the flight are what they would have been had it never been off.
- Leaving out the boxes a camera cannot see changes nothing in its picture,
  and the mapper's quick way of marking what it has looked through marks the
  same cubes as the long way.
- The page only asks for colours, numbers and methods that the bridge
  really sends.
- A flight key takes the controls back from the autopilot; a demonstration
  cannot be interrupted. The mouse steers only while the page has hold of it
  or the right button is down: 300 pixels is an eighth of a turn.
- The map an exploring autopilot draws, and the drone's own 32 x 32 picture,
  reach the page whole.
- The site serves the files whose names begin with an underscore, and the two
  libraries are asked for at fixed versions.
- A demonstration carries on by itself: a lost drone is followed by the next
  a few seconds later, and the last one by the next course.
- Whatever keys are pressed, at all three levels of knowing, what the page is
  sent is text a browser can read (strict JSON: no NaN, no infinity).
- Pressing `I` with the autopilot off puts the same line on the page as in
  the window, for the same few seconds.

FPV flying and the huge room (`tests/test_fpv.py`):

- In FPV a key held rolls or pitches the drone at its rate and no faster,
  right over and round again; let go, and it stops turning and stays at
  whatever lean it was left at. Nothing levels it.
- Upside down, the rotors stop pushing the drone at the floor. `1` or `2`
  rights it from any angle.
- Tipping over costs nothing in the game until something is hit. Easy and
  Sport still have their lean limits, and the autopilot flies the easy way
  whichever mode the pilot chose.
- The mouse pitches the nose in FPV and nowhere else, and only while it is
  caught. The first-person view looks up from the nose only in FPV.
- Through a whole loop the viewer behind the drone never jumps or swings
  round, in the window and on the page.
- The huge room's course is the big room's built four times larger, the game
  is flown faster and planned coarser there, and the autopilot delivers in it.
- In the huge room a pad keeps four times as far from walls and from the
  edge of a roof as in the other rooms. Coming down, the autopilot is pulled
  to the middle of the pad as strongly in every room, and "over the pad" is
  36 cm from the end of its path there, where it is 15 cm in the others.
- Taking off, the autopilot goes straight up until it is clear of what it
  stood on (a quarter of a metre; a metre in the huge room) and plans again
  from up there, once. On course 111, on its own map, it leaves the roof its
  second pad stands on and makes its third delivery inside 75 seconds. (Led
  to the cube under that roof, it used to bob over it for two and a half
  minutes.)

The race (`tests/test_race.py`):

- A gate is only flown through the right way and through its opening. The
  same number builds the same course. Every course can be raced: its line
  goes through the middle of every gate in order, keeps clear of every
  frame, and its speeds can be flown.
- The clock starts at the first gate, a lap is every gate in order, and a
  gate flown past on the outside has to be gone back for.
- The racing pilot flies three laps from the pad with its nose the way it is
  going. It turns from where its nose is, not from where it meant it to be:
  asked what it would do while somebody else flies, it still says "turn
  toward the point".
- The reward pays for racing, less for racing with the nose anywhere, less
  again for dawdling, and nothing for falling out of the air.
- In the game a race starts on the pad in FPV with the clock stopped; a crash
  ends it and `R` starts it again; the racing pilot finishes and the screen
  says so; `P` shows the racing line.
- The `F` key can be given to another pilot, which is shown what a network is
  shown in training, and the window keeps the camera on for it.
- `T` gives the `F` key to the racing pilot in a hurry and back, in the
  middle of a race too, and `--faster` starts a race that way.
- The window and the page play a race, turn down what a race is not, and a
  demonstration goes on to the next course by itself.

The racing lesson and the practice after it (`tests/test_fast_lesson.py`,
`tests/test_race_practice.py`):

- A racing simulator hands over, next to each observation, exactly what the
  racing pilot would do there, and the network is never shown it.
- The teacher keeps nothing in its head: what it says about turning can be
  worked out from what the student sees. (With the heading the flight
  controller keeps for itself left in, it cannot.)
- In the simulators that fly the earlier lessons the teacher is the network
  as it was, and a lesson with moments that have no answer for the critic
  is still learned from.
- The networks of lessons 8, 9 and 10 each fly the first 25 seconds of a
  race from the pad without a crash, at over 11 m/s, with their noses
  typically less than 20° off the way they are going. Each still hovers
  within 4 cm, lands on a charging station and takes off again.
- Over three laps of two courses neither was trained on, lesson 8's network
  takes 84.3 s and lesson 9's at least two seconds less.
- In racing practice the race simulators come first and the rest go on with
  the earlier lessons; while `--critic-first` lasts only the critic's
  numbers change; the log keeps racing and the earlier lessons apart.
- Reminded (`--remind`), after a round of practice the network is put back
  towards what it did in the earlier lessons, on what those simulators saw
  in that round, and ends a run nearer to where it began than one that was
  not. What it has just learned to do in the race is held where it is: not
  shown the racing, the same reminder carries it more than twice as far. Its
  critic and its exploration noise are not touched. Within the tolerance,
  with no passes asked for, or while only the critic is learning, nothing is.
  It can be reminded of another network, but not of one that sees something
  else.

The faster racing lesson (`tests/test_faster_lesson.py`):

- In a hurry the racing pilot leans as far as its battery can hold it up,
  70° at most and never less than the usual 55°, and the lean it may take
  is set from the battery's voltage at every step as it flies.
- It flies the line as fast as that lean can take a bend, and does not
  hurry into a climb or a drop faster than 4 m/s.
- Thrust is turned up for a lean by as much as the pilot's settings say
  (`lean_thrust`), and for every other pilot by no more than twice, as ever.
- A racing simulator of the faster lesson hands over what the pilot in a
  hurry would do, and that pilot keeps nothing in its head either.
- Over the same courses it gets round sooner than the racing pilot and as
  safely, and on a battery that is running down it takes its time.
- `evaluate.py --race` has the pilot in a hurry in its table, and
  `teach.py --lesson faster` runs from the command line and can race its
  teacher by itself.
- Lesson 10's network takes at least an eighth less time over two courses
  than lesson 9's, leans past 58° on a full battery as its teacher does,
  and less on one 30% full.

The faster mode (`tests/test_faster_mode.py`):

- It is off until it is asked for, and it is the game's: another course or
  a new drone and it is still on. Switched off again the Easy keys fly
  exactly as they did, and with it on Sport and FPV are flown as they were.
- With it on a held key is twice the speed, the drone leans further to get
  there and to stop, and letting go still means "stop, and stay exactly
  there". On a low battery it leans less and keeps its height.
- Held keys fly where they say: four key combinations each settle at over
  10 m/s within 3° of where the keys point, steady to half a metre a second.
  The heading it steers by is the one the flight controller leans the drone
  about, whatever the lean.
- The autopilot hurries on a straight stretch and is back at its usual speed
  for the corner. It does not hurry until it is flying the stretch it is on,
  or on a slope any faster than it can climb at the rate it always climbs
  at: on one steeper than one in two, not at all.
- In a hurry the keys it presses point exactly at the point it is flying at,
  wherever its nose points. On four courses, in all three rooms, it never
  has to break off a hurry for having strayed, and gets no further off its
  line than 12 cm more than when it began (four times that in the huge room).
- In a hurry it makes at least an eighth more deliveries over two courses,
  loses no drone, comes no nearer to things and goes up and down no faster
  than it ever does.
- Only an autopilot that knows the whole room hurries: on its own map, or
  kept to its sensors, it flies tick for tick as it does with the mode off.
- `T` pressed every second or two through a flight loses no drone. Switched
  off at 8 m/s the drone keeps the further lean until it has slowed down,
  and sent to charge at 8 m/s it all but stops before it turns onto another
  path.
- In the two smaller rooms it hurries where there is room, and never at
  more than twice a held key's speed.
- `T` is the key in the window and on the page, the screen says which
  pilots it speeds up, both key lists name it, and `--faster` and
  `?faster=1` start with it on.

Turning back (`tests/test_turning_back.py`):

- Sent to charge in mid-air, and off to the pad again, the autopilot presses
  no key and keeps the path it had until it has all but stopped, and then
  turns. It stays within 1.6 m of its new path and 80 cm clear of
  everything on three flights where it used to hit an obstacle, or swing
  two and three metres wide.
- A path planned from a stop is not cut short at its first corner, and only
  such a path: every other corner is flown as it always was.
- A take-off is not broken off when the battery turns out to be low, and with
  a person at the keys the yellow line changes at once.
- It stops first in the two smaller rooms as well, and on its own map, where
  it goes by its own instruments to know that it has.

Places (`tests/test_places.py`):

- The six places are never picked by `any`, for the game or for training, and
  every older kind of course is box for box what it was.
- In all three rooms every place is made of real boxes, inside the room, with
  a way from the start to the pad for the planner, and is the same for the
  same seed. A small room is not an empty one.
- Each has its own materials, floor and light, in the window and on the page,
  and keeps them when the drone is replaced after a crash.
- `G` goes round all of them on the same course number and back to the very
  same room it began with.
- Nothing hangs over the start. (An island half a metre above it shut the
  drone in on one course: the autopilot saw no way out and never took off.)
- The autopilot delivers in each of them and loses no drone.

Missions (`tests/test_missions.py`):

- A course has the same missions for everybody, and they get harder. A
  campaign does all four in turn.
- A parcel makes the drone heavier, for the physics and for the flight
  controller, and breaks when it is set down faster than 1.2 m/s.
- A ring counts when it is flown through, not past. A photograph takes
  standing still, near enough, facing the mark, with nothing in between.
- Nothing on the screen gives away where a lost beacon is: no marker, no
  path, no pad. It is not found through a wall except from right beside it.
- The search finds it from its strength alone, and also when it does not know
  where in the room it is.
- The autopilot finishes each sort of mission: knowing everything, on its own
  map, and with its sensors only.
- The battery comes before the mission, and a crash costs a drone and not the
  mission.

Obstacles on the race track (`tests/test_hurdles.py`):

- On 24 courses the racing line keeps 2 m from everything, and from
  everywhere a moving obstacle ever gets to.
- A line that is led round nothing is, number for number, the line it always
  was, and the simulator the network trains in has no obstacles unless it is
  asked for them.
- A moving obstacle stays inside the space it says it sweeps, goes by the
  clock, and starts again with the race. Flying into one ends the race.
- The racing pilot gets round three courses with obstacles, in a hurry or not.
- `O` takes them away and puts the same ones back. The window, the drone's
  camera and the page all show the moving ones where they are.

Paths that slope (`tests/test_slopes.py`):

- Up or down a slope of one in five or two in five, from a hover or already
  flying, in a hurry or not, in the huge room and the small one, the
  autopilot gets no more than 11 cm ahead of the slope (four times that in
  the huge room) and never has to plan again. It did in every one of the
  sixteen flights in the huge room before.
- Where a path is steeper than it can climb, it gets along slower and stays
  on it. Straight up or down it still goes at the full rate.
- It passes the two places where it used to get too near to an obstacle at
  more than 1.4 m.

The page's own script (`tests/test_page.py`; these need Node.js and are
skipped without it):

- `play.js` and `logic.js` are valid JavaScript, and the page asks `logic.js`
  only for things it has.
- The address is read as this README says: names in any case, a course that
  is not a whole number or a `demo` that is neither yes nor no is turned down
  in words, and names it does not know are ignored.
- The page's clock flies sixty ticks a second whatever the screen's refresh
  rate, never more than four ticks in a frame, and nothing at all after a
  pause (a tab left in the background). Its "running slow" line only appears
  when the game really is behind.
- The fog on the page's map is where the drone has not looked: `play.js`'s own
  map-drawing code is run on a real map from the game.
- A page that cannot start (no WebGL, a library that would not load) says so.
- The whole of `play.js` is run, on a stand-in for the browser that is fed
  what the game really sends: it starts, draws frame after frame, passes the
  keys and the mouse on, and lets go of them all when the tab is left.
- A tap where the mouse cannot be caught (a phone, a tablet) does not stop
  the page, and a demonstration leaves the mouse alone.
- A computer too slow to keep up is not taken for a tab left in the
  background: the game goes on, slowly, and the page says how slowly.

## Changes from the original brief

- **3D, not 2D.** A standard X quadcopter with four motors, so the action is
  four throttles and the telemetry has 31 values.
- **`pygame-ce`** instead of `pygame` (see Setup).
- **The camera is a depth camera** with colour-coded surfaces, so that a map
  can be rebuilt from the picture alone.
- **Dense reward, no bonuses.** The brief's +15 per sub-waypoint and +100 for
  the goal are not used. The path follower gives the pilot a waypoint that is
  always close (the carrot), so the per-step reward for closing in on it and
  holding it is enough, and a network trained only to "fly to the waypoint and
  stop" can follow a whole path.
- **The network does not plan.** Planning (A\*) and mapping are ordinary
  programs. The network's job is the flying: turning "go there" into four
  throttles.
- **`play_manual.py` is a game** (take off, land on pads, score, recharge)
  with first and third person views, numbered courses and an autopilot, not
  only a test flight.
- **Four lessons are not reinforcement learning.** Lessons 1 to 5 are PPO,
  as the brief asked. Lesson 6 (flying on a part-used battery), lesson 7
  (landing), lesson 8 (racing) and lesson 10 (racing in a hurry) are taught
  by imitation: practice alone was far too slow at the first, for the
  second a good teacher was a few lines away, for the third the teacher
  was already flying the game's races, and for the fourth that teacher was
  let lean further. Lesson 9 is PPO again, on top of lesson 8, with a
  reminder between its rounds that is imitation: of lesson 8's network for
  everything but racing.

## Roadmap

What could come next (there is no fixed schedule):

1. **The network in the delivery game.** In a race the `F` key can be given
   to the network (`--race --network`). In the delivery game it is still the
   flight controller that flies, for you and for the autopilot, though the
   network can do everything that autopilot does: follow a planned path,
   land on a pad, and go and charge when its battery is low. The page has no
   network at all: PyTorch does not run there.
2. **Keeping its distance.** The network gets where it is going, but it passes
   far closer to obstacles than the PID does: within a few centimetres on some
   courses. At speed it strays 30 cm and more from the planned line, and
   nothing in its lessons rewards staying on the line. The reward only knows
   the waypoint. Practice at chasing a moving waypoint along a path, with a
   cost for leaving the path, is the obvious next lesson. (This is about the
   supplied network, lesson 7's. In still air the racing lessons turned out
   to be something like that practice: lesson 9's network passes 19 cm from
   the nearest thing on the 205 known courses, where lesson 7's passes 5 cm.
   Not in wind: see the last two tables under [Racing](#racing).)
3. **Keeping to a path in wind.** Every network hovers in a 4 m/s wind, and
   none is safe on a path in it: lesson 5's crashed on 3 of 205 known courses,
   lesson 6's on 4, lesson 7's on 3 and lesson 9's on 2, and lesson 7's and
   lesson 9's each crashed on two of five working days in that wind. The
   lessons practise hovering in wind, never following a path in it. (Lesson
   10's network crashed on 3 of the 205, on three working days of five, and
   on 3 of 40 missions in the big room: see [Racing](#racing).)
4. **Exploring in wind.** The PID controller crashed once in 205 unknown
   courses in a 4 m/s wind. The lesson-5 and lesson-7 networks did not crash,
   but each passed within 3 cm of something, lesson 7's within half a
   centimetre, the lesson-6 network hit a wall, and lesson 9's crashed on a
   course of walls. The explorer's rules keep it out of space it has not
   looked at; they do not yet leave room for being blown about.
5. **The last half-centimetre.** Lesson 3, which never had to turn, hovered
   0.9 cm from its target. Lessons 5 to 7 hover 1.4 to 1.6 cm from it, and in
   a few episodes still turn slowly when nobody has asked them to. A cost for
   turning unasked might close some of that. Most of it is the camera: see
   the next item but one.
6. **More lessons by showing.** Lesson 6 took 42 minutes to teach something
   that hours of practice had not, lesson 7 taught landing in 77, and lesson
   8 taught racing in 100. The
   same might work wherever a good teacher already exists. The PID controller keeps its distance from
   obstacles and leans into a wind it can feel, and the network could be
   shown how it does both.
7. **The camera in the network.** The network is given the picture, and
   nothing in its lessons so far needs it: the planner keeps it away from
   obstacles. At the moment the picture only costs. With it blacked out the
   network hovers 1.0 cm from its target instead of 1.9 cm, and none of its
   hovers parks to one side (see
   [One hover in twenty](#one-hover-in-twenty-is-pushed-off-target-by-the-camera)).
   Either the picture should be given a job, such as keeping clear of
   something the planner does not know about, or the network should be taught
   to fly as it does blind. The second is one more taught lesson, and its
   teacher is the network itself with the picture blacked out. It would have
   to be checked on every other test first: so far only hovering has been
   flown blind.
8. **A racer that flies like an FPV pilot.** Lesson 10 took the first of
   the two things that had room in them: a teacher that leans as far as its
   battery can hold and flies the line up to 1.4 times as fast took a sixth
   off the network's races. What is left on that road is small. Practice
   after the lesson found nothing, and the reward itself pays only 2% more
   for flying a twentieth faster again. The other thing is untouched: the
   line is still the same smooth line through the middle of every gate,
   and nothing here flies the way an FPV pilot can when the angle limits
   are off (key `3` in the game): no flips, no rolls, no dive through a
   gate from above, no line that cuts close to a frame to save a metre.
   That would need a line, a teacher and a reward of its own. And the
   faster racer is a little worse in wind than the one before it (item 3),
   which a lesson that races in wind might put right.
9. **Moving things in the delivery game**, and a mapper that can forget. In a
   race two kinds of obstacle move, and the racing pilot knows beforehand
   everywhere they ever get to. An autopilot that draws its own map does
   not: a box that has moved on would stay on its map for good.
10. **An explorer that can look up.** Starting at the bottom of a hollow about
   a metre across, the exploring drone gives up, because its camera cannot
   see the air above it (5 of 1,200 courses of hills). The rangefinder on its
   back can. Rising straight up for as long as that rangefinder reads clear
   air, the way the pilot with no map already does, would get it out.
11. **A graphics card for the window's picture.** In the window every pixel is
   worked out by the processor, in Python. That is why each face of the drone
   is one flat colour, why shadows only ever fall straight down, and why the
   window is no bigger. The [browser version](#play-it-in-your-browser)
   already does it the other way: the page is handed the same model file and
   the same room, and is sent the drone's position 60 times a second by the
   simulator, which stays exactly as it is. The same could be done for the
   window, or with a full 3D engine for real lighting and textures: the
   physics, the sensors and the training do not depend on how the picture is
   made.
