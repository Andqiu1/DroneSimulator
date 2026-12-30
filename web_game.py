"""The game, for a web page: https://andqiu1.github.io/DroneSimulator/play/

The page (play/index.html) runs this very simulator inside the browser: the same physics, flight controller,
courses and autopilot as `python play_manual.py`, with Python itself compiled to WebAssembly (Pyodide). Python is
several times slower there, and the desktop game's picture is painted by Python, so the page does not use it: it
draws the room with the graphics card instead (three.js, from the same 3D model file and the same colours).

This file is the bridge between the two, and it knows nothing about browsers. ``WebGame`` is handed key presses
by name ("KeyW", "Space": the names a browser gives them) and mouse movement, flies the game, and hands back what
there is to draw as text (JSON). So all of it can be tested here, with no browser: tests/test_web.py.

    game = WebGame(seed=7)
    game.key("Space", True)          # hold SPACE
    state = json.loads(game.frame(1))  # one sixtieth of a second later
"""

from __future__ import annotations

import base64
import json
import math
import zlib

import numpy as np

from env import palette, terrain
from env.drone_env import CHARGE_SECONDS, CHARGER_RADIUS, ROOMS
from env.race import LAPS
from game import (
    ACRO, ACRO_LOOK_UP, AWARE, CRASHED, EASY, FLYING, GAME_OVER, KNOWS, KNOWS_NOTES, KNOWS_WORDS, MODE_NOTES,
    MOUSE_PITCH, MOUSE_TURN, SPORT, TOLD_FOR, Controls, Game,
)  # fmt: skip
from missions import MISSIONS
from race_game import RaceGame

CHASE, FPV, ROOM = "chase", "fpv", "room"  # (the same words as env/rendering.py, which needs pygame and is not loaded here)
VIEW_NAMES = {ROOM: "room view", CHASE: "third person", FPV: "first person"}
VIEW_WORDS = {"third": CHASE, "first": FPV, "room": ROOM}
MODE_KEYS = {"Digit1": EASY, "Digit2": SPORT, "Digit3": ACRO}  # manual (no flight controller at all) is not offered on the page
MODE_WORDS = {"easy": EASY, "sport": SPORT, "fpv": ACRO}  # what the address calls them: ?mode=fpv
#: The keys that fly. Touching one takes the controls back from the autopilot. (Left Ctrl is not one of them here,
#: as it is in the window: in a browser, Ctrl with W closes the page.)
FLIGHT_KEYS = (
    "KeyW", "KeyS", "KeyA", "KeyD", "Space", "ShiftLeft", "ShiftRight", "KeyQ", "KeyE", "ArrowLeft", "ArrowRight",
)  # fmt: skip
HELP = (
    "MOUSE turn   W/S forward/back   A/D left/right   SPACE up   SHIFT down   Q/E turn   K knock   M free the mouse",
    "V first/third person   B room view ([ ] walk round)   1 easy  2 sport  3 FPV   T faster mode   R to pad",
    "F autopilot   I what it knows (everything / own map / sensors only)   P show the path   H hide these lines",
    f"N next course   G next place   J next mission   C, X what the camera sees   yellow pad: recharge in {CHARGE_SECONDS:.0f} s",
)
RACE_HELP = (
    "MOUSE turn (FPV: and nose up/down)   W/S nose down/up   A/D roll   SPACE more power   SHIFT less   Q/E turn",
    "1 easy  2 sport  3 FPV   T faster mode   R start again   N next course   O obstacles on/off   M free the mouse",
    "V first/third person   B room view ([ ] walk round)   F the racing pilot flies   P show the racing line   H hide",
    "through the green gate, then the yellow one: three laps. The clock starts at the first gate",
)
BANNER_CLEAR = 4  # lines at the top left that the big message clears as it is (env/rendering.py has the same number)
DEMO_WAIT = 4.0  # seconds a demonstration leaves a crash on the screen before it carries on by itself
RACE_WAIT = 5.0  # ...and a race that is over
PANEL_EVERY = 3  # the drone's own camera picture is sent with every third frame (20 times a second)
MAP_EVERY = 12  # the map an exploring autopilot has drawn is sent five times a second


def _round(values, places: int = 4) -> list[float]:
    return [round(float(v), places) for v in values]


class WebGame:
    """One game and the pilot's keys: what `play_manual.App` is to the window, this is to the web page."""

    def __init__(
        self,
        seed: int | None = None,
        room: str | None = None,
        knows: str | None = None,
        view: str = "third",
        mode: str | None = None,
        demo: bool = False,
        terrain_kind: str | None = None,
        obstacles: int = 4,
        drones: int = 3,
        drain: float | None = None,
        noise: bool = True,
        mouse_turn: float = MOUSE_TURN,
        race: bool = False,
        laps: int | None = None,
        faster: bool = False,
        mission: str | None = None,
        clear: bool = False,
    ):
        """``race``: the race (race_game.py) and not the delivery game. It starts in FPV mode unless ``mode`` says otherwise.

        ``room``, ``knows``, ``terrain_kind`` and ``mission`` belong to the delivery game (left out: the huge room, an
        autopilot that knows everything, any kind of course, and flying from pad to pad), and ``laps`` to the race (left out: three).
        So does ``clear``: a track with nothing on it between the gates (the O key switches that).
        ``faster``: the game starts in the faster mode (the T key). The EASY keys are twice as fast; the delivery
        game's autopilot hurries along its path, and in a race the racing pilot at the F key is the one in a hurry.
        """
        if view not in VIEW_WORDS:
            raise ValueError(f"view must be one of {sorted(VIEW_WORDS)}, not {view!r}")
        if mode is not None and mode.lower() not in MODE_WORDS:
            raise ValueError(f"mode must be one of {', '.join(MODE_WORDS)}, not {mode!r}")
        self.race = bool(race)  # gates and a clock, not pads and a score
        if self.race:
            for name, given in (("room", room), ("knows", knows), ("terrain", terrain_kind), ("mission", mission)):
                if given is not None:
                    raise ValueError(f"{name} is for the delivery game, not for a race")
            if laps is not None and not 1 <= int(laps) <= 99:
                raise ValueError(f"laps must be from 1 to 99, not {laps!r}")
            self.game = RaceGame(
                seed, noise, MODE_WORDS[(mode or "fpv").lower()], LAPS if laps is None else int(laps), drain, faster,
                obstacles=not clear,
            )  # fmt: skip
        else:
            room = "huge" if room is None else room
            knows = "everything" if knows is None else knows
            terrain_kind = "any" if terrain_kind is None else terrain_kind
            if laps is not None:
                raise ValueError("laps is for a race: ?race=1&laps=5")
            if clear:
                raise ValueError("clear is for a race: ?race=1&clear=1")
            if room not in ROOMS:
                raise ValueError(f"room must be one of {sorted(ROOMS)}, not {room!r}")
            if knows not in KNOWS_WORDS:
                raise ValueError(f"knows must be one of {sorted(KNOWS_WORDS)}, not {knows!r}")
            if terrain_kind != "any" and terrain_kind not in terrain.EVERY_STYLE:
                raise ValueError(f"terrain must be any or one of {terrain.EVERY_STYLE}, not {terrain_kind!r}")
            if mission is not None and mission not in MISSIONS:
                raise ValueError(f"mission must be one of {MISSIONS}, not {mission!r}")
            self.game = Game(
                seed, obstacles, noise, MODE_WORDS[(mode or "easy").lower()], drones, terrain_kind, drain,
                knows=KNOWS_WORDS[knows], room=room, kinds=terrain.ALL_STYLES, faster=faster,
                mission=mission,
            )  # fmt: skip
        self.demo = demo  # the computer flies, and cannot be interrupted
        self.auto = demo  # the autopilot is flying (F)
        self.show_path = demo  # draw the planned path to the pad (P)
        self.told = 0.0  # s: how much longer the line saying what the autopilot may know stays up after I
        self.view = VIEW_WORDS[view]
        self.show_frustum = False  # C: lines from the lens to the corners of what the camera sees
        self.sharp_camera = True  # X: the panel shows the view from the lens, or the drone's own 32 x 32 picture
        self.show_help = True  # H
        self.mouse_look = False  # has the page caught the mouse pointer, so that moving it steers?
        self.dragging = False  # is the right mouse button down? (steers while the pointer is free)
        self.mouse_turn = mouse_turn  # degrees of turn per pixel
        self.mouse_dx = 0.0  # how far the mouse has moved since the last frame (pixels)
        self.mouse_dy = 0.0  # ...and towards the pilot (FPV: pulls the nose up). Only a caught mouse does that
        self.orbit = 0  # [ and ]: which way the room view is walking round the room (-1, 0, 1)
        self.held: set[str] = set()  # the keys that are down right now
        self.frames = 0
        self.trail = 0  # goes up when the drone is put back on its pad: the page forgets the trail it has drawn
        self.waited = 0.0  # a demonstration: seconds since the drone was lost (see _carry_on)
        self._path_of, self._path = None, []  # the path the autopilot last gave, and that path rounded for the page

    # ------------------------------------------------------------------ what the pilot does
    def key(self, code: str, down: bool) -> None:
        """A key went down or came up. ``code`` is the browser's name for where the key is: "KeyW", "Space"."""
        if not down:
            self.held.discard(code)
            return
        again = code in self.held  # (a key that is held down keeps reporting itself: only its first press counts)
        self.held.add(code)
        if again:
            return
        game = self.game
        if code in MODE_KEYS:
            game.set_mode(MODE_KEYS[code])
        elif code == "KeyT":
            game.set_faster(not game.faster)
        elif code == "KeyV":
            self.view = CHASE if self.view == FPV else FPV
        elif code == "KeyB":
            self.view = CHASE if self.view == ROOM else ROOM
        elif code == "KeyR":
            game.respawn()
            self.trail += 1
        elif code == "KeyN":
            game.new_game()
            self.trail += 1
        elif code == "KeyG" and not self.race:  # (a race has its own room, with gates in it)
            game.next_place()
            self.trail += 1
        elif code == "KeyJ" and not self.race:
            game.next_mission()
            self.trail += 1
        elif code == "KeyO" and self.race:
            game.set_obstacles(not game.with_obstacles)
            self.trail += 1
        elif code == "KeyK":
            game.knock()
        elif code == "KeyF" and not self.demo:
            self.auto = not self.auto
            self.show_path = self.show_path or self.auto
        elif code == "KeyI" and not self.race:  # (the racing pilot is what it is)
            game.set_knows(KNOWS[(KNOWS.index(game.knows) + 1) % len(KNOWS)])
            self.told = TOLD_FOR  # (with the autopilot off and no path shown, nothing else would say so)
        elif code == "KeyP":
            self.show_path = not self.show_path
        elif code == "KeyC":
            self.show_frustum = not self.show_frustum
        elif code == "KeyX":
            self.sharp_camera = not self.sharp_camera
        elif code == "KeyH":
            self.show_help = not self.show_help

    def mouse(self, dx: float, dy: float = 0.0) -> None:
        """The mouse moved ``dx`` pixels to the right and ``dy`` towards the pilot.

        Sideways it steers, while the page has hold of it or it is being dragged. Towards the pilot
        it pulls the nose up, flown the FPV way, and only while the page has hold of it.
        """
        if (self.mouse_look or self.dragging) and math.isfinite(dx):
            self.mouse_dx += max(-150.0, min(150.0, float(dx)))
        if self.mouse_look and math.isfinite(dy):
            self.mouse_dy += max(-150.0, min(150.0, float(dy)))

    def pointer(self, caught: bool) -> None:
        """The page caught the mouse pointer (moving it steers), or let it go."""
        self.mouse_look = bool(caught) and not self.demo
        self.mouse_dx = self.mouse_dy = 0.0

    def drag(self, on: bool) -> None:
        """The right mouse button went down (dragging the mouse now steers) or came up."""
        self.dragging = bool(on) and not self.demo

    def let_go(self) -> None:
        """The page lost the keyboard (another window was clicked): no key-up will arrive, so let go of every key."""
        self.held.clear()
        self.dragging = False
        self.pointer(False)

    def controls(self, mouse_dx: float = 0.0, mouse_dy: float = 0.0) -> Controls:
        """What the keys that are down are asking for: the same as `play_manual.read_controls`."""
        def down(*codes) -> bool:
            return any(code in self.held for code in codes)

        return Controls(
            forward=down("KeyW") - down("KeyS"),
            right=down("KeyD") - down("KeyA"),
            up=down("Space") - down("ShiftLeft", "ShiftRight"),
            turn=down("KeyQ", "ArrowLeft") - down("KeyE", "ArrowRight"),
            turn_by=-math.radians(self.mouse_turn * mouse_dx),  # mouse to the right turns right
            pitch_by=-math.radians(MOUSE_PITCH * mouse_dy),  # FPV: mouse pushed away puts the nose down
        )

    # ------------------------------------------------------------------ one frame
    def frame(self, ticks: int = 1) -> str:
        """Advance the game by ``ticks`` sixtieths of a second. Returns what there is to draw, as JSON."""
        ticks = max(1, min(8, int(ticks)))
        game = self.game
        game.env.use_camera(self.wants_pictures())
        self.orbit = ("BracketRight" in self.held) - ("BracketLeft" in self.held)
        if self.auto and not self.demo and any(code in self.held for code in FLIGHT_KEYS):
            self.auto = False  # the pilot has grabbed the controls
        for _ in range(ticks):  # the mouse's movement is shared out between the ticks
            if self.auto:
                pilot = game.autopilot.controls()
            else:
                pilot = self.controls(self.mouse_dx / ticks, self.mouse_dy / ticks)
                if self.show_path:
                    game.autopilot.refresh()  # keep the yellow line leading from the drone to the pad
            game.update(pilot)
        self.mouse_dx = self.mouse_dy = 0.0  # the mouse only steers for as long as it keeps moving
        self.told = max(0.0, self.told - ticks * game.env.dt)
        if self.demo:
            self._carry_on(ticks * game.env.dt)
        state = self.state()
        self.frames += 1
        return json.dumps(state, separators=(",", ":"))

    def _carry_on(self, seconds: float) -> None:
        """A demonstration has nobody at the keys, and on a phone there are none to press.

        So it does not wait for R after a crash: a few seconds later it brings
        out the next drone by itself, and after the last drone it starts a
        new game on the next course.
        """
        game = self.game
        if self.race:  # a race that is over, or lost: a few seconds later, the next course
            if game.state != CRASHED and game.race.finished is None:
                self.waited = 0.0
                return
            self.waited += seconds
            if self.waited >= RACE_WAIT:
                self.waited = 0.0
                game.new_game()
                self.trail += 1
            return
        if game.state not in (CRASHED, GAME_OVER):
            self.waited = 0.0
            return
        self.waited += seconds
        if self.waited >= DEMO_WAIT:
            self.waited = 0.0
            game.new_game() if game.state == GAME_OVER else game.respawn()
            self.trail += 1

    def wants_pictures(self) -> bool:
        """Is anything looking at the drone's own camera pictures?

        Taking one is half the work of a tick, and Python in a browser is
        slow, so the camera is only on while its pictures are used: by an
        autopilot that maps the room or feels its way (one that knows
        everything does not look), by the panel (X) or by the lines from the
        lens (C). The flight is the same either way, tick for tick.
        """
        looking = (self.auto or self.show_path) and self.game.knows != AWARE and not self.race
        return looking or not self.sharp_camera or self.show_frustum

    def hud(self) -> list[str]:
        """The lines at the top left: the same words as the window's."""
        game = self.game
        hud = [MODE_NOTES[game.mode], f"{game.state}   {VIEW_NAMES[self.view]}"]
        hud.append(game.course_note)
        if game.mission_note:
            hud.append(game.mission_note)
        if self.auto:
            hud[0] = game.auto_note  # whichever mode the pilot has chosen (it comes back with the controls)
            hud.append("AUTOPILOT" + ("" if self.demo else " (any flight key takes over)"))
        elif not self.demo:
            hud.append("mouse steers (M frees it)" if self.mouse_look else "click to steer with the mouse")
        if game.faster_note:
            hud.append(game.faster_note)
        if (self.auto or self.show_path or self.told > 0.0) and not self.race:
            hud.append(KNOWS_NOTES[game.knows] + ("" if self.demo else "  (I)"))
        if self.auto or self.show_path:
            if game.autopilot.set_down:
                hud.append("no way found: down to save the battery, and still looking")
            elif game.autopilot.lost:
                hud.append("no way found yet: looking again")
            elif game.autopilot.tight and self.auto:
                hud.append("a tight way: taking it slowly")
            if self.auto and game.autopilot.feeling and game.autopilot.finder and game.state == FLYING:
                hud.append(f"feeling its way: {game.autopilot.finder.doing}")
        return hud

    def state(self) -> dict:
        """Everything the page draws that can change from frame to frame."""
        game, env = self.game, self.game.env
        dyn, world = env.dyn, env.world
        headline, note, colour = game.banner()
        if self.demo and self.race:  # (nobody is there to press R or N: see _carry_on)
            if game.state == CRASHED or game.race.finished is not None:
                note = "the next course is coming up"
        elif self.demo and game.state in (CRASHED, GAME_OVER):
            note = "the next course is coming up" if game.state == GAME_OVER else "the next drone is on its way"
        hud = self.hud()
        lens, basis = env.sensors.camera_pose(dyn)
        state = {
            "frame": self.frames,
            "time": round(dyn.time, 4),
            "room": self.room_id(),
            "trail": self.trail,
            "position": _round(dyn.position),
            "quat": _round(dyn.quat, 5),  # w, x, y, z: the drone's axes -> the room's
            "rotors": _round(dyn.n, 3),  # how fast each rotor is turning, 0..1
            "ground": round(float(world.top_under(dyn.x, dyn.y, dyn.z)), 4),  # how high whatever is under the drone is
            "lens": _round(lens),
            "looking": _round(basis[0]),  # the way the camera points...
            "lens_down": _round(basis[2]),  # ...and which way is down in its picture
            "view": self.view,
            # Flown the FPV way, first person looks up from the nose, as a racing drone's camera does (rad).
            "look_up": ACRO_LOOK_UP if game.mode == ACRO and not self.auto else 0.0,
            "orbit": self.orbit,
            "state": game.state,
            "mode": game.mode,
            "auto": self.auto,
            "hud": hud,
            "status": list(game.status),
            "footer": list(RACE_HELP if self.race else HELP) if self.show_help else ["H  show the keys"],
            "banner": headline or None,
            "banner_lower": max(0, len(hud) - BANNER_CLEAR),  # lines the big message moves down, to clear the ones above it
            "banner_colour": list(colour),
            "note": note or None,
            "note_colour": list(palette.TEXT if headline else colour),  # a note with no headline over it takes the colour
            "pads": [[*_round(pad[:2]), pad[2], list(pad[3]), round(pad[4], 4)] for pad in game.pads_drawn],
            # Where the column of light stands (x, y, the height of its foot), or None for none.
            "beacon": None if game.beacon is None else _round(game.beacon),
            # Openings to light up (a race's gates): x, y, z, the way through (0 east, 1 north, 2 west, 3 south),
            # width, height, colour.
            "gates": [[*_round(gate[:3]), int(gate[3]), gate[4], gate[5], list(gate[6])] for gate in game.gates_drawn],
            "aim_name": game.aim_name,  # what the compass marker and the panel's "TO ..." point at
            "charger": None if game.charger is None else [*_round(game.charger), CHARGER_RADIUS],
            "path": self.path_drawn(),
            # Where the boxes that move are now: which box of ``room()`` each is, and its low corner.
            "movers": [[row, *_round(world.obstacles[row, :3])] for row, _ in world.movers],
            "signal": None if game.signal is None else round(game.signal, 4),  # a lost beacon's radio (missions.py), 0 to 1
            "parcels": game.parcels,  # how many are slung under the drone
            "sharp": self.sharp_camera,
        }
        if self.show_frustum:
            state["frustum"] = self.frustum()
        state["panel"] = self.panel()
        mapper = game.autopilot.mapper if self.auto or self.show_path else None
        state["mapping"] = mapper is not None
        if mapper is not None and self.frames % MAP_EVERY == 0:
            state["map"] = self.map_drawn(mapper)
        return state

    def path_drawn(self) -> list:
        """The yellow line (P), rounded for the page. A line that has not changed is not rounded again."""
        if not self.show_path:
            return []
        path = self.game.autopilot.path
        if path is not self._path_of:
            self._path_of, self._path = path, [_round(point, 3) for point in path]
        return self._path

    def panel(self) -> dict:
        """What the instruments read: the numbers on the panel at the right, from the drone's own sensors."""
        game, env = self.game, self.game.env
        r, dyn = env.readings, env.dyn
        way = r.to_waypoint
        fix = [w - t for w, t in zip(env.waypoint, way)]  # where the drone is, by its own position fix
        height = max(0.0, float(fix[2]))
        if game.aim is not None:  # (a race: the next gate, not the point the simulator leads the racing pilot with)
            way = [a - f for a, f in zip(game.aim, fix)]
        panel = {
            # Where the drone is by its own position fix (what the map on the panel shows).
            "fix": _round(fix[:2]),
            "euler": _round(r.euler),  # roll, pitch, yaw (rad), from the attitude sensor
            "gyro": _round(r.gyro),  # rad/s
            "accel": _round(r.accel),  # m/s^2
            "velocity": _round(r.velocity),  # m/s: east, north, up
            "to_pad": _round(way),  # m: east, north, up
            # Kept to its senses the autopilot is told which way the pad is, not how far: the panel says the same.
            "direction_only": bool(self.auto and game.autopilot.feeling),
            "height": round(height, 4),
            "motors": _round(r.motors, 3),  # how fast each rotor is turning, as the drone measures it
            "command": _round(dyn.cmd, 3),  # and how fast each has been told to turn
            "thrust": round(float(sum(dyn.thrust)), 3),
            "power": round(float(dyn.power), 2),
            "battery": round(float(r.battery), 4),
            "voltage": round(float(r.voltage), 3),
            "current": round(float(dyn.current), 3),
        }
        if not self.sharp_camera and r.camera is not None and self.frames % PANEL_EVERY == 0:
            # The drone's own picture: 32 x 32, three bytes a pixel, row by row from the top.
            picture = np.ascontiguousarray(r.camera, dtype=np.uint8)
            panel["camera"] = base64.b64encode(picture.tobytes()).decode("ascii")
            panel["camera_size"] = int(picture.shape[0])
        return panel

    def frustum(self) -> list[list[float]]:
        """Where the four corners of the camera's picture land (the lines from the lens that the C key shows)."""
        env = self.game.env
        camera = env.sensors.camera
        lens, basis = env.sensors.camera_pose(env.dyn)
        n = camera.params.resolution
        corners = [0, n - 1, n * n - 1, n * (n - 1)]
        reach = np.minimum(camera.last_depth.reshape(-1)[corners], camera.params.max_range)
        hits = np.array(lens) + (camera.rays[corners] @ basis) * reach[:, None]
        return [_round(hit, 3) for hit in hits]

    def map_drawn(self, mapper) -> dict:
        """The map the autopilot has drawn from its camera: how high each square is built up, and which it has seen."""
        heights = mapper.plan_view()
        top = float(self.game.env.world.size[2])
        seen = mapper.seen.any(axis=2)
        scaled = np.clip(np.round(255.0 * heights / top), 0, 255).astype(np.uint8)
        return {
            "cell": float(mapper.course.cell),
            "shape": [int(heights.shape[0]), int(heights.shape[1])],  # squares east, squares north
            "heights": base64.b64encode(np.ascontiguousarray(scaled).tobytes()).decode("ascii"),  # 0..255 = floor..ceiling
            "seen": base64.b64encode(np.ascontiguousarray(seen, dtype=np.uint8).tobytes()).decode("ascii"),
        }

    # ------------------------------------------------------------------ what rarely changes
    def room_id(self) -> int:
        """A number that changes whenever the room is rebuilt: the page then asks for ``room()`` again."""
        world = self.game.env.world
        boxes = np.array(world.obstacles, dtype=np.float64)
        for row, mover in world.movers:
            boxes[row] = mover.box[:6]  # (a box that moves is still the same box: `frame` says where it has got to)
        return zlib.crc32(world.scene.encode(), zlib.crc32(boxes.tobytes(), int(self.game.course) & 0xFFFFFFFF)) & 0x7FFFFFFF

    def room(self) -> str:
        """The room and everything that stands in it, as JSON. It only changes with a new game."""
        env = self.game.env
        return json.dumps(
            {
                "id": self.room_id(),
                "size": _round(env.world.size),  # east-west, north-south, floor to ceiling (m)
                "boxes": [_round(box) for box in env.world.obstacles.tolist()],  # x0, y0, z0, x1, y1, z1
                # The colours of each of them, sides and then top; and of the room itself (env/palette.py).
                "paints": [[*sides, *top] for sides, top in (palette.paint(look, box) for *box, look in env.world.boxes())],
                "scene": palette.scene(env.world.scene),
                "movers": [row for row, _ in env.world.movers],  # which of the boxes move (``frame`` says where they are)
                "course": self.game.course,
                "terrain": env.terrain_built,
            },
            separators=(",", ":"),
        )

    def setup(self) -> str:
        """What never changes: the colours, where the drone's middle is in its model, its rotors, its camera."""
        env = self.game.env
        airframe = env.dyn.airframe
        camera = env.sensors.camera.params
        colours = {name: list(value) for name, value in vars(palette).items() if name.isupper() and isinstance(value, tuple)}
        return json.dumps(
            {
                "colours": colours,
                "centre": _round(airframe.com, 5),  # the centre of mass, in the model's axes: the drone turns about it
                "rotors": [[round(r.x, 5), round(r.y, 5), round(r.z, 5), int(r.spin)] for r in airframe.rotors],
                "camera_fov": round(math.degrees(camera.fov), 3),
                "tick": env.dt,
                "charge_seconds": CHARGE_SECONDS,
                "crate": list(palette.MATERIALS["crate"][0]),  # what a parcel is made of
            },
            separators=(",", ":"),
        )
