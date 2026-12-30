"""Fly the quadcopter yourself: a small delivery game.

    python play_manual.py

You start standing on a landing pad with the motors off. Hold SPACE to take
off, fly to the green pad and land on it: put the landing legs on the floor and
the motors switch themselves off. Landing gently, in the middle of the pad and
quickly scores more. Hit something or land too hard and you lose a drone. You
have three.

Watch the battery. It is a small one: about two and a half minutes of flying.
Somewhere in every room there is a charging station, the yellow pad with the
lightning bolt. Land on it and stay put: the battery is full again in five
seconds. If the battery runs out in the air, the motors stop and the drone
falls.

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
    1 / 2 / 3    how the flight controller flies for you
                   1  EASY     you pick a direction; let go and the drone brakes and hovers on the spot
                   2  SPORT    you pick how far to lean; let go and it levels out, but it keeps drifting
                   3  FPV      the way a racing drone is flown: W/S pitch it and A/D roll it for as long
                               as they are held, and it stays at whatever angle you leave it. Nothing
                               levels it and no angle is too far: it will loop and roll right over.
                               SPACE and SHIFT are the throttle, and push along the drone's own "up".
                               The mouse pitches as well as turns. First person looks 25 degrees up
                               from the nose, as a racing drone's camera does: leaning forward at
                               speed, you look where you are going.
                               (Upside down and falling? 1 or 2 turns it the right way up.)
    T            the faster mode, on and off. Flown the EASY way, a held key is then twice the speed,
                 and the drone leans up to 55 degrees (and not 30) to get there and to stop again.
                 The autopilot (F) hurries along the straight stretches of its path, and is back at
                 its usual speed for every corner and for the pad: only while it knows the whole
                 room (I). In a race it is the racing pilot at F that hurries: up to 70 degrees
    F            autopilot: the computer plans a path round the obstacles, flies it and lands.
                 When the battery gets low it goes to the charging station first.
                 It always flies the EASY way, whichever of 1 and 2 you have chosen.
                 Touch any flight key to take over again, in your own mode
    I            what the autopilot is allowed to know
                   FULLY AWARE    everything: the whole map of the room before it takes off, and
                                  exactly where it is, how fast it is going and which way up
                   OWN MAP        what its own instruments tell it: it starts with an empty map,
                                  fills it in from its camera as it flies, and plans on that
                   SENSORS ONLY   no map to plan on and no planner. It is told which way the pad
                                  is (not how far), and has to feel its way there with its
                                  camera and its rangefinders
    P            show / hide the planned path to the pad (the yellow line)
    R            put the drone back on its pad, with the battery as it is (after a crash: bring out the next drone)
    N            new game on the next course
    G            the same course number, built as another place: forest, canyon, downtown, warehouse,
                 ruins, islands, and then back to whatever the number says
    J            the same course, with something else to do there: courier, rings, inspect, rescue,
                 campaign (all four in turn, harder every time), and then back to flying from pad to pad
    O            in a race: take away the obstacles between the gates, or put them back
    K            knock the drone (a shove and a spin)
    C            show what the camera can see       H  hide / show the key list       ESC  quit
    X            the camera picture on the panel: sharp (128 x 128), or the drone's own 32 x 32

`--scale 2` draws the window twice as big (1 is 1240 x 680; left out, the display's own scale).

In all three the flight controller does the stabilising: the rotors are never
yours to balance. In EASY and SPORT it also keeps the drone level; in FPV it
holds whatever angle you have put it at. To find out what it is like with no
flight controller at all, start the game with
`--mode manual`. Then the keys drive the four motors directly and nothing keeps
the drone level. That mode cannot be switched on from the keyboard, so you
cannot land in it by accident.

Every room is a numbered course (shown at the top left). The same number always
builds the same course, so `python play_manual.py --seed 7 --terrain hills` is the
same game for everyone. `--terrain` picks what the course is made of: scatter,
pillars, walls, hills, mixed, city, platforms, gates, cave, everything, or any
(a different one of those each time); or a whole place: forest, canyon,
downtown, warehouse, ruins or islands. `--mission` picks what there is to do
(see missions.py). `--room small` is the 8 x 6 m room the networks
practise in; the game is played in one four times that size.

The legs can stand on anything flat: the floor, a roof, a table, the top of a
hill. Some of the green pads are up on a roof. Anything but the legs touching
anything is still a crash, and so is coming down too hard.

This file is the window: the keyboard, the mouse and the picture. The rules
(`Game`: taking off, landing, scoring) and the autopilot are in game.py, which
knows nothing about the keyboard or the screen, so the same rules are driven
by this window, by the tests, and by the game that plays in a web browser.
"""

from __future__ import annotations

import argparse
import math
import os
import time

import pygame

from env import terrain
from env.drone_env import CHARGE_SECONDS, CHARGER_RADIUS, ROOMS
from env.rendering import CHASE, FPV, ROOM, TARGET, TEXT, VIEW_NAMES, Renderer
from game import (  # noqa: F401  (the rules; the tests reach some of these through here)
    ACRO, ACRO_LOOK_UP, AWARE, AutoPilot, CRASHED, Controls, DRAIN, EASY, FLYING, GAME_OVER, Game, HOME_PAD, KNOWS,
    KNOWS_NOTES, KNOWS_WORDS, LANDED, MANUAL, MAX_LEAD, MODE_NOTES, MOUSE_PITCH, MOUSE_TURN, OWN_MAP, PAD_RADIUS,
    RED, SENSORS, SPORT, TOLD_FOR, TURN_RATE, demo_pilot, Senses,
)
from env.race import LAPS
from missions import DELIVERY, MISSIONS
from options import SCALE, number, picture, saved_network, whole
from race_game import RACING_NETWORK, RaceGame

MODE_KEYS = {pygame.K_1: EASY, pygame.K_2: SPORT, pygame.K_3: ACRO}  # manual is deliberately not on a key: see above
MODE_WORDS = {"easy": EASY, "sport": SPORT, "fpv": ACRO, "manual": MANUAL}  # what --mode calls them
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
RACE_WAIT = 5.0  # s: how long a demonstration leaves a finished race (or a crash) on the screen
FLIGHT_KEYS = (
    pygame.K_w, pygame.K_s, pygame.K_a, pygame.K_d, pygame.K_SPACE, pygame.K_LSHIFT, pygame.K_RSHIFT,
    pygame.K_LCTRL, pygame.K_q, pygame.K_e, pygame.K_LEFT, pygame.K_RIGHT,
)  # fmt: skip


def read_controls(held, mouse_dx: float = 0.0, mouse_turn: float = MOUSE_TURN, mouse_dy: float = 0.0) -> Controls:
    """``held`` is the set of keys that are down right now; ``mouse_dx`` and ``mouse_dy`` are how far the mouse
    moved (pixels: to the right, and towards the pilot)."""
    def down(*keys) -> bool:
        return any(key in held for key in keys)

    return Controls(
        forward=down(pygame.K_w) - down(pygame.K_s),
        right=down(pygame.K_d) - down(pygame.K_a),
        up=down(pygame.K_SPACE) - down(pygame.K_LSHIFT, pygame.K_RSHIFT, pygame.K_LCTRL),
        turn=down(pygame.K_q, pygame.K_LEFT) - down(pygame.K_e, pygame.K_RIGHT),
        turn_by=-math.radians(mouse_turn * mouse_dx),  # mouse to the right turns right
        pitch_by=-math.radians(MOUSE_PITCH * mouse_dy),  # FPV: mouse pushed away puts the nose down
    )


class App:
    """The window: reads the keyboard and mouse, runs the game, draws it."""

    def __init__(
        self,
        game: Game,
        view: str = CHASE,
        window: bool = True,
        demo: bool = False,
        mouse_turn: float = MOUSE_TURN,
        scale: float | None = None,
    ):
        """``scale``: how big to draw (pixels per unit of layout). Left out, the window is made to suit the screen."""
        self.game = game
        self.demo = demo  # the computer flies, and cannot be interrupted
        self.auto = demo  # the autopilot is flying (F)
        self.show_path = demo  # draw the planned path to the pad (P)
        self.told = 0.0  # s: how much longer the line saying what the autopilot may know stays up after I
        self.renderer = Renderer(game.env, window=window, title="Quadcopter simulator - fly it yourself", scale=scale)
        self.renderer.view_mode = view
        self.renderer.show_hud = True
        self.renderer.show_waypoint = False  # the landing pad is the target here, not a ball in the air
        self.race = isinstance(game, RaceGame)  # gates and a clock, not pads and a score
        self.waited = 0.0  # s: a demonstration's race has been over for this long
        self.held: set[int] = set()  # keys that are down right now
        self.mouse_turn = mouse_turn  # degrees of turn per pixel
        self.mouse_look = False  # has the game caught the mouse pointer, so that moving it steers?
        self.dragging = False  # is the right mouse button down? (steers while the pointer is free)
        self.mouse_dx = 0.0  # how far the mouse has moved since the last frame (pixels)
        self.mouse_dy = 0.0  # ...and towards the pilot (FPV: pulls the nose up). Only a caught mouse does that
        self._skip_motion = False
        self.show_help = True
        self.running = True
        self.catch_mouse(not demo)

    def catch_mouse(self, on: bool) -> None:
        """Catch the mouse pointer (hide it, keep it in the window, steer with it) or let it go."""
        self.mouse_look = on
        self.mouse_dx = self.mouse_dy = 0.0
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
                # A caught mouse reports how far the hand moved. A free one (dragging) reports how far the pointer
                # moved, which on a display set to 150% is one and a half times as many pixels: allow for that.
                moved = event.rel[0] if self.mouse_look else event.rel[0] / self.renderer.system_scale
                self.mouse_dx += max(-150, min(150, moved))
                if self.mouse_look:
                    self.mouse_dy += max(-150, min(150, event.rel[1]))
        elif event.type == pygame.KEYDOWN:
            self.held.add(event.key)
            if event.key == pygame.K_ESCAPE:
                self.running = False
            elif event.key == pygame.K_m:
                self.catch_mouse(not self.mouse_look)
            elif event.key in MODE_KEYS:
                game.set_mode(MODE_KEYS[event.key])
            elif event.key == pygame.K_t:
                game.set_faster(not game.faster)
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
            elif event.key == pygame.K_g and not self.race:  # (a race has its own room, with gates in it)
                game.next_place()
                renderer.clear_trail()
            elif event.key == pygame.K_j and not self.race:
                game.next_mission()
                renderer.clear_trail()
            elif event.key == pygame.K_o and self.race:
                game.set_obstacles(not game.with_obstacles)
                renderer.clear_trail()
            elif event.key == pygame.K_k:
                game.knock()
            elif event.key == pygame.K_f and not self.demo:
                self.auto = not self.auto
                self.show_path = self.show_path or self.auto
            elif event.key == pygame.K_i and not self.race:  # (the racing pilot is what it is)
                game.set_knows(KNOWS[(KNOWS.index(game.knows) + 1) % len(KNOWS)])
                self.told = TOLD_FOR  # (with the autopilot off and no path shown, nothing else would say so)
            elif event.key == pygame.K_p:
                self.show_path = not self.show_path
            elif event.key == pygame.K_c:
                renderer.show_frustum = not renderer.show_frustum
            elif event.key == pygame.K_x:  # the panel's camera picture: sharp, or the 32 x 32 the drone itself is given
                renderer.sharp_camera = not renderer.sharp_camera
            elif event.key == pygame.K_h:
                self.show_help = not self.show_help

    def frame(self, ticks: int = 1) -> None:
        """Advance the game by ``ticks`` sixtieths of a second and paint the result."""
        game, renderer = self.game, self.renderer
        renderer.orbit(0.03 * ((pygame.K_RIGHTBRACKET in self.held) - (pygame.K_LEFTBRACKET in self.held)))
        # The drone's own camera is only on while something looks through it: an autopilot that maps the room or
        # feels its way (one that knows everything does not look), the panel's 32 x 32 picture (X), the lines from
        # the lens (C). Taking a picture is half the work of a tick, and the flight is the same either way.
        looking = ((self.auto or self.show_path) and game.knows != AWARE) or (self.auto and game.wants_pictures)
        game.env.use_camera(looking or not renderer.sharp_camera or renderer.show_frustum)
        if self.auto and not self.demo and any(key in self.held for key in FLIGHT_KEYS):
            self.auto = False  # the pilot has grabbed the controls
        for _ in range(ticks):  # the mouse's movement is shared out between the ticks
            if self.auto:
                pilot = game.autopilot.controls()
            else:
                pilot = read_controls(self.held, self.mouse_dx / ticks, self.mouse_turn, self.mouse_dy / ticks)
                if self.show_path:
                    game.autopilot.refresh()  # keep the yellow line leading from the drone to the pad
            game.update(pilot)
        if self.demo and self.race:
            self._race_on(ticks * game.env.dt)
        self.mouse_dx = self.mouse_dy = 0.0  # the mouse only steers for as long as it keeps moving
        self.told = max(0.0, self.told - ticks * game.env.dt)
        # Flown the FPV way, first person looks up from the nose, as a racing drone's camera does.
        renderer.look_up = ACRO_LOOK_UP if game.mode == ACRO and not self.auto else 0.0

        headline, note, colour = game.banner()
        hud = [MODE_NOTES[game.mode], f"{game.state}   {VIEW_NAMES[renderer.view_mode]}"]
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
        renderer.path = game.autopilot.path if self.show_path else []
        # Kept to its senses the autopilot is told which way the pad is, not how far: the panel says the same.
        renderer.direction_only = self.auto and game.autopilot.feeling
        # Without the whole map, the one on the panel is what the camera has shown it (grey: not looked at yet).
        renderer.mapper = game.autopilot.mapper if self.auto or self.show_path else None
        renderer.pads = game.pads_drawn
        renderer.charger = None if game.charger is None else (*game.charger, CHARGER_RADIUS)
        renderer.beacon = game.beacon
        renderer.gates = game.gates_drawn
        renderer.aim, renderer.waypoint_name = game.aim, game.aim_name
        renderer.signal, renderer.parcels = game.signal, game.parcels
        renderer.draw(
            hud=hud,
            status=game.status,
            footer=(RACE_HELP if self.race else HELP) if self.show_help else ("H  show the keys",),
            banner=headline or None,
            banner_colour=colour,
            note=note or None,
            note_colour=TEXT if headline else colour,  # a note with no headline over it takes the colour
        )

    def _race_on(self, seconds: float) -> None:
        """A demonstration's race, once it is over (or the drone is lost): a few seconds later, the next course."""
        game = self.game
        if game.state != CRASHED and game.race.finished is None:
            self.waited = 0.0
            return
        self.waited += seconds
        if self.waited >= RACE_WAIT:
            self.waited = 0.0
            game.new_game()
            self.renderer.clear_trail()

    def close(self) -> None:
        self.catch_mouse(False)
        self.game.env.close()
        self.renderer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=whole(0), default=None, help="the number of the course to start on (0 or more)")
    parser.add_argument(
        "--mode", choices=sorted(MODE_WORDS), default=None,
        help="how to fly (as it comes: easy, and fpv in a race). fpv = any angle, nothing levels it (key 3); "
        "manual = no flight controller at all: it can only be chosen here, not from the keyboard",
    )  # fmt: skip
    parser.add_argument("--view", choices=["third", "first", "room"], default="third")
    parser.add_argument("--obstacles", type=whole(0, 40), default=4, help="how much to build, 0 to 40 (0 = an empty room)")
    parser.add_argument(
        "--terrain", choices=terrain.EVERY_STYLE + ("any",), default="any",
        help="what the course is made of (the G key goes round the last six); with --seed, the same course every time",
    )  # fmt: skip
    parser.add_argument(
        "--room", choices=sorted(ROOMS), default="huge",
        help="huge = 80 x 60 x 20 m, its course built four times larger than life; big = 16 x 12 x 5 m; "
        "small = the 8 x 6 x 4 m room the networks practise in",
    )  # fmt: skip
    parser.add_argument(
        "--mission", choices=MISSIONS, default=DELIVERY,
        help="what there is to do (the J key goes round them): delivery = from pad to pad; courier = carry parcels; "
        "rings = fly through a chain of rings; inspect = photograph marked spots; rescue = find somebody by how strong "
        "their radio is, and bring them home; campaign = all of them in turn, harder every time",
    )  # fmt: skip
    parser.add_argument("--drones", type=whole(1), default=3, help="how many crashes before the game is over")
    parser.add_argument(
        "--drain", type=number(least=0.0), default=None,
        help="how many times faster than a real battery the game's battery runs down "
        "(6 = about two and a half minutes of flying, 1 = a real one: about a quarter of an hour). "
        "Left out: 3 in the huge room, 6 in the others",
    )  # fmt: skip
    parser.add_argument("--no-noise", action="store_true", help="perfect sensors")
    parser.add_argument(
        "--mouse", type=number(least=-10.0, most=10.0), default=MOUSE_TURN,
        help="degrees of turn per pixel of mouse movement (0 = the mouse does not steer; less than 0 = the other way)",
    )  # fmt: skip
    parser.add_argument(
        "--scale", type=SCALE, default=None,
        help="how big to draw, 0.5 to 4: 1 = a 1240 x 680 window, 2 = twice that each way (default: the display's own scale)",
    )  # fmt: skip
    parser.add_argument("--demo", action="store_true", help="the computer flies: it plans a path and follows it")
    parser.add_argument(
        "--race", action="store_true",
        help="the race: through the gates in order, three laps against the clock, in the huge room. It starts in "
        "FPV mode unless --mode says otherwise. With --demo the racing pilot flies it",
    )  # fmt: skip
    parser.add_argument("--laps", type=whole(1, 99), default=None, help="--race: how many laps a race is (as it comes: 3)")
    parser.add_argument(
        "--clear-track", action="store_true",
        help="--race: nothing to fly round between the gates (the O key takes the obstacles away and puts them back)",
    )  # fmt: skip
    parser.add_argument(
        "--faster", action="store_true",
        help="start in the faster mode (the T key switches it). The EASY keys are twice as fast, and the autopilot "
        "hurries along the straight stretches of its path. With --race: the racing pilot at F (and --demo) is in a "
        "hurry, leaning up to 70 degrees instead of 55 and flying the line up to 1.4 times as fast as the line says",
    )  # fmt: skip
    parser.add_argument(
        "--network", type=saved_network, nargs="?", const=RACING_NETWORK, default=None, metavar="ZIP",
        help="--race: F (and --demo) hands the drone to a trained network instead of the racing pilot. "
        f"--network alone: the one that races best ({RACING_NETWORK}); or name another",
    )  # fmt: skip
    parser.add_argument(
        "--knows", choices=sorted(KNOWS_WORDS), default="everything",
        help="what the autopilot is allowed to know (the I key): everything = the whole map and its exact state; "
        "map = only its own instruments, with a map it builds from its camera and plans on; "
        "sensors = no map and no planner, only which way the pad is",
    )  # fmt: skip
    parser.add_argument("--max-frames", type=whole(0), default=0, help="quit after this many frames (for testing)")
    parser.add_argument("--screenshot", type=picture, default=None, help="save the last frame to this file")
    args = parser.parse_args()
    if args.laps is not None and not args.race:
        parser.error("--laps is for --race")
    if args.clear_track and not args.race:
        parser.error("--clear-track is for --race (for a delivery game in an empty room: --obstacles 0)")
    if args.network is not None and not args.race:
        parser.error("--network is for --race (the delivery game's autopilot is the flight controller, with a planner)")

    if args.race:
        # (What a race is not: a room of your choosing, things to deliver, drones to lose, an autopilot to brief.)
        for name, usual in (("obstacles", 4), ("terrain", "any"), ("room", "huge"), ("drones", 3), ("knows", "everything"), ("mission", DELIVERY)):
            if getattr(args, name) != usual:
                parser.error(f"--{name} is for the delivery game, not for --race")
        mode = MODE_WORDS[args.mode or "fpv"]
        game = RaceGame(
            args.seed, not args.no_noise, mode, LAPS if args.laps is None else args.laps, args.drain, args.faster,
            obstacles=not args.clear_track,
        )  # fmt: skip
        if args.network is not None:
            from evaluate import NetworkPilot  # (here, not at the top: it brings in PyTorch, which the game does not need)

            pilot = NetworkPilot(args.network, game.env)
            if not pilot.can_race:
                print(f"Note: {args.network} was never taught to race. It is not shown how fast to fly, and takes its own time.")
            game.fly_with(pilot)
    else:
        game = Game(
            args.seed, args.obstacles, not args.no_noise, MODE_WORDS[args.mode or "easy"], args.drones, args.terrain,
            args.drain, knows=KNOWS_WORDS[args.knows], room=args.room, kinds=terrain.ALL_STYLES, faster=args.faster,
            mission=args.mission,
        )  # fmt: skip
    view = {"third": CHASE, "first": FPV, "room": ROOM}[args.view]
    app = App(game, view, demo=args.demo, mouse_turn=args.mouse, scale=args.scale)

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
    print(f"{frames} frames in {seconds:.1f} s; {1000 * work / max(1, frames):.1f} ms of work per frame "
          f"(60 fps allows 16.7 ms); {slow} frames had to catch up")  # fmt: skip
    if args.race:
        race = game.race
        print(f"gates {race.passed}, laps {race.lap}, lap times {[round(t, 2) for t in race.lap_times]}, "
              f"race {'not finished' if race.finished is None else f'{race.finished:.2f} s'}")  # fmt: skip
    else:
        print(f"score {game.score}, deliveries {game.deliveries}, drones left {game.drones}")
    if args.screenshot:
        try:
            pygame.image.save(app.renderer.screen, args.screenshot)
        except (OSError, pygame.error) as problem:  # a kind of picture pygame cannot write, or a disk that is full
            print(f"could not save {args.screenshot}: {problem}")
    app.close()


if __name__ == "__main__":
    main()
