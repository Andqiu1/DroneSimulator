"""Look at the drone's 3D model, by itself.

    python view_model.py                  the game's drone (assets/quadcopter.obj)
    python view_model.py my_drone.obj     any other model file, before it goes into the game
    python view_model.py --sheet out.png  save four views of it as a picture, and open no window

Drag with the mouse to turn it round. Roll the wheel to come closer.

    SPACE   start / stop the propellers
    T       turntable: let it turn by itself
    R       back to where you started
    ESC     quit

The model is painted by the very code that paints it in the game
(``DronePainter`` in ``env/rendering.py``), so what you see here is what the
game will show: same lighting, same smooth edges, same blur on a spinning
propeller.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from env.model import QUADCOPTER, Model
from env.rendering import _UNIT_CIRCLE, BACKGROUND, DIM, TEXT, DronePainter, _Projection, system_scale
from options import picture, whole

STAND, STAND_EDGE = (27, 35, 52), (52, 64, 92)  # the disc the model stands over
START = (35.0, 22.0, 2.5)  # where the viewer starts: degrees round, degrees up, and how far off (in model sizes)
LENS = 1.5  # how long the lens is: the picture's smaller side is this many times the model's size, seen from one size away
SHEET = (  # the four views of --sheet: (label, degrees round, degrees up, propellers turning)
    ("front, flying", 35.0, 22.0, True),
    ("back, standing", 215.0, 24.0, False),
    ("from above (nose up)", 180.0, 89.0, False),
    ("from its left side", 90.0, 4.0, False),
)


class Stage:
    """A model and the painter that paints it, with the viewer on a ball around it."""

    def __init__(self, path=QUADCOPTER):
        self.path = Path(path)
        self.model = Model.load(self.path)
        low, high = self.model.bounds()
        self.low, self.high = low, high
        self.middle = 0.5 * (low + high)
        self.painter = DronePainter(self.model, self.middle)
        self.reach = self.painter.reach  # how far from its middle the model reaches (m)

    def facts(self) -> list[str]:
        """A few lines about the file: how much is in it, and how big the thing is."""
        model = self.model
        wide = self.high - self.low
        return [
            f"{self.path.name}",
            f"{len(model.faces)} faces   {len(model.points)} points   {len(model.objects)} parts   {len(set(model.face_material))} materials",
            f"{100 * wide[0]:.1f} cm long   {100 * wide[1]:.1f} cm wide   {100 * wide[2]:.1f} cm tall",
        ]

    def paint(self, surface: pygame.Surface, around: float, up: float, away: float, turning: bool, clock: float = 0.0) -> None:
        """Paint the model onto ``surface``, seen from ``around`` degrees round it and ``up`` degrees above level.

        ``away`` is how far off the viewer stands, in model sizes; ``turning``
        is whether the propellers are spinning.
        """
        wide, high = surface.get_size()
        a, e = math.radians(around), math.radians(up)
        eye = away * self.reach * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        proj = _Projection(surface, eye, -eye, focal=LENS * min(wide, high), near=0.2 * self.reach, px=max(1.0, wide / 900.0))
        floor = self.low[2] - self.middle[2] - 0.02 * self.reach
        if eye[2] > floor:  # (from underneath, the disc would be in front of the model)
            proj.polygon(_UNIT_CIRCLE * (0.8 * self.reach) + (0.0, 0.0, floor), STAND, STAND_EDGE)
        speeds = [0.6 if turning else 0.0] * max(1, len(self.painter.rotors))
        self.painter.paint(proj, np.eye(3), (0.0, 0.0, 0.0), speeds, clock)


def sheet(stage: Stage, size=(1600, 1040)) -> pygame.Surface:
    """Four views of the model on one picture, with a line about the file underneath."""
    pygame.font.init()
    font = pygame.font.SysFont("consolas", max(12, size[1] // 52))
    strip = 2 * font.get_height()  # the line of writing along the bottom
    picture = pygame.Surface(size)
    picture.fill(BACKGROUND)
    wide, high = size[0] // 2, (size[1] - strip) // 2
    for k, (label, around, up, turning) in enumerate(SHEET):
        corner = ((k % 2) * wide, (k // 2) * high)
        stage.paint(picture.subsurface((*corner, wide, high)), around, up, START[2], turning, clock=0.37)
        picture.blit(font.render(label, True, DIM), (corner[0] + 14, corner[1] + 12))
    pygame.draw.line(picture, STAND_EDGE, (wide, 0), (wide, 2 * high))
    pygame.draw.line(picture, STAND_EDGE, (0, high), (size[0], high))
    pygame.draw.line(picture, STAND_EDGE, (0, 2 * high), (size[0], 2 * high))
    text = font.render(":   ".join(stage.facts()[:1]) + ":   " + "   ".join(stage.facts()[1:]), True, TEXT)
    picture.blit(text, text.get_rect(center=(size[0] // 2, 2 * high + strip // 2)))
    return picture


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", nargs="?", default=str(QUADCOPTER), help="a Wavefront .obj file (default: the game's drone)")
    parser.add_argument("--sheet", default="", help="save four views of the model to this file, and open no window")
    parser.add_argument("--max-frames", type=whole(0), default=0, help="quit after this many frames (for testing)")
    parser.add_argument("--screenshot", type=picture, default=None, help="save the last frame to this file")
    args = parser.parse_args()

    try:
        stage = Stage(args.model)
    except (OSError, ValueError) as problem:  # no such file, or not a model this can read
        parser.error(str(problem))
    for line in stage.facts():
        print(line)
    pygame.display.init()
    pygame.font.init()
    if args.sheet:
        try:
            pygame.image.save(sheet(stage), args.sheet)
        except (OSError, pygame.error) as problem:  # no such folder, or a kind of picture pygame cannot write
            parser.error(f"could not save {args.sheet}: {problem}")
        print(f"saved {args.sheet}")
        return

    on_screen = os.environ.get("SDL_VIDEODRIVER") != "dummy"
    scale = system_scale() if on_screen else 1.0  # (draw at the display's own pixels, as the game does)
    size = (round(900 * scale), round(620 * scale))
    screen = pygame.display.set_mode(size)
    pygame.display.set_caption(f"Quadcopter simulator - the model ({stage.path.name})")
    font = pygame.font.SysFont("consolas", round(15 * scale))
    small = pygame.font.SysFont("consolas", round(13 * scale))
    facts = [font.render(line, True, TEXT) for line in stage.facts()]
    keys = small.render("drag: turn it   wheel: closer / further   SPACE propellers   T turntable   R start again   ESC quit", True, DIM)

    around, up, away = START
    turning, turntable = True, True
    clock = pygame.time.Clock()
    began = time.perf_counter()
    frames, running = 0, True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    turning = not turning
                elif event.key == pygame.K_t:
                    turntable = not turntable
                elif event.key == pygame.K_r:
                    (around, up, away), turntable = START, True
            elif event.type == pygame.MOUSEMOTION and event.buttons[0]:
                turntable = False  # the hand has it now
                around -= 0.4 * event.rel[0] / scale
                up = min(89.0, max(-85.0, up + 0.4 * event.rel[1] / scale))
            elif event.type == pygame.MOUSEWHEEL:
                away = min(9.0, max(1.5, away * 0.9**event.y))
        if turntable:
            around += 0.35
        screen.fill(BACKGROUND)
        stage.paint(screen, around, up, away, turning, time.perf_counter() - began)
        for k, line in enumerate(facts):
            screen.blit(line, (round(12 * scale), round(10 * scale) + round(19 * scale) * k))
        screen.blit(keys, (round(12 * scale), size[1] - round(22 * scale)))
        pygame.display.flip()
        clock.tick(60)
        frames += 1
        if args.max_frames and frames >= args.max_frames:
            running = False
    if args.screenshot:
        try:
            pygame.image.save(screen, args.screenshot)
        except (OSError, pygame.error) as problem:  # a kind of picture pygame cannot write, or a disk that is full
            print(f"could not save {args.screenshot}: {problem}")
    pygame.quit()


if __name__ == "__main__":
    main()
