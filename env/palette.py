"""The colours everything is drawn in. Kept apart from the drawing itself (env/rendering.py), so that the game's
rules, and the browser version of the game, can name a colour without loading pygame.
"""

BACKGROUND = (13, 17, 26)
FLOOR = (24, 31, 46)
WALL_NS, WALL_EW, CEILING = (32, 41, 61), (39, 49, 72), (17, 21, 32)
GRID = (42, 53, 76)
WALL_GRID = (60, 74, 106)
EDGE = (66, 80, 110)
SHADOW = (12, 15, 23)
OBSTACLE = (236, 104, 44)
HAZE = (30, 38, 56)  # far things fade towards this, so that distance can be read
TARGET = (70, 255, 100)
TRAIL = (90, 200, 255)
PATH = (255, 214, 90)
CHARGER = (255, 228, 64)  # the charging station
FOG = (44, 50, 66)  # on the map: parts of the room an exploring drone has not looked at yet
BODY = (206, 212, 224)
FRONT_ROTOR = (255, 128, 64)
REAR_ROTOR = (150, 190, 255)
THRUST = (120, 240, 255)
NOSE = (255, 226, 80)
FRONT_LIGHT, REAR_LIGHT = (255, 246, 214), (255, 72, 60)
PANEL_BG = (20, 24, 34)
WELL = (26, 31, 44)  # the dark background of a gauge
FRAME = (86, 98, 124)
TEXT = (222, 228, 238)
DIM = (136, 148, 170)
HUD = (130, 255, 180)
SKY, GROUND = (58, 128, 214), (134, 92, 52)
CCW, CW = (64, 214, 190), (240, 110, 190)

#: A parcel under the drone (missions.py): how long and wide it is, and where its top and its bottom are under the drone's middle (m).
PARCEL = (0.075, 0.115, -0.03, -0.062)

#: What a box can be made of: the colour of its sides, and the colour of its top. "box" is the plain orange that
#: every box used to be. (Only the pictures for people know about these. The drone's own camera reports that a
#: thing is an obstacle and how far away it is, whatever the thing is made of: env/camera.py.)
MATERIALS = {
    "box": (OBSTACLE, OBSTACLE),
    "brick": ((172, 88, 68), (128, 112, 108)),
    "concrete": ((146, 152, 162), (168, 173, 181)),
    "plaster": ((188, 178, 158), (204, 196, 178)),
    "steel": ((104, 126, 156), (126, 148, 178)),
    "yellow": ((232, 182, 58), (244, 200, 86)),
    "red": ((206, 74, 62), (222, 98, 84)),
    "blue": ((72, 122, 200), (94, 144, 218)),
    "wood": ((158, 112, 70), (186, 140, 92)),
    "crate": ((192, 146, 90), (212, 170, 114)),
    "bark": ((112, 80, 56), (176, 138, 96)),
    "leaves": ((52, 120, 62), (74, 150, 78)),
    "pine": ((36, 96, 72), (52, 122, 90)),
    "turf": ((128, 94, 64), (92, 156, 74)),
    "rock": ((126, 118, 116), (148, 141, 137)),
    "redrock": ((184, 98, 62), (208, 126, 84)),
    "sandstone": ((206, 156, 104), (224, 182, 132)),
    "stone": ((158, 152, 136), (180, 175, 158)),
    "moss": ((132, 134, 112), (110, 146, 88)),
    "glass": ((84, 146, 182), (120, 132, 150)),
    "office": ((112, 118, 146), (136, 140, 160)),
}

#: The room itself, painted to go with what stands in it. A kind of course that is not named here has the room's
#: usual dark blue (the colours at the top of this file).
SCENES = {
    "forest": {
        "FLOOR": (32, 54, 36), "WALL_NS": (36, 60, 62), "WALL_EW": (42, 69, 70), "CEILING": (24, 40, 50),
        "GRID": (44, 70, 46), "WALL_GRID": (50, 80, 80), "HAZE": (38, 62, 62),
    },
    "canyon": {
        "FLOOR": (78, 54, 40), "WALL_NS": (70, 56, 68), "WALL_EW": (80, 63, 74), "CEILING": (42, 40, 62),
        "GRID": (94, 67, 50), "WALL_GRID": (94, 76, 88), "HAZE": (74, 58, 68),
    },
    "downtown": {
        "FLOOR": (34, 36, 42), "WALL_NS": (30, 34, 62), "WALL_EW": (36, 41, 74), "CEILING": (15, 17, 38),
        "GRID": (52, 54, 62), "WALL_GRID": (52, 58, 98), "HAZE": (33, 38, 68),
    },
    "warehouse": {
        "FLOOR": (56, 58, 60), "WALL_NS": (50, 58, 66), "WALL_EW": (58, 66, 75), "CEILING": (32, 36, 40),
        "GRID": (74, 76, 78), "WALL_GRID": (74, 84, 94), "HAZE": (54, 62, 70),
    },
    "ruins": {
        "FLOOR": (58, 60, 42), "WALL_NS": (62, 60, 80), "WALL_EW": (71, 68, 90), "CEILING": (40, 40, 64),
        "GRID": (74, 76, 54), "WALL_GRID": (84, 82, 106), "HAZE": (64, 62, 80),
    },
    "islands": {
        "FLOOR": (26, 62, 92), "WALL_NS": (48, 88, 128), "WALL_EW": (56, 98, 140), "CEILING": (44, 84, 128),
        "GRID": (38, 80, 112), "WALL_GRID": (68, 112, 154), "HAZE": (52, 94, 134),
    },
}  # fmt: skip


def scene(name: str) -> dict[str, tuple[int, int, int]]:
    """The seven colours of the room itself, for this kind of course."""
    usual = {"FLOOR": FLOOR, "WALL_NS": WALL_NS, "WALL_EW": WALL_EW, "CEILING": CEILING, "GRID": GRID, "WALL_GRID": WALL_GRID, "HAZE": HAZE}
    return {**usual, **SCENES.get(name, {})}


def paint(look: str, box) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """The colours of this very box: its sides and its top.

    Boxes of the same stuff are not all exactly the same shade (a wall of bricks is not): each is up to a
    tenth darker or lighter, by where it stands, so the same box is always the same colour.
    """
    sides, top = MATERIALS.get(look, MATERIALS["box"])
    if look not in MATERIALS or look == "box":
        return sides, top
    a, b, c = (int(round(8.0 * float(v))) for v in box[:3])
    much = 0.92 + 0.02 * ((a * 73856093 ^ b * 19349663 ^ c * 83492791) % 9)
    return tuple(min(255, int(v * much)) for v in sides), tuple(min(255, int(v * much)) for v in top)
