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
