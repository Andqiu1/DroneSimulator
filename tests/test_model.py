"""The drone you see: a 3D model read from a file, and painted the right way round from every side."""

import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame
import pytest

from env.airframe import Airframe
from env.model import QUADCOPTER, Material, Model, PaintOrder, read_materials
from env.rendering import DronePainter, _Projection, drone_model


@pytest.fixture(scope="module")
def model() -> Model:
    return Model.load()


@pytest.fixture(scope="module")
def painter(model) -> DronePainter:
    return DronePainter(model, Airframe().com)


# ---------------------------------------------------------------- the file
def test_the_drone_is_a_model_file_and_not_shapes_made_up_by_the_program(model):
    assert QUADCOPTER.name == "quadcopter.obj" and QUADCOPTER.is_file()
    assert QUADCOPTER.with_suffix(".mtl").is_file()
    assert model.source.endswith("quadcopter.obj")
    assert len(model.faces) > 1000 and len(model.points) > 1500  # a real mesh, not a handful of boxes
    for part in ("canopy", "frame", "battery", "camera", "landing_gear", "gps", "antenna", "tail_light"):
        assert len(model.faces_of(part)) > 0, part
    for k in (1, 2, 3, 4):
        for part in (f"arm_{k}", f"motor_{k}", f"light_{k}", f"propeller_{k}", f"propeller_blur_{k}"):
            assert len(model.faces_of(part)) > 0, part
    assert drone_model() is drone_model()  # the game reads the file once


def test_the_renderer_holds_no_shapes_of_its_own_for_the_drone():
    """Everything the painter draws comes out of the file: a different file gives a different drone."""
    points = [(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1)]
    faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    red = Material("red", (1.0, 0.0, 0.0), 0.0, 1.0, None, 1.0)
    pyramid = DronePainter(Model(points, faces, [red], [0] * 4, ["body"] * 4))
    assert pyramid.body.count == 4 and pyramid.rotors == []
    surface = pygame.Surface((200, 200))
    surface.fill((0, 0, 40))
    eye = np.array([0.5, 0.4, 0.3])
    pyramid.paint(_Projection(surface, eye, -eye, focal=600.0), np.eye(3), (0.0, 0.0, 0.0))
    picture = pygame.surfarray.array3d(surface).astype(int)
    drawn = (picture != (0, 0, 40)).any(axis=2)
    assert 300 < drawn.sum() < 9000
    assert (picture[drawn][:, 0] > picture[drawn][:, 2]).mean() > 0.9  # ... and it is red


def test_every_face_in_the_file_is_flat_and_has_a_material(model):
    assert all(len(face) >= 3 for face in model.faces)
    assert model.face_material.min() >= 0 and model.face_material.max() < len(model.materials)
    for k, face in enumerate(model.faces):
        off = (model.points[face] - model.middles[k]) @ model.normals[k]
        assert np.abs(off).max() < 1e-5, (k, model.face_object[k])  # (a hundredth of a millimetre: the file keeps six decimal places)


def test_the_materials_say_what_glows_and_what_is_see_through():
    materials = {m.name: m for m in read_materials(QUADCOPTER.with_suffix(".mtl"))}
    assert materials["led_red"].glow is not None and materials["led_green"].glow is not None
    assert materials["shell_white"].glow is None and materials["shell_white"].solid == 1.0
    assert 0.0 < materials["blur_front"].solid < 1.0 and 0.0 < materials["blur_inner"].solid < 1.0
    assert materials["aluminium"].shine > materials["rubber"].shine  # metal gleams, rubber does not
    for m in materials.values():
        assert all(0.0 <= c <= 1.0 for c in m.colour)


def test_the_file_reads_the_usual_ways_of_writing_a_face(tmp_path):
    (tmp_path / "t.mtl").write_text("newmtl a\nKd 0.5 0.25 1\nNs 40\nKs 0.2 0.2 0.2\nd 0.5\nnewmtl b\nKe 1 0 0\n")
    (tmp_path / "t.obj").write_text(
        "# a comment\nmtllib t.mtl\no first\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvn 0 0 1\n"
        "usemtl a\nf 1 2 3 4\no second\nv 0 0 1\nusemtl b\nf 1/1/1 2/1/1 5/1/1\nf -1 -4 -3\n"
    )
    m = Model.load(tmp_path / "t.obj")
    assert m.faces == [[0, 1, 2, 3], [0, 1, 4], [4, 1, 2]]
    assert m.face_object == ["first", "second", "second"] and m.objects == ["first", "second"]
    assert [m.materials[i].name for i in m.face_material] == ["a", "b", "b"]
    a, b = (next(material for material in m.materials if material.name == name) for name in "ab")
    assert a.colour == (0.5, 0.25, 1.0) and a.solid == 0.5 and a.gloss == 40.0 and a.glow is None
    assert b.glow == (1.0, 0.0, 0.0)
    assert m.normals[0] == pytest.approx((0.0, 0.0, 1.0))


# ---------------------------------------------------------------- it is the drone the physics flies
def test_the_model_is_the_size_and_shape_of_the_airframe_the_physics_flies(model):
    frame = Airframe()
    for number, rotor in enumerate(frame.rotors, start=1):
        for name in (f"propeller_{number}", f"propeller_blur_{number}"):
            spots = model.points[model.points_of(name)]
            shaft = spots.mean(axis=0)
            assert shaft[:2] == pytest.approx((rotor.x, rotor.y), abs=0.002), name  # each propeller is on its own rotor
            reach = np.linalg.norm((spots - shaft)[:, :2], axis=1).max()
            assert reach == pytest.approx(frame.rotor_radius, abs=0.002), name  # ... and is the size the physics gives it
            assert spots[:, 2].min() > 0.02 and abs(np.median(spots[:, 2]) - rotor.z) < 0.01
        assert np.linalg.norm(model.points[model.points_of(f"motor_{number}")].mean(axis=0)[:2] - (rotor.x, rotor.y)) < 0.004
    low, high = model.bounds()
    assert low[2] == pytest.approx(frame.feet[0][2], abs=0.0015)  # it stands on its skids where the physics says the feet are
    gear = model.points[model.points_of("landing_gear")]
    for foot in frame.feet:
        assert np.linalg.norm(gear - foot, axis=1).min() < 0.012, foot
    # The camera's lens is where the simulated camera looks out from, and points where it looks.
    glass = [k for k in model.faces_of("camera").tolist() if model.materials[model.face_material[k]].name == "lens_glass"]
    assert len(glass) == 1
    assert model.middles[glass[0]] == pytest.approx(frame.camera_pos, abs=0.002)
    tilt = frame.camera_tilt
    assert model.normals[glass[0]] == pytest.approx((math.cos(tilt), 0.0, -math.sin(tilt)), abs=0.02)
    assert high[0] < 0.20 and low[0] > -0.20 and high[1] < 0.20 and low[1] > -0.20  # no wider than the propellers reach


def test_you_can_tell_the_front_from_the_back(model):
    by_name = {m.name: m for m in model.materials}
    for number, rotor in enumerate(Airframe().rotors, start=1):
        lamp = model.materials[model.face_material[model.faces_of(f"light_{number}")[0]]]
        assert lamp.glow is not None
        red = lamp.glow[0] > 0.8 and lamp.glow[1] < 0.5
        assert red == (rotor.x < 0), number  # red lamps at the back, white at the front
    assert by_name["prop_tip_front"].colour != by_name["prop_tip_rear"].colour


# ---------------------------------------------------------------- what is in front of what
def _cube(lo, hi, first=0):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    points = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]  # outward normals
    return points, [tuple(first + i for i in face) for face in faces]


def test_a_solid_with_no_dents_is_never_cut_and_shows_only_the_faces_turned_to_you():
    points, faces = _cube((0, 0, 0), (1, 2, 3))
    order = PaintOrder(points, faces)
    assert len(order) == 6 and order.cuts == []
    for eye in ((5, 6, 7), (-5, 1, 1.5), (0.5, 1, 9), (-3, -3, -3), (4, 1, -6)):
        seen = order.far_to_near(eye)
        assert 1 <= len(seen) <= 3
        normals = Model(points, faces, [], [], []).normals
        for piece in seen:
            face = order.piece_face[piece]
            assert normals[face] @ (np.array(eye) - np.array(points)[list(faces[face])].mean(axis=0)) > 0
    assert order.far_to_near((0.5, 1.0, 1.5)) == []  # from inside, every face is turned away


def test_the_nearer_of_two_boxes_is_painted_last_whichever_side_you_look_from():
    a_points, a_faces = _cube((0, 0, 0), (1, 1, 1))
    b_points, b_faces = _cube((3, 0.2, 0.2), (3.5, 0.8, 0.8), first=8)
    order = PaintOrder(a_points + b_points, a_faces + b_faces)
    assert len(order) == 12 and order.cuts == []  # two solids that stand apart: nothing to saw
    box = [0 if order.piece_face[piece] < 6 else 1 for piece in range(len(order))]
    facing = [order.piece_face[piece] % 6 for piece in range(len(order))]  # which of its box's six faces
    for eye, nearer in (((9, 0.5, 0.5), 1), ((-9, 0.5, 0.5), 0), ((8, 0.6, 0.7), 1), ((-6, 0.4, 0.6), 0)):
        seen = order.far_to_near(eye)
        # Looking along the line through both: the face of the far box that is turned to the viewer is
        # (partly) behind the near box, so it must be painted before every face of the near box.
        hidden = next(piece for piece in seen if box[piece] != nearer and facing[piece] in (4, 5))
        assert all(seen.index(hidden) < seen.index(piece) for piece in seen if box[piece] == nearer), (eye, seen)


def test_a_small_box_behind_the_near_end_of_a_long_wall_is_painted_first():
    """The case that sorting by distance gets wrong: the wall's middle is further away than the box's."""
    wall_points, wall_faces = _cube((0, 0, 0), (0.2, 10, 2))
    box_points, box_faces = _cube((-1, 0.2, 0), (-0.5, 0.7, 0.5), first=8)
    order = PaintOrder(wall_points + box_points, wall_faces + box_faces)
    eye = np.array([2.0, 0.4, 1.0])
    assert np.linalg.norm(eye - (-0.75, 0.45, 0.25)) < np.linalg.norm(eye - (0.1, 5.0, 1.0))
    seen = order.far_to_near(eye)
    wall_face = next(piece for piece in seen if order.piece_face[piece] == 5)  # the wall's face on the viewer's side
    small = [piece for piece in seen if order.piece_face[piece] >= 6]
    assert small and all(seen.index(piece) < seen.index(wall_face) for piece in small)
    assert _nearest_is_painted_last(order, eye, 20, np.random.default_rng(0)) >= 1


def test_two_sheets_that_cross_are_cut_so_that_each_half_can_be_in_front():
    points = [(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1), (0, -1, -1), (0, 1, -1), (0, 1, 1), (0, -1, 1)]
    order = PaintOrder(points, [(0, 1, 2, 3), (4, 5, 6, 7)], both=[True, True])
    assert len(order) == 3 and len(order.cuts) == 1  # one sheet is sawn in two along the other
    assert len(order.far_to_near((3, 4, 0))) == 3  # see-through sheets are seen from both sides


def _nearest_is_painted_last(order: PaintOrder, eye, rays: int, rng) -> int:
    """Look along ``rays`` lines of sight: of the pieces each one passes through, was the nearest painted last?"""
    seen = order.far_to_near(eye)
    if not seen:
        return 0
    eye = np.asarray(eye, dtype=float)
    most = max(len(order.pieces[piece]) for piece in seen)
    corners = np.array([order.xyz[(list(order.pieces[p]) + [order.pieces[p][-1]] * most)[:most]] for p in seen])  # (pieces, most, 3)
    after = np.roll(corners, -1, axis=1)
    normals = np.cross(corners, after).sum(axis=1)  # Newell: each piece's own normal
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    offsets = (normals * corners[:, 0]).sum(axis=1)
    checked = 0
    for target in rng.choice(len(seen), size=min(rays, len(seen)), replace=False):
        middle = order.xyz[list(order.pieces[seen[target]])].mean(axis=0)
        way = middle - eye
        slope = normals @ way
        level = np.abs(slope) <= 1e-9  # the line of sight runs along this piece's plane: it never goes through it
        reach = (offsets - normals @ eye) / np.where(level, 1.0, slope)  # how far along the line it meets each piece's plane (1 = the target)
        hit = eye + reach[:, None] * way
        # How far inside each of the piece's edges the line passes (m). Measured as a distance, so that a sliver
        # a few thousandths of a millimetre wide which the line just misses is not taken for one it goes through.
        edges = after - corners
        lengths = np.linalg.norm(edges, axis=2)
        clear = np.einsum("pkc,pc->pk", np.cross(edges, hit[:, None, :] - corners), normals) / np.where(lengths > 0.0, lengths, 1.0)
        inside = (clear >= -1e-9).all(axis=1)
        inside[target] = True  # (the line was aimed at the middle of this one)
        through = np.flatnonzero(inside & ~level & (reach > 1e-6))
        assert target in through
        if reach[through].max() - reach[through].min() < 1e-4:
            continue  # nothing else on this line of sight
        # ``seen`` is furthest first, so the piece painted last is the one with the largest number.
        assert reach[through.max()] <= reach[through].min() + 1e-7, (eye.tolist(), seen[target])
        checked += 1
    return checked


@pytest.mark.parametrize("eye", [(0.5, -0.3, 0.25), (-0.4, 0.45, 0.12), (0.1, 0.55, -0.3), (-0.55, -0.2, 0.02), (0.02, 0.03, 0.7)])
def test_from_every_side_the_nearest_surface_of_the_drone_is_the_one_left_showing(model, painter, eye):
    """The real test of the paint order: on hundreds of lines of sight through the model, what is nearest is painted last."""
    rng = np.random.default_rng(3)
    body = painter.body
    assert body.count < 2.2 * len([n for n in model.face_object if not n.startswith("propeller")])  # not shattered
    assert _nearest_is_painted_last(body.order, np.array(eye) + Airframe().com, 150, rng) > 40
    for rotor in painter.rotors[:2]:
        for part in (rotor["still"], rotor["blur"]):
            _nearest_is_painted_last(part.order, np.array(eye) + Airframe().com, 40, rng)


def test_the_order_is_remembered_until_the_viewer_crosses_a_surface(painter):
    order = painter.body.order
    first = order.far_to_near((0.6, 0.2, 0.3))
    assert order.far_to_near((0.6001, 0.2001, 0.3001)) is first  # nothing crossed: not worked out again
    assert order.far_to_near((-0.6, 0.2, 0.3)) != first


# ---------------------------------------------------------------- painting it
def _paint(painter, eye, speeds=(0.0,) * 4, size=(360, 260), focal=420.0, smooth=True, background=None, **where):
    surface = pygame.Surface(size)
    if background is None:
        surface.fill((20, 30, 50))
    else:
        pygame.surfarray.blit_array(surface, background)
    eye = np.asarray(eye, dtype=float)
    proj = _Projection(surface, eye, -eye, focal=focal, smooth=smooth)
    painter.paint(proj, where.get("rotation", np.eye(3)), where.get("origin", (0.0, 0.0, 0.0)), speeds, 0.4)
    return pygame.surfarray.array3d(surface).astype(int), proj


def test_the_painter_draws_the_drone_and_leaves_the_rest_of_the_picture_alone(painter, model):
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (360, 260, 3)).astype(np.uint8)  # any change to the background would show
    for eye, focal in (((0.9, -0.5, 0.45), 420.0), ((0.45, 0.3, 0.25), 300.0), ((2.5, 1.5, 1.2), 420.0)):
        picture, proj = _paint(painter, eye, speeds=(0.6,) * 4, focal=focal, background=noise)
        changed = (picture != noise).any(axis=2)
        assert changed.sum() > 300
        pixels = proj._pixel_array(proj.camera(model.points - Airframe().com))
        (left, top), (right, bottom) = np.floor(pixels.min(axis=0)) - 3, np.ceil(pixels.max(axis=0)) + 3
        xs, ys = np.nonzero(changed)
        assert xs.min() >= left and xs.max() <= right and ys.min() >= top and ys.max() <= bottom
        assert changed.sum() < 0.8 * (right - left) * (bottom - top)  # the gaps between its arms are still background


def test_the_drone_is_smooth_edged_only_when_asked(painter):
    eye = (0.9, -0.5, 0.45)
    smooth, _ = _paint(painter, eye)
    plain, _ = _paint(painter, eye, smooth=False)
    def colours(picture):
        return len(np.unique(picture.reshape(-1, 3), axis=0))
    assert colours(smooth) > 3 * colours(plain)  # the in-between shades along every edge


def test_a_spinning_propeller_is_a_blur_and_a_stopped_one_has_blades(painter):
    eye = (0.2, -0.1, 0.9)  # from above
    still, _ = _paint(painter, eye)
    spinning, _ = _paint(painter, eye, speeds=(0.6,) * 4)
    one, _ = _paint(painter, eye, speeds=(0.6, 0.0, 0.0, 0.0))
    assert (still != spinning).any(axis=2).sum() > 1500
    assert 200 < (still != one).any(axis=2).sum() < 0.5 * (still != spinning).any(axis=2).sum()
    later, _ = _paint(painter, eye, speeds=(0.02,) * 4)  # barely turning: still drawn as blades
    assert (later == still).all()


def test_the_lamps_glow_whatever_the_light(painter, model):
    red = next(m for m in model.materials if m.name == "led_red")
    lamp = tuple(round(255 * c) for c in red.glow)
    for eye in ((-0.9, 0.0, 0.25), (-0.7, 0.5, -0.2)):  # from behind, from above and from below
        picture, _ = _paint(painter, eye, size=(480, 360), focal=900.0, smooth=False)
        assert (np.abs(picture - lamp).max(axis=2) <= 1).sum() > 20, eye


def test_nothing_is_drawn_when_the_drone_is_behind_the_viewer_or_the_viewer_is_inside_it(painter):
    for origin in ((-3.0, 0.0, 0.0), (0.999, 0.0, 0.0), (1.05, 0.02, 0.0)):
        surface = pygame.Surface((200, 150))
        surface.fill((1, 2, 3))
        proj = _Projection(surface, np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), focal=300.0)
        painter.paint(proj, np.eye(3), origin, (0.5,) * 4, 0.0)
        assert (pygame.surfarray.array3d(surface) == (1, 2, 3)).all(), origin


def test_the_drone_turns_with_its_attitude(painter):
    level, _ = _paint(painter, (0.9, 0.0, 0.3))
    c, s = math.cos(0.5), math.sin(0.5)
    rolled, _ = _paint(painter, (0.9, 0.0, 0.3), rotation=np.array([[1, 0, 0], [0, c, -s], [0, s, c]]))
    assert (level != rolled).any(axis=2).sum() > 2000
    moved, proj = _paint(painter, (0.9, 0.0, 0.3), origin=(0.0, 0.2, 0.0))
    assert (level != moved).any(axis=2).sum() > 2000


def test_the_shadow_is_under_the_body_and_each_propeller(painter):
    frame = Airframe()
    circles = painter.footprint(np.eye(3), (2.0, 3.0, 1.0))
    assert len(circles) == 5
    assert circles[0][:2] == pytest.approx((2.0, 3.0))
    for (x, y, radius), rotor in zip(circles[1:], frame.rotors):
        assert (x - 2.0 + frame.com[0], y - 3.0 + frame.com[1]) == pytest.approx((rotor.x, rotor.y), abs=0.003)
        assert radius == pytest.approx(frame.rotor_radius, abs=0.002)


# ---------------------------------------------------------------- view_model.py: looking at the model by itself
def test_the_model_viewer_shows_the_games_own_model():
    import view_model

    stage = view_model.Stage()
    assert stage.model.faces == Model.load().faces and stage.path.name == "quadcopter.obj"
    facts = stage.facts()
    assert facts[0] == "quadcopter.obj" and f"{len(stage.model.faces)} faces" in facts[1] and "30 parts" in facts[1]
    assert "cm long" in facts[2] and "cm tall" in facts[2]
    shown = {}
    for name, (around, up, turning) in dict(front=(35.0, 22.0, True), back=(215.0, 24.0, False), below=(35.0, -40.0, False)).items():
        surface = pygame.Surface((600, 420))
        surface.fill(view_model.BACKGROUND)
        stage.paint(surface, around, up, view_model.START[2], turning)
        picture = pygame.surfarray.array3d(surface)
        drawn = (picture != view_model.BACKGROUND).any(axis=2)
        columns, rows = np.where(drawn.any(axis=1))[0], np.where(drawn.any(axis=0))[0]
        assert drawn.mean() > 0.05  # it is there ...
        if name == "below":  # ... in the middle of the picture (seen from below, the model is all there is)
            across, down = np.where(drawn)
            assert 200 < across.mean() < 400 and 130 < down.mean() < 290
            assert columns.min() > 0 and columns.max() < 599
        shown[name] = picture
    assert (shown["front"] != shown["back"]).any()
    # From underneath, the disc it stands over is left out (it would be in front of the model).
    stand = (shown["below"] == view_model.STAND).all(axis=2).sum()
    assert stand == 0 and (shown["front"] == view_model.STAND).all(axis=2).sum() > 5000


def test_the_model_viewer_saves_a_sheet_of_four_views(tmp_path, monkeypatch):
    import sys

    import view_model

    out = tmp_path / "sheet.png"
    monkeypatch.setattr(sys, "argv", ["view_model.py", "--sheet", str(out)])
    view_model.main()
    sheet = pygame.image.load(str(out))
    assert sheet.get_size() == (1600, 1040)
    picture = pygame.surfarray.array3d(sheet)
    for corner in ((0, 0), (800, 0), (0, 500), (800, 500)):  # something of the model in every quarter
        quarter = picture[corner[0] + 100 : corner[0] + 700, corner[1] + 60 : corner[1] + 440]
        colours = {tuple(c) for c in quarter.reshape(-1, 3)[::7]}
        assert len(colours) > 40, corner


def test_the_model_viewer_opens_any_model_file(tmp_path, monkeypatch):
    """A file of somebody else's making: no propellers, no materials file, one object. It is still shown."""
    import sys

    import view_model

    path = tmp_path / "pyramid.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0.5 0.5 1\nf 1 4 3 2\nf 1 2 5\nf 2 3 5\nf 3 4 5\nf 4 1 5\n")
    shot = tmp_path / "shot.png"
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr(sys, "argv", ["view_model.py", str(path), "--max-frames", "3", "--screenshot", str(shot)])
    view_model.main()
    pygame.display.init()  # (the viewer shuts pygame down when it is closed: later tests need it again)
    pygame.font.init()
    picture = pygame.surfarray.array3d(pygame.image.load(str(shot)))
    assert picture.shape[:2] == (900, 620)
    middle = picture[300:600, 200:420]
    assert (middle != view_model.BACKGROUND).any(axis=2).mean() > 0.2


TRIANGLE = "v 0 0 0\nv 1 0 0\nv 0 1 0\n"


def test_a_file_saved_by_notepad_or_with_carried_on_lines_still_reads(tmp_path):
    marked = tmp_path / "marked.obj"
    marked.write_bytes(b"\xef\xbb\xbf" + (TRIANGLE + "f 1 2 3\n").encode())  # Notepad's invisible mark comes first
    assert len(Model.load(marked).points) == 3
    carried = tmp_path / "carried.obj"
    carried.write_text(TRIANGLE + "v 1 1 0\nf 1 2 \\\n  4 3\n")  # a line ending in a backslash goes on on the next
    assert Model.load(carried).faces == [[0, 1, 3, 2]]
    windows = tmp_path / "windows.obj"
    windows.write_bytes((TRIANGLE + "f 1 2 3\n").replace("\n", "\r\n").encode())
    assert Model.load(windows).faces == [[0, 1, 2]]


@pytest.mark.parametrize(
    "face, says",
    [("f 1 2 9", "no point 9"), ("f 0 1 2", "no point 0"), ("f -1 -2 -7", "no point -7"), ("f 1 2 x", "not the number of a point")],
)
def test_a_face_that_names_a_point_that_is_not_there_is_reported_with_its_line(tmp_path, face, says):
    path = tmp_path / "wrong.obj"
    path.write_text(TRIANGLE + face + "\n")
    with pytest.raises(ValueError, match="line 4") as problem:
        Model.load(path)
    assert says in str(problem.value) and "wrong.obj" in str(problem.value)
    path.write_text("v 0 0 zero\n" + TRIANGLE + "f 1 2 3\n")
    with pytest.raises(ValueError, match="line 1"):
        Model.load(path)


def test_a_face_may_name_a_point_that_comes_later_in_the_file(tmp_path):
    path = tmp_path / "later.obj"
    path.write_text("f 1 2 3\n" + TRIANGLE)
    assert Model.load(path).faces == [[0, 1, 2]]


def test_material_statements_it_does_not_know_are_passed_over(tmp_path):
    path = tmp_path / "odd.mtl"
    path.write_text("newmtl odd\nKd spectral file.rfl 1\nd -halo 0.5\nNs shiny\nKs 0.5 0.5 0.5\nnewmtl plain\nKd 0.1 0.2 0.3\n")
    odd, plain = read_materials(path)
    assert odd.name == "odd" and odd.colour == Material("x").colour and odd.solid == 1.0 and odd.shine == 0.5
    assert plain.colour == (0.1, 0.2, 0.3)


def test_a_model_with_no_body_or_with_faces_of_no_area_can_still_be_looked_at(tmp_path):
    """The painter used to stop with an error on a part with nothing in it."""
    import view_model

    square = "v 0 0 0\nv 0.1 0 0\nv 0.1 0.1 0\nv 0 0.1 0\n"
    only_propeller = tmp_path / "only_propeller.obj"
    only_propeller.write_text(square + "o propeller_1\nf 1 2 3 4\n")
    no_area = tmp_path / "no_area.obj"
    no_area.write_text("v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n")  # three points in a line
    pygame.display.init()
    pygame.font.init()
    for path in (only_propeller, no_area):
        stage = view_model.Stage(path)
        picture = view_model.sheet(stage, (400, 300))
        assert picture.get_size() == (400, 300)
        stage.paint(pygame.Surface((200, 150)), 30.0, 20.0, 2.0, True, 0.5)


def test_the_model_viewer_says_plainly_when_it_cannot_open_or_save(tmp_path, monkeypatch, capsys):
    import view_model

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    for arguments, says in (
        ([str(tmp_path / "missing.obj")], "missing.obj"),
        (["--sheet", str(tmp_path / "no_such_folder" / "sheet.png")], "could not save"),
    ):
        monkeypatch.setattr("sys.argv", ["view_model.py", *arguments])
        with pytest.raises(SystemExit) as stopped:
            view_model.main()
        assert stopped.value.code == 2 and says in capsys.readouterr().err


def _ball(rings: int, around: int):
    """A ball of flat faces: ``rings`` bands of ``around`` four-cornered faces each (three-cornered at the two ends)."""
    points, faces = [(0.0, 0.0, 1.0)], []
    for i in range(1, rings):
        tilt = math.pi * i / rings
        points += [(math.sin(tilt) * math.cos(2 * math.pi * j / around), math.sin(tilt) * math.sin(2 * math.pi * j / around), math.cos(tilt)) for j in range(around)]
    points.append((0.0, 0.0, -1.0))
    last = len(points) - 1
    for j in range(around):
        k = (j + 1) % around
        faces.append([0, 1 + j, 1 + k])
        faces.append([last, last - around + k, last - around + j])
        for i in range(rings - 2):
            a, b = 1 + i * around, 1 + (i + 1) * around
            faces.append([a + j, b + j, b + k, a + k])
    return points, faces


def test_a_big_rounded_shape_is_ordered_in_one_go_however_many_faces_it_has():
    """Its faces are all "on the outside", and used to be taken off 64 at a time: thousands of faces took for ever."""
    points, faces = _ball(40, 60)
    assert len(faces) == 2400
    order = PaintOrder(points, faces)
    assert len(order._planes) == 1  # one step...
    assert len(order.pieces) == len(faces) and not order.cuts  # ... and not a face cut
    spots = np.array(points)
    for eye in ([3.0, 0.5, 1.0], [-2.0, -2.0, -2.5], [0.2, 0.1, 4.0]):
        # From anywhere, what is painted is the faces turned towards the viewer and no others. (On a ball none of
        # those is in front of another, so any order will do.)
        shown = sorted(order.piece_face[piece] for piece in order.far_to_near(eye))
        facing = []
        for k, face in enumerate(faces):
            a, b, c = spots[face[0]], spots[face[1]], spots[face[2]]
            if (np.array(eye) - a) @ np.cross(b - a, c - a) > 0.0:
                facing.append(k)
        assert shown == facing and 0.2 * len(faces) < len(shown) < 0.5 * len(faces)

