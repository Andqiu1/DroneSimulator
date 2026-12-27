"""The picture: how big it is drawn, the sharp camera feed on the panel, what is painted over what."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from dataclasses import replace

import numpy as np
import pygame
import pytest

import play_manual
from env import terrain
from env.camera import Camera
from env.drone_env import DroneEnv, EnvConfig
from env.rendering import CHASE, FEED, FPV, PANEL_W, ROOM, VIEW_H, VIEW_W, Helper, Renderer, fitting_scale, paint_order


def _picture(renderer) -> np.ndarray:
    return np.transpose(pygame.surfarray.array3d(renderer.screen), (1, 0, 2)).astype(int)


@pytest.fixture()
def game():
    game = play_manual.Game(seed=301, terrain="any", room="big", kinds=terrain.ALL_STYLES)
    yield game
    game.env.close()


def _fly(game, ticks):
    for _ in range(ticks):
        game.update(game.autopilot.controls())


# ---------------------------------------------------------------- how big it is drawn
def test_the_picture_is_drawn_at_the_size_asked_for_and_not_stretched_to_it():
    env = DroneEnv(EnvConfig(landing=True))
    env.reset(seed=2)
    sizes = {}
    for scale in (1.0, 1.5, 2.0):
        renderer = Renderer(env, window=False, scale=scale)
        renderer.view_mode = CHASE
        renderer.show_hud = True
        renderer.draw(hud=("hud",), status=("SCORE 0",), footer=("keys",))
        picture = _picture(renderer)
        assert picture.shape == (round(VIEW_H * scale), round((VIEW_W + PANEL_W) * scale), 3)
        assert renderer.view.get_size() == (round(VIEW_W * scale), round(VIEW_H * scale))
        sizes[scale] = picture
        renderer.close()
    # Drawn afresh at twice the size, not blown up: more distinct shades, and it is not the small picture doubled.
    small, big = sizes[1.0], sizes[2.0]
    doubled = small.repeat(2, axis=0).repeat(2, axis=1)
    assert (np.abs(big - doubled).max(axis=2) > 24).mean() > 0.01
    assert len(np.unique(big.reshape(-1, 3), axis=0)) > len(np.unique(small.reshape(-1, 3), axis=0))
    env.close()


def test_a_picture_made_in_memory_is_the_usual_size_whatever_the_display():
    env = DroneEnv(render_mode="rgb_array")
    env.reset(seed=0)
    assert env.render().shape == (VIEW_H, VIEW_W + PANEL_W, 3) == (680, 1240, 3)
    renderer = Renderer(env, window=False)
    assert renderer.scale == 1.0 and renderer.system_scale == 1.0  # (and Windows is not asked about its display)
    renderer.close()
    env.close()


@pytest.mark.parametrize(
    "desktop, scale",
    [((1280, 720), 1.0), ((1366, 768), 1.0), ((1920, 1080), 1.25), ((2560, 1440), 1.75), ((2560, 1600), 1.75),
     ((3840, 2160), 2.5), ((7680, 4320), 3.0), ((800, 600), 1.0)],
)  # fmt: skip
def test_the_biggest_window_that_sits_comfortably_on_a_desktop(desktop, scale):
    assert fitting_scale(desktop) == scale
    wide, high = (VIEW_W + PANEL_W) * scale, VIEW_H * scale
    assert scale == 1.0 or (wide <= 0.92 * desktop[0] and high <= 0.86 * desktop[1])


@pytest.mark.parametrize(
    "system, desktop, scale",
    [(1.0, (1920, 1080), 1.0), (1.25, (1920, 1080), 1.25), (1.5, (2560, 1600), 1.5), (2.0, (3840, 2160), 2.0),
     (1.5, (1920, 1080), 1.25), (2.5, (2560, 1440), 1.75), (1.6, (2560, 1600), 1.5), (1.5, None, 1.5), (0.8, None, 1.0)],
)  # fmt: skip
def test_a_window_is_drawn_at_the_displays_own_scale_unless_that_would_not_fit(system, desktop, scale):
    """The window is as big on the screen as it ever was; what changes is that all of its pixels are drawn."""
    from env.rendering import window_scale

    assert window_scale(system, desktop) == scale


def test_edges_are_smooth_unless_that_is_turned_off():
    env = DroneEnv(EnvConfig(landing=True))
    env.reset(seed=2)
    shades = {}
    for smooth in (True, False):
        renderer = Renderer(env, window=False)
        renderer.smooth = smooth
        renderer.view_mode = ROOM
        renderer.draw()
        view = _picture(renderer)[:, :VIEW_W]
        shades[smooth] = len(np.unique(view.reshape(-1, 3), axis=0))
        renderer.close()
    assert shades[True] > 2 * shades[False]
    env.close()


@pytest.mark.parametrize("scale", [1.0, 1.75])
def test_every_line_of_help_fits_in_the_view(scale):
    env = DroneEnv(EnvConfig(landing=True))
    env.reset(seed=2)
    renderer = Renderer(env, window=False, scale=scale)
    for line in play_manual.HELP + play_manual.RACE_HELP:
        assert renderer.small.size(line)[0] <= renderer.view_w - renderer.u(24), line
    renderer.close()
    env.close()


# ---------------------------------------------------------------- the camera picture on the panel
def test_the_panels_sharp_picture_is_the_one_the_camera_would_take_with_more_pixels(game):
    renderer = Renderer(game.env, window=False)
    env = game.env
    assert FEED == 4 * env.sensors.camera.params.resolution
    fine = Camera(replace(env.sensors.camera.params, resolution=FEED))
    for _ in range(6):
        _fly(game, 40)
        lens, basis = env.sensors.camera_pose(env.dyn)
        slowly = fine.render(env.world, lens, basis, env.waypoint)
        quick = renderer.camera_picture()
        assert quick.shape == (FEED, FEED, 3) and quick.dtype == np.uint8
        assert (quick == slowly).all()  # to the last pixel, though it is made a quicker way
        assert len(np.unique(quick.reshape(-1, 3), axis=0)) > 20
    renderer.close()


def test_the_sharp_picture_is_only_for_show(game):
    """The drone is still given its own 32 x 32 picture; X on the keyboard shows that one instead."""
    renderer = Renderer(game.env, window=False)
    _fly(game, 30)
    before = game.env.readings.camera.copy()
    assert renderer.sharp_camera and renderer.camera_picture().shape == (FEED, FEED, 3)
    assert (game.env.readings.camera == before).all() and before.shape == (32, 32, 3)
    assert game.env.sensors.camera.params.resolution == 32
    renderer.sharp_camera = False
    assert renderer.camera_picture() is game.env.readings.camera
    renderer.close()


def test_the_sharp_picture_is_made_half_at_a_time_between_two_showings(game):
    """So that no frame has all of the work: but it is still a picture of one moment."""
    renderer = Renderer(game.env, window=False)
    _fly(game, 20)
    renderer.draw()  # frame 0: the panel is painted (with a picture made on the spot)
    assert renderer._feed is None
    _fly(game, 1)
    shot = renderer._camera_shot()
    whole = renderer._camera_rows(shot, 0, FEED)
    assert (whole == renderer.camera_picture()).all()
    renderer.draw()  # frame 1: the top half
    assert renderer._feed is None and (renderer._feed_top == whole[: FEED // 2]).all()
    _fly(game, 1)  # the drone moves on ...
    renderer.draw()  # frame 2: the bottom half, of the same moment as the top
    assert (renderer._feed == whole).all()
    assert not (renderer.camera_picture() == whole).all()  # (... so a picture taken now would differ)
    _fly(game, 1)
    renderer.draw()  # frame 3: shown
    assert renderer._feed is None
    renderer.close()


def test_a_half_made_picture_of_a_room_that_is_gone_is_thrown_away(game):
    renderer = Renderer(game.env, window=False)
    _fly(game, 5)
    renderer.draw()
    renderer.draw()  # the top half, of this room
    game.new_game()
    renderer.draw()
    assert renderer._feed is None and renderer._shot is None
    renderer.draw()  # painted with a picture made on the spot
    renderer.close()


def test_developing_some_of_the_rays_gives_those_pixels_of_the_whole_picture(game):
    env = game.env
    _fly(game, 60)
    camera = env.sensors.camera
    n = camera.params.resolution
    lens, basis = env.sensors.camera_pose(env.dyn)
    whole = camera.render(env.world, lens, basis, env.waypoint)
    origin, directions = np.asarray(lens, dtype=float), camera.rays @ basis
    dist, kind = env.world.raycast(origin, directions, env.waypoint)
    rows = slice(5 * n, 19 * n)
    part = camera.develop(origin, directions[rows], dist[rows], kind[rows])
    assert part.shape == (14 * n, 3) and (part.reshape(14, n, 3) == whole[5:19]).all()


def test_x_switches_the_panel_between_the_sharp_picture_and_the_drones_own():
    app = play_manual.App(play_manual.Game(seed=1, obstacles=0), window=False)
    assert app.renderer.sharp_camera
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_x))
    app.frame()
    assert not app.renderer.sharp_camera
    own = _picture(app.renderer)
    app.handle(pygame.event.Event(pygame.KEYUP, key=pygame.K_x))
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_x))
    for _ in range(3):
        app.frame()
    assert app.renderer.sharp_camera
    assert (own[:200, VIEW_W:] != _picture(app.renderer)[:200, VIEW_W:]).any()  # the panel's picture has changed
    app.close()


def test_the_game_can_be_drawn_at_any_scale():
    app = play_manual.App(play_manual.Game(seed=1, obstacles=2), window=False, scale=1.75, demo=True)
    for view in (CHASE, FPV, ROOM):
        app.renderer.view_mode = view
        for _ in range(4):
            app.frame()
        picture = _picture(app.renderer)
        assert picture.shape == (1190, 2170, 3) and picture[:, :1540].std() > 5 and picture[:, 1540:].std() > 5
    app.close()


# ---------------------------------------------------------------- the drone in the picture
def test_the_drone_is_drawn_in_the_third_person_and_room_views_and_not_in_first_person(game):
    renderer = Renderer(game.env, window=False)
    _fly(game, 60)
    painted = []
    real = renderer._model.paint
    renderer._model.paint = lambda *args, **kwargs: (painted.append(args[0]), real(*args, **kwargs))[1]
    for view, times in ((CHASE, 1), (FPV, 0), (ROOM, 2)):  # the room view also has a close-up of it
        painted.clear()
        renderer.view_mode = view
        renderer.draw()
        assert len(painted) == times, view
    assert painted[1].surface is renderer.inset
    renderer.close()


def test_the_drone_in_the_picture_is_the_model_from_the_file(game):
    """Take the model away and the drone is gone from the picture: nothing else draws it."""
    renderer = Renderer(game.env, window=False)
    _fly(game, 60)
    renderer.view_mode = CHASE
    renderer.draw()
    with_drone = _picture(renderer)[:, :VIEW_W]
    renderer._model.paint = lambda *args, **kwargs: None
    renderer.draw()
    without = _picture(renderer)[:, :VIEW_W]
    changed = (with_drone != without).any(axis=2)
    ys, xs = np.nonzero(changed)
    assert 800 < changed.sum() < 20000
    assert abs(xs.mean() - VIEW_W / 2) < 40 and xs.max() - xs.min() < 260  # one drone-sized patch in the middle
    renderer.close()


# ---------------------------------------------------------------- what is painted over what
def test_boxes_are_painted_furthest_first():
    boxes = np.array([(0, 0, 0, 1, 1, 1), (5, 0, 0, 6, 1, 1), (10, 0, 0, 11, 1, 1)], dtype=float)
    assert paint_order(boxes, (20.0, 0.5, 0.5)) == [0, 1, 2]
    assert paint_order(boxes, (-9.0, 0.5, 0.5)) == [2, 1, 0]
    assert paint_order(np.zeros((0, 6)), (0, 0, 0)) == []


def test_a_small_box_behind_the_near_end_of_a_long_wall_is_painted_before_the_wall():
    """Its middle is nearer than the wall's middle, so sorting by distance would paint it over the wall."""
    wall, small = (0, 0, 0, 0.2, 10, 2), (-1, 0.2, 0, -0.5, 0.7, 0.5)
    eye = np.array([2.0, 0.4, 1.0])
    assert np.linalg.norm(eye - (-0.75, 0.45, 0.25)) < np.linalg.norm(eye - (0.1, 5.0, 1.0))
    assert paint_order(np.array([wall, small], dtype=float), eye) == [1, 0]
    assert paint_order(np.array([small, wall], dtype=float), eye) == [0, 1]


def test_what_stands_on_a_roof_is_painted_after_the_roof_from_above_and_before_it_from_below():
    block, on_top = (0, 0, 0, 4, 4, 1), (1.8, 1.8, 1.0, 2.2, 2.2, 1.14)
    boxes = np.array([block, on_top], dtype=float)
    assert paint_order(boxes, (9.0, 2.0, 3.0)) == [0, 1]
    assert paint_order(boxes, (2.0, 2.0, 30.0)) == [0, 1]  # from straight above, where the block's middle is the nearer
    hanging = np.array([(0, 0, 3, 4, 4, 4), (1.8, 1.8, 2.86, 2.2, 2.2, 3.0)], dtype=float)  # a slab, and something under it
    assert paint_order(hanging, (9.0, 2.0, 0.5)) == [0, 1]


def test_every_box_is_painted_once_however_they_are_arranged():
    rng = np.random.default_rng(5)
    for _ in range(20):
        lo = rng.uniform(0, 8, (30, 3))
        boxes = np.hstack([lo, lo + rng.uniform(0.2, 3.0, (30, 3))])
        order = paint_order(boxes, rng.uniform(-5, 15, 3))
        assert sorted(order) == list(range(30))


# ---------------------------------------------------------------- keeping up 60 frames a second
def test_the_drone_as_a_cut_out_laid_over_a_picture_is_the_drone_painted_on_it():
    """The helper makes cut-outs; the window lays them on. The result must be the picture painting gives."""
    from env.airframe import Airframe
    from env.rendering import DronePainter, _Projection, drone_model

    painter = DronePainter(drone_model(), Airframe().com)
    rng = np.random.default_rng(0)
    for size, eye, focal, speeds in (
        ((360, 260), (0.9, -0.5, 0.45), 420.0, (0.6,) * 4), ((360, 260), (2.5, 1.5, 1.2), 420.0, (0.6,) * 4),
        ((700, 500), (0.5, 0.3, 0.3), 700.0, (0.0,) * 4), ((300, 200), (-0.8, 0.2, -0.3), 380.0, (0.5, 0.0, 0.5, 0.0)),
    ):  # fmt: skip
        noise = rng.integers(0, 255, (*size, 3)).astype(np.uint8)
        painted, laid = pygame.Surface(size), pygame.Surface(size)
        pygame.surfarray.blit_array(painted, noise)
        pygame.surfarray.blit_array(laid, noise)
        proj = _Projection(painted, np.array(eye), -np.array(eye), focal=focal)
        painter.paint(proj, np.eye(3), (0.0, 0.0, 0.0), speeds, 0.4)
        view = (proj.eye, proj.basis, proj.focal, proj.near, proj.cx, proj.cy, True, size)
        cut_out, (wide, high), corner, middle = painter.sprite(view, np.eye(3), (0.0, 0.0, 0.0), speeds, 0.4)
        assert len(cut_out) == wide * high * 4
        assert middle == pytest.approx((size[0] / 2, size[1] / 2), abs=1e-6)  # the viewer looks straight at the drone
        laid.blit(pygame.image.frombuffer(cut_out, (wide, high), "RGBA"), corner, special_flags=pygame.BLEND_PREMULTIPLIED)
        a, b = pygame.surfarray.array3d(painted).astype(int), pygame.surfarray.array3d(laid).astype(int)
        difference = np.abs(a - b).max(axis=2)
        drawn = (a != noise).any(axis=2)
        assert drawn.sum() > 500 and difference.max() <= 8  # (rounding, where see-through blades overlap)
        assert (difference > 3).sum() < 0.02 * drawn.sum()
        # ... and nothing else is touched (but for a level or two where a lamp's faint glow rounds the other way)
        stray = np.abs(b - noise.astype(int)).max(axis=2)[~drawn]
        assert stray.max() <= 4 and (stray > 0).sum() < 0.002 * drawn.sum() + 4
    # Out of sight, there is no cut-out to make.
    behind = (np.array([1.0, 0.0, 0.0]), np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]), 300.0, 0.25, 100.0, 80.0, True, (200, 160))
    assert painter.sprite(behind, np.eye(3), (-3.0, 0.0, 0.0)) is None


def _wait_for(condition, seconds=40.0):
    import time

    until = time.perf_counter() + seconds
    while time.perf_counter() < until:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_the_helper_process_makes_the_same_pictures_and_goes_when_the_window_closes(game):
    """A real second process, as a window on the screen has: the drone's cut-out and the sharp camera picture."""
    renderer = Renderer(game.env, window=False, helper=True)
    helper = renderer._helper
    assert helper is not None and renderer.governor is False  # (the governor is only for a window on the screen)
    try:
        _fly(game, 40)
        assert _wait_for(lambda: helper.ready), "the helper never started"
        assert helper._process.poll() is None

        # The camera picture, asked for and answered.
        shot = renderer._camera_shot()
        assert helper.ask("feed", 0, "tag", (renderer._fine_camera().params, shot))
        assert not helper.ask("feed", 0, "again", (renderer._fine_camera().params, shot))  # one job at a time in a slot
        assert _wait_for(lambda: helper.answer("feed", 0) is not None)
        tag, picture = helper.answer("feed", 0)
        assert tag == "tag"
        assert (np.frombuffer(picture, dtype=np.uint8).reshape(FEED, FEED, 3) == renderer.camera_picture()).all()

        # The drone's cut-out: byte for byte what this process would make.
        renderer.view_mode = CHASE
        proj = renderer._make_projection()
        dyn = game.env.dyn
        from env.rotations import quat_to_matrix

        rotation = np.array(quat_to_matrix(dyn.quat)).reshape(3, 3)
        view = (proj.eye, proj.basis, proj.focal, proj.near, proj.cx, proj.cy, proj.smooth, proj.surface.get_size())
        job = (view, rotation, tuple(dyn.position), tuple(dyn.n), dyn.time)
        assert helper.ask("drone", 7, "now", job)
        assert _wait_for(lambda: helper.answer("drone", 7) is not None)
        assert helper.answer("drone", 7) == ("now", renderer._model.sprite(*job))

        # And a game drawn with its help looks like one drawn without.
        plain = Renderer(game.env, window=False)
        plain.view_mode = CHASE
        for _ in range(12):  # (a few frames, so that the helper's cut-outs are in use)
            renderer.draw()
            plain.draw()
            _wait_for(lambda: not helper._asked, 5.0)
        assert renderer._feed is not None
        ours, theirs = _picture(renderer)[:, :VIEW_W], _picture(plain)[:, :VIEW_W]
        assert (np.abs(ours - theirs).max(axis=2) > 8).mean() < 0.002
        plain.close()
    finally:
        process = helper._process
        renderer.close()
    assert process.poll() is not None and renderer._helper is None  # the helper has gone


def _is_running(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT: it has not ended
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_the_helper_does_not_outlive_a_game_that_is_killed(tmp_path):
    """No helper is left running behind, even when the game has no chance to close it."""
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys, time\n"
        "from env.rendering import Helper\n"
        "helper = Helper((0.0, 0.0, 0.0))\n"
        "began = time.time()\n"
        "while not helper.ready and time.time() - began < 60.0: time.sleep(0.02)\n"
        "if not helper.ready: sys.exit(3)\n"  # (it used to wait for ever, and this test with it)
        "print(helper._process.pid, flush=True)\n"
        "time.sleep(600)\n"
    )
    quiet = dict(os.environ, PYGAME_HIDE_SUPPORT_PROMPT="1", SDL_VIDEODRIVER="dummy")
    parent = subprocess.Popen([sys.executable, "-c", code], cwd=str(Path(play_manual.__file__).resolve().parent), env=quiet, stdout=subprocess.PIPE, text=True)  # fmt: skip
    try:
        line = parent.stdout.readline()
        assert line.strip(), "the helper never started"
        pid = int(line)
        assert _is_running(pid)
    finally:
        parent.kill()
        parent.wait(timeout=10)
    assert _wait_for(lambda: not _is_running(pid), 15.0), "the helper is still running after its game was killed"


def test_a_helper_that_has_not_started_yet_can_be_closed(game):
    renderer = Renderer(game.env, window=False, helper=True)
    process = renderer._helper._process
    renderer.close()  # at once: it has had no time to start
    assert process.poll() is not None


def test_only_what_is_off_the_floor_has_a_shadow_on_the_floor():
    """A box standing on the floor covers its own shadow from every side, so none is painted for it."""
    from env.rendering import SHADOW

    env = DroneEnv(EnvConfig(landing=True))
    env.reset(seed=4)
    dark = {}
    for name, box in (("nothing", None), ("standing", (3.0, 2.0, 0.0, 4.0, 3.0, 1.0)), ("hanging", (3.0, 2.0, 1.5, 4.0, 3.0, 2.5))):
        env.world.clear()
        if box is not None:
            env.world.add_obstacle(*box)
        renderer = Renderer(env, window=False)
        renderer.smooth = False
        renderer.view_mode = ROOM
        renderer.draw()
        dark[name] = int((_picture(renderer)[:, :VIEW_W] == SHADOW).all(axis=2).sum())  # (the drone's own shadow is in all three)
        renderer.close()
    assert dark["nothing"] > 0 and dark["standing"] <= dark["nothing"] and dark["hanging"] > dark["nothing"] + 200, dark
    env.close()


def test_the_window_never_waits_for_the_helper_however_big_the_job(game):
    """The freeze this guards against: the helper is sending a big picture back, the window is sending it a big
    job, and each waits for the other to take what it is sending. Nothing here may wait on the line at all."""
    import time

    from env.rotations import quat_to_matrix

    renderer = Renderer(game.env, window=False)  # (only to borrow a view and a camera shot from)
    renderer.view_mode = CHASE
    helper = Helper(game.env.dyn.airframe.com)
    try:
        assert _wait_for(lambda: helper.ready)
        proj = renderer._make_projection()
        dyn = game.env.dyn
        view = (proj.eye, proj.basis, proj.focal, proj.near, proj.cx, proj.cy, proj.smooth, proj.surface.get_size())
        job = (view, np.array(quat_to_matrix(dyn.quat)).reshape(3, 3), tuple(dyn.position), tuple(dyn.n), dyn.time)
        assert helper.ask("drone", 0, "the drone", job)
        time.sleep(1.5)  # by now the helper has made the picture (a few hundred thousand bytes) and sent it back
        _, room, lens, basis, waypoint = renderer._camera_shot()
        params = renderer._fine_camera().params
        for count in (150, 400, 2000):  # rooms far bigger than any course: jobs of 7,000 to 96,000 bytes
            many = np.tile(np.array([[1.0, 1.0, 0.0, 1.2, 1.2, 0.5]]), (count, 1))
            began = time.perf_counter()
            assert helper.ask("feed", count, count, (params, (many, room, lens, basis, waypoint)))
            assert time.perf_counter() - began < 0.5, f"asking with {count} boxes took {time.perf_counter() - began:.2f} s"
        # ... and every one of them is answered.
        assert _wait_for(lambda: helper.answer("drone", 0) is not None)
        assert helper.answer("drone", 0) == ("the drone", renderer._model.sprite(*job))
        for count in (150, 400, 2000):
            assert _wait_for(lambda: helper.answer("feed", count) is not None), count
            tag, picture = helper.answer("feed", count)
            assert tag == count and len(picture) == FEED * FEED * 3
        assert not helper._asked
    finally:
        process = helper._process
        began = time.perf_counter()
        helper.close()
        renderer.close()
    assert process.poll() is not None and time.perf_counter() - began < 4.0  # it went when it was told to


def test_without_a_helper_the_window_paints_everything_itself(game, monkeypatch):
    import env.rendering as rendering

    def broken(*args, **kwargs):
        raise OSError("no second process to be had")

    monkeypatch.setattr(rendering, "Helper", broken)
    renderer = Renderer(game.env, window=False, helper=True)
    assert renderer._helper is None
    renderer.view_mode = CHASE
    _fly(game, 20)
    for _ in range(4):
        renderer.draw()
    assert _picture(renderer)[:, :VIEW_W].std() > 5
    renderer.close()


def test_a_helper_that_dies_is_done_without(game):
    renderer = Renderer(game.env, window=False, helper=True)
    helper = renderer._helper
    assert _wait_for(lambda: helper.ready)
    renderer.view_mode = CHASE
    _fly(game, 20)
    renderer.draw()
    helper._process.kill()
    helper._process.wait(timeout=10)
    for _ in range(5):
        renderer.draw()  # no error: it paints the drone itself again
    assert not helper.ready and not helper.alive
    plain = Renderer(game.env, window=False)
    plain.view_mode = CHASE
    plain.trail.extend(renderer.trail)
    plain._frame = renderer._frame
    renderer.draw()
    plain.draw()
    assert (_picture(renderer)[:, :VIEW_W] == _picture(plain)[:, :VIEW_W]).mean() > 0.999
    renderer.close()
    plain.close()


def test_the_room_view_kept_as_a_picture_looks_like_the_room_view_painted_afresh():
    """Only what moves is repainted; the result must still be the same picture (but for the odd pixel on a smoothed edge)."""
    game = play_manual.Game(seed=110, terrain="any", room="big", kinds=terrain.ALL_STYLES)
    quick, plain = Renderer(game.env, window=False), Renderer(game.env, window=False)
    plain.keep_still = False
    game.autopilot.refresh()
    used = 0
    for tick in range(600):
        game.update(game.autopilot.controls())
        if tick % 12:
            continue
        for renderer in (quick, plain):
            renderer.view_mode = ROOM
            renderer.show_waypoint = tick > 300
            renderer.show_frustum = 400 < tick < 450
            renderer.path = game.autopilot.path if tick > 150 else []
            renderer.pads = [(*game.home, 0.5, (110, 124, 150), game.home_height), (*game.pad, 0.5, (70, 255, 100), game.pad_height)]
            renderer.beacon = (*game.pad, game.pad_height)
            renderer.draw()
        used += quick._still is not None
        a, b = _picture(quick)[:, :VIEW_W], _picture(plain)[:, :VIEW_W]
        difference = np.abs(a - b).max(axis=2)
        assert (difference > 0).sum() < 0.004 * difference.size, tick
        assert (difference > 60).sum() < 40, tick
    assert used >= 45  # nearly every frame began as a copy of the kept picture
    # Walk round the room: the kept picture is of the old place, and is not used.
    quick.orbit(0.2)
    plain.orbit(0.2)
    quick.draw()
    plain.draw()
    assert quick._still is None
    difference = np.abs(_picture(quick)[:, :VIEW_W] - _picture(plain)[:, :VIEW_W]).max(axis=2)
    assert (difference > 0).sum() < 0.004 * difference.size and (difference > 60).sum() < 40
    quick.draw()  # ... until the viewer has stood still again for a frame
    assert quick._still is not None
    quick.close()
    plain.close()
    game.env.close()


def test_a_new_room_is_never_drawn_from_the_old_rooms_picture(game):
    renderer = Renderer(game.env, window=False)
    renderer.view_mode = ROOM
    for _ in range(3):
        renderer.draw()
    assert renderer._still is not None
    game.new_game()
    renderer.draw()
    assert renderer._still is None
    fresh = Renderer(game.env, window=False)
    fresh.view_mode = ROOM
    fresh.trail.extend(renderer.trail)
    fresh.draw()
    renderer.draw()
    fresh.draw()
    assert (np.abs(_picture(renderer)[:, :VIEW_W] - _picture(fresh)[:, :VIEW_W]).max(axis=2) > 60).sum() < 40
    renderer.close()
    fresh.close()


def test_the_governor_gives_up_grid_smoothing_when_frames_run_late_and_takes_it_back_when_there_is_time():
    env = DroneEnv(EnvConfig(landing=True))
    env.reset(seed=2)
    renderer = Renderer(env, window=False)
    assert not renderer.governor and not renderer.thrifty  # in memory: always the same picture
    frame = 1.0 / 60.0
    clock = 100.0

    def frames(count, work):
        nonlocal clock
        for _ in range(count):
            renderer._shown_at = clock
            renderer._govern(clock + work)
            clock += max(work, frame)

    frames(200, 0.6 * frame)
    assert not renderer.thrifty
    frames(1, 10 * frame)  # one long hitch (a new room being built) is not a trend
    assert not renderer.thrifty
    frames(120, 1.1 * frame)  # frames keep coming late
    assert renderer.thrifty
    frames(200, 0.85 * frame)  # in time now, but only just: stay thrifty (smoothing would make them late again)
    assert renderer.thrifty
    frames(200, 0.55 * frame)  # time to spare
    assert not renderer.thrifty
    renderer.close()
    env.close()


def test_thrift_only_touches_the_grid_lines():
    env = DroneEnv(EnvConfig(landing=True))
    env.reset(seed=2)
    pictures = {}
    for thrifty in (False, True):
        renderer = Renderer(env, window=False)
        renderer.view_mode = CHASE
        renderer.thrifty = thrifty
        renderer.draw()
        pictures[thrifty] = _picture(renderer)[:, :VIEW_W]
        renderer.close()
    changed = (pictures[False] != pictures[True]).any(axis=2)
    assert 0.001 < changed.mean() < 0.08  # thin lines only
    assert np.abs(pictures[False] - pictures[True]).max() < 90  # ... and faint ones
    env.close()


def test_boxes_surveyed_all_at_once_land_where_each_would_alone(game):
    from env.rendering import _box_corners

    renderer = Renderer(game.env, window=False)
    renderer.view_mode = CHASE
    _fly(game, 80)
    proj = renderer._make_projection()
    boxes = game.env.world.obstacles
    surveyed = proj.survey(boxes)
    assert len(surveyed) == len(boxes) > 10 and proj.survey(np.zeros((0, 6))) == []
    seen = 0
    for row, entry in zip(boxes.tolist(), surveyed):
        cam = proj.camera(_box_corners(*row))
        if entry is None:  # behind the viewer, or off one side of the picture
            spots = proj._pixel_array(cam[cam[:, 2] > proj.near])
            wide, high = renderer.view.get_size()
            off = len(spots) == 0 or spots[:, 0].max() < 0 or spots[:, 0].min() > wide or spots[:, 1].max() < 0 or spots[:, 1].min() > high
            assert cam[:, 2].max() < proj.near or off
            continue
        corners, own, spots = entry
        assert np.allclose(corners, _box_corners(*row)) and np.allclose(own, cam)
        if spots is not None:
            assert np.allclose(spots, proj._pixel_array(cam))
            seen += 1
    assert seen >= 3
    renderer.close()


def test_closing_one_renderer_leaves_the_others_working():
    """They share pygame's fonts: shutting those down under a renderer that is still open would break it."""
    first, second = DroneEnv(EnvConfig(landing=True)), DroneEnv(EnvConfig(landing=True))
    first.reset(seed=1)
    second.reset(seed=2)
    one, other = Renderer(first, window=False), Renderer(second, window=False)
    one.draw(hud=("one",))
    other.draw(hud=("other",))
    one.close()
    one.close()  # (twice is once)
    other.draw(hud=("words it has not written before",), banner="STILL HERE")
    assert _picture(other).any()
    other.close()
    again = Renderer(first, window=False)  # and after the last one has closed, a new one starts afresh
    again.draw(hud=("back again",))
    again.close()
    first.close()
    second.close()


@pytest.mark.parametrize("view", [CHASE, FPV, ROOM])
@pytest.mark.parametrize("scale", [1.0, 1.5])
def test_the_big_message_is_never_written_over_the_lines_at_the_top_left(view, scale):
    """With the autopilot flying there are up to seven lines of words there, and the message used to go through them."""
    env = DroneEnv(EnvConfig(landing=True))
    env.reset(seed=4)
    renderer = Renderer(env, window=False, scale=scale)
    renderer.view_mode = view
    lines = [
        "AUTOPILOT: flies the easy way", "FLYING   third person", "course 12345 (everything)",
        "AUTOPILOT (any flight key takes over)", "SENSORS ONLY: no map, no planner, just which way the pad is  (I)",
        "no way found yet: looking again", "feeling its way: going round to the left of it",
    ]  # fmt: skip
    for count in (3, 5, 6, 7):
        renderer.draw(hud=lines[:count])
        plain = _picture(renderer)[:, : renderer.view_w].copy()
        renderer.draw(hud=lines[:count], banner="DELIVERED  +250", note="soft landing 50    on target 50    quick 50")
        written = (_picture(renderer)[:, : renderer.view_w] != plain).any(axis=2)
        rows = np.flatnonzero(written.any(axis=1))
        assert len(rows) > 20  # the message is there...
        last_line = renderer.u(10) + renderer.u(19) * (count - 1) + renderer.font.get_height()
        left = np.flatnonzero(written.any(axis=0)).min()
        clear_of_words = rows.min() >= last_line or left > renderer.u(12) + max(renderer.font.size(line)[0] for line in lines[:count])
        assert clear_of_words, (view, scale, count, rows.min(), last_line)  # ... and not on top of the lines
        assert rows.max() < renderer.view_h // 2 - renderer.u(40)  # nor down among the speed and height boxes
    renderer.close()
    env.close()


def test_a_long_line_is_carried_on_below_instead_of_running_under_the_close_up():
    env = DroneEnv(EnvConfig(landing=True))
    env.reset(seed=4)
    for scale in (1.0, 1.5, 2.0):
        renderer = Renderer(env, window=False, scale=scale)
        renderer.view_mode = ROOM
        long = "EXPLORING (GAVE UP: no way it can check with its camera): 1234 cubes mapped, 45% of the room seen, 12 plans"
        two = "mission 7 (everything: 43 boxes, up to 5.0 m tall)   path 17.5 m, 16.9 m to go"
        room = renderer.view_w - renderer.u(250) - renderer.u(22)
        folded = renderer._folded(["short", long, two], room)
        assert folded[0] == "short" and len(folded) >= 5
        assert all(renderer.font.size(line)[0] <= room for line in folded)
        assert " ".join(" ".join(folded).split()) == " ".join(f"short {long} {two}".split())  # not a word lost
        assert folded[-2].rstrip().endswith("tall)") and folded[-1].strip().startswith("path")  # (cut between two remarks)
        assert renderer._folded(["x" * 400], room) == ["x" * 400]  # one endless word is left alone (and does not hang)
        # Nothing is written where the close-up is.
        renderer.draw()
        plain = _picture(renderer).copy()
        renderer.draw(hud=["short", long, two])
        changed = (_picture(renderer) != plain).any(axis=2)
        box = renderer.inset.get_abs_offset()
        size = renderer.inset.get_size()
        assert not changed[box[1] : box[1] + size[1], box[0] : box[0] + size[0]].any()
        assert changed[:, : renderer.view_w].any()
        renderer.close()
    env.close()


class _FailingHelper:
    """A helper that has started, takes every job, and cannot make any picture."""

    ready = True

    def __init__(self):
        self.tags = {}

    def ask(self, kind, slot, tag, payload):
        self.tags[(kind, slot)] = tag
        return True

    def answer(self, kind, slot):
        return (self.tags[(kind, slot)], False) if (kind, slot) in self.tags else None

    def close(self):
        pass


@pytest.mark.parametrize("view", [CHASE, ROOM])
def test_a_picture_the_helper_cannot_make_is_painted_by_the_window_itself(view):
    """It used to be taken for "the drone is out of sight", and the drone vanished."""
    env = DroneEnv(EnvConfig(landing=True))
    env.reset(seed=4)
    pictures = []
    for helper in (None, _FailingHelper()):
        renderer = Renderer(env, window=False)
        renderer.view_mode = view
        renderer._helper = helper
        for _ in range(4):
            renderer.draw()
        pictures.append(_picture(renderer)[:, :VIEW_W].copy())
        renderer._helper = None
        renderer.close()
    assert (pictures[0] == pictures[1]).all()
    env.close()


def test_a_helper_closed_before_it_has_started_leaves_nothing_behind():
    """Its receiving thread used to wait for ever for a helper that would never ring in."""
    import threading

    before = threading.active_count()
    for _ in range(3):
        helper = Helper((0.0, 0.0, 0.0))
        helper.close()
        helper.close()
        assert not helper.ready and helper._process.poll() is not None
    assert _wait_for(lambda: threading.active_count() <= before, seconds=10.0)

