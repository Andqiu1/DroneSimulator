"""The drone as you see it: a 3D model, read from a file.

``assets/quadcopter.obj`` is an ordinary Wavefront OBJ file, with its colours
in ``assets/quadcopter.mtl``. It can be opened, changed and saved again in any
3D modelling program (Blender: File > Import > Wavefront). The viewer draws
what is in the file: none of the drone's shape is made up in code.

The file's units are metres and its axes are the drone's own: +x toward the
nose, +y to the left, +z up, measured from the middle of the frame (the same
place ``Airframe`` measures its parts from). The model was made to fit the
airframe the simulator flies: its feet are where the physics says the feet
are, and its propellers sit on the four rotors.

Names the viewer looks for (anything else is simply drawn):

    propeller_1 .. propeller_4            a propeller standing still. Hidden while that rotor spins.
    propeller_blur_1 .. propeller_blur_4  the same propeller as a blur. Shown while it spins, and
                                          turned slowly about the rotor's shaft.

The numbers are the airframe's rotor numbers (1 front right, 2 rear left,
3 front left, 4 rear right).

What the viewer reads from the materials file:

    Kd r g b   the colour
    Ks, Ns     how shiny, and how tight the highlight
    Ke r g b   it glows this colour, whatever the light (a lamp)
    d          1 = solid; less = see-through (drawn from both sides)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: The model the simulator comes with.
QUADCOPTER = Path(__file__).resolve().parent.parent / "assets" / "quadcopter.obj"


@dataclass(frozen=True)
class Material:
    name: str
    colour: tuple[float, float, float] = (0.8, 0.8, 0.8)  # Kd, each 0 to 1
    shine: float = 0.0  # Ks: how bright its highlight is
    gloss: float = 10.0  # Ns: how tight the highlight is
    glow: tuple[float, float, float] | None = None  # Ke: a lamp of this colour
    solid: float = 1.0  # d: 1 = solid, less = see-through


class Model:
    """A mesh: points, flat faces, a material for each face, and the name of the object each face belongs to."""

    def __init__(self, points, faces, materials, face_material, face_object, source: str = ""):
        self.points = np.asarray(points, dtype=float).reshape(-1, 3)
        self.faces: list[list[int]] = [list(face) for face in faces]
        self.materials: list[Material] = list(materials)
        self.face_material = np.asarray(face_material, dtype=int)
        self.face_object: list[str] = list(face_object)
        self.source = source
        # Each face's outward normal (Newell's method: right for any flat polygon) and its middle.
        normals, middles = np.zeros((len(self.faces), 3)), np.zeros((len(self.faces), 3))
        for k, face in enumerate(self.faces):
            p = self.points[face]
            q = np.roll(p, -1, axis=0)
            normal = np.array([
                ((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])).sum(),
                ((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])).sum(),
                ((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1])).sum(),
            ])  # fmt: skip
            length = float(np.linalg.norm(normal))
            normals[k] = normal / length if length > 0.0 else (0.0, 0.0, 1.0)
            middles[k] = p.mean(axis=0)
        self.normals, self.middles = normals, middles

    @property
    def objects(self) -> list[str]:
        """The names of the objects in the file, in the order they first appear."""
        return list(dict.fromkeys(self.face_object))

    def faces_of(self, name: str) -> np.ndarray:
        """Which faces belong to the object called ``name``."""
        return np.array([k for k, owner in enumerate(self.face_object) if owner == name], dtype=int)

    def points_of(self, name: str) -> np.ndarray:
        """Which points the object called ``name`` uses."""
        return np.unique([i for k in self.faces_of(name).tolist() for i in self.faces[k]]).astype(int)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.points.min(axis=0), self.points.max(axis=0)

    @classmethod
    def load(cls, path=QUADCOPTER) -> "Model":
        """Read a Wavefront OBJ file (and the materials file it names)."""
        path = Path(path)
        points: list[tuple[float, float, float]] = []
        faces: list[list[int]] = []
        face_material: list[int] = []
        face_object: list[str] = []
        materials: list[Material] = [Material("default")]
        index = {"default": 0}
        material, name = 0, path.stem
        face_line: list[int] = []  # the line of the file each face came from (to say where a mistake is)
        for number, raw in _lines(path):
            words = raw.split("#", 1)[0].split()
            if not words:
                continue
            key = words[0]
            if key == "v" and len(words) >= 4:
                try:
                    points.append((float(words[1]), float(words[2]), float(words[3])))
                except ValueError:
                    raise ValueError(f"{path}, line {number}: a point needs three numbers, not {' '.join(words[1:4])!r}") from None
            elif key == "f" and len(words) >= 4:
                corners = []
                for word in words[1:]:
                    try:
                        i = int(word.split("/")[0])  # "7", "7/2" or "7/2/5": only the point's number matters here
                    except ValueError:
                        raise ValueError(f"{path}, line {number}: {word!r} is not the number of a point") from None
                    if i == 0 or len(points) + i < 0:  # (points are numbered from 1; -1 is the last one so far)
                        raise ValueError(f"{path}, line {number}: there is no point {i} ({len(points)} points so far)")
                    corners.append(i - 1 if i > 0 else len(points) + i)  # (a negative number counts back from the end)
                faces.append(corners)
                face_material.append(material)
                face_object.append(name)
                face_line.append(number)
            elif key in ("o", "g") and len(words) >= 2:
                name = " ".join(words[1:])
            elif key == "usemtl" and len(words) >= 2:
                wanted = " ".join(words[1:])
                if wanted not in index:  # a material the materials file never described: plain grey
                    index[wanted] = len(materials)
                    materials.append(Material(wanted))
                material = index[wanted]
            elif key == "mtllib" and len(words) >= 2:
                library = path.parent / " ".join(words[1:])
                if library.exists():
                    for found in read_materials(library):
                        if found.name in index:
                            materials[index[found.name]] = found
                        else:
                            index[found.name] = len(materials)
                            materials.append(found)
        if not faces:
            raise ValueError(f"{path} has no faces in it")
        for corners, number in zip(faces, face_line):
            if max(corners) >= len(points):
                raise ValueError(f"{path}, line {number}: there is no point {max(corners) + 1} (the file has {len(points)})")
        return cls(points, faces, materials, face_material, face_object, str(path))


def _lines(path):
    """The lines of a model or materials file, numbered from 1. A line that ends in a backslash carries on on the next."""
    # ("utf-8-sig": a file saved by Windows Notepad begins with an invisible mark, which is not part of its first line.)
    whole, began = "", 0
    for number, raw in enumerate(Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines(), start=1):
        began = began or number
        if raw.rstrip().endswith("\\"):
            whole += raw.rstrip()[:-1] + " "
            continue
        yield began, whole + raw
        whole, began = "", 0
    if whole:
        yield began, whole


def read_materials(path) -> list[Material]:
    """Read a Wavefront MTL file. A statement it cannot make sense of is passed over: the material keeps its plain value."""
    found: list[dict] = []
    for _, raw in _lines(path):
        words = raw.split("#", 1)[0].split()
        if not words:
            continue
        key = words[0]
        if key == "newmtl" and len(words) >= 2:
            found.append(dict(name=" ".join(words[1:])))
            continue
        if not found:
            continue
        try:
            if key == "Kd" and len(words) >= 4:
                found[-1]["colour"] = tuple(float(w) for w in words[1:4])
            elif key == "Ks" and len(words) >= 2:
                found[-1]["shine"] = max(float(w) for w in words[1:4])
            elif key == "Ns" and len(words) >= 2:
                found[-1]["gloss"] = float(words[1])
            elif key == "Ke" and len(words) >= 4:
                glow = tuple(float(w) for w in words[1:4])
                found[-1]["glow"] = glow if max(glow) > 0.0 else None
            elif key == "d" and len(words) >= 2:
                found[-1]["solid"] = float(words[1])
            elif key == "Tr" and len(words) >= 2:  # (some programs write how see-through it is instead)
                found[-1]["solid"] = 1.0 - float(words[1])
        except ValueError:
            pass  # (a colour given as a spectrum file, "d -halo 0.5", and other forms this reader does not know)
    return [Material(**each) for each in found]


_R2, _R3 = 0.7071067811865476, 0.5773502691896258
_DIRECTIONS = np.array([
    (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
    (_R2, _R2, 0.0), (_R2, -_R2, 0.0), (_R2, 0.0, _R2), (_R2, 0.0, -_R2), (0.0, _R2, _R2), (0.0, _R2, -_R2),
    (_R3, _R3, _R3), (_R3, _R3, -_R3), (_R3, -_R3, _R3), (_R3, -_R3, -_R3),
])  # fmt: skip


class PaintOrder:
    """Which face to paint before which, from wherever the viewer is.

    A painter covers what is behind with what is in front, so the faces have to
    be painted from the far side of the model to the near side. For a shape as
    knotted as a quadcopter no simple rule gives that order (sorting the faces
    by how far away their middles are goes wrong wherever a big face and a
    small one overlap).

    What does work is a *binary space partition*. Take a flat plane. Every face
    is in front of it, behind it, in it, or cut by it (then it is sawn in two
    along the plane). Do the same again with the faces in front, and with the
    faces behind, until none are left: a tree. To paint, start at the top:
    whichever side of the plane the viewer is on, everything on the *other*
    side is further away, so paint that side first, then the faces lying in the
    plane, then the viewer's own side. The order is exact from every direction,
    and the tree only has to be made once.

    Faces that are turned away from the viewer are left out: they are the
    inside of a closed shape. A see-through face (``both``) is painted from
    either side.

    Every cut makes one more piece to paint, so the tree is built to cut as
    little as it can. Two things do most of that:

    * Faces on the outside of everything else (the whole group is behind their
      plane) are taken off all together and painted last, in any order: when
      such a face can be seen at all, nothing in the group is in front of it.
      A part that bulges outward everywhere (a motor's bell, the canopy) is
      nothing but such faces, and is never cut by its own planes.
    * Otherwise the dividing plane is the one with the best bargain between
      how many faces it cuts and how many it gets out of each other's way. The
      planes of the faces themselves are tried, and planes that hold no face at
      all, slid along many directions to wherever they do the least damage
      (into the gap between two parts, if there is one).
    """

    NEAR = 2e-6  # (m) closer to a plane than this counts as lying in it
    WHOLE = 320  # with this many faces or fewer, every face's plane is tried (with more, only SAMPLE of them)
    SAMPLE = 64
    WORTH = 0.2  # a plane may cut one face for every five it gets out of the way of the rest

    def __init__(self, points, faces, both=None):
        self.points: list[list[float]] = np.asarray(points, dtype=float).reshape(-1, 3).tolist()
        self.pieces: list[list[int]] = []  # each piece of a face: its corners (numbers into ``points``)
        self.piece_face: list[int] = []  # ... and which face it is a piece of
        self.cuts: list[tuple[int, int]] = []  # (the face whose plane did it, or -1 for a plane of no face; the face cut)
        both = [False] * len(faces) if both is None else [bool(b) for b in both]
        near = self.NEAR
        planes: list[tuple[float, float, float, float]] = []  # one for each node of the tree: (nx, ny, nz, d)
        in_front: list[int] = []  # the node holding what is in front of this node's plane (-1: nothing)
        behind: list[int] = []
        here: list[list[int]] = []  # the pieces that are painted at this node
        piece_planes: list[tuple[float, float, float, float]] = []
        seen_both: list[bool] = []

        # Every face's own plane (Newell's method: the best flat fit when its corners are not quite flat).
        working = []  # (corners, face, plane)
        for k, face in enumerate(faces):
            if len(face) < 3:
                continue
            p = np.array([self.points[i] for i in face])
            q = np.roll(p, -1, axis=0)
            normal = np.array([
                ((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])).sum(),
                ((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])).sum(),
                ((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1])).sum(),
            ])  # fmt: skip
            length = float(np.linalg.norm(normal))
            if length < 1e-14:
                continue  # a face with no area: nothing to paint
            normal = normal / length
            working.append((list(face), k, (*normal.tolist(), float(normal @ p.mean(axis=0)))))

        def place(node, corners, face, own):
            here[node].append(len(self.pieces))
            self.pieces.append(corners)
            self.piece_face.append(face)
            piece_planes.append(own)
            seen_both.append(both[face])

        jobs = [(working, -1, True)]  # (faces still to place, the node they hang from, on its front side?)
        while jobs:
            group, parent, front_side = jobs.pop()
            if not group:
                continue
            node = len(planes)
            planes.append((0.0, 0.0, 0.0, -1.0))  # (a plane that the viewer is always "in front" of, until one is chosen)
            in_front.append(-1)
            behind.append(-1)
            here.append([])
            if parent >= 0:
                (in_front if front_side else behind)[parent] = node

            count = len(group)
            most = max(len(corners) for corners, _, _ in group)
            spots = np.array([[self.points[i] for i in corners] + [self.points[corners[0]]] * (most - len(corners)) for corners, _, _ in group])
            normals = np.array([own[:3] for _, _, own in group])
            offsets = np.array([own[3] for _, _, own in group])
            pick = np.arange(count) if count <= self.WHOLE else np.unique(np.linspace(0, count - 1, self.SAMPLE).astype(int))
            # far[i, j, k]: how far in front of picked face i's plane corner k of face j is
            far = np.einsum("jkc,ic->ijk", spots, normals[pick]) - offsets[pick][:, None, None]
            high, low = far.max(axis=2), far.min(axis=2)
            cut = ((low < -near) & (high > near)).sum(axis=1)
            flat = ((low >= -near) & (high <= near)).sum(axis=1)  # faces lying in the plane (the face itself is one)
            front = (low >= -near).sum(axis=1) - flat
            back = (high <= near).sum(axis=1) - flat

            # 1. Faces on the outside of all the rest: off they come, all together, to be painted after the rest.
            if count <= self.WHOLE:
                outside = [int(i) for i, c, f in zip(pick.tolist(), cut.tolist(), front.tolist()) if c == 0 and f == 0 and not both[group[i][1]]]
            else:
                # (Every face is tried here, not only the ones picked: a big rounded shape, a ball of ten thousand
                # faces, is nothing but outside faces, and taken off 64 at a time it would take all day. A face is
                # on the outside when no corner of any face is in front of its plane.)
                cloud = np.unique(spots.reshape(-1, 3), axis=0)
                reach = np.empty(count)
                for a in range(0, count, 256):
                    reach[a : a + 256] = (cloud @ normals[a : a + 256].T).max(axis=0) - offsets[a : a + 256]
                outside = [i for i in np.flatnonzero(reach <= near).tolist() if not both[group[i][1]]]
            if outside:
                taken = set(outside)
                for i in outside:
                    place(node, *group[i])
                jobs.append(([g for i, g in enumerate(group) if i not in taken], node, False))
                continue

            # 2. Otherwise: the plane with the best bargain.
            price = cut - self.WORTH * np.minimum(front, back) - 0.5  # (half a face off: it also places a face)
            best = int(price.argmin())
            best_price, plane, cutter = float(price[best]), group[int(pick[best])][2], int(pick[best])
            if count > 2:
                directions = np.concatenate((_DIRECTIONS, normals[pick][:: max(1, len(pick) // 48)]))
                along = spots @ directions.T  # (faces, corners, directions)
                starts, ends = along.min(axis=1) + near, along.max(axis=1)  # (an end comes before a start at the same place)
                values = np.concatenate((starts, ends), axis=0)
                kinds = np.concatenate((np.ones(count, dtype=int), -np.ones(count, dtype=int)))
                order = np.argsort(values, axis=0, kind="stable")
                values = np.take_along_axis(values, order, axis=0)
                steps = kinds[order]
                crossing = np.cumsum(steps, axis=0)[:-1]  # how many faces a plane just past each start or end would cut
                behind_it = np.cumsum(steps < 0, axis=0)[:-1]
                ahead_of_it = count - np.cumsum(steps > 0, axis=0)[:-1]
                free = crossing - self.WORTH * np.minimum(behind_it, ahead_of_it)
                free = np.where((behind_it == 0) | (ahead_of_it == 0), np.inf, free)  # (it has to divide them at all)
                e, d = np.unravel_index(int(free.argmin()), free.shape)
                if free[e, d] < best_price:
                    direction, at = directions[d], 0.5 * float(values[e, d] + values[e + 1, d])
                    exact = spots @ direction - at
                    if (exact.min(axis=1) >= -near).any() and (exact.max(axis=1) <= near).any():
                        plane, cutter = (*direction.tolist(), at), -1
            nx, ny, nz, d = plane
            planes[node] = plane
            distances = (spots @ np.array((nx, ny, nz)) - d).tolist()
            chosen = group[cutter][0] if cutter >= 0 else None
            cutter_face = group[cutter][1] if cutter >= 0 else -1

            front_group, back_group = [], []
            for (corners, face, own), row in zip(group, distances):
                away = row[: len(corners)]
                top, bottom = max(away), min(away)
                if corners is chosen or (top <= near and bottom >= -near):
                    place(node, corners, face, own)  # it lies in this plane: it is painted here
                elif bottom >= -near:
                    front_group.append((corners, face, own))
                elif top <= near:
                    back_group.append((corners, face, own))
                else:  # the plane goes through it: saw it in two
                    self.cuts.append((cutter_face, face))
                    one, other = [], []
                    last, last_away = corners[-1], away[-1]
                    for corner, now in zip(corners, away):
                        if (now > near and last_away < -near) or (now < -near and last_away > near):
                            t = last_away / (last_away - now)
                            a, b = self.points[last], self.points[corner]
                            self.points.append([a[i] + (b[i] - a[i]) * t for i in range(3)])
                            one.append(len(self.points) - 1)
                            other.append(len(self.points) - 1)
                        if now >= -near:
                            one.append(corner)
                        if now <= near:
                            other.append(corner)
                        last, last_away = corner, now
                    if len(one) >= 3:
                        front_group.append((one, face, own))
                    if len(other) >= 3:
                        back_group.append((other, face, own))
            jobs.append((front_group, node, True))
            jobs.append((back_group, node, False))

        self.xyz = np.array(self.points) if self.points else np.zeros((0, 3))
        self._planes = np.array(planes).reshape(-1, 4)
        self._piece_planes = np.array(piece_planes).reshape(-1, 4)
        self._both = np.array(seen_both, dtype=bool)
        self._in_front, self._behind, self._here = in_front, behind, here
        self._last: tuple[bytes, list[int]] | None = None

    def __len__(self) -> int:
        return len(self.pieces)

    def far_to_near(self, eye) -> list[int]:
        """The pieces that can be seen from ``eye`` (a point in the model's own axes), furthest first."""
        if not len(self._planes):
            return []
        eye = np.asarray(eye, dtype=float)
        ahead = self._planes[:, :3] @ eye > self._planes[:, 3]  # for each plane: is the viewer in front of it?
        facing = (self._piece_planes[:, :3] @ eye > self._piece_planes[:, 3]) | self._both  # each piece: turned toward the viewer?
        key = ahead.tobytes() + facing.tobytes()
        if self._last is not None and self._last[0] == key:
            return self._last[1]  # the viewer has not crossed any plane since last time: the same order
        ahead, facing = ahead.tolist(), facing.tolist()
        in_front, behind, here = self._in_front, self._behind, self._here
        order: list[int] = []
        stack = [0]
        while stack:
            node = stack.pop()
            if node < 0:  # (a node on its way back: paint its own pieces)
                for piece in here[-node - 1]:
                    if facing[piece]:
                        order.append(piece)
                continue
            near, far = (in_front[node], behind[node]) if ahead[node] else (behind[node], in_front[node])
            if near >= 0:
                stack.append(near)
            stack.append(-node - 1)
            if far >= 0:
                stack.append(far)
        self._last = (key, order)
        return order
