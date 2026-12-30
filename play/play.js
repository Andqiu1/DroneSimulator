// The game, in a web page.
//
// The simulator itself is not rewritten here: the page loads Python (Pyodide: Python compiled to WebAssembly) and
// runs the project's own code in it: web_game.py, game.py, env/ and controllers/, fetched as they are from the
// repository. Sixty times a second the page hands Python the keys that are down, Python flies the drone for one
// tick, and hands back where everything is. This file draws that:
//
//   * the room, with the graphics card (three.js), from the same 3D model file as the Python game;
//   * the pilot's visor (compass, speed, height, the words) and the instrument panel, on two 2D canvases laid
//     over it. They are the same instruments as the window's (env/rendering.py), drawn from the same numbers.

import * as THREE from "three";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { MTLLoader } from "three/addons/loaders/MTLLoader.js";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { BUILT, FLOOR, Pace, asks, options, square, viewYaw as facing } from "./logic.js"; // (what can be checked without a browser)

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.27.8/full/";
const ROOT = new URL("../", import.meta.url); // the top of the repository, as the web server serves it

// The simulator's own files: everything `import web_game` loads. (tests/test_web.py checks this list.)
const SOURCES = [
  "web_game.py",
  "game.py",
  "race_game.py",
  "missions.py",
  "controllers/__init__.py",
  "controllers/flight_controller.py",
  "controllers/navigator.py",
  "controllers/racer.py",
  "controllers/wayfinder.py",
  "env/__init__.py",
  "env/airframe.py",
  "env/camera.py",
  "env/drone_env.py",
  "env/dynamics.py",
  "env/hurdles.py",
  "env/palette.py",
  "env/pathfinder.py",
  "env/perception_mapper.py",
  "env/race.py",
  "env/race_env.py",
  "env/rotations.py",
  "env/sensors.py",
  "env/terrain.py",
  "env/wind.py",
  "env/world.py",
];

// The layout, in the same units as the window's: 880 x 680 for the picture, 360 more for the panel.
const VIEW_W = 880, VIEW_H = 680, PANEL_W = 360, W = VIEW_W + PANEL_W, H = VIEW_H;
const FEED = { x: VIEW_W + 16, y: 27, side: 152 }; // where the camera's picture sits on the panel
const INSET = { x: VIEW_W - 250, y: 10, w: 240, h: 190 }; // the close-up of the drone, in the room view
const FOCAL = { chase: 500, fpv: 400, room: 760, inset: 440 }; // how long each view's lens is (layout units)
const FONT = 'Consolas, "DejaVu Sans Mono", Menlo, "Liberation Mono", monospace';
const SPIN = 0.03; // a rotor turning faster than this (as a share of flat out) is shown as a blur
const TRAIL = 300; // how many frames of trail are kept
const COMPASS = { 0: "N", 90: "E", 180: "S", 270: "W" };
const BOLT = [[0.10, 0.80], [-0.42, -0.10], [-0.06, -0.10], [-0.16, -0.80], [0.42, 0.12], [0.06, 0.12]];

const $ = (id) => document.getElementById(id);
const stage = $("stage"), sceneCanvas = $("scene"), hudCanvas = $("hud"), panelCanvas = $("panel");
const hud = hudCanvas.getContext("2d"), panel = panelCanvas.getContext("2d");

let C = {}; // the colours, from env/palette.py
let setup = null; // what never changes (web_game.WebGame.setup)
let room = null; // the room that is built now (web_game.WebGame.room)
let scale = 1, ratio = 1; // layout units -> CSS pixels, and CSS pixels -> the screen's own
let py = null; // the Python side: the game's methods
let measured = ""; // what ?bench=1 found
let failed = false;

// ---------------------------------------------------------------------------------------------- small helpers
const css = (c, k = 1) => `rgb(${Math.round(k * c[0])},${Math.round(k * c[1])},${Math.round(k * c[2])})`;
const colour = (c, k = 1) => new THREE.Color().setRGB((k * c[0]) / 255, (k * c[1]) / 255, (k * c[2]) / 255, THREE.SRGBColorSpace);
const degrees = (radians) => (radians * 180) / Math.PI;
const wrapDegrees = (angle) => ((((angle + 180) % 360) + 360) % 360) - 180;
const clamp = (x, low, high) => Math.max(low, Math.min(high, x));

/** A number as Python's format would write it: fixed places, an optional sign, padded to a width. */
function fmt(value, places, width = 0, sign = false, zero = false) {
  let text = Math.abs(value).toFixed(places);
  const minus = value < 0 && Number(text) !== 0;
  if (zero) text = text.padStart(width - (minus || sign ? 1 : 0), "0");
  text = (minus ? "-" : sign ? "+" : "") + text;
  return text.padStart(width, " ");
}

function bytes(base64) {
  const text = atob(base64), out = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) out[i] = text.charCodeAt(i);
  return out;
}

// ---------------------------------------------------------------------------------------------- loading
function step(name) {
  let before = true;
  for (const item of $("steps").children) {
    if (item.dataset.step === name) before = false;
    item.className = item.dataset.step === name ? "doing" : before ? "done" : "";
  }
}

function problem(error) {
  failed = true;
  console.error(error);
  const lines = String(error && error.message ? error.message : error).trim().split("\n");
  // Python's complaint ends with the line that says what was wrong ("room must be one of ..."); the lines
  // before it say where in the code, which is for the console.
  const text = lines[0].startsWith("Traceback")
    ? lines[lines.length - 1].replace(/^ValueError: /, "")
    : lines.slice(-6).join("\n");
  $("problem").hidden = false;
  $("problem").textContent = "Something went wrong:\n" + text;
  $("loading").hidden = false;
  $("loading").style.display = "";
  $("start").hidden = true;
}

async function fetchText(url) {
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) throw new Error(`could not load ${url} (${response.status})`);
  return response.text();
}

/** ?bench=1 in the address: how long this computer takes to fly one tick, measured over 300 of them, nothing drawn. */
function measure() {
  for (let i = 0; i < 60; i++) py.frame(1);
  const began = performance.now(), ticks = 300;
  for (let i = 0; i < ticks; i++) py.frame(1);
  const each = (performance.now() - began) / ticks;
  measured = ` · measured: ${each.toFixed(1)} ms a tick (${Math.round(1000 / each)} a second; the game needs 60)`;
  $("speed").textContent = measured.slice(3);
}

async function boot() {
  if (!renderer) {
    throw new Error(
      "this browser could not start WebGL, which draws the room. 3D graphics may be switched off in its settings, " +
      "or the browser or the graphics driver may be too old.\n(" + String(noGraphics && noGraphics.message || noGraphics) + ")",
    );
  }
  const wanted = options(location.search); // (a mistake in the address is said before anything is fetched)
  fit();
  step("python");
  const sources = Promise.all(SOURCES.map((path) => fetchText(new URL(path, ROOT))));
  const shim = fetchText(new URL("gymnasium.py", import.meta.url));
  const model = loadModel();
  sources.catch(() => {}); shim.catch(() => {}); model.catch(() => {}); // (reported when they are awaited, below)
  const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
  const pyodide = await loadPyodide({ indexURL: PYODIDE });
  step("numpy");
  await pyodide.loadPackage("numpy");
  step("sources");
  const texts = await sources;
  pyodide.FS.mkdirTree("/sim/env");
  pyodide.FS.mkdirTree("/sim/controllers");
  SOURCES.forEach((path, i) => pyodide.FS.writeFile("/sim/" + path, texts[i]));
  pyodide.FS.writeFile("/sim/gymnasium.py", await shim);
  step("model");
  const loaded = await model;
  step("start");
  await new Promise((done) => setTimeout(done, 0)); // (let the page show the step before Python takes over)
  pyodide.runPython('import sys\nsys.path.insert(0, "/sim")\nimport web_game');
  const game = pyodide.pyimport("web_game").WebGame.callKwargs(wanted);
  py = {
    frame: game.frame, key: game.key, mouse: game.mouse, pointer: game.pointer, drag: game.drag,
    letGo: game.let_go, room: game.room, demo: game.demo,
  };
  setup = JSON.parse(game.setup());
  C = setup.colours;
  if (asks(location.search, "bench")) measure();
  buildScene(loaded);
  listen();
  step("flying"); // (every step done)
  $("loading").style.display = "none";
  $("start").hidden = py.demo;
  pace = new Pace(setup.tick, performance.now());
  requestAnimationFrame(loop);
}

// ---------------------------------------------------------------------------------------------- the scene
THREE.Object3D.DEFAULT_UP.set(0, 0, 1); // the simulator's axes: x east, y north, z up
let renderer = null, noGraphics = null;
try {
  renderer = new THREE.WebGLRenderer({ canvas: sceneCanvas, antialias: true, powerPreference: "high-performance" });
  renderer.autoClear = false;
} catch (error) {
  noGraphics = error; // (boot() says so, where the page's problems are shown)
}
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, VIEW_W / VIEW_H, 0.04, 200);
const lensCamera = new THREE.PerspectiveCamera(100, 1, 0.03, 200);
const insetCamera = new THREE.PerspectiveCamera(25, INSET.w / INSET.h, 0.05, 20);
// Who sees what. 0: the room and what stands in it. 1: the drone and what goes with it (not seen in first
// person: you are inside it). 2: the drone alone, for the close-up.
lensCamera.layers.set(0);
insetCamera.layers.set(2);

const drone = new THREE.Group(); // at the drone's centre of mass, turned as the drone is turned
const rotors = []; // {still, blur, pivot, shaft, radius}
let roomGroup = null, padGroup = null, walls = [];
let movers = []; // the boxes that move: [which box of the room, its solid, its shadow on the floor]
let shadows = [], dropLine = null, beacon = null, pathLine = null, trailLine = null, frustum = null, corners = [];
const parcels = []; // what is slung under the drone
let gateGroup = null, arrows = []; // a race's lit gates, and the arrowheads sliding through them
let lineMaterials = [];
let padsKey = "", pathKey = "", gatesKey = "", trailId = -1;
const trail = [];
let viewYaw = 0, azimuth = (-22 * Math.PI) / 180, elevation = (27 * Math.PI) / 180;

async function loadModel() {
  const materials = await new MTLLoader().setPath(new URL("assets/", ROOT).href).loadAsync("quadcopter.mtl");
  materials.preload();
  return new OBJLoader().setMaterials(materials).loadAsync(new URL("assets/quadcopter.obj", ROOT).href);
}

function dispose(group) {
  if (!group) return;
  group.traverse((thing) => {
    if (thing.geometry) thing.geometry.dispose();
    for (const material of [].concat(thing.material || [])) material.dispose();
  });
  group.removeFromParent();
}

/** The same colour at every corner of each thing in a list, for a geometry whose things are not all one colour. */
function painted(geometry, shades, corners) {
  const values = new Float32Array(3 * corners * shades.length);
  shades.forEach((shade, i) => {
    for (let k = 0; k < corners; k++) shade.toArray(values, 3 * (i * corners + k));
  });
  geometry.setAttribute("color", new THREE.BufferAttribute(values, 3));
  return geometry;
}

function quads(list) {
  // list: [a, b, c, d] corners, anticlockwise as seen from the side that is to be seen
  const positions = [], normals = [];
  const ab = new THREE.Vector3(), ac = new THREE.Vector3(), n = new THREE.Vector3();
  for (const [a, b, c, d] of list) {
    ab.set(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    ac.set(c[0] - a[0], c[1] - a[1], c[2] - a[2]);
    n.crossVectors(ab, ac).normalize();
    for (const corner of [a, b, c, a, c, d]) {
      positions.push(corner[0], corner[1], corner[2]);
      normals.push(n.x, n.y, n.z);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  return geometry;
}

function segments(list, shade, layer = 0) {
  // list: [a, b] pairs of points
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(list.flat(2), 3));
  const lines = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: shade }));
  lines.layers.set(layer);
  return lines;
}

function flat(geometry, shade) {
  return new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color: shade }));
}

function fatLine(shade, width) {
  const material = new LineMaterial({ color: shade, linewidth: width, worldUnits: false });
  lineMaterials.push(material);
  const line = new Line2(new LineGeometry(), material);
  line.layers.set(1);
  line.frustumCulled = false;
  line.visible = false;
  return line;
}

function buildScene(model) {
  // Light: a main light from above and to one side, a weaker one from the other side, and light from the sky.
  // (Multiplied by pi because three.js measures light in physical units: 1 here is "as bright as the colour".)
  const key = new THREE.DirectionalLight(0xffffff, 0.55 * Math.PI);
  key.position.set(0.30, -0.45, 0.84);
  const fill = new THREE.DirectionalLight(0xffffff, 0.2 * Math.PI);
  fill.position.set(-0.62, 0.52, 0.26);
  const sky = new THREE.HemisphereLight(0xffffff, 0x202020, 0.22 * Math.PI);
  sky.position.set(0, 0, 1);
  for (const light of [new THREE.AmbientLight(0xffffff, 0.3 * Math.PI), key, fill, sky]) {
    light.layers.enableAll();
    scene.add(light);
  }

  // The drone: the model file, with its middle moved to the centre of mass (the point the drone turns about).
  const centre = new THREE.Vector3(...setup.centre);
  model.position.copy(centre).negate();
  drone.add(model);
  const numbered = {};
  for (const part of [...model.children]) {
    for (const material of [].concat(part.material)) {
      material.side = THREE.DoubleSide;
      if (material.opacity < 1) { material.transparent = true; material.depthWrite = false; }
    }
    const match = /^(propeller|propeller_blur)_(\d+)$/.exec(part.name);
    if (match) (numbered[match[2]] ||= {})[match[1]] = part;
  }
  for (const number of Object.keys(numbered).sort((a, b) => a - b)) {
    const still = numbered[number].propeller || numbered[number].propeller_blur;
    const blur = numbered[number].propeller_blur || numbered[number].propeller;
    // A propeller is the same all the way round, so its middle is its shaft.
    const spots = still.geometry.getAttribute("position"), shaft = new THREE.Vector3(), spot = new THREE.Vector3();
    for (let i = 0; i < spots.count; i++) shaft.add(spot.fromBufferAttribute(spots, i));
    shaft.divideScalar(spots.count);
    let radius = 0;
    for (const part of new Set([still, blur])) {
      const points = part.geometry.getAttribute("position");
      for (let i = 0; i < points.count; i++) {
        spot.fromBufferAttribute(points, i);
        radius = Math.max(radius, Math.hypot(spot.x - shaft.x, spot.y - shaft.y));
      }
    }
    const pivot = new THREE.Group(); // turns about the shaft
    pivot.position.copy(shaft);
    model.add(pivot);
    for (const part of new Set([still, blur])) {
      pivot.add(part);
      part.position.copy(shaft).negate();
    }
    rotors.push({ still, blur, pivot, shaft: shaft.clone().sub(centre), radius });
  }
  // The parcels a mission puts on board, slung under the body: as many are shown as there are.
  const [long, wide, top, low] = C.PARCEL;
  for (let k = 0; k < 3; k++) {
    const parcel = new THREE.Mesh(new THREE.BoxGeometry(long, wide, top - low), new THREE.MeshLambertMaterial({ color: colour(setup.crate) }));
    parcel.add(new THREE.LineSegments(new THREE.EdgesGeometry(parcel.geometry), new THREE.LineBasicMaterial({ color: colour([90, 62, 34]) })));
    parcel.position.z = (top + low) / 2;
    parcel.visible = false;
    parcels.push(parcel);
    drone.add(parcel);
  }
  drone.traverse((thing) => { thing.layers.set(1); thing.layers.enable(2); });
  scene.add(drone);

  // What goes with the drone: its shadow (straight down, on whatever is under it), the line down to the floor.
  const disc = new THREE.CircleGeometry(1, 20);
  for (let i = 0; i <= rotors.length; i++) {
    const shadow = flat(disc, colour(C.SHADOW));
    shadow.layers.set(1);
    shadows.push(shadow);
    scene.add(shadow);
  }
  dropLine = segments([[[0, 0, 0], [0, 0, 1]]], colour([70, 84, 110]), 1);
  dropLine.frustumCulled = false;
  scene.add(dropLine);
  pathLine = fatLine(colour(C.PATH), 1.5);
  trailLine = fatLine(colour(C.TRAIL), 1.5);
  scene.add(pathLine, trailLine);
  const ball = new THREE.SphereGeometry(0.04, 10, 8), yellow = new THREE.MeshBasicMaterial({ color: colour(C.PATH) });
  for (let i = 0; i < 48; i++) {
    const corner = new THREE.Mesh(ball, yellow);
    corner.layers.set(1);
    corner.visible = false;
    corners.push(corner);
    scene.add(corner);
  }
  frustum = segments(Array.from({ length: 8 }, () => [[0, 0, 0], [0, 0, 0]]), colour([250, 220, 90]), 1);
  frustum.frustumCulled = false;
  frustum.visible = false;
  scene.add(frustum);

  // The beacon over the pad to land on: a column of light with rings sliding down it.
  beacon = new THREE.Group();
  const column = flat(new THREE.CylinderGeometry(0.008, 0.008, 1, 6), colour([40, 150, 70]));
  column.rotation.x = Math.PI / 2; // (a cylinder is made standing along y: stand it along z)
  beacon.add(column);
  for (let k = 0; k < 3; k++) beacon.add(flat(new THREE.TorusGeometry(1, 0.035, 6, 40), colour(C.TARGET)));
  scene.add(beacon);
}

function buildRoom() {
  dispose(roomGroup);
  roomGroup = new THREE.Group();
  walls = [];
  const [w, d, h] = room.size;
  const S = room.scene; // the room's own colours go with the kind of place it is
  const lift = 0.004;

  // The floor and the ceiling, each with a one-metre grid; the four walls. Each is only shown to a viewer on
  // the room's side of it: from outside, the near walls would hide everything.
  const surface = (corner4, shade, lines, lineShade, seen) => {
    const group = new THREE.Group();
    group.add(flat(quads([corner4]), colour(shade)));
    group.add(segments(lines, colour(lineShade)));
    roomGroup.add(group);
    walls.push({ group, seen });
  };
  const grid = (z) => {
    const lines = [];
    for (let x = 0; x <= Math.floor(w); x++) lines.push([[x, 0, z], [x, d, z]]);
    for (let y = 0; y <= Math.floor(d); y++) lines.push([[0, y, z], [w, y, z]]);
    return lines;
  };
  surface([[0, 0, 0], [w, 0, 0], [w, d, 0], [0, d, 0]], S.FLOOR, grid(0.002), S.GRID, (eye) => eye.z > 0);
  surface([[0, 0, h], [0, d, h], [w, d, h], [w, 0, h]], S.CEILING, grid(h - 0.002), S.GRID, (eye) => eye.z < h);
  const wall = (a, b, inward, shade, seen) => {
    const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const at = (t, z) => [a[0] + (b[0] - a[0]) * t + inward[0] * lift, a[1] + (b[1] - a[1]) * t + inward[1] * lift, z];
    const lines = [];
    for (let i = 1; i < Math.floor(length); i++) lines.push([at(i / length, 0), at(i / length, h)]);
    for (let z = 1; z < Math.floor(h); z++) lines.push([at(0, z), at(1, z)]);
    const group = new THREE.Group();
    const face = flat(quads([[[a[0], a[1], 0], [b[0], b[1], 0], [b[0], b[1], h], [a[0], a[1], h]]]), colour(shade));
    face.material.side = THREE.DoubleSide;
    group.add(face, segments(lines, colour(S.WALL_GRID)), segments([[at(0, lift), at(1, lift)]], colour(C.EDGE)));
    roomGroup.add(group);
    walls.push({ group, seen });
  };
  wall([0, 0], [w, 0], [0, 1], S.WALL_NS, (eye) => eye.y > 0);
  wall([0, d], [w, d], [0, -1], S.WALL_NS, (eye) => eye.y < d);
  wall([0, 0], [0, d], [1, 0], S.WALL_EW, (eye) => eye.x > 0);
  wall([w, 0], [w, d], [-1, 0], S.WALL_EW, (eye) => eye.x < w);
  const frame = [[[0, 0, h], [w, 0, h]], [[w, 0, h], [w, d, h]], [[w, d, h], [0, d, h]], [[0, d, h], [0, 0, h]]];
  for (const [x, y] of [[0, 0], [w, 0], [w, d], [0, d]]) frame.push([[x, y, 0], [x, y, h]]);
  roomGroup.add(segments(frame, colour(C.EDGE)));

  // The boxes: one solid for all of them, lit, each in its own colours, with their edges drawn in.
  // (One that moves is a solid of its own, made with its low corner at (0, 0, 0): moveBoxes puts it where it is.)
  let faces = [], edges = [], shade = [], faceShades = [], edgeShades = [];
  const solid = (into) => {
    if (!faces.length) return;
    into.add(new THREE.Mesh(painted(quads(faces), faceShades, 6), new THREE.MeshLambertMaterial({ vertexColors: true })));
    const lines = segments(edges, 0xffffff);
    painted(lines.geometry, edgeShades, 2);
    lines.material.vertexColors = true;
    into.add(lines);
    faces = [], edges = [], faceShades = [], edgeShades = [];
  };
  const add = (i, x0, y0, z0, x1, y1, z1) => {
    const sides = room.paints[i].slice(0, 3), top = room.paints[i].slice(3);
    faceShades.push(...Array(5).fill(colour(sides)), colour(top)); // (in the order of the faces below: the top is the last)
    edgeShades.push(...Array(12).fill(colour(sides, 0.42)));
    faces.push(
      [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]], [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
      [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]],
      [[x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]], [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
    );
    for (const z of [z0, z1]) {
      edges.push([[x0, y0, z], [x1, y0, z]], [[x1, y0, z], [x1, y1, z]], [[x1, y1, z], [x0, y1, z]], [[x0, y1, z], [x0, y0, z]]);
    }
    for (const [x, y] of [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) edges.push([[x, y, z0], [x, y, z1]]);
  };
  const moving = new Set(room.movers);
  for (const [i, [x0, y0, z0, x1, y1, z1]] of room.boxes.entries()) {
    if (moving.has(i)) continue;
    add(i, x0, y0, z0, x1, y1, z1);
    // Shadows straight down onto the floor make heights readable (only of what hangs or stands above the floor).
    if (z0 > 0) shade.push([[x0, y0, lift], [x1, y0, lift], [x1, y1, lift], [x0, y1, lift]]);
  }
  solid(roomGroup);
  movers = room.movers.map((i) => {
    const [x0, y0, z0, x1, y1, z1] = room.boxes[i], block = new THREE.Group(), w = x1 - x0, d = y1 - y0;
    add(i, 0, 0, 0, w, d, z1 - z0);
    solid(block);
    const shadow = flat(quads([[[0, 0, lift], [w, 0, lift], [w, d, lift], [0, d, lift]]]), colour(C.SHADOW));
    roomGroup.add(block, shadow);
    return [i, block, shadow];
  });
  if (shade.length) roomGroup.add(flat(quads(shade), colour(C.SHADOW)));
  scene.add(roomGroup);

  // Far things fade a little towards the haze, so that distance can be read.
  const far = Math.hypot(w, d, h);
  scene.fog = new THREE.Fog(colour(S.HAZE), 2, 2 + (far - 2) / 0.3);
  trail.length = 0;
}

/** Put the boxes that move where they are now (on the map on the panel too, which is drawn from room.boxes). */
function moveBoxes(state) {
  state.movers.forEach(([i, x, y, z], k) => {
    const [, block, shadow] = movers[k], box = room.boxes[i];
    block.position.set(x, y, z);
    shadow.position.set(x, y, 0);
    room.boxes[i] = [x, y, z, x + box[3] - box[0], y + box[4] - box[1], z + box[5] - box[2]];
  });
}

function buildPads(state) {
  dispose(padGroup);
  padGroup = new THREE.Group();
  const ring = (radius, shade, x, y, z) => {
    const mesh = flat(new THREE.RingGeometry(radius - 0.012, radius + 0.012, 48), colour(shade));
    mesh.position.set(x, y, z);
    padGroup.add(mesh);
  };
  for (const [x, y, radius, shade, height] of state.pads) {
    const fill = flat(new THREE.CircleGeometry(radius, 48), colour(shade, 0.28));
    fill.position.set(x, y, height + 0.007);
    padGroup.add(fill);
    ring(radius, shade, x, y, height + 0.009);
    ring(0.55 * radius, shade, x, y, height + 0.009);
  }
  if (state.charger) {
    const [x, y, radius] = state.charger;
    const fill = flat(new THREE.CircleGeometry(radius, 48), colour(C.CHARGER, 0.28));
    fill.position.set(x, y, 0.007);
    padGroup.add(fill);
    ring(radius, C.CHARGER, x, y, 0.009);
    const bolt = new THREE.Shape(BOLT.map(([bx, by]) => new THREE.Vector2(0.8 * radius * bx, 0.8 * radius * by)));
    const mark = flat(new THREE.ShapeGeometry(bolt), colour(C.CHARGER));
    mark.position.set(x, y, 0.010);
    padGroup.add(mark);
  }
  scene.add(padGroup);
}

/** A race's gates to fly through next, lit up: a sheet of light across each opening with a bright rim, and
 *  arrowheads the way it is flown through. `gates`: [x, y, z, way through, width, height, colour] each. */
function buildGates(gates) {
  dispose(gateGroup);
  lineMaterials = lineMaterials.filter((material) => !material.gate);
  gateGroup = new THREE.Group();
  arrows = [];
  for (const [x, y, z, way, width, height, shade] of gates) {
    const left = [[0, 1], [-1, 0], [0, -1], [1, 0]][way], ahead = [left[1], -left[0]];
    const half = width / 2 - 0.06, tall = height / 2 - 0.06;
    const rim = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([s, t]) => [x + s * half * left[0], y + s * half * left[1], z + t * tall]);
    const sheet = new THREE.Mesh(quads([rim]), new THREE.MeshBasicMaterial({
      color: colour(shade), transparent: true, opacity: 0.18, side: THREE.DoubleSide, depthWrite: false,
    }));
    const edge = fatLine(colour(shade), 3);
    edge.material.gate = true; // (thrown away with the gate: see above)
    edge.geometry = new LineGeometry().setPositions([...rim, rim[0]].flat());
    edge.layers.set(0);
    edge.visible = true;
    gateGroup.add(sheet, edge);
    const size = 0.18 * Math.min(width, height);
    for (const k of [-1, 0]) {
      const tip = [size * ahead[0], size * ahead[1], 0];
      const head = segments([-1, 1].map((s) => [[s * size * left[0], s * size * left[1], 0], tip]), colour(shade));
      gateGroup.add(head);
      arrows.push({ head, at: [x, y, z], ahead, size, k });
    }
  }
  scene.add(gateGroup);
}

const _m = new THREE.Matrix4(), _v = new THREE.Vector3(), _nose = new THREE.Vector3(), _up = new THREE.Vector3();

function place(state) {
  const [x, y, z] = state.position, [qw, qx, qy, qz] = state.quat;
  drone.position.set(x, y, z);
  drone.quaternion.set(qx, qy, qz, qw);
  parcels.forEach((parcel, k) => {
    parcel.visible = k < state.parcels;
    parcel.position.x = (k - 0.5 * (state.parcels - 1)) * (C.PARCEL[0] + 0.012);
  });
  drone.updateMatrixWorld(true);

  // The propellers: one that is spinning is swapped for its blur, which (as under a strobe light) seems to
  // creep round far slower than the propeller really turns.
  rotors.forEach((rotor, k) => {
    const speed = state.rotors[k] || 0, spinning = speed >= SPIN;
    rotor.still.visible = !spinning || rotor.still === rotor.blur;
    rotor.blur.visible = spinning || rotor.still === rotor.blur;
    rotor.pivot.rotation.z = spinning ? (1.7 + 2.6 * speed) * state.time * (k % 2 ? 1 : -1) + k : 0;
  });

  // Its shadow, straight below it: one disc under the body and one under each propeller.
  const nearest = Math.min(...rotors.map((rotor) => Math.hypot(rotor.shaft.x, rotor.shaft.y)), 0.16);
  const ground = state.ground + 0.012;
  shadows[0].position.set(x, y, ground);
  shadows[0].scale.setScalar(0.5 * nearest);
  rotors.forEach((rotor, k) => {
    _v.copy(rotor.shaft).applyQuaternion(drone.quaternion);
    shadows[k + 1].position.set(x + _v.x, y + _v.y, ground);
    shadows[k + 1].scale.setScalar(rotor.radius);
  });
  const line = dropLine.geometry.getAttribute("position");
  line.setXYZ(0, x, y, state.ground);
  line.setXYZ(1, x, y, z);
  line.needsUpdate = true;

  // The beacon stands on the pad to land on, which may be up on a roof, and has its colour: green, or blue where a
  // parcel is waiting. (A race has none: its gates are lit.)
  beacon.visible = Boolean(state.beacon);
  if (state.beacon) {
    const [px, py_, foot] = state.beacon, top = Math.min(2.4, room.size[2] - foot);
    beacon.position.set(px, py_, foot);
    beacon.children[0].position.z = top / 2;
    beacon.children[0].scale.y = top;
    const under = state.pads.find((pad) => pad[0] === px && pad[1] === py_), shade = under ? under[3] : C.TARGET;
    beacon.children[0].material.color.copy(colour(shade, 0.6));
    for (const ring of beacon.children.slice(1)) ring.material.color.copy(colour(shade));
    const slide = (state.time * 0.6) % 0.8;
    for (let k = 0; k < 3; k++) {
      const ring = beacon.children[k + 1], height = top - slide - 0.8 * k;
      ring.visible = height > 0.05;
      ring.position.z = height;
      ring.scale.setScalar(0.12 + 0.1 * height);
      ring.scale.z = 0.12; // (a thin ring, whatever its size)
    }
  }
  // The arrowheads slide through the lit gates, the way to fly.
  const through = (state.time * 1.5) % 1;
  for (const { head, at, ahead, size, k } of arrows) {
    const deep = (through + k) * 1.5 * size;
    head.position.set(at[0] + deep * ahead[0], at[1] + deep * ahead[1], at[2]);
  }

  // The planned path (yellow) and where the drone has been (blue).
  const key = JSON.stringify(state.path);
  if (key !== pathKey) {
    pathKey = key;
    pathLine.visible = state.path.length > 1;
    if (pathLine.visible) {
      pathLine.geometry.dispose();
      pathLine.geometry = new LineGeometry().setPositions(state.path.flat());
    }
    const dotted = state.path.length <= corners.length; // (a long line, such as a racing line, has no corners to mark)
    corners.forEach((corner, i) => {
      corner.visible = pathLine.visible && dotted && i + 1 < state.path.length;
      if (corner.visible) corner.position.set(...state.path[i + 1]);
    });
  }
  if (state.trail !== trailId) {
    trailId = state.trail;
    trail.length = 0;
  }
  trail.push(x, y, z);
  if (trail.length > 3 * TRAIL) trail.splice(0, trail.length - 3 * TRAIL);
  trailLine.visible = trail.length >= 6;
  if (trailLine.visible && state.frame % 2 === 0) {
    trailLine.geometry.dispose();
    trailLine.geometry = new LineGeometry().setPositions(trail);
  }

  // What the camera can see (C): lines from the lens to the corners of its picture.
  frustum.visible = Boolean(state.frustum);
  if (state.frustum) {
    const spots = frustum.geometry.getAttribute("position"), hits = state.frustum;
    for (let i = 0; i < 4; i++) {
      spots.setXYZ(2 * i, ...state.lens);
      spots.setXYZ(2 * i + 1, ...hits[i]);
      spots.setXYZ(8 + 2 * i, ...hits[i]);
      spots.setXYZ(9 + 2 * i, ...hits[(i + 1) % 4]);
    }
    spots.needsUpdate = true;
  }
}

function aim(state) {
  const [x, y, z] = state.position;
  _m.makeRotationFromQuaternion(drone.quaternion);
  _nose.setFromMatrixColumn(_m, 0);
  _up.setFromMatrixColumn(_m, 2);
  const view = state.view;
  camera.fov = 2 * degrees(Math.atan(VIEW_H / 2 / FOCAL[view]));
  camera.near = view === "room" ? 2 : 0.04;
  camera.up.set(0, 0, 1);
  if (view === "fpv") {
    // First person: the eye is at the camera lens and looks along the drone's nose, so the picture leans and
    // pitches with the drone. Flown the FPV way it looks up from the nose a little, as a racing drone's camera
    // does: flying fast the nose is down, and the eye is then on where the drone is going.
    const c = Math.cos(state.look_up || 0), s = Math.sin(state.look_up || 0);
    const look = [c * _nose.x + s * _up.x, c * _nose.y + s * _up.y, c * _nose.z + s * _up.z];
    camera.position.set(...state.lens);
    camera.up.set(c * _up.x - s * _nose.x, c * _up.y - s * _nose.y, c * _up.z - s * _nose.z);
    camera.lookAt(state.lens[0] + look[0], state.lens[1] + look[1], state.lens[2] + look[2]);
    camera.layers.set(0);
  } else if (view === "chase") {
    // Third person: the viewer is bolted to the drone, always the same distance behind its tail and above it,
    // and turns exactly as the drone turns. (It does not lean when the drone leans: the room stays level.)
    // (Through a flip it does not swing round with the nose: logic.js says which way it faces.)
    viewYaw = facing(viewYaw, [_nose.x, _nose.y, _nose.z], [_up.x, _up.y, _up.z]);
    const c = Math.cos(viewYaw), s = Math.sin(viewYaw);
    camera.position.set(x - 1.6 * c, y - 1.6 * s, z + 0.75);
    camera.lookAt(x + 0.6 * c, y + 0.6 * s, z);
    camera.layers.set(0);
    camera.layers.enable(1);
  } else {
    // The room view: stand outside and look in, far enough back to see the whole room.
    const [w, d, h] = room.size, ce = Math.cos(elevation);
    const back = 12 * Math.max(w / 8, d / 6, h / 4);
    camera.position.set(w / 2 + back * ce * Math.sin(azimuth), d / 2 - back * ce * Math.cos(azimuth), 0.3 * h + back * Math.sin(elevation));
    camera.lookAt(w / 2, d / 2, 0.3 * h);
    camera.layers.set(0);
    camera.layers.enable(1);
    // The close-up: the drone, seen from the same direction, from one and a quarter metres away.
    camera.getWorldDirection(_v);
    insetCamera.fov = 2 * degrees(Math.atan(INSET.h / 2 / FOCAL.inset));
    insetCamera.position.set(x - 1.25 * _v.x, y - 1.25 * _v.y, z - 1.25 * _v.z);
    insetCamera.lookAt(x, y, z);
    insetCamera.updateProjectionMatrix();
  }
  camera.updateProjectionMatrix();

  // The drone's own camera: at the lens, tilted down as the real one is.
  lensCamera.fov = setup.camera_fov;
  lensCamera.position.set(...state.lens);
  lensCamera.up.set(-state.lens_down[0], -state.lens_down[1], -state.lens_down[2]);
  lensCamera.lookAt(state.lens[0] + state.looking[0], state.lens[1] + state.looking[1], state.lens[2] + state.looking[2]);
  lensCamera.updateProjectionMatrix();
}

function shoot(eye, rect, background) {
  for (const wall of walls) wall.group.visible = wall.seen(eye.position);
  const left = rect.x * scale, bottom = (H - rect.y - rect.h) * scale, wide = rect.w * scale, tall = rect.h * scale;
  renderer.setViewport(left, bottom, wide, tall);
  renderer.setScissor(left, bottom, wide, tall);
  renderer.setClearColor(background, 1);
  renderer.clear();
  for (const material of lineMaterials) material.resolution.set(wide * ratio, tall * ratio);
  renderer.render(scene, eye);
}

function paint(state) {
  place(state);
  aim(state);
  renderer.setScissorTest(true);
  shoot(camera, { x: 0, y: 0, w: VIEW_W, h: VIEW_H }, colour(C.BACKGROUND));
  if (state.view === "room") {
    const fog = scene.fog;
    scene.fog = null;
    shoot(insetCamera, INSET, colour([18, 23, 35]));
    scene.fog = fog;
  }
  if (state.sharp) shoot(lensCamera, { x: FEED.x, y: FEED.y, w: FEED.side, h: FEED.side }, colour(C.BACKGROUND));
}

// ---------------------------------------------------------------------------------------------- the visor
function words(ctx, text, x, y, shade, size, bold = false, align = "left") {
  ctx.font = `${bold ? "bold " : ""}${size}px ${FONT}`;
  ctx.fillStyle = shade;
  ctx.textAlign = align;
  ctx.textBaseline = "top";
  ctx.fillText(text, x, y);
}

function stroke(ctx, shade, a, b, width = 1) {
  ctx.strokeStyle = shade;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(a[0], a[1]);
  ctx.lineTo(b[0], b[1]);
  ctx.stroke();
}

function dot(ctx, shade, centre, radius, rim = 0) {
  ctx.beginPath();
  ctx.arc(centre[0], centre[1], Math.max(0.5, radius - rim / 2), 0, 2 * Math.PI);
  if (rim) {
    ctx.strokeStyle = shade;
    ctx.lineWidth = rim;
    ctx.stroke();
  } else {
    ctx.fillStyle = shade;
    ctx.fill();
  }
}

function shape(ctx, shade, spots) {
  ctx.fillStyle = shade;
  ctx.beginPath();
  spots.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
  ctx.fill();
}

function hudBox(x, y, name, value, unit) {
  words(hud, name, x, y - 34, css(C.HUD), 13, false, "center");
  hud.fillStyle = "rgb(10,16,22)";
  hud.fillRect(x - 38, y - 15, 76, 30);
  hud.strokeStyle = css(C.HUD);
  hud.lineWidth = 1;
  hud.strokeRect(x - 37.5, y - 14.5, 75, 29);
  words(hud, value, x, y - 9, css(C.TEXT), 19, true, "center");
  words(hud, unit, x + 38 + 5, y - 6, css(C.HUD), 13);
}

function drawVisor(state) {
  const p = state.panel, [roll, pitch, yaw] = p.euler;
  const TEXT = css(C.TEXT), HUD = css(C.HUD), cx = VIEW_W / 2;
  hud.clearRect(0, 0, VIEW_W, VIEW_H);

  if (state.view === "room") {
    hud.strokeStyle = css(C.FRAME);
    hud.lineWidth = 1;
    hud.strokeRect(INSET.x + 0.5, INSET.y + 0.5, INSET.w - 1, INSET.h - 1);
    words(hud, "close-up", INSET.x + 8, INSET.y + 6, css(C.DIM), 13);
  } else {
    // Compass strip. Yaw is measured anticlockwise from east; a compass heading clockwise from north.
    const heading = (((90 - degrees(yaw)) % 360) + 360) % 360, perDegree = 2.6, half = 62, top = 14;
    stroke(hud, HUD, [cx - half * perDegree, top + 22.5], [cx + half * perDegree, top + 22.5]);
    for (let mark = 0; mark < 360; mark += 15) {
      const offset = wrapDegrees(mark - heading);
      if (Math.abs(offset) > half) continue;
      const x = cx + offset * perDegree, tall = mark % 45 === 0;
      stroke(hud, HUD, [x, top + (tall ? 12 : 17)], [x, top + 22]);
      if (tall) words(hud, COMPASS[mark] || String(mark).padStart(3, "0"), x, top - 4, HUD, 13, false, "center");
    }
    shape(hud, TEXT, [[cx, top + 24], [cx - 6, top + 34], [cx + 6, top + 34]]);
    words(hud, fmt(heading, 0, 3, false, true), cx, top + 36, TEXT, 15, false, "center");
    // Which way the pad is (in a race: the next gate), as a green marker sliding along the compass.
    const way = p.to_pad;
    if (Math.hypot(way[0], way[1]) > 0.3 && state.signal === null) { // (somebody is lost: nothing to point at)
      const bearing = (((90 - degrees(Math.atan2(way[1], way[0]))) % 360) + 360) % 360;
      const x = cx + clamp(wrapDegrees(bearing - heading), -half, half) * perDegree;
      shape(hud, css(C.TARGET), [[x, top + 22], [x - 7, top + 8], [x + 7, top + 8]]);
    }
    // Speed on the left, height and climb rate on the right.
    const speed = Math.hypot(...p.velocity), mid = VIEW_H / 2;
    hudBox(150, mid, "SPEED", fmt(speed, 1, 4), "m/s");
    hudBox(VIEW_W - 150, mid, "HEIGHT", fmt(p.height, 2, 4), "m");
    words(hud, `climb ${fmt(p.velocity[2], 1, 4, true)} m/s`, VIEW_W - 150, mid + 34, HUD, 15, false, "center");
    if (state.view === "fpv") {
      // First person only: a fixed sight in the middle, and a line where the attitude sensor thinks the horizon is.
      const cy = VIEW_H / 2;
      stroke(hud, HUD, [cx - 28, cy], [cx - 9, cy], 2);
      stroke(hud, HUD, [cx + 9, cy], [cx + 28, cy], 2);
      dot(hud, HUD, [cx, cy], 2);
      const along = [Math.cos(roll), -Math.sin(roll)], down = [Math.sin(roll), Math.cos(roll)];
      const shift = clamp(-Math.tan(pitch) * FOCAL.fpv, -300, 300); // nose down: the horizon climbs
      const mx = cx + down[0] * shift, my = cy + down[1] * shift;
      for (const sign of [-1, 1]) {
        stroke(hud, HUD, [mx + sign * 70 * along[0], my + sign * 70 * along[1]], [mx + sign * 200 * along[0], my + sign * 200 * along[1]]);
      }
    }
  }

  state.hud.forEach((line, i) => words(hud, line, 12, 10 + 19 * i, TEXT, 15));
  const top = state.view === "room" ? 210 : 10; // in the room view the close-up sits in this corner
  state.status.forEach((line, i) => words(hud, line, VIEW_W - 14, top + 24 * i, TEXT, 19, true, "right"));
  const last = state.footer.length - 1;
  // A dark strip behind the list of keys: it is often in front of a brightly lit box, and could not be read.
  hud.font = `13px ${FONT}`;
  const widest = Math.max(0, ...state.footer.map((line) => hud.measureText(line).width));
  hud.fillStyle = "rgba(13, 17, 26, 0.62)";
  hud.fillRect(6, VIEW_H - 25 - 16 * last, widest + 12, 16 * (last + 1) + 8);
  state.footer.forEach((line, i) => words(hud, line, 12, VIEW_H - 20 - 16 * (last - i), css(C.DIM), 13));
  if (state.banner) {
    hud.textBaseline = "middle";
    hud.font = `bold 30px ${FONT}`;
    hud.fillStyle = css(state.banner_colour);
    hud.textAlign = "center";
    hud.fillText(state.banner, cx, 110 + 19 * state.banner_lower);
  }
  if (state.note) {
    hud.textBaseline = "middle";
    hud.font = `15px ${FONT}`;
    hud.fillStyle = css(state.note_colour);
    hud.textAlign = "center";
    hud.fillText(state.note, cx, 142 + 19 * state.banner_lower);
  }
}

// ---------------------------------------------------------------------------------------------- the panel
const label = (text, x, y) => words(panel, text, x, y, css(C.DIM), 13);
const text = (value, x, y, shade = css(C.TEXT), size = 15) => words(panel, value, x, y, shade, size);
let mapDrawn = null; // the last map the autopilot sent (web_game.WebGame.map_drawn)
const picture = document.createElement("canvas"); // the drone's own 32 x 32 picture, before it is blown up

function bar(x, y, name, value, full, places) {
  // A gauge for a number that can be positive or negative: the bar grows left or right from the middle.
  label(name, x, y);
  const track = { x: x + 38, y: y + 1, w: 72, h: 11 }, middle = track.x + track.w / 2;
  const length = Math.trunc(clamp(value / full, -1, 1) * 0.5 * track.w);
  panel.fillStyle = css(C.WELL);
  panel.fillRect(track.x, track.y, track.w, track.h);
  if (length) {
    panel.fillStyle = Math.abs(value) < full ? css(C.NOSE) : "rgb(240,110,80)"; // red once it is off the scale
    panel.fillRect(middle + Math.min(0, length), track.y, Math.abs(length), track.h);
  }
  panel.strokeStyle = css(C.FRAME);
  panel.lineWidth = 1;
  panel.strokeRect(track.x + 0.5, track.y + 0.5, track.w - 1, track.h - 1);
  stroke(panel, css(C.DIM), [middle, track.y - 2], [middle, track.y + track.h + 1]);
  text(fmt(value, places, 5, true), x + 114, y - 1, css(C.TEXT), 13);
}

function horizon(x, y, roll, pitch) {
  // Artificial horizon: the view of sky and ground as seen from the cockpit.
  const r = 72;
  panel.save();
  panel.beginPath();
  panel.arc(x + r, y + r, r - 1, 0, 2 * Math.PI);
  panel.clip();
  panel.fillStyle = css(C.SKY);
  panel.fillRect(x, y, 2 * r, 2 * r);
  // Leaning right tips the horizon's right end up; nose down slides it up.
  const along = [Math.cos(roll), -Math.sin(roll)], down = [Math.sin(roll), Math.cos(roll)];
  const shift = (-pitch * r) / ((60 * Math.PI) / 180); // the rim of the dial is 60 degrees of pitch
  const mx = x + r + down[0] * shift, my = y + r + down[1] * shift, far = 4 * r;
  const a = [mx - along[0] * far, my - along[1] * far], b = [mx + along[0] * far, my + along[1] * far];
  shape(panel, css(C.GROUND), [a, b, [b[0] + down[0] * far, b[1] + down[1] * far], [a[0] + down[0] * far, a[1] + down[1] * far]]);
  stroke(panel, css(C.TEXT), a, b, 2);
  stroke(panel, css(C.NOSE), [x + r - 30, y + r], [x + r - 10, y + r], 3); // the little fixed aeroplane
  stroke(panel, css(C.NOSE), [x + r + 10, y + r], [x + r + 30, y + r], 3);
  dot(panel, css(C.NOSE), [x + r, y + r], 3);
  panel.restore();
  dot(panel, css(C.FRAME), [x + r, y + r], r - 1, 1);
}

function drawMap(x, y, width, height, state) {
  // The room from above: obstacles, landing pads, and where the drone thinks it is.
  const p = state.panel, [w, d, top] = room.size;
  const k = Math.min(width / w, height / d);
  const ox = x + (width - w * k) / 2, oy = y + (height + d * k) / 2; // where the room's (0, 0) is
  const spot = (px, py_) => [ox + px * k, oy - py_ * k]; // north (y) is up the screen
  const orange = (share) => css([170, 80, 38], 0.35 + 0.65 * Math.min(1, share));
  panel.fillStyle = css(C.WELL);
  panel.fillRect(x, y, width, height);
  const mapping = state.mapping && mapDrawn;
  if (mapping) {
    const { cell, shape: [nx, ny] } = mapDrawn;
    const heights = mapDrawn.heights_bytes, seen = mapDrawn.seen_bytes, side = cell * k + 1;
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const at = i * ny + j, kind = square(seen[at], heights[at]);
        if (kind === FLOOR) continue; // (looked at, and nothing there)
        // Fog: the parts of the room the camera has not looked at yet. Orange: what it has found, by height.
        panel.fillStyle = kind === BUILT ? orange(heights[at] / 255) : css(C.FOG);
        const [sx, sy] = spot(i * cell, (j + 1) * cell);
        panel.fillRect(sx, sy, side, side);
      }
    }
  }
  panel.lineWidth = 1;
  const order = room.boxes.map((_, i) => i).sort((a, b) => room.boxes[a][5] - room.boxes[b][5]);
  for (const i of order) {
    const [x0, y0, z0, x1, y1, z1] = room.boxes[i], shade = room.paints[i].slice(3);
    const [sx, sy] = spot(x0, y1), bw = (x1 - x0) * k + 1, bh = (y1 - y0) * k + 1;
    if (mapping) { // what is really there, faintly: the drone has to find it for itself
      panel.strokeStyle = "rgb(70,60,60)";
      panel.strokeRect(sx + 0.5, sy + 0.5, bw - 1, bh - 1);
      continue;
    }
    if (z0 <= 0) { // stands on the floor: solid, and brighter the taller it is (so hills read like a map)
      panel.fillStyle = css(shade, 0.72 * (0.35 + 0.65 * Math.min(1, z1 / top)));
      panel.fillRect(sx, sy, bw, bh);
    }
    if (z0 > 0 || z1 >= top) { // hanging, floating, or floor to ceiling: outlined
      panel.strokeStyle = css(shade);
      panel.strokeRect(sx + 0.5, sy + 0.5, bw - 1, bh - 1);
    }
  }
  if (state.path.length > 1) {
    panel.strokeStyle = css(C.PATH);
    panel.beginPath();
    state.path.forEach(([px, py_], i) => (i ? panel.lineTo(...spot(px, py_)) : panel.moveTo(...spot(px, py_))));
    panel.stroke();
  }
  for (const [px, py_, radius, shade] of state.pads) dot(panel, css(shade), spot(px, py_), Math.max(3, radius * k), 2);
  for (const [gx, gy, , way, wide, , shade] of state.gates) { // a lit gate: a bar across its opening
    const [ax, ay] = way % 2 === 0 ? [0, wide / 2] : [wide / 2, 0];
    stroke(panel, css(shade), spot(gx - ax, gy - ay), spot(gx + ax, gy + ay), 3);
  }
  if (state.charger) {
    const [px, py_, radius] = state.charger;
    dot(panel, css(C.CHARGER), spot(px, py_), Math.max(3, radius * k), 2);
    shape(panel, css(C.CHARGER), BOLT.map(([bx, by]) => spot(px + 0.8 * radius * bx, py_ + 0.8 * radius * by)));
  }
  // The drone, from its own position fix and compass: an arrow pointing where the nose points.
  const [px, py_] = spot(...p.fix), yaw = p.euler[2], c = Math.cos(yaw), s = Math.sin(yaw);
  const tail = [px - 5 * c, py_ + 5 * s];
  shape(panel, css(C.TEXT), [[px + 8 * c, py_ - 8 * s], [tail[0] - 5 * s, tail[1] - 5 * c], [tail[0] + 5 * s, tail[1] + 5 * c]]);
  panel.strokeStyle = css(C.FRAME);
  panel.strokeRect(x + 0.5, y + 0.5, width - 1, height - 1);
}

function drawPanel(state) {
  const p = state.panel, left = 16, right = left + 172, TEXT = css(C.TEXT), FRAME = css(C.FRAME);
  const [roll, pitch, yaw] = p.euler;
  panel.fillStyle = css(C.PANEL_BG);
  panel.fillRect(0, 0, PANEL_W, VIEW_H);
  stroke(panel, FRAME, [0.5, 0], [0.5, VIEW_H]);

  // --- the camera's picture: the view from the lens (the graphics card draws it, through a hole left here),
  //     or the 32 x 32 picture the drone itself is given
  const side = FEED.side, top = FEED.y;
  if (state.sharp) {
    label("CAMERA  lens view", left, 8);
    panel.clearRect(left, top, side, side);
  } else {
    if (p.camera) {
      const n = p.camera_size, raw = bytes(p.camera), image = new ImageData(n, n);
      for (let i = 0; i < n * n; i++) {
        image.data[4 * i] = raw[3 * i];
        image.data[4 * i + 1] = raw[3 * i + 1];
        image.data[4 * i + 2] = raw[3 * i + 2];
        image.data[4 * i + 3] = 255;
      }
      picture.width = picture.height = n;
      picture.getContext("2d").putImageData(image, 0, 0);
    }
    label(`CAMERA  ${picture.width}x${picture.height} depth`, left, 8);
    panel.imageSmoothingEnabled = false; // the drone's own picture is shown as it is: squares, not a smear
    panel.drawImage(picture, left, top, side, side);
  }
  panel.strokeStyle = FRAME;
  panel.lineWidth = 1;
  panel.strokeRect(left - 0.5, top - 0.5, side + 1, side + 1);

  // --- attitude
  label("ATTITUDE  (AHRS)", right, 8);
  horizon(right + 6, 31, roll, pitch);
  text(`roll ${fmt(degrees(roll), 1, 6, true)}   pitch ${fmt(degrees(pitch), 1, 6, true)}   yaw ${fmt(degrees(yaw), 1, 6, true)}`, left, 186);

  // --- rotors, seen from above with the nose pointing up the screen
  label("ROTOR POWER  (%)", left, 212);
  const box = { x: left, y: 230, w: 160, h: 136 }, cx = box.x + box.w / 2, cy = box.y + box.h / 2;
  panel.fillStyle = css(C.WELL);
  panel.fillRect(box.x, box.y, box.w, box.h);
  panel.strokeStyle = FRAME;
  panel.strokeRect(box.x + 0.5, box.y + 0.5, box.w - 1, box.h - 1);
  const spots = setup.rotors.map(([rx, ry, , spin], i) => {
    const sx = cx - Math.sign(ry) * 46, sy = cy - Math.sign(rx) * 37; // the drone's left is the screen's left; the nose is up
    stroke(panel, FRAME, [cx, cy], [sx, sy], 3);
    return { i, rx, ry, spin, sx, sy };
  });
  shape(panel, css(C.NOSE), [[cx, cy - 15], [cx - 7, cy - 3], [cx + 7, cy - 3]]);
  const full = 27;
  for (const { i, rx, ry, spin, sx, sy } of spots) {
    dot(panel, "rgb(34,40,56)", [sx, sy], full);
    dot(panel, css(spin > 0 ? C.CCW : C.CW), [sx, sy], Math.max(2, full * p.motors[i])); // disc = actual speed
    dot(panel, TEXT, [sx, sy], Math.max(2, full * p.command[i]), 1); // ring = commanded
    dot(panel, FRAME, [sx, sy], full, 1);
    panel.textBaseline = "middle";
    panel.textAlign = "center";
    panel.font = `15px ${FONT}`;
    panel.fillStyle = p.motors[i] > 0.42 ? "rgb(10,12,18)" : TEXT;
    panel.fillText((100 * p.motors[i]).toFixed(0), sx, sy + 1);
    words(panel, String(i + 1), sx - Math.sign(ry) * 31 - 3, sy - Math.sign(rx) * 22 - 7, css(C.DIM), 13);
  }
  words(panel, "ccw", left, 370, css(C.CCW), 13);
  words(panel, "cw", left + 30, 370, css(C.CW), 13);
  label("ring = command", left + 54, 370);

  // --- gyroscope and accelerometer: bars that grow from the middle
  label("GYROSCOPE  (deg/s)", right, 212);
  ["roll", "pitch", "yaw"].forEach((name, k) => bar(right, 232 + 19 * k, name, degrees(p.gyro[k]), 200, 0));
  label("ACCELEROMETER  (g)", right, 296);
  ["fwd", "left", "up"].forEach((name, k) => bar(right, 316 + 19 * k, name, p.accel[k] / 9.81, 1.5, 2));

  // --- map: the room seen from above
  label("MAP  (north is up)", left, 394);
  drawMap(left, 412, 160, 120, state);

  // --- flight data
  const way = p.to_pad, speed = Math.hypot(...p.velocity);
  label("FLIGHT DATA", right, 394);
  const rows = [
    ["height", `${fmt(p.height, 2, 5)} m`],
    ["speed", `${fmt(speed, 2, 5)} m/s`],
    ["climb", `${fmt(p.velocity[2], 2, 5, true)} m/s`],
    ["heading", `${fmt((((90 - degrees(yaw)) % 360) + 360) % 360, 0, 5)} deg`],
    ["thrust", `${fmt(p.thrust, 1, 5)} N`],
    ["power", `${fmt(p.power, 0, 5)} W`],
  ];
  rows.forEach(([name, value], k) => {
    label(name, right, 414 + 19 * k);
    text(value, right + 58, 412 + 19 * k);
  });

  // --- numbers
  let y = 544;
  label("OPTICAL FLOW  (m/s)", left, y);
  text(`east ${fmt(p.velocity[0], 2, 5, true)}  north ${fmt(p.velocity[1], 2, 5, true)}  up ${fmt(p.velocity[2], 2, 5, true)}`, left, y + 17);
  y += 42;
  if (state.signal !== null) {
    label("RADIO SIGNAL  (somebody is lost)", left, y);
    panel.fillStyle = css(C.WELL);
    panel.fillRect(left, y + 20, 150, 14);
    panel.fillStyle = css(C.TARGET);
    panel.fillRect(left, y + 20, Math.trunc(150 * state.signal), 14);
    panel.strokeStyle = FRAME;
    panel.strokeRect(left + 0.5, y + 20.5, 149, 13);
    text(`${fmt(100 * state.signal, 0, 3)}%`, left + 160, y + 18);
  } else if (p.direction_only) {
    // Whoever is flying is told which way it is and nothing else, so that is all the panel says.
    const bearing = (((90 - degrees(Math.atan2(way[1], way[0]))) % 360) + 360) % 360; // clockwise from north, like the compass
    const slope = degrees(Math.atan2(way[2], Math.hypot(way[0], way[1])));
    label(`WHICH WAY TO ${state.aim_name}`, left, y);
    text(`bearing ${fmt(bearing, 0, 3, false, true)}  ${slope >= 0 ? "up" : "down"} ${fmt(Math.abs(slope), 0, 2)} deg  no distance`, left, y + 17);
  } else {
    label(`TO ${state.aim_name}  (m)`, left, y);
    text(`east ${fmt(way[0], 2, 5, true)}  north ${fmt(way[1], 2, 5, true)}  up ${fmt(way[2], 2, 5, true)}`, left, y + 17);
  }
  y += 42;
  label("BATTERY", left, y);
  panel.fillStyle = css(C.WELL);
  panel.fillRect(left, y + 20, 150, 14);
  panel.fillStyle = p.battery > 0.3 ? "rgb(90,220,120)" : "rgb(240,110,80)";
  panel.fillRect(left, y + 20, Math.trunc(150 * p.battery), 14);
  panel.strokeStyle = FRAME;
  panel.strokeRect(left + 0.5, y + 20.5, 149, 13);
  text(`${fmt(100 * p.battery, 0, 3)}%  ${fmt(p.voltage, 1, 4)} V  ${fmt(p.current, 1, 4)} A`, left + 160, y + 18);
}

// ---------------------------------------------------------------------------------------------- the page
let fitted = ""; // the window the stage was last fitted to (see sized())

/** The room there is for the page, in CSS pixels. Not window.innerWidth: on a phone that one grows when the
 *  browser zooms out to show a page that is too wide, and a stage fitted to it would never fit. */
function space() {
  const page = document.documentElement;
  return [page.clientWidth || window.innerWidth, page.clientHeight || window.innerHeight];
}

/** The window's size and sharpness, as one word: a change in any of them means the stage must be fitted again. */
function sized() {
  return `${space().join(" ")} ${window.devicePixelRatio}`;
}

function fit() {
  fitted = sized();
  // As big as the window allows, the whole picture always in view (on a narrow screen it is small, not cut off).
  const [wide, high] = space();
  scale = Math.max(0.2, Math.min((wide - 8) / W, (high - 58) / H)); // (58: the lines of words under the picture)
  ratio = Math.min(2, window.devicePixelRatio || 1);
  stage.style.width = `${W * scale}px`;
  stage.style.height = `${H * scale}px`;
  stage.style.fontSize = `${Math.max(9, 15 * scale)}px`;
  $("under").style.width = `${W * scale}px`;
  renderer.setPixelRatio(ratio);
  renderer.setSize(W * scale, H * scale, false);
  for (const [canvas, wide, ctx] of [[hudCanvas, VIEW_W, hud], [panelCanvas, PANEL_W, panel]]) {
    canvas.width = Math.round(wide * scale * ratio);
    canvas.height = Math.round(H * scale * ratio);
    canvas.style.width = `${wide * scale}px`;
    ctx.setTransform(scale * ratio, 0, 0, scale * ratio, 0, 0); // draw in layout units from here on
  }
  panelDue = true;
}

function catchMouse(on) {
  if (!py || py.demo) return;
  if (on && document.pointerLockElement !== stage) {
    // (A phone or a tablet has no mouse to catch, and its browser no way of catching one: a tap does nothing.)
    if (!stage.requestPointerLock) return;
    const asked = stage.requestPointerLock();
    if (asked && asked.catch) asked.catch(() => {});
  } else if (!on && document.pointerLockElement === stage && document.exitPointerLock) {
    document.exitPointerLock();
  }
}

const GAME_KEYS = new Set([
  "KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE", "Space", "ShiftLeft", "ShiftRight", "ArrowLeft", "ArrowRight",
  "ArrowUp", "ArrowDown", "Digit1", "Digit2", "Digit3", "KeyV", "KeyB", "KeyR", "KeyN", "KeyK", "KeyF", "KeyI", "KeyP",
  "KeyC", "KeyX", "KeyH", "KeyM", "KeyT", "KeyG", "KeyJ", "KeyO", "BracketLeft", "BracketRight",
]);

/** What the page does when something happens (a key, the mouse). Python runs in here too (N builds a room), so
 *  a problem is shown to the player like one in a frame, not left in a console nobody is looking at. */
function when(target, name, act) {
  target.addEventListener(name, (event) => {
    if (failed) return;
    try {
      act(event);
    } catch (error) {
      problem(error);
    }
  });
}

function listen() {
  window.addEventListener("resize", fit);
  when(window, "keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey || !GAME_KEYS.has(event.code)) return;
    event.preventDefault(); // (SPACE and the arrows would scroll the page)
    $("start").hidden = true;
    if (event.repeat) return;
    if (event.code === "KeyM") catchMouse(document.pointerLockElement !== stage);
    else py.key(event.code, true);
  });
  when(window, "keyup", (event) => { if (GAME_KEYS.has(event.code)) py.key(event.code, false); });
  when(window, "blur", () => py.letGo());
  when(document, "visibilitychange", () => {
    if (!document.hidden) return;
    py.letGo();
    if (pace) pace.away(); // (the time behind another tab is not the game's, and not this computer being slow)
  });
  when(document, "pointerlockchange", () => py.pointer(document.pointerLockElement === stage));
  stage.addEventListener("contextmenu", (event) => event.preventDefault());
  when(stage, "mousedown", (event) => {
    $("start").hidden = true;
    if (event.button === 0) catchMouse(true);
    else if (event.button === 2) py.drag(true);
  });
  when(window, "mouseup", (event) => { if (event.button === 2) py.drag(false); });
  when(window, "mousemove", (event) => {
    if (event.movementX || event.movementY) py.mouse(event.movementX || 0, event.movementY || 0);
  });
}

let pace = null, panelDue = true; // (pace: how many ticks each frame flies, and how the page is keeping up)

function loop(now) {
  if (failed) return;
  requestAnimationFrame(loop);
  if (fitted !== sized()) fit(); // (a window can change size without saying so: a phone turned, a page zoomed)
  const ticks = pace.due(now); // one as a rule; none on a fast screen's spare frames; up to four on a slow computer
  if (ticks < 1) return;
  try {
    const began = performance.now();
    const state = JSON.parse(py.frame(ticks));
    const flown = performance.now();
    if (!room || state.room !== room.id) {
      room = JSON.parse(py.room());
      buildRoom();
      padsKey = "";
    }
    moveBoxes(state);
    const key = JSON.stringify([state.pads, state.charger]);
    if (key !== padsKey) {
      padsKey = key;
      buildPads(state);
    }
    const lit = JSON.stringify(state.gates);
    if (lit !== gatesKey) {
      gatesKey = lit;
      buildGates(state.gates);
    }
    if (state.map) {
      mapDrawn = state.map;
      mapDrawn.heights_bytes = bytes(mapDrawn.heights);
      mapDrawn.seen_bytes = bytes(mapDrawn.seen);
    }
    azimuth += 0.03 * state.orbit * ticks;
    paint(state);
    drawVisor(state);
    if (panelDue || state.frame % 3 === 0) { // the panel is repainted 20 times a second: faster is only a blur
      drawPanel(state);
      panelDue = false;
    }
    const keepingUp = pace.spent(now, ticks, flown - began, performance.now() - flown);
    if (keepingUp) $("speed").textContent = keepingUp + measured;
  } catch (error) {
    problem(error);
  }
}

$("start").addEventListener("click", () => {
  $("start").hidden = true;
  catchMouse(true);
});

boot().catch(problem);
