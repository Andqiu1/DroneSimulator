"""The web page's own JavaScript (play/), run without a browser.

tests/test_web.py checks the Python the page runs. This file checks the page's own code, as far as that can
be done with no browser: play/logic.js (what the address asks for, the page's clock, what each square of the
map shows) is run for real, and so is the function in play/play.js that paints the map, on a map the
simulator drew. And the whole of play/play.js is run on a stand-in for the browser (a page with the same
elements, a three.js that accepts anything, and a game that plays back frames recorded from the real one), which
shows that it starts, keeps going, and takes keys, taps and a change of size without a complaint. What it draws
is not looked at: that needs a real browser. All of this needs Node.js. Where it is not installed these checks
are SKIPPED, and pytest says so: the page's JavaScript has then not been checked at all.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from game import ACRO, OWN_MAP, SPORT
from web_game import WebGame

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "play"
SCRIPT = (PAGE / "play.js").read_text(encoding="utf-8")
LOGIC = (PAGE / "logic.js").read_text(encoding="utf-8")
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed: the page's JavaScript was not run")

#: Runs one of the page's own functions and prints what it did, as JSON. argv: logic.js, play.js, the job.
HARNESS = r"""
import fs from "fs";
import { pathToFileURL } from "url";
const [logicPath, playPath, jobPath] = process.argv.slice(2);
const logic = await import(pathToFileURL(logicPath).href);
const job = JSON.parse(fs.readFileSync(jobPath, "utf8"));
const out = {};

if (job.addresses) {
  out.addresses = job.addresses.map((search) => {
    try { return { options: logic.options(search) }; } catch (error) { return { error: String(error.message) }; }
  });
  out.asks = job.asks.map(([search, name]) => logic.asks(search, name));
}

if (job.squares) out.squares = job.squares.map(([seen, height]) => logic.square(seen, height));

if (job.clocks) {
  // Each clock: the game's tick (s), then stretches of [how many frames, ms between them, ms of Python a tick].
  out.clocks = job.clocks.map(({ tick, start, stretches }) => {
    let now = start;
    const pace = new logic.Pace(tick, 0), lines = [], flown = [];
    let most = 0, total = 0;
    for (const [frames, gap, python, away] of stretches) {
      let ticksHere = 0;
      if (away) pace.away(); // (the page tells its clock when it goes behind another tab)
      for (let i = 0; i < frames; i++) {
        now += gap;
        const ticks = pace.due(now);
        most = Math.max(most, ticks);
        ticksHere += ticks;
        if (ticks < 1) continue;
        const line = pace.spent(now, ticks, python * ticks, 1.0);
        if (line) lines.push(line);
      }
      flown.push(ticksHere);
      total += ticksHere;
    }
    return { lines, flown, most, total };
  });
}

if (job.map) {
  // play.js's own drawMap, cut out of the file and handed a canvas that only writes down what is painted.
  const source = fs.readFileSync(playPath, "utf8");
  const from = source.indexOf("function drawMap("), to = source.indexOf("function drawPanel(");
  if (from < 0 || to < from) throw new Error("drawMap is not where this check looks for it in play.js");
  const fills = [];
  const panel = new Proxy(
    { fillStyle: "", fillRect(x, y, w, h) { fills.push([this.fillStyle, x, y, w, h]); } },
    { get: (target, name) => (name in target ? target[name] : () => {}), set: (target, name, value) => ((target[name] = value), true) },
  );
  const css = (c, k = 1) => `rgb(${Math.round(k * c[0])},${Math.round(k * c[1])},${Math.round(k * c[2])})`;
  const bytes = (text) => Uint8Array.from(Buffer.from(text, "base64"));
  const { room, state, colours, map } = job.map;
  const mapDrawn = { ...map, heights_bytes: bytes(map.heights), seen_bytes: bytes(map.seen) };
  const names = ["room", "mapDrawn", "panel", "C", "css", "BOLT", "dot", "shape", "square", "FLOOR", "FOG", "BUILT"];
  const drawMap = new Function(...names, source.slice(from, to) + "; return drawMap;")(
    room, mapDrawn, panel, colours, css, [], () => {}, () => {}, logic.square, logic.FLOOR, logic.FOG, logic.BUILT,
  );
  const [x, y, width, height] = [16, 412, 160, 120];
  drawMap(x, y, width, height, state);
  // Which square of the map each painted square is (undoing the function's own arithmetic).
  const [w, d] = room.size, k = Math.min(width / w, height / d);
  const ox = x + (width - w * k) / 2, oy = y + (height + d * k) / 2, side = map.cell * k;
  const cells = (colour) => fills.filter((f) => colour(f[0]) && Math.abs(f[3] - (side + 1)) < 1e-6)
    .map((f) => [Math.round((f[1] - ox) / side), Math.round((oy - f[2]) / side) - 1]);
  const fog = css(colours.FOG), well = css(colours.WELL);
  out.map = { fog: cells((c) => c === fog), built: cells((c) => c !== fog && c !== well), well: fills[0] };
}

console.log(JSON.stringify(out));
"""


def run_page(tmp_path, job: dict) -> dict:
    """Hand the page's own code a job, in Node.js, and read back what it did."""
    (tmp_path / "harness.mjs").write_text(HARNESS, encoding="utf-8")
    (tmp_path / "logic.mjs").write_text(LOGIC, encoding="utf-8")  # (.mjs: Node then reads it as the browser does)
    (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")
    run = subprocess.run(
        [NODE, str(tmp_path / "harness.mjs"), str(tmp_path / "logic.mjs"), str(PAGE / "play.js"), str(tmp_path / "job.json")],
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr[-3000:]
    return json.loads(run.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- it is JavaScript a browser will accept
@needs_node
@pytest.mark.parametrize("name", ["play.js", "logic.js"])
def test_the_pages_script_is_valid_javascript(name, tmp_path):
    """A slip of the keyboard in play.js is a page that never loads, and no Python test would notice."""
    copy = tmp_path / (Path(name).stem + ".mjs")
    copy.write_text((PAGE / name).read_text(encoding="utf-8"), encoding="utf-8")
    run = subprocess.run([NODE, "--check", str(copy)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-2000:]


def test_the_page_asks_logic_js_only_for_what_it_has():
    asked = re.search(r"import \{([^}]*)\} from \"\./logic\.js\";", SCRIPT)
    assert asked, "play.js no longer takes its decisions from logic.js"
    there = set(re.findall(r"^export (?:function|const|class) (\w+)", LOGIC, re.M))
    names = {name.strip().split(" as ")[0] for name in asked.group(1).split(",") if name.strip()}  # (viewYaw as facing)
    assert names and names <= there, names - there
    assert not re.search(r"^\s*import\b", LOGIC, re.M)  # it stands alone: nothing to fetch, nothing of the page's
    assert "document" not in LOGIC and "window" not in LOGIC


def test_a_page_that_cannot_start_says_so():
    """No internet for the two libraries, or no WebGL: a message, not a list of steps that never moves."""
    page = (PAGE / "index.html").read_text(encoding="utf-8")
    fallback, module = page.index('window.addEventListener("error"'), page.index('<script type="module" src="play.js">')
    assert fallback < module  # (it must be listening before the script it watches is fetched)
    assert 'getElementById("problem")' in page[fallback:module] and "three.js and Pyodide" in page[fallback:module]
    # The room's renderer is made where a failure can be reported, and boot() reports it.
    made = SCRIPT.index("new THREE.WebGLRenderer(")
    assert "try {" in SCRIPT[made - 80 : made] and "noGraphics = error" in SCRIPT[made : made + 400]
    assert re.search(r"async function boot\(\) \{\s*if \(!renderer\) \{\s*throw new Error\(", SCRIPT)
    assert SCRIPT.rstrip().endswith("boot().catch(problem);")
    # Python runs when a key is pressed too (N builds a room): those problems are shown as well.
    listening = SCRIPT[SCRIPT.index("function listen()") : SCRIPT.index("let pace = null")]
    assert "problem(error)" in SCRIPT[SCRIPT.index("function when(") : SCRIPT.index("function listen()")]
    for called in re.findall(r"py\.\w+\(", listening):
        assert called in ("py.key(", "py.letGo(", "py.pointer(", "py.drag(", "py.mouse(")
    for line in listening.splitlines():
        if "py." in line and "addEventListener" in line:
            pytest.fail(f"a listener that calls Python without showing its problems: {line.strip()}")


# ---------------------------------------------------------------- the address
@needs_node
def test_the_address_is_read_as_the_readme_says(tmp_path):
    full = "?seed=7&room=small&knows=map&view=first&mode=sport&terrain=hills&demo=1"
    good = {
        "": {},
        full: dict(seed=7, room="small", knows="map", view="first", mode="sport", terrain_kind="hills", demo=True),
        "?Seed=7&ROOM=Small&Terrain=City": dict(seed=7, room="small", terrain_kind="city"),  # capitals do not matter
        "?seed=0": dict(seed=0),
        "?seed=999999999": dict(seed=999999999),
        "?seed=%207%20": dict(seed=7),  # (spaces round it)
        "?demo": dict(demo=True),
        "?demo=": dict(demo=True),
        "?demo=TRUE": dict(demo=True),
        "?demo=yes&knows=sensors": dict(demo=True, knows="sensors"),
        "?demo=0": {},
        "?demo=no": {},
        "?utm_source=a&fbclid=b": {},  # what other sites add to a link is not the game's business
        "?room=moon": dict(room="moon"),  # (the game itself knows which rooms there are, and says so)
    }
    bad = {
        "?seed=-1": "course", "?seed=abc": "course", "?seed=": "course", "?seed=1234567890": "course",
        "?seed=7.5": "course", "?seed=7&demo=maybe": "demo",
    }  # fmt: skip
    asks = [["?bench=1", "bench"], ["?Bench", "bench"], ["?seed=7", "bench"], ["", "bench"]]
    told = run_page(tmp_path, {"addresses": [*good, *bad], "asks": asks})
    answers = dict(zip([*good, *bad], told["addresses"]))
    for address, wanted in good.items():
        assert answers[address] == {"options": wanted}, address
    for address, word in bad.items():
        assert "options" not in answers[address] and word in answers[address]["error"], address
    assert told["asks"] == [True, True, False, False]
    # ...and what it makes of the README's own example is a game the bridge will start, as asked.
    page = WebGame(**answers[full]["options"])
    state, room = json.loads(page.frame(1)), json.loads(page.room())
    assert room["course"] == 7 and room["terrain"] == "hills" and room["size"][0] == 8.0
    assert state["view"] == "fpv" and state["auto"] and page.game.knows == OWN_MAP and page.game.mode == SPORT
    with pytest.raises(ValueError, match="room"):
        WebGame(**answers["?room=moon"]["options"])


@needs_node
def test_the_address_can_ask_for_a_race_and_for_fpv(tmp_path):
    """play/?race=1 (and &laps=5, &demo=1), and ?mode=fpv for the delivery game flown the FPV way."""
    good = {
        "?race=1": dict(race=True),
        "?race": dict(race=True),
        "?Race=YES": dict(race=True),
        "?race=1&laps=5&seed=3": dict(race=True, laps=5, seed=3),
        "?race=1&demo=1": dict(race=True, demo=True),
        "?race=1&mode=sport&view=first": dict(race=True, mode="sport", view="first"),
        "?race=1&laps=1": dict(race=True, laps=1),
        "?race=1&laps=99": dict(race=True, laps=99),
        "?race=1&demo=1&faster=1": dict(race=True, demo=True, faster=True),
        "?race=1&Faster": dict(race=True, faster=True),
        "?race=1&faster=no": dict(race=True),
        "?faster=1": dict(faster=True),  # (the delivery game has a faster mode too)
        "?demo=1&faster=yes&seed=7": dict(demo=True, faster=True, seed=7),
        "?race=0": {},
        "?race=off&seed=4": dict(seed=4),
        "?mode=fpv": dict(mode="fpv"),
        "?mode=FPV&seed=7": dict(mode="fpv", seed=7),
        "?laps=5": dict(laps=5),  # (the game itself says that laps are for a race)
        "?race=1&clear=1": dict(race=True, clear=True),
        "?race=1&Clear&demo=1": dict(race=True, clear=True, demo=True),
        "?race=1&clear=no": dict(race=True),
        "?clear=1": dict(clear=True),  # (and that a clear track is)
        "?mission=Rescue&demo=1": dict(mission="rescue", demo=True),
        "?terrain=Forest&mission=campaign&seed=3": dict(terrain_kind="forest", mission="campaign", seed=3),
        "?race=1&mission=rings": dict(race=True, mission="rings"),  # (and that there are no missions in a race)
        "?mission=picnic": dict(mission="picnic"),  # (and what missions there are)
    }
    bad = {
        "?race=maybe": "race", "?race=2": "race", "?race=1&laps=0": "laps", "?race=1&laps=100": "laps",
        "?race=1&laps=two": "laps", "?race=1&laps=": "laps", "?race=1&laps=-3": "laps", "?race=1&laps=2.5": "laps",
        "?race=1&faster=very": "faster", "?faster=2": "faster", "?race=1&clear=perhaps": "clear",
    }  # fmt: skip
    told = run_page(tmp_path, {"addresses": [*good, *bad], "asks": []})
    answers = dict(zip([*good, *bad], told["addresses"]))
    for address, wanted in good.items():
        assert answers[address] == {"options": wanted}, address
    for address, word in bad.items():
        assert "options" not in answers[address] and word in answers[address]["error"], address
    # ...and the bridge starts what was asked for.
    page = WebGame(**answers["?race=1&laps=5&seed=3"]["options"])
    assert page.race and page.game.laps == 5 and page.game.mode == ACRO and json.loads(page.room())["course"] == 3
    assert WebGame(**answers["?race=1&mode=sport&view=first"]["options"]).game.mode == SPORT
    flown = WebGame(**answers["?mode=FPV&seed=7"]["options"])
    assert not flown.race and flown.game.mode == ACRO and json.loads(flown.room())["size"] == [80.0, 60.0, 20.0]
    with pytest.raises(ValueError, match="laps is for a race"):
        WebGame(**answers["?laps=5"]["options"])
    hurried = WebGame(**answers["?race=1&demo=1&faster=1"]["options"])
    assert hurried.race and hurried.game.faster and hurried.game.racer.hurry and hurried.auto
    assert not WebGame(**answers["?race=1&faster=no"]["options"]).game.faster
    delivering = WebGame(**answers["?demo=1&faster=yes&seed=7"]["options"])
    assert not delivering.race and delivering.game.faster and delivering.auto
    assert WebGame(**answers["?faster=1"]["options"]).game.faster and not WebGame(seed=7).game.faster
    assert not WebGame(**answers["?race=1&Clear&demo=1"]["options"]).game.with_obstacles
    assert WebGame(**answers["?race=1&clear=no"]["options"]).game.with_obstacles  # (they are there unless told otherwise)
    lost = WebGame(**answers["?mission=Rescue&demo=1"]["options"])
    assert lost.game.mission == "rescue" and json.loads(lost.frame(1))["signal"] is not None
    woods = WebGame(**answers["?terrain=Forest&mission=campaign&seed=3"]["options"])
    assert woods.game.mission == "campaign" and woods.game.place == "forest"
    for address, words in {"?clear=1": "clear is for a race", "?race=1&mission=rings": "mission", "?mission=picnic": "mission"}.items():
        with pytest.raises(ValueError, match=words):
            WebGame(**answers[address]["options"])


# ---------------------------------------------------------------- the page's clock
@needs_node
def test_the_pages_clock_flies_sixty_ticks_a_second_whatever_the_screen_does(tmp_path):
    tick = 1 / 60
    clocks = [
        # 20 s of loading, then a 60 Hz screen and a quick computer
        dict(tick=tick, start=20000.0, stretches=[[600, 1000 / 60, 2.0]]),
        # a 144 Hz screen: most frames have nothing new to show
        dict(tick=tick, start=0.0, stretches=[[1440, 1000 / 144, 2.0]]),
        # a slow computer: 20 frames a second, three ticks in each
        dict(tick=tick, start=0.0, stretches=[[200, 50.0, 12.0]]),
        # too slow even for that: 10 frames a second can fly only four ticks each
        dict(tick=tick, start=0.0, stretches=[[130, 100.0, 22.0]]),
        # ten seconds of flying, a minute behind another tab, ten seconds more
        dict(tick=tick, start=0.0, stretches=[[600, 1000 / 60, 2.0], [1, 60000.0, 2.0], [600, 1000 / 60, 2.0]]),
        # a computer that takes more than half a second over every frame
        dict(tick=tick, start=0.0, stretches=[[100, 600.0, 100.0]]),
        # the same computer, with a short while behind another tab in the middle (the page says when it goes)
        dict(tick=tick, start=0.0, stretches=[[30, 600.0, 100.0], [1, 300.0, 100.0, True], [70, 600.0, 100.0]]),
    ]
    quick, fast_screen, slow, too_slow, hidden, crawling, crawling_away = run_page(tmp_path, {"clocks": clocks})["clocks"]

    assert 598 <= quick["total"] <= 600 and quick["most"] == 1
    assert len(quick["lines"]) == 9 and all("real speed" not in line for line in quick["lines"])  # (no false alarm)
    assert quick["lines"][0].startswith("Python 2.0 ms a tick · drawing 1.0 ms · 60 frames a second")

    assert 598 <= fast_screen["total"] <= 601 and fast_screen["most"] == 1  # 10 s at 144 Hz: still 600 ticks
    assert all("real speed" not in line for line in fast_screen["lines"])

    assert 597 <= slow["total"] <= 600 and slow["most"] == 3  # 10 s at 20 Hz: 600 ticks, three at a time
    assert slow["lines"] and all("20 frames a second" in line and "real speed" not in line for line in slow["lines"])

    assert too_slow["most"] == 4 and too_slow["total"] <= 4 * 130  # never more than four: the picture must keep moving
    assert too_slow["lines"] and all("67% of its real speed" in line for line in too_slow["lines"])

    before, gap, after = hidden["flown"]
    assert gap == 0 and hidden["most"] == 1  # the minute away is not flown in a burst when the tab comes back...
    assert 598 <= before <= 600 and 598 <= after <= 600
    assert all("real speed" not in line for line in hidden["lines"])  # ...and is not taken for a slow computer

    # Every gap over half a second used to be taken for a pause: on a computer that slow the game never flew
    # at all, and the line that says why never appeared.
    assert crawling["most"] == 4 and crawling["total"] >= 4 * 98
    assert len(crawling["lines"]) == 1 and "11% of its real speed" in crawling["lines"][0]
    before, gap, after = crawling_away["flown"]
    assert gap == 0 and before >= 4 * 28 and after >= 4 * 68
    assert len(crawling_away["lines"]) == 1 and "11% of its real speed" in crawling_away["lines"][0]


# ---------------------------------------------------------------- the map on the panel
@needs_node
def test_the_fog_on_the_pages_map_is_where_the_drone_has_not_looked(tmp_path):
    """The window paints fog over what the camera has not seen (env/rendering.py). So must the page."""
    page = WebGame(seed=301, demo=True, knows="map")
    drawn = None
    for _ in range(360):
        state = json.loads(page.frame(1))
        drawn = state.get("map", drawn)
    assert drawn and state["mapping"]
    mapper = page.game.autopilot.mapper
    seen, heights = mapper.seen.any(axis=2), mapper.plan_view()
    assert 0.05 < seen.mean() < 0.95  # (some of the room looked at, some not: or this checks nothing)
    setup = json.loads(page.setup())
    job = {"room": json.loads(page.room()), "state": state, "colours": setup["colours"], "map": page.map_drawn(mapper)}
    told = run_page(tmp_path, {"map": job, "squares": [[0, 0], [1, 0], [0, 9], [1, 9]]})

    assert told["squares"] == [1, 0, 2, 2]  # not seen: fog. Seen and empty: floor. Anything found: built.
    cells = lambda where: sorted(map(tuple, np.argwhere(where).tolist()))  # noqa: E731
    assert sorted(map(tuple, told["map"]["built"])) == cells(heights > 0.0)
    assert sorted(map(tuple, told["map"]["fog"])) == cells(~seen & ~(heights > 0.0))
    assert len(told["map"]["fog"]) > 100 and len(told["map"]["built"]) > 20


# ---------------------------------------------------------------- the whole page, on a stand-in for the browser
#: Runs play.js itself. argv: play.js, logic.mjs, the job, a folder to write in. The job: what the address asks
#: for, frames recorded from the real game, whether this browser can catch the mouse, and what happens (a script
#: of frames, taps, keys, a change of size, a spell behind another tab).
WHOLE_PAGE = r"""
import fs from "fs";
import path from "path";
import { pathToFileURL } from "url";
const [playPath, logicPath, jobPath, folder] = process.argv.slice(2);
const job = JSON.parse(fs.readFileSync(jobPath, "utf8"));

// three.js: something that can be called, made, read from and written to, whatever is asked of it.
function anything() {
  const kept = {};
  return new Proxy(function () {}, {
    get(_, name) {
      if (name === Symbol.toPrimitive) return () => 0;
      if (name === Symbol.iterator) return function* () {};
      if (name === "then") return undefined;
      if (!(name in kept)) kept[name] = anything();
      return kept[name];
    },
    set(_, name, value) { kept[name] = value; return true; },
    apply() { return anything(); },
    construct() { return anything(); },
  });
}
globalThis.THREE = new Proxy({}, { get: (kept, name) => (name in kept ? kept[name] : (kept[name] = anything())) });

// The page: the elements play.js asks for by name, which remember who is listening to them.
const words = [];
function element(id) {
  const heard = {};
  return {
    id, hidden: id === "start" || id === "problem", style: {}, textContent: "", children: [], dataset: {}, className: "",
    addEventListener(name, act) { (heard[name] ||= []).push(act); },
    fire(name, event = {}) { (heard[name] || []).forEach((act) => act(event)); },
    getContext() {
      return new Proxy(
        { measureText: () => ({ width: 100 }), fillText: (text) => words.push(String(text)) },
        { get: (kept, name) => (name in kept ? kept[name] : () => {}), set: (kept, name, value) => ((kept[name] = value), true) },
      );
    },
  };
}
const elements = {}, $ = (id) => (elements[id] ||= element(id));
const win = element("window"), doc = element("document"), stage = $("stage");
Object.assign(win, { devicePixelRatio: 1, innerWidth: 1280, innerHeight: 800 });
Object.assign(doc, {
  getElementById: $, documentElement: { clientWidth: 1280, clientHeight: 800 }, pointerLockElement: null, hidden: false,
  createElement: () => Object.assign(element("made"), { width: 300, height: 150 }),
});
if (job.catches) { // a browser that can catch the mouse (Pointer Lock). A phone's cannot: it has neither function.
  stage.requestPointerLock = () => { doc.pointerLockElement = stage; doc.fire("pointerlockchange"); };
  doc.exitPointerLock = () => { doc.pointerLockElement = null; doc.fire("pointerlockchange"); };
}
globalThis.window = win;
globalThis.document = doc;
globalThis.location = { search: job.search };
globalThis.ImageData = class { constructor(w, h) { this.data = new Uint8ClampedArray(4 * w * h); } };
let next = null;
globalThis.requestAnimationFrame = (act) => { next = act; };
globalThis.fetch = async () => ({ ok: true, text: async () => "" });

// Python: a game that plays back what the real one sent, and writes down what the page tells it.
let played = 0, room = null;
const told = [];
const game = {
  demo: job.demo,
  setup: () => job.setup,
  frame() { const state = job.states[Math.min(played++, job.states.length - 1)]; room = JSON.parse(state).room; return state; },
  room: () => job.rooms[room],
  key: (code, down) => told.push(["key", code, down]),
  mouse: (dx) => told.push(["mouse", dx]),
  pointer: (on) => told.push(["pointer", on]),
  drag: (on) => told.push(["drag", on]),
  let_go: () => told.push(["let_go"]),
};
globalThis.pyodideStandIn = {
  loadPackage: async () => {}, FS: { mkdirTree() {}, writeFile() {} }, runPython() {},
  pyimport: () => ({ WebGame: { callKwargs: (wanted) => { told.push(["new game", wanted]); return game; } } }),
};

// play.js as it is, but for where three.js, logic.js and Python come from.
let source = fs.readFileSync(playPath, "utf8");
function swap(from, to) {
  if (source.split(from).length !== 2) throw new Error("play.js no longer has exactly one " + JSON.stringify(from));
  source = source.replace(from, () => to);
}
swap('import * as THREE from "three";', "const THREE = globalThis.THREE;");
for (const name of ["OBJLoader", "MTLLoader", "Line2", "LineGeometry", "LineMaterial"]) {
  const line = source.split("\n").find((text) => text.startsWith(`import { ${name} } from "three/`));
  if (!line) throw new Error("play.js no longer imports " + name + " as this check expects");
  swap(line, `const ${name} = globalThis.THREE.${name};`);
}
swap('from "./logic.js"', "from " + JSON.stringify(pathToFileURL(logicPath).href));
swap('const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");', "const loadPyodide = async () => globalThis.pyodideStandIn;");
fs.writeFileSync(path.join(folder, "play.mjs"), source);

const out = { after: [] };
const problem = () => ($("problem").hidden ? null : $("problem").textContent);
await import(pathToFileURL(path.join(folder, "play.mjs")).href);
for (let i = 0; i < 300 && !next && !problem(); i++) await new Promise((done) => setTimeout(done, 10));
out.started = Boolean(next) && !problem();
let now = performance.now();
for (const [what, ...more] of out.started ? job.script : []) {
  if (what === "frames") for (let i = 0; i < more[0]; i++) { now += 1000 / 60; next(now); }
  else if (what === "tap") stage.fire("mousedown", { button: 0 });
  else if (what === "right button") { stage.fire("mousedown", { button: 2 }); win.fire("mouseup", { button: 2 }); }
  else if (what === "move") win.fire("mousemove", { movementX: more[0] });
  else if (what === "click to fly") $("start").fire("click");
  else if (what === "key") {
    win.fire("keydown", { code: more[0], preventDefault() {} });
    win.fire("keyup", { code: more[0] });
  } else if (what === "size") {
    Object.assign(doc.documentElement, { clientWidth: more[0], clientHeight: more[1] });
    win.fire("resize");
  } else if (what === "behind another tab") {
    doc.hidden = true; doc.fire("visibilitychange");
    doc.hidden = false; doc.fire("visibilitychange");
  } else throw new Error("this check knows no " + what);
  out.after.push([what, played, problem()]);
}
Object.assign(out, { played, told, words: words.length, problem: problem(), under: $("speed").textContent, start: $("start").hidden });
console.log(JSON.stringify(out));
process.exit(0);
"""


@pytest.fixture(scope="module")
def recorded() -> dict:
    """A short game, as the page is sent it: taking off by autopilot, the pictures, the map, the room view, the next course."""
    page = WebGame(seed=5)
    states, rooms = [], {}

    def fly(ticks):
        for _ in range(ticks):
            states.append(page.frame(1))
            number = json.loads(states[-1])["room"]
            if number not in rooms:
                rooms[number] = page.room()

    def press(code):
        page.key(code, True)
        page.key(code, False)

    fly(5)
    for code, ticks in (("KeyF", 60), ("KeyX", 10), ("KeyC", 10), ("KeyI", 30), ("KeyB", 20), ("KeyN", 30), ("KeyI", 30), ("KeyV", 10)):
        press(code)
        fly(ticks)
    assert len(rooms) == 2  # (N built another room on the way)
    return dict(setup=page.setup(), states=states, rooms=rooms)


def run_whole_page(tmp_path, recorded, script, search="", catches=True, demo=False) -> dict:
    (tmp_path / "whole.mjs").write_text(WHOLE_PAGE, encoding="utf-8")
    (tmp_path / "logic.mjs").write_text(LOGIC, encoding="utf-8")
    job = dict(recorded, script=script, search=search, catches=catches, demo=demo)
    (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")
    run = subprocess.run(
        [NODE, str(tmp_path / "whole.mjs"), str(PAGE / "play.js"), str(tmp_path / "logic.mjs"), str(tmp_path / "job.json"), str(tmp_path)],
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr[-3000:]
    return json.loads(run.stdout.strip().splitlines()[-1])


@needs_node
def test_the_whole_page_starts_and_keeps_going_on_what_the_game_really_sends(tmp_path, recorded):
    """Every name play.js reads from a frame, a room and the setup is one the game sends, or this stops with an error."""
    frames = len(recorded["states"])
    script = [["frames", 100], ["size", 400, 700], ["frames", 20], ["size", 1920, 1080], ["frames", frames - 120]]
    page = run_whole_page(tmp_path, recorded, script, search="?seed=5&knows=map")
    assert page["started"] and page["problem"] is None, page["problem"]
    assert page["played"] == frames  # one frame of the game for every frame of a 60 Hz screen
    assert page["told"][0] == ["new game", {"seed": 5, "knows": "map"}]  # what the address asked for
    assert page["words"] > 2000  # (the lines on the visor and the panel were written, frame after frame)
    assert page["under"].startswith("Python ") and "frames a second" in page["under"] and "real speed" not in page["under"]


@needs_node
def test_keys_the_mouse_and_a_spell_behind_another_tab_reach_the_game(tmp_path, recorded):
    script = [
        ["frames", 3], ["tap"], ["move", 40], ["key", "KeyW"], ["key", "KeyZ"], ["key", "KeyM"], ["move", 25],
        ["right button"], ["behind another tab"], ["frames", 3], ["click to fly"], ["frames", 3],
    ]  # fmt: skip
    page = run_whole_page(tmp_path, recorded, script)
    assert page["problem"] is None and page["played"] == 8  # (the first frame back from another tab flies nothing)
    assert page["told"][1:] == [
        ["pointer", True],  # a click on the picture catches the mouse...
        ["mouse", 40],
        ["key", "KeyW", True], ["key", "KeyW", False],  # (Z is no key of the game's: it is not passed on)
        ["pointer", False],  # ...and M lets it go
        ["key", "KeyM", False],  # (the page keeps M to itself, but for its release, which means nothing to Python)
        ["mouse", 25],  # (Python decides what a move of a free mouse is worth: nothing)
        ["drag", True], ["drag", False],
        ["let_go"],
        ["pointer", True],
    ]  # fmt: skip
    assert page["start"]  # "Click to fly" has gone


@needs_node
def test_a_tap_where_the_mouse_cannot_be_caught_does_not_stop_the_game(tmp_path, recorded):
    """A phone's browser has no way to catch a mouse. Asking it to was an error, and since errors in what a
    key or a click sets off are shown to the player, one tap on the picture ended the game with
    "Something went wrong: stage.requestPointerLock is not a function"."""
    script = [["frames", 2], ["tap"], ["frames", 10], ["click to fly"], ["key", "KeyM"], ["frames", 10]]
    page = run_whole_page(tmp_path, recorded, script, catches=False)
    assert page["problem"] is None and page["played"] == 22  # still flying
    assert all(call[0] != "pointer" for call in page["told"])  # (nothing was caught, so Python is not told so)


@needs_node
def test_a_demonstration_leaves_the_mouse_alone(tmp_path, recorded):
    page = run_whole_page(tmp_path, recorded, [["frames", 2], ["tap"], ["click to fly"], ["frames", 2]], search="?demo=yes", demo=True)
    assert page["problem"] is None and page["played"] == 4
    assert page["told"] == [["new game", {"demo": True}]]
