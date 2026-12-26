"""The web page's own JavaScript (play/), run without a browser.

tests/test_web.py checks the Python the page runs. This file checks the page's own code, as far as that can
be done with no browser: play/logic.js (what the address asks for, the page's clock, what each square of the
map shows) is run for real, and so is the function in play/play.js that paints the map, on a map the
simulator drew. That needs Node.js. Where it is not installed these checks are SKIPPED, and pytest says so:
the page's JavaScript has then not been checked at all.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from game import OWN_MAP, SPORT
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
    for (const [frames, gap, python] of stretches) {
      let ticksHere = 0;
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
    names = {name.strip() for name in asked.group(1).split(",") if name.strip()}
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
    ]
    quick, fast_screen, slow, too_slow, hidden = run_page(tmp_path, {"clocks": clocks})["clocks"]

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
