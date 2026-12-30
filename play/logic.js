// The page's own small decisions, kept apart from the drawing (play.js) so that they can be checked without a
// browser: tests/test_page.py runs them with Node.js, when that is installed. Nothing here touches the page.

/**
 * What the address asks for: ?seed=7&room=small&knows=map&view=first&mode=fpv&terrain=forest&mission=courier&demo=1,
 * or a race:
 * ?race=1&laps=5&seed=7&mode=sport&demo=1&faster=1&clear=1
 * Returns the options for web_game.WebGame. A course that is not a number, or a demo that is neither yes nor
 * no, is an Error with words for the player: the page shows it instead of quietly starting some other game.
 * (Whether a room, a view, a mission or a kind of course exists is for the game itself to say: it knows the list.)
 */
export function options(search) {
  const asked = new Map();
  for (const [name, value] of new URLSearchParams(search)) asked.set(name.toLowerCase(), value.trim());
  const out = {};
  if (asked.has("seed")) {
    const seed = asked.get("seed");
    if (!/^\d{1,9}$/.test(seed)) {
      throw new Error(`the address asks for course "${seed}": a course is a whole number from 0 to 999999999, as in ?seed=7`);
    }
    out.seed = Number(seed);
  }
  for (const name of ["room", "knows", "view", "mode", "mission"]) if (asked.has(name)) out[name] = asked.get(name).toLowerCase();
  if (asked.has("terrain")) out.terrain_kind = asked.get("terrain").toLowerCase();
  if (asked.has("demo")) {
    const demo = asked.get("demo").toLowerCase();
    if (["", "1", "true", "yes", "on"].includes(demo)) out.demo = true;
    else if (!["0", "false", "no", "off"].includes(demo)) {
      throw new Error(`the address says demo=${demo}: it is ?demo=1 to watch the autopilot, and nothing at all to fly yourself`);
    }
  }
  if (asked.has("race")) {
    const race = asked.get("race").toLowerCase();
    if (["", "1", "true", "yes", "on"].includes(race)) out.race = true;
    else if (!["0", "false", "no", "off"].includes(race)) {
      throw new Error(`the address says race=${race}: it is ?race=1 for the race, and nothing at all for the delivery game`);
    }
  }
  if (asked.has("faster")) {
    const faster = asked.get("faster").toLowerCase();
    if (["", "1", "true", "yes", "on"].includes(faster)) out.faster = true;
    else if (!["0", "false", "no", "off"].includes(faster)) {
      throw new Error(`the address says faster=${faster}: it is ?faster=1 to start in the faster mode (the T key), and nothing at all to start as usual`);
    }
  }
  if (asked.has("clear")) {
    const clear = asked.get("clear").toLowerCase();
    if (["", "1", "true", "yes", "on"].includes(clear)) out.clear = true;
    else if (!["0", "false", "no", "off"].includes(clear)) {
      throw new Error(`the address says clear=${clear}: it is ?race=1&clear=1 for a race with nothing between the gates, and nothing at all for one with obstacles`);
    }
  }
  if (asked.has("laps")) {
    const laps = asked.get("laps");
    if (!/^\d{1,2}$/.test(laps) || Number(laps) < 1) {
      throw new Error(`the address asks for "${laps}" laps: a race is 1 to 99 laps, as in ?race=1&laps=5`);
    }
    out.laps = Number(laps);
  }
  return out;
}

/**
 * Which way the third-person viewer faces, given the way it faced a moment ago and the drone's nose and up
 * (each [x, y, z] in the room). It faces the way the nose points on the map. Not while the drone is going over,
 * though: half-way through a loop the nose points back the way it came, and a viewer that followed it would
 * swing right round the drone and back again. So while the drone is on its side or its back the viewer takes
 * whichever is nearer to where it was looking: the nose's way or the opposite. (With the nose straight up or
 * down, which is no way at all, it stays as it was.) The same rule as env/rendering.py's view_yaw.
 */
export function viewYaw(had, nose, up) {
  if (nose[0] * nose[0] + nose[1] * nose[1] <= 0.05) return had;
  const way = Math.atan2(nose[1], nose[0]);
  if (up[2] > 0.3) return way; // the right way up (within about 70 degrees): the nose's way, as ever
  const off = Math.atan2(Math.sin(way - had), Math.cos(way - had));
  return Math.abs(off) <= Math.PI / 2 ? way : Math.atan2(-nose[1], -nose[0]);
}

/** Does the address ask for this extra (?bench=1)? */
export function asks(search, name) {
  for (const [given] of new URLSearchParams(search)) if (given.toLowerCase() === name) return true;
  return false;
}

// One square of the map an exploring autopilot has drawn, as the panel shows it.
export const FLOOR = 0; // looked at, and nothing there: the floor shows through
export const FOG = 1; // not looked at yet, at any height
export const BUILT = 2; // something found there (how high decides how bright)

/** `seen`: has the camera looked at this square? `height`: how high it found it built up (0 = nothing). */
export function square(seen, height) {
  return height ? BUILT : seen ? FLOOR : FOG;
}

/**
 * The page's clock. The screen asks for a frame whenever it likes (60 times a second, or 144, or 20 on a slow
 * computer); the game wants exactly one tick every `tick` seconds. This says how many ticks each frame should
 * fly, and every 60 flown frames how the page is keeping up.
 */
export class Pace {
  constructor(tick, now) {
    this.tick = tick; // seconds of the game's time in one tick
    this.last = now; // when the last frame was asked for (milliseconds)
    this.owed = 0; // seconds of the game's time not yet flown
    this.hidden = false; // the page has been behind another tab since the last frame
    this.slow = false; // the last frame came more than half a second after the one before
    this.restart(now);
  }

  /** The page says it has gone out of sight: the time until the next frame is a pause, however long or short. */
  away() {
    this.hidden = true;
  }

  restart(now) {
    this.since = now;
    this.python = this.drawing = 0;
    this.frames = this.ticks = 0;
  }

  /** A frame is asked for at `now`: how many ticks should it fly? 0 (nothing new to show yet) to 4. */
  due(now) {
    let gap = now - this.last;
    this.last = now;
    const long = gap > 500;
    if (this.hidden || (long && !this.slow)) {
      // A pause: the page was still loading, or was hidden behind another tab (it says so with away(), and a
      // single long gap out of nowhere is taken for the same). That time is not owed to the game, and it says
      // nothing about how fast this computer is: start counting afresh.
      this.restart(now);
      this.owed = 0;
      gap = 0;
    }
    // Two long gaps running are no pause: this computer takes that long over every frame. That time counts,
    // or the game would never fly at all and the line under the picture would never say why.
    this.slow = long && !this.hidden;
    this.hidden = false;
    // Normally one tick per frame. On a screen that shows more than 60 frames a second some frames have
    // nothing new to show; on a computer that cannot keep up, a frame flies two to four ticks, so that the
    // drone still flies at its real speed instead of in slow motion.
    this.owed = Math.min(0.1, this.owed + gap / 1000);
    const ticks = Math.min(4, Math.floor(this.owed / this.tick + 0.5));
    if (ticks < 1) return 0;
    this.owed = Math.max(-this.tick, this.owed - ticks * this.tick);
    return ticks;
  }

  /**
   * A frame of `ticks` ticks has been flown (`python` ms in all) and drawn (`drawing` ms). Every 60th time
   * this returns the line for under the picture; otherwise null. The game's clock only moves when Python
   * flies a tick, so a computer that cannot fly sixty a second shows the game in slow motion: the line says
   * so, instead of leaving it a puzzle.
   */
  spent(now, ticks, python, drawing) {
    this.python += python / ticks;
    this.drawing += drawing;
    this.ticks += ticks;
    if (++this.frames < 60) return null;
    const seconds = Math.max(1e-3, (now - this.since) / 1000);
    const pace = Math.min(1, (this.ticks * this.tick) / seconds);
    const slow = pace < 0.93 ? ` · the game is running at ${Math.round(100 * pace)}% of its real speed on this computer` : "";
    const line =
      `Python ${(this.python / this.frames).toFixed(1)} ms a tick · drawing ${(this.drawing / this.frames).toFixed(1)} ms` +
      ` · ${(this.frames / seconds).toFixed(0)} frames a second${slow}`;
    this.restart(now);
    return line;
  }
}
