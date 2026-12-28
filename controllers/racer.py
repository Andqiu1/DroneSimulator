"""The racing pilot: flies at a point, at a speed, as hard as the drone will go.

    racer = Racer(env.dyn)
    motors = racer.act(readings, pace, dt)        # readings.to_waypoint is where the point is

It is the same flight controller that flies everything else
(controllers/flight_controller.py), allowed to lean much further: 55 degrees
instead of 30, which is 14 m/s^2 sideways instead of 5.7. What it is told is
what the racing line's guide works out (env/race.py): a point on the line a
little way ahead, and the speed the line is flown at there. It flies at the
point at that speed, and keeps its nose pointing the way it is going.

It knows nothing about gates. A drone that follows the line goes through
them, because the line does.

**In a hurry** (``Racer(dyn, hurry=True)``) it flies the same line faster
than the line says, by leaning further. How far depends on its battery: a
leaning drone needs more thrust to stay up (1 / cos(lean) times its
weight), and a battery that is running down has less to give. So it reads
the battery's voltage, works out the thrust it has, and leans as far as
that thrust can hold it up, and a little further: 70 degrees at most, on a
full battery, and never less than the 55 it leans anyway. A bend that the
line takes at 13 m/s^2 sideways, it can take at g * tan(lean): 27 m/s^2 at
70 degrees. Speed in a bend goes with the square root of that, so it flies
sqrt(g * tan(lean) / 13) times the pace it is given: 1.44 times at 70
degrees, 1.04 times at 55. And it is quicker about changing its lean
(``hurried_gains``), which is what keeps it on the line at that speed.

Up and down are another matter. Leaning does nothing for a climb, and a
drone can only come down as fast as letting go of its thrust lets it fall.
So where the way to the point is steep, it hurries only as far as keeps
its climb or its sink to 4 m/s (``STEEP``), and where even the pace it is
given asks for more than that, it flies at that pace. teach.py's faster
racing lesson has this pilot for a teacher.
"""

from __future__ import annotations

import math

from dataclasses import replace

from env.race import GRIP

from .flight_controller import FlightController, Gains

LEAN = math.radians(55.0)  # how far it may lean
HURRY_LEAN = math.radians(70.0)  # in a hurry: how far it may lean at most, on a battery that can hold it there
COUNTS_ON = 1.1  # in a hurry: it leans until staying up would take this many times the thrust its battery has
STEEP = 4.0  # m/s: in a hurry, it does not hurry into a climb or a sink faster than this


def racing_gains() -> Gains:
    """The flight controller's settings for racing: it may lean further, and turn its nose faster.

    And it keeps no running total of how far its turning has been off (``yaw_rate_i``). Flying a race the
    total stays near nothing, and does nothing (the same laps to the hundredth of a second with it or
    without). But asked what it would do while another pilot flies, one that turns a little slower than it
    would, the total runs up to its limit and stays there, and the answer is full twist for no reason the
    other pilot could see.
    """
    return Gains(max_tilt=LEAN, max_yaw_rate=4.0, yaw_rate_i=0.0)


def shown_gains() -> Gains:
    """The racing pilot as a teacher (teach.py): with nothing at all kept from one moment to the next.

    A network remembers nothing between steps, so it can only learn answers that follow from what it is shown
    at that moment. The flight controller's other running totals (for rolling and pitching, ``rate_i``) are
    worth about 3% of a lap to the pilot when it flies. Asked what it would do while a student flies, they
    fill up with the student's mistakes, and its answers then depend on a past the student cannot see. So
    the teacher flies, and answers, without them: a little slower, and the same every time.
    """
    return replace(racing_gains(), rate_i=0.0)


def hurried_gains() -> Gains:
    """The racing pilot in a hurry (``Racer(dyn, hurry=True)``): quicker about changing its lean.

    Flying a bend faster means leaning into it sooner and coming out of the lean sooner. With the flight
    controller's usual settings the lean arrives late, and the drone runs wide: over thirty courses at 1.4
    times the line's pace it came within half a metre of a gate's frame, where the racing pilot at its own
    pace keeps 1.1 m away. Asking for a lean nearly twice as hard (``angle_p`` 8 instead of 4.5), and
    letting it roll and pitch faster to get there (``max_rate`` 10 rad/s instead of 6), put it back to
    1.1 m at that speed, and took two seconds off a race.

    It keeps nothing from one moment to the next either (``shown_gains``): it is a teacher (teach.py).
    ``max_tilt`` here is only the most it ever leans. In flight it is set at every step, from the battery
    (``Racer.lean``). ``lean_thrust``: leaning 70 degrees takes 2.9 times the thrust that hovering does,
    and the flight controller turns thrust up for a lean by no more than 2 unless it is told to (that is a
    lean of 60 degrees, further than anything else leans on purpose). Left at 2, this pilot flew its
    hardest bends a third short of the thrust it was asking for, and slid as much as 3 m wide of the line
    (2 m, once it was told).
    """
    return replace(shown_gains(), max_tilt=HURRY_LEAN, angle_p=8.0, max_rate=10.0, lean_thrust=1.0 / math.cos(HURRY_LEAN))


class Racer:
    NOSE = 6.0  # rad/s of turning per rad that the nose is off the way to the point

    def __init__(self, dyn, gains: Gains | None = None, hurry: bool = False):
        if hurry:  # (a copy of the settings: the lean in them is changed as it flies)
            gains = replace(gains or hurried_gains())
        self.controller = FlightController.for_drone(dyn, gains or racing_gains())
        self.hurry = hurry
        self.reset()

    def reset(self) -> None:
        self.controller.reset()

    def lean(self, volts: float) -> float:
        """In a hurry: how far it may lean (rad) with the battery at this voltage.

        Leaning by an angle, the rotors have to push 1 / cos(angle) times the drone's weight to keep it up.
        What they can push goes with the voltage squared (the same sum the flight controller's mixer does).
        It leans as far as ``COUNTS_ON`` times that would hold: a little further than it could stay up at
        for long, because a bend does not last long, and it climbs back what a bend cost it on the next
        straight. Never further than ``HURRY_LEAN``, and never less than the racing pilot's own ``LEAN``.
        """
        c = self.controller
        thrust = 4.0 * c.max_thrust * (volts / c.full_voltage) ** 2  # N: all four rotors flat out, on the battery as it is
        holds = math.acos(min(1.0, c.mass * c.gravity / max(1e-9, COUNTS_ON * thrust)))
        return min(HURRY_LEAN, max(LEAN, holds))

    def haste(self, lean: float) -> float:
        """In a hurry: how many times the pace it is given it flies at, when it may lean this far (rad).

        The line's speeds are what a sideways acceleration of ``GRIP`` allows in each bend (env/race.py).
        Leaning this far it can pull g * tan(lean), and speed in a bend goes with the square root of that.
        """
        return math.sqrt(self.controller.gravity * math.tan(lean) / GRIP)

    def hurried(self, pace: float, lean: float, to_waypoint) -> float:
        """In a hurry: the speed it flies at (m/s) when it is given ``pace``, may lean ``lean`` and the point is there.

        ``haste`` times the pace, except up and down hill. Flown 1.4 times as fast, a line that drops four
        metres in a second and a half drops them in one, and the drone cannot fall that fast: on one course
        in sixty it came to the next gate 2 m above the line, and passed 0.2 m under the frame's top bar. So
        it hurries only as far as keeps its climb or its sink to ``STEEP``. (Where the pace itself asks for
        more than that, the pace is what it flies: never slower than it is told.)
        """
        fast = self.haste(lean) * pace
        dx, dy, dz = to_waypoint
        far = math.sqrt(dx * dx + dy * dy + dz * dz)
        if far > 1e-6 and fast * abs(dz) / far > STEEP:
            fast = max(min(pace, fast), STEEP * far / abs(dz))
        return fast

    def act(self, s, pace: float, dt: float) -> tuple[float, ...]:
        """Four motor throttles that fly at the waypoint (``s.to_waypoint`` away) at ``pace`` m/s."""
        if self.hurry:
            self.controller.gains.max_tilt = self.lean(s.voltage)
            pace = self.hurried(pace, self.controller.gains.max_tilt, s.to_waypoint)
        dx, dy, dz = s.to_waypoint
        far = math.sqrt(dx * dx + dy * dy + dz * dz)
        if far < 1e-6:
            return self.controller.fly_velocity(s, (0.0, 0.0, 0.0), dt)
        velocity = (pace * dx / far, pace * dy / far, pace * dz / far)
        # Nose toward the point (unless it is almost straight above or below: then any heading will do).
        turn = 0.0
        if math.hypot(dx, dy) > 0.5:
            off = math.atan2(dy, dx) - s.euler[2]
            off = math.atan2(math.sin(off), math.cos(off))
            most = self.controller.gains.max_yaw_rate
            turn = max(-most, min(most, self.NOSE * off))
        # It turns from where its nose is now, not from where it meant its nose to be by now. (The flight
        # controller keeps a heading of its own, moved on by the turn it is asked for. Turning is the weakest
        # thing a quadcopter does, so in a hard corner the nose falls behind that heading, and the pilot would
        # go on turning after the corner to catch it up. And a pilot that is only asked what it would do, while
        # another flies (teach.py), would be answering for a heading the drone was never on: nothing anyone
        # watching could learn from.)
        self.controller.yaw_target = s.euler[2]
        return self.controller.fly_velocity(s, velocity, dt, yaw_rate=turn, learn=(False, False))
