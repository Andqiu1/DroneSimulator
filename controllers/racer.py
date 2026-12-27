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
"""

from __future__ import annotations

import math

from dataclasses import replace

from .flight_controller import FlightController, Gains

LEAN = math.radians(55.0)  # how far it may lean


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


class Racer:
    NOSE = 6.0  # rad/s of turning per rad that the nose is off the way to the point

    def __init__(self, dyn, gains: Gains | None = None):
        self.controller = FlightController.for_drone(dyn, gains or racing_gains())
        self.reset()

    def reset(self) -> None:
        self.controller.reset()

    def act(self, s, pace: float, dt: float) -> tuple[float, ...]:
        """Four motor throttles that fly at the waypoint (``s.to_waypoint`` away) at ``pace`` m/s."""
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
