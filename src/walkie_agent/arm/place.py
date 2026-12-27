"""Where place_object puts an object down, where it stands and where it moves the hand.

place_object puts a held object on a flat top of a piece of furniture, such as a
shelf's board (decision PK-82). The hand keeps the angles of the level grasp that
picked the object, waits in front of the top's edge, goes straight in above the spot,
straight down until the object is just above the top, opens, and comes straight back
out. This module holds the plain geometry of that: which tops lie at a height the hand
reaches, which spots on them are free, and the poses for each spot. The numbers are the
[place] table of config/pick.toml (walkie_agent.arm.pick.PlaceSettings). None of it
reaches the LLM (ADR-0022), and nothing here imports ROS.

Every position is in the settings' frame, the map frame of the object memory. The robot
faces the edge squarely, and the hand goes in square to it too. A pick turns the hand
toward the object instead, along the line from the base (walkie_agent.arm.pick). In the
study behind the [place] numbers, that turn left a joint of the arm within 0.01 rad of
its limit at the shelf, and the square way kept about 0.3 rad.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from walkie_agent.arm.pick import ArmPlan, Grasp, HandPose, PickSettings, height_problem
from walkie_agent.capabilities.records import RecalledObject, Surface

# How far apart the spots tried along an edge are, in metres. They count from the robot's
# own line, so wider steps can miss a narrow gap from one place and find it from the next:
# with 0.05 m the gap chosen before a drive was gone after it (decision PK-96).
SPOT_STEP_M = 0.01
# How far below a top the centre of an object standing on it may be remembered, in metres.
BELOW_TOP_M = 0.05
# Half the width of an object the memory has no box for, in metres.
UNMEASURED_HALF_M = 0.05
# How much higher than the top below it a top must be to count as the next level, in metres.
LEVEL_GAP_M = 0.05


def levels(tops: Sequence[Surface]) -> dict[str, int]:
    """The level of each of a piece of furniture's tops, by its key, the lowest being 1.

    Tops at nearly one height, such as the two halves of a desk, share a level. People
    count a shelf's boards this way, so the LLM may name a level where a height would be
    a number it must not see (ADR-0022).
    """
    found: dict[str, int] = {}
    level, below = 0, -math.inf
    for top in sorted(tops, key=lambda top: top.z):
        if top.z - below > LEVEL_GAP_M:
            level += 1
        found[top.key] = level
        below = top.z
    return found


@dataclass(frozen=True)
class PlacePlan(ArmPlan):
    """One spot to put an object down on, with the hand's four targets.

    `top` is the key of the Surface. `spot` is where the hand lets go of the object:
    the object's centre across the floor, at the hand's height. The hand waits at
    `front`, goes straight in to `over`, straight down to `release`, and straight back
    out to `out`.
    """

    top: str
    spot: tuple[float, float, float]
    front: HandPose
    over: HandPose
    release: HandPose
    out: HandPose


def plan_places(
    settings: PickSettings,
    grasp: Grasp,
    tops: Sequence[Surface],
    objects: Sequence[RecalledObject],
    robot_x: float,
    robot_y: float,
    grip_m: float,
) -> list[PlacePlan]:
    """The free spots on `tops` within the hand's height, best first.

    `grasp` is the level grasp that holds the object, and `grip_m` how far above the
    object's bottom the hand holds it. The robot stands at, or will come from, (robot_x,
    robot_y), and each top is approached over the edge on that side. `objects` are the
    remembered objects that may stand on the tops, without the furniture itself.

    The tops nearest the middle of the hand's height range come first, where the arm has
    the most room to move, and on each top the spots nearest the robot's own line. A
    spot next to a remembered object is left out, and so is one with too little room
    under the next top above it, or whose stand-off lies closer than edge_clear_m to any
    of the tops, where the base would stand under the furniture (decision PK-84).
    """
    middle = (settings.min_reach_z_m + settings.max_reach_z_m) / 2
    release_m = grip_m + settings.place.drop_m
    plans = []
    for top in sorted(tops, key=lambda top: abs(top.z + release_m - middle)):
        standing = standing_on(tops, top, objects)
        for x, y, heading in _spots(settings, top, robot_x, robot_y):
            plan = _plan(settings, grasp, top, x, y, heading, release_m)
            if (
                height_problem(settings, plan, plan.spot[2]) is None
                and _ceiling(tops, top, x, y) - plan.over.z >= settings.place.headroom_m
                and all(
                    _gap(thing, x, y) >= settings.place.object_gap_m for thing in standing
                )
                and all(
                    other.distance_to(plan.standoff_x, plan.standoff_y) >= settings.edge_clear_m
                    for other in tops
                )
            ):
                plans.append(plan)
    return plans


def standing_on(
    tops: Sequence[Surface], top: Surface, objects: Sequence[RecalledObject]
) -> list[RecalledObject]:
    """The `objects` that stand on `top`, one of a piece of furniture's `tops`.

    One with no height may stand on any top it lies over, so it counts for each of them.
    """
    return [
        thing
        for thing in objects
        if thing.x is not None
        and thing.y is not None
        and top.contains(thing.x, thing.y)
        and (
            thing.z is None
            or top.z <= thing.z + BELOW_TOP_M < _ceiling(tops, top, thing.x, thing.y)
        )
    ]


def top_under(tops: Sequence[Surface], thing: RecalledObject, near_m: float) -> Surface | None:
    """The one of a piece of furniture's `tops` that `thing`, which has a position, stands on.

    The highest one at or below it that it lies over, else the highest one within `near_m`
    of it. The memory measured the tops at another time than the thing, and the robot may
    have corrected where it is on the map in between, so a thing at the edge can lie just
    outside its top.
    """
    near = [
        top
        for top in tops
        if top.z <= thing.z + BELOW_TOP_M and top.distance_to(thing.x, thing.y) <= near_m
    ]
    return max(near, key=lambda top: (top.contains(thing.x, thing.y), top.z), default=None)


def _ceiling(tops: Sequence[Surface], top: Surface, x: float, y: float) -> float:
    """The height of the next of `tops` above `top` at (x, y), or infinity under none.

    Only a top that covers the point counts: the higher half of a desk is no ceiling over
    the lower one.
    """
    return min(
        (other.z for other in tops if other.z > top.z and other.contains(x, y)),
        default=math.inf,
    )


def _spots(
    settings: PickSettings, top: Surface, robot_x: float, robot_y: float
) -> list[tuple[float, float, float]]:
    """The spots (x, y, heading) along the top's edge that faces the robot.

    The first is where the object lands when the robot drives straight up to the edge,
    and the others follow by their distance from it.
    """
    place = settings.place
    middle_x = sum(x for x, _ in top.outline) / len(top.outline)
    middle_y = sum(y for _, y in top.outline) / len(top.outline)

    def edge(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
        """The heading square to the edge a-b, into the top, and how far in front the robot is."""
        heading = math.atan2(a[0] - b[0], b[1] - a[1])
        cos, sin = math.cos(heading), math.sin(heading)
        if (middle_x - a[0]) * cos + (middle_y - a[1]) * sin < 0:
            heading, cos, sin = math.atan2(-sin, -cos), -cos, -sin
        return heading, (a[0] - robot_x) * cos + (a[1] - robot_y) * sin

    corners = tuple(zip(top.outline, top.outline[1:] + top.outline[:1], strict=True))
    a, b = max(corners, key=lambda ends: edge(*ends)[1])
    heading, _ = edge(a, b)
    cos, sin = math.cos(heading), math.sin(heading)

    def ahead(point: tuple[float, float]) -> float:
        return point[0] * cos + point[1] * sin

    def right(point: tuple[float, float]) -> float:
        return point[0] * sin - point[1] * cos

    front = ahead(a)
    half_depth = (max(ahead(corner) for corner in top.outline) - front) / 2
    at = front + min(place.edge_depth_m, half_depth)
    low, high = sorted((right(a), right(b)))
    margin = min(place.end_margin_m, (high - low) / 2)
    low, high = low + margin, high - margin
    first = min(max(right((robot_x, robot_y)) + place.standoff_left_m, low), high)
    steps = math.ceil((high - low) / SPOT_STEP_M)
    along = [first + step * SPOT_STEP_M for step in sorted(range(-steps, steps + 1), key=abs)]
    spots = [
        (at * cos + side * sin, at * sin - side * cos, heading)
        for side in along
        if low <= side <= high
    ]
    return [spot for spot in spots if top.contains(spot[0], spot[1])]


def _plan(
    settings: PickSettings,
    grasp: Grasp,
    top: Surface,
    x: float,
    y: float,
    heading: float,
    release_m: float,
) -> PlacePlan:
    """The plan for the spot (x, y) of `top`, with the hand `release_m` above it as it opens."""
    place = settings.place
    cos, sin = math.cos(heading), math.sin(heading)
    release_z = top.z + release_m

    def hand(back_m: float, z: float) -> HandPose:
        return HandPose(
            x=x - back_m * cos,
            y=y - back_m * sin,
            z=z,
            roll=math.radians(grasp.hand_roll_deg),
            pitch=math.radians(grasp.hand_pitch_deg),
            yaw=math.remainder(heading + math.radians(grasp.hand_yaw_offset_deg), math.tau),
            frame_id=settings.frame_id,
        )

    front_m = grasp.grasp_back_m + place.preplace_back_m
    return PlacePlan(
        standoff_x=x - place.standoff_m * cos - place.standoff_left_m * sin,
        standoff_y=y - place.standoff_m * sin + place.standoff_left_m * cos,
        heading=heading,
        top=top.key,
        spot=(x, y, release_z),
        front=hand(front_m, release_z + place.hover_m),
        over=hand(grasp.grasp_back_m, release_z + place.hover_m),
        release=hand(grasp.grasp_back_m, release_z),
        out=hand(front_m, release_z),
    )


def _gap(thing: RecalledObject, x: float, y: float) -> float:
    """How far (x, y) is from the side of a remembered object, taken as a round one."""
    half = UNMEASURED_HALF_M if thing.size is None else max(thing.size[0], thing.size[1]) / 2
    return math.hypot(thing.x - x, thing.y - y) - half
