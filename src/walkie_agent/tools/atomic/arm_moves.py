"""The moves that pick_object and place_object share, on ctx.base and ctx.arms.

Each skill plans a stand-off pose and a few hand poses of its own (arm.pick,
arm.place), and both then drive to that stand-off, clear the other arm out of the way,
reach pose by pose and bring both arms home. An error keeps its code and its class on
the way up, so a GoalFailed, after which the next goal may go, stays one. Every message
from an arm goal still ends with the arm sentence (ADR-0024).
"""

import logging
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple, TypeVar

from walkie_agent.arm.pick import (
    AT_STANDOFF_DEG,
    AT_STANDOFF_M,
    NEAR_STANDOFF_DEG,
    NEAR_STANDOFF_M,
    ArmPlan,
    HandPose,
    PickSettings,
    relative_move,
)
from walkie_agent.capabilities import Ctx, HeldBox, Pose2D, RecalledObject, Surface
from walkie_agent.capabilities.guards import MAX_MOVE_M
from walkie_agent.errors import ErrorCode, GoalFailed, GoalNotStarted, StepError

logger = logging.getLogger(__name__)

P = TypeVar("P", bound=ArmPlan)

# How far apart the points of a drive's way are checked against the furniture's tops,
# and how much closer to a top than its start a drive that starts too close may come,
# in metres.
WAY_STEP_M = 0.05
CLOSER_M = 0.01
# Half the base's length and width, in metres: the footprint that walkie-ros gives Nav2,
# taken as a rectangle, and the 0.02 m that the global costmap adds around it.
BASE_HALF_M = (0.32, 0.26)
# The room beside a remembered object, in metres, from which on a stand-off pose counts as
# roomy. In the simulation Nav2 drove between two stools in 5 to 17 s with this much on
# each side, and no faster with more (decision PK-98).
ROOM_M = 0.10
# A thing whose bottom is this high or higher, in metres, is above the base, which is 0.33 m
# high with a thin column on it. The limit lies above a seat, since the memory may not have
# seen the legs of a chair, and below a table's top.
ABOVE_BASE_M = 0.60
# How many remembered objects, nearest the target first, may stand where the base would.
AROUND_LIMIT = 50
# How far apart two stand-off poses are at least, in metres, for the second to be worth a
# drive once the first has failed. Nav2 would fail a neighbour for the same reason.
SPOTS_APART_M = 0.15
# Where the arm that does not reach goes once the base stands at the stand-off pose,
# before the reach. The straight moves of the arm with the lift can lower the lift by
# over 0.1 m, and the other arm hangs from the same column: at home its fingers then
# touch the base, and MoveIt cuts the approach short (walkie-ros sim_bottle_pick.py
# tucks the left arm the same way).
OTHER_ARM_POSE = "standby"
_OTHER_ARM = {"left": "right", "right": "left"}
# Where both arms end, held object or not: the one offered pose that is safe for
# driving with an object in the hand (walkie-agent-v2 carried objects in it).
HOME_POSE = "home"
# How often a straight move that MoveIt finds no path for is tried, and the pause between
# two tries, in seconds. In the simulation the forearm sometimes touched an octomap voxel at
# the table's edge after the close. The commander then clears the octomap, which also ends
# the fingers' allowance in MoveIt, and the lift is refused for the can in the hand. The
# next try sets the allowance again (RosArms.reach), and the voxel is gone (decision
# PK-86).
STRAIGHT_TRIES = 3
REPLAN_S = 3.0
# The same for the move home that keeps the fingers' allowance, which a cleared octomap ends
# in the same way.
HOME_TRIES = 2
# How far the hand may be from the pose it should be at, in metres, before a pick moves it in
# or a place lets go. The commander takes a straight move that covered 90 % of its way for a
# success, which leaves the hand up to 0.025 m short of the spot.
HAND_TOLERANCE_M = 0.03
# A hand that ends further than this from where the whole-body reach should have put it, in
# metres, is not lined up, and one still this far off after that stops the skill. In the
# simulation the hand ended up to 0.09 m off when the reach pushed the base a little, and
# 0.16 to 0.28 m off with the hand under the table's edge (decision PK-100). Nobody then
# knows what a straight move would run into.
LINE_UP_MAX_M = 0.10


def distance(pose: Pose2D, plan: ArmPlan) -> float:
    """How far `pose` stands from the plan's stand-off pose, in metres."""
    return math.hypot(plan.standoff_x - pose.x, plan.standoff_y - pose.y)


def spots_apart(plan: ArmPlan, other: ArmPlan) -> float:
    """How far apart the stand-off poses of two plans are, in metres."""
    return math.hypot(plan.standoff_x - other.standoff_x, plan.standoff_y - other.standoff_y)


def near(pose: Pose2D, plan: ArmPlan) -> bool:
    """Whether `pose` is within NEAR_STANDOFF_M and NEAR_STANDOFF_DEG of the plan's stand-off."""
    return _within(pose, plan, NEAR_STANDOFF_M, NEAR_STANDOFF_DEG)


def _there(pose: Pose2D, plan: ArmPlan) -> bool:
    """Whether a base at `pose` needs no drive to the plan's stand-off."""
    return _within(pose, plan, AT_STANDOFF_M, AT_STANDOFF_DEG)


def _within(pose: Pose2D, plan: ArmPlan, away_m: float, turned_deg: float) -> bool:
    turn = math.degrees(math.remainder(plan.heading - pose.yaw, math.tau))
    return distance(pose, plan) <= away_m and abs(turn) <= turned_deg


class _Room(NamedTuple):
    """The room beside the base at a stand-off pose: `m` in whole centimetres, up to ROOM_M.

    `thing` is the remembered object that leaves no more than that, or None at ROOM_M. `m`
    is below 0 where the object stands in the pose.
    """

    m: float
    thing: RecalledObject | None


def roomiest_first(ctx: Ctx, plans: Sequence[P], target: RecalledObject) -> list[P]:
    """`plans` by the room at their stand-off poses, and in their order where that is equal.

    Nav2 tries for minutes to reach a pose that a stool stands on (decision PK-95), and
    can take over a minute to reach one in a narrow gap (decision PK-98). Such a plan is
    kept, since the object may be gone by now. The pose where the base already stands, so
    that it needs no drive, counts as roomy. A memory that cannot be read leaves the order
    as it is.
    """
    room = _room_around(ctx, target)
    here = ctx.base.pose()

    def rank(plan: P) -> float:
        return -(ROOM_M if _there(here, plan) else room(plan).m)

    ordered = sorted(plans, key=rank)
    if ordered[0] is not plans[0]:
        thing = room(plans[0]).thing
        logger.info(
            "The first stand-off, (%.2f, %.2f), has %.2f m of room beside the %s (object %s). "
            "(%.2f, %.2f), with %.2f m or more, goes before it.",
            plans[0].standoff_x,
            plans[0].standoff_y,
            room(plans[0]).m,
            thing.name,
            thing.id,
            ordered[0].standoff_x,
            ordered[0].standoff_y,
            -rank(ordered[0]),
        )
    return ordered


def _room_around(ctx: Ctx, target: RecalledObject) -> Callable[[ArmPlan], _Room]:
    """A function that gives the room that the remembered objects leave at a plan's stand-off.

    Not `target` nor the furniture under it, whose tops the callers check, and not what is
    above the base (_above_base). With a memory that cannot be read every pose is roomy.
    """
    try:
        around = ctx.object_memory.search("", limit=AROUND_LIMIT, near=(target.x, target.y))
    except StepError as error:
        if error.code is ErrorCode.CANCELLED:
            raise
        logger.warning("Could not read what stands around object %s: %s", target.id, error)
        around = ()
    others = [
        thing
        for thing in around
        if thing.id not in (target.id, target.on_id) and not _above_base(thing)
    ]

    def room(plan: ArmPlan) -> _Room:
        # In whole centimetres, so that equal gaps keep their order (roomiest_first).
        beside = (_Room(round(_room_beside(thing, plan), 2), thing) for thing in others)
        return min((_Room(ROOM_M, None), *beside), key=lambda found: found.m)

    return room


def _above_base(thing: RecalledObject) -> bool:
    """Whether the thing is too high for the base to touch, as a cup on a table is.

    A thing on furniture is, however low that is: the base meets the furniture first, which
    counts itself. So is one with its bottom at ABOVE_BASE_M or higher, for a cup on a table
    whose top the memory has not measured, or a screen on a wall.
    """
    if thing.on_id is not None:
        return True
    return (
        thing.z is not None
        and thing.size is not None
        and thing.z - thing.size[2] / 2 >= ABOVE_BASE_M
    )


def _room_beside(thing: RecalledObject, plan: ArmPlan) -> float:
    """How far the thing's box is from the base at the plan's stand-off, seen from above.

    In metres, along the side of either rectangle where they are furthest apart. Below 0
    they overlap along every side, which is when two rectangles meet.
    """
    if thing.x is None or thing.y is None or thing.size is None:
        return math.inf
    dx, dy = thing.x - plan.standoff_x, thing.y - plan.standoff_y
    yaw = thing.yaw or 0.0
    boxes = (
        (*BASE_HALF_M, plan.heading),
        (thing.size[0] / 2, thing.size[1] / 2, yaw),
    )

    def apart_along(angle: float) -> float:
        halves = sum(
            length * abs(math.cos(angle - turn)) + width * abs(math.sin(angle - turn))
            for length, width, turn in boxes
        )
        return abs(dx * math.cos(angle) + dy * math.sin(angle)) - halves

    return max(apart_along(turn + side) for *_, turn in boxes for side in (0.0, math.pi / 2))


def drive_to_one(
    ctx: Ctx,
    plans: Sequence[ArmPlan],
    target: RecalledObject,
    purpose: str,
    tops: Sequence[Surface],
    clear_m: float,
) -> None:
    """Drive to the stand-off pose of the first of `plans` that the base reaches.

    A plan whose drive Nav2 ended without success (GoalFailed) gives way to the next,
    unless the base stopped near its stand-off pose (near), and so does one further
    than one relative move allows, or whose straight way comes closer than `clear_m` to
    one of `tops`, the furniture's flat tops (way_clear). Any other error ends the drive
    with its code: after a goal whose state is unknown the base may still be driving, so
    neither its pose nor the next goal is any use (S2-9). Each plan goes to ctx.display,
    drawn for `target`, before its drive. SKILL_FAILED when no plan is reached; `purpose`
    says there what the spot was for, such as "pick up the bottle from".

    A failed drive can take minutes. So once one has failed, a pose that a remembered
    object leaves little room at is not tried any more, and the answer names the object
    (decision PK-97). Nor is one within SPOTS_APART_M of a roomy pose whose drive failed:
    nothing explains that failure, and the neighbour has the same cause near it.
    """
    failures: list[str] = []
    failed: list[ArmPlan] = []
    in_the_way: RecalledObject | None = None
    # What stands around, read again after each failed drive.
    room: Callable[[ArmPlan], _Room]
    for plan in plans:
        if failed:
            thing = room(plan).thing
            if thing is not None:
                in_the_way = in_the_way or thing
                continue
            if any(
                spots_apart(plan, other) < SPOTS_APART_M and room(other).thing is None
                for other in failed
            ):
                continue
        here = ctx.base.pose()
        if distance(here, plan) > MAX_MOVE_M:
            failures.append("a spot too far for one move")
            continue
        if not way_clear(here, plan, tops, clear_m):
            logger.info(
                "No drive to a spot to %s at heading %.2f: the way there leads under the "
                "furniture's top or too close to it.",
                purpose,
                plan.heading,
            )
            failures.append("the way there leads too close to the furniture")
            continue
        if _there(here, plan):
            return
        forward, left, turn = relative_move(
            here.x, here.y, here.yaw, plan.standoff_x, plan.standoff_y, plan.heading
        )
        ctx.display.show_pick(plan, target, "driving to the stand-off")
        try:
            ctx.base.move_relative(forward, left, turn)
        except GoalFailed as error:
            if near(ctx.base.pose(), plan):
                logger.info(
                    "The drive to a spot to %s at heading %.2f failed close to its goal; "
                    "Walkie goes on from there: %s",
                    purpose,
                    plan.heading,
                    error,
                )
                return
            logger.info(
                "The drive to a spot to %s at heading %.2f failed: %s", purpose, plan.heading, error
            )
            failures.append(error.message.rstrip("."))
            failed.append(plan)
            room = _room_around(ctx, target)
            in_the_way = room(plan).thing or in_the_way
            continue
        except StepError as error:
            if error.code is not ErrorCode.TIMEOUT:
                raise
            in_the_way = _room_around(ctx, target)(plan).thing
            if in_the_way is None:
                raise
            raise StepError(error.code, f"{error.message} {_ask_to_move(in_the_way)}") from error
        return
    tries = "1 try" if len(failures) == 1 else f"{len(failures)} tries"
    why = f"The last one: {failures[-1]}." if in_the_way is None else _ask_to_move(in_the_way)
    raise StepError(
        ErrorCode.SKILL_FAILED, f"Walkie could not reach a spot to {purpose}, after {tries}. {why}"
    )


def _ask_to_move(thing: RecalledObject) -> str:
    """The end of an answer about a drive that `thing` stood in the way of."""
    return (
        f"The {thing.name} is too close to where Walkie has to stand. Ask the person to move "
        "it away, then try again."
    )


def way_clear(here: Pose2D, plan: ArmPlan, tops: Sequence[Surface], clear_m: float) -> bool:
    """Whether the straight way from `here` to the stand-off keeps `clear_m` from each top.

    A base that already stands closer to a top may drive on as long as it comes no
    closer, but never under the top. Nav2 drives about straight over floor it takes for
    free, and a table's top is floor to its 2D lidar, so the way under a table is refused
    here (decision PK-84).
    """
    steps = math.ceil(distance(here, plan) / WAY_STEP_M)
    points = [
        (
            here.x + (plan.standoff_x - here.x) * step / steps,
            here.y + (plan.standoff_y - here.y) * step / steps,
        )
        for step in range(1, steps + 1)
    ]
    for top in tops:
        # At least CLOSER_M, since distance_to is 0 anywhere under the top.
        least = max(CLOSER_M, min(clear_m, top.distance_to(here.x, here.y) - CLOSER_M))
        if any(top.distance_to(x, y) < least for x, y in points):
            return False
    return True


def hand_holds(ctx: Ctx, arm: str, when: str) -> bool | None:
    """Whether the `arm` gripper holds something by its grasp band; None when unread.

    `when` goes to the log of a read that failed, such as "before the pick".
    """
    try:
        reading = ctx.arms.read()
    except StepError as error:
        if error.code is ErrorCode.CANCELLED:
            raise
        logger.warning("Could not read the %s gripper %s: %s", arm, when, error.message)
        return None
    gripper = next((found for found in reading.grippers if found.arm == arm), None)
    return None if gripper is None else gripper.in_grasp_band


def raise_arm(ctx: Ctx, settings: PickSettings, refused: str) -> None:
    """Move the reaching arm to HOME_POSE with the lift at home_lift_m, before the reach.

    With the lift low, the hanging hand is at the height of a chair's seat, and the reach
    swings it forward from there. In the Chula simulation it then hooked on the stool
    beside the table and turned the base (decision PK-101). At home the hand hangs within
    the base's footprint, so raising it straight up clears the seat first. `refused` starts
    the message of a failure: what Walkie did not do because of it.
    """
    arm = settings.arm
    try:
        ctx.arms.move_to(HOME_POSE, arm, lift_m=settings.home_lift_m)
    except StepError as error:
        raise type(error)(
            error.code, f"{refused}: it could not raise the {arm} arm first. {error.message}"
        ) from None


def clear_other_arm(ctx: Ctx, arm: str, refused: str) -> None:
    """Move the arm that does not reach to OTHER_ARM_POSE, out of the way of `arm`.

    `refused` starts the message of a failure: what Walkie did not do because of it.
    """
    other = _OTHER_ARM[arm]
    try:
        ctx.arms.move_to(OTHER_ARM_POSE, other)
    except StepError as error:
        raise type(error)(
            error.code,
            f"{refused}: it could not move the {other} arm out of the way first. {error.message}",
        ) from None


def reach(
    ctx: Ctx,
    settings: PickSettings,
    pose: HandPose,
    prefix: str,
    *,
    whole_body: bool = False,
    cartesian: bool = False,
    touch: bool = False,
    clear_of: Surface | None = None,
    holding: HeldBox | None = None,
    ready: Callable[[], object] | None = None,
) -> None:
    """One reach of the settings' arm, with `prefix` before its error's message.

    The way there keeps out of the furniture top `clear_of`, if given, and takes the
    object `holding` along in the hand, if given. A move that MoveIt found no path for
    (GoalNotStarted) is sent again after a pause: a straight move STRAIGHT_TRIES times in
    all, and any other once more if it took `holding` along. The last try goes without
    `holding`: when the cameras sense more of the object than its box holds, the box itself
    is in collision with it. The error of the last try keeps its code and its class, and its
    message still ends with the arm sentence. `ready` runs right before each goal
    (Arms.reach), and its error passes without `prefix`: no goal was sent, so the reach did
    not fail.
    """
    timeout_s = settings.reach_timeout_s if whole_body else settings.cartesian_timeout_s
    refused: list[StepError] = []
    check = None
    if ready is not None:
        call = ready

        def check() -> None:
            try:
                call()
            except StepError as error:
                refused.append(error)
                raise

    tries = STRAIGHT_TRIES if cartesian else 1 if holding is None else 2
    for tries_left in reversed(range(tries)):
        try:
            ctx.arms.reach(
                settings.arm,
                pose,
                whole_body=whole_body,
                cartesian=cartesian,
                touch=touch,
                clear_of=clear_of,
                holding=holding if tries_left else None,
                timeout_s=timeout_s,
                ready=check,
            )
            return
        except StepError as error:
            if refused and error is refused[0]:
                raise
            if not tries_left or not isinstance(error, GoalNotStarted):
                raise type(error)(error.code, f"{prefix}{error.message}") from None
            logger.info("Trying the reach again in %g s: %s", REPLAN_S, error)
        pause(ctx, REPLAN_S, "the wait before the reach is tried again")


def reach_and_line_up(
    ctx: Ctx,
    settings: PickSettings,
    pose: HandPose,
    prefix: str,
    within_m: float,
    clear_of: Surface | None,
    holding: HeldBox | None = None,
) -> float | None:
    """The whole-body reach to `pose`, and a straight move there when the hand ended beside it.

    The way there keeps out of `clear_of`, the top under `pose`, when the memory holds it.
    Both moves take the object `holding` along in the hand, if given.
    The commander reports success for a whole-body reach whose hand ended centimetres
    beside its goal. The reach moves the base too and takes up to a minute, and the pose is
    fixed to the map, on which the robot may correct where it is meanwhile (decisions
    PK-87 and PK-99). So the hand's own position is read, and a hand further than `within_m`
    from the pose gets one straight move to it. One whose position cannot be read gets
    none, since nobody knows how far that would go. Returns how far off the hand is in the
    end, as off_by gives it. A failed move raises reach's error, with `prefix`. A hand more
    than LINE_UP_MAX_M off, after either move, is a plain SKILL_FAILED and no GoalFailed, so
    no caller sends a move after it: the arm may be caught on something.
    """
    reach(ctx, settings, pose, prefix, whole_body=True, clear_of=clear_of, holding=holding)
    off = off_by(ctx, settings.arm, pose)
    if off is not None and within_m < off <= LINE_UP_MAX_M:
        logger.info("Lining the hand up with a straight move.")
        reach(ctx, settings, pose, prefix, cartesian=True, holding=holding)
        off = off_by(ctx, settings.arm, pose)
    if off is not None and off > LINE_UP_MAX_M:
        raise StepError(
            ErrorCode.SKILL_FAILED,
            f"{prefix}the hand stopped {off:.2f} m away from where it should be, so something may "
            "have caught the arm. Ask a person to check the arm before it moves again. "
            f"{ctx.arms.state().sentence()}",
        )
    return off


def off_by(ctx: Ctx, arm: str, pose: HandPose) -> float | None:
    """How far the `arm` hand is from `pose`, in metres; None when that cannot be read."""
    try:
        at = ctx.arms.hand_position(arm, pose.frame_id)
    except StepError as error:
        if error.code is ErrorCode.CANCELLED:
            raise
        logger.warning("Could not read where the hand is: %s", error)
        return None
    off = math.dist(at, (pose.x, pose.y, pose.z))
    logger.info("The hand is %.3f m from where the move should have ended.", off)
    return off


def pause(ctx: Ctx, seconds: float, what: str) -> None:
    """Wait `seconds` with nothing moving. A stop ends the wait with its CANCELLED."""
    try:
        ctx.cancel.wait_for(lambda: False, seconds, what)
    except StepError as error:
        if error.code is not ErrorCode.TIMEOUT:
            raise


def go_home(ctx: Ctx, settings: PickSettings, prefix: str, *, touch: bool = True) -> None:
    """Move the reaching arm home with the lift at home_lift_m, then the other arm home.

    The straight moves may have lowered the lift so far that the arm's home pose
    touches the base, so the first move also raises the lift. With `touch` it keeps the
    fingers' octomap allowance: right after the last straight move the octomap still has
    voxels at the hand, and MoveIt finds the start state in collision without it. That move
    is sent again after a pause when MoveIt found no path for it, HOME_TRIES times in all.
    The second move ends the allowance. An error keeps its code and class, with `prefix`
    before its message.
    """
    arm = settings.arm
    try:
        for tries_left in reversed(range(HOME_TRIES if touch else 1)):
            try:
                ctx.arms.move_to(HOME_POSE, arm, lift_m=settings.home_lift_m, touch=touch)
                break
            except GoalNotStarted as error:
                if not tries_left:
                    raise
                logger.info("Trying the move home again in %g s: %s", REPLAN_S, error)
            pause(ctx, REPLAN_S, "the wait before the move home is tried again")
        ctx.arms.move_to(HOME_POSE, _OTHER_ARM[arm])
    except StepError as error:
        raise type(error)(error.code, f"{prefix}{error.message}") from None


def then_touch_off(ctx: Ctx, what: str, moves: Callable[[], str]) -> str:
    """The answer of `moves`, with the fingers' octomap allowance turned off, however it ended.

    `moves` turns the allowance on for the moves that touch what the cameras sense, and
    its last move home turns it off. But a failed step, a stop, or any other error ends
    `moves` with the allowance on, and the commander keeps it for every motion after, of
    any tool. So ctx.arms.restore_touch() runs on every path out: after an answer, a
    StepError (CANCELLED from a stop included) or any other exception. It sends no
    motion and goes through a stop. `what` names the moves in the log.

    If the reset fails, the skill fails too: the reset's error leads the message,
    which still ends with the arm sentence, under the original error's code and
    class, or, after an answer, under the reset's own code. Another exception
    keeps its type and gets the failure as a note. ctx.arms then knows the
    allowance's state as unknown, so its next motion first turns the allowance to
    what that motion needs and is refused if the commander does not confirm it.
    """
    error: BaseException | None = None
    answer = ""
    try:
        answer = moves()
    except BaseException as raised:
        error = raised
        raise
    finally:
        _touch_off(ctx, what, error, answer)
    return answer


def _touch_off(ctx: Ctx, what: str, error: BaseException | None, answer: str) -> None:
    """Turn the allowance off after the moves; raise if that fails (then_touch_off)."""
    try:
        ctx.arms.restore_touch()
        return
    except Exception as failure:  # Any failure: the skill's own outcome must survive it.
        logger.error("Could not turn off allow_gripper_vs_octomap after %s: %r", what, failure)
        if isinstance(failure, StepError):
            code, why = failure.code, failure.message.rstrip(".")
        else:
            code, why = ErrorCode.INTERNAL, "the reset failed"
    note = (
        "Walkie could not turn off its fingers' allowance to touch what its cameras sense: "
        f"{why}. Its next motion of an arm or a gripper sets the allowance again first, and "
        "moves only if that works."
    )
    if error is None:
        raise StepError(code, f"{note} {answer}")
    if isinstance(error, StepError):
        raise type(error)(error.code, f"{note} {error.message}") from None
    error.add_note(note)
