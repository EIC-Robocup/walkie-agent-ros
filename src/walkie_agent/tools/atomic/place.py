"""place_object: put the held object down on a piece of furniture (decision PK-82), and
list_levels: what stands on each level of one, to choose from (decision PK-83).

The object memory says what the hand holds, how it was picked, where the furniture's
flat tops are and what stands on them. walkie_agent.arm.place turns that into free spots
within the hand's height, each with a stand-off pose and four hand poses. The atomic
then drives up, looks at the furniture for a moment, raises the other arm out of the way,
reaches to in front of the top's edge, moves straight in and straight down, opens the
hand, comes straight back out and brings both arms home. The numbers are the [place]
table of config/pick.toml.

The LLM gives the furniture's name and, when it matters, the level of a shelf. It never
sees a position or a height (ADR-0022). Which level suits an object is the LLM's choice,
or the person's (decision PK-83): list_levels gives what was seen on each level and
whether the hand can put something there. A level that is full or out of reach is
refused with the levels that work, and never swapped for another one.

What is remembered on the tops is read again after the drive and right before the reach.
An object Walkie never saw is not in the memory, so a spot counts as free when nothing is
remembered there, not when it was seen empty.

After each move that must have ended in the right place, the hand's own pose is read
(Arms.hand_position), because the commander reports success for a straight move that
stopped short. A hand that ends beside the spot in front of the edge gets one straight
move to it (decision PK-87). The hand opens only within HAND_TOLERANCE_M of the release
pose. When a goal is known to have ended without success, the hand comes straight back
out the way it went in and both arms go home with the object. After a goal whose state is
unknown, nothing more is sent. Every answer after the drive ends with the arm sentence
(ADR-0024).

Only an object held from the side can be put down. One picked from above hangs under the
hand, which needs poses of its own. No camera checks that the object stands afterwards:
the memory records it as placed, and holds it as missing until the camera sees it again.
"""

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from walkie_agent.arm import answers
from walkie_agent.arm.pick import (
    Grasp,
    HandPose,
    PickSettings,
    load_pick_settings,
    reach_problems,
)
from walkie_agent.arm.place import PlacePlan, levels, plan_places, standing_on
from walkie_agent.capabilities import Ctx, RecalledObject, Surface
from walkie_agent.capabilities.guards import MAX_MOVE_M
from walkie_agent.errors import ErrorCode, GoalFailed, StepError
from walkie_agent.perception.object_words import matches
from walkie_agent.tools.atomic.arm_moves import (
    clear_other_arm,
    distance,
    drive_to_one,
    go_home,
    hand_holds,
    near,
    pause,
    reach,
    then_touch_off,
    unblocked_first,
    way_clear,
)
from walkie_agent.tools.atomic.held import handover_advice, held_objects, lost, record
from walkie_agent.tools.atomic.navigation import APPROACH_PLACE_MAX_M, approach_place

logger = logging.getLogger(__name__)

T = TypeVar("T")

# How many pieces of furniture of the name are looked at for a measured top.
SEARCH_LIMIT = 10
# How many remembered objects, nearest the furniture first, may stand in the way.
STANDING_LIMIT = 50
# How many spots the drive tries, and how far apart their stand-off poses are at least,
# in metres: Nav2 would fail a neighbouring spot for the same reason.
DRIVE_TRIES = 3
SPOTS_APART_M = 0.15
# How often Walkie lines up in front of the furniture until a free spot is within reach
# from where the base stopped (decision PK-96).
LINE_UPS = 3
# How long Walkie stands before the furniture so that the memory takes in what the camera
# sees there, in seconds. The memory saves a sighting about every 2 s (config/pick.toml).
LOOK_S = 4.0
# How far the hand may be from the pose a straight move should have ended at, in metres.
# The commander takes a straight move that covered 90 % of its way for a success, which
# leaves the hand up to 0.025 m short of the spot.
HAND_TOLERANCE_M = 0.03
# The heights above an object's bottom at which a pick can have taken it, in metres. The
# hand reaches 0.03 m below its own link, so it cannot let go lower than the first.
GRIP_M = (0.04, 0.25)


@dataclass(frozen=True)
class _Job:
    """What the hand holds and the furniture it goes on.

    `level` is the level asked for, or 0 to let Walkie choose. `grip_m` is how far above
    the object's bottom the hand holds it.
    """

    settings: PickSettings
    grasp: Grasp
    grip_m: float
    held: tuple[RecalledObject, ...]
    furniture: RecalledObject
    tops: tuple[Surface, ...]
    level: int

    @property
    def label(self) -> str:
        return _names(self.held)

    def where(self, level: int) -> str:
        """The furniture's `level` in words; the furniture alone for level 0 or its only one."""
        name = f"the {self.furniture.name}"
        only = max(levels(self.tops).values()) == 1
        return name if only or not level else f"level {level} of {name}"

    def plans(self, standing: Sequence[RecalledObject], x: float, y: float) -> list[PlacePlan]:
        """The spots on every level with `standing` in the way, for a robot at (x, y)."""
        return plan_places(self.settings, self.grasp, self.tops, standing, x, y, self.grip_m)


def place_object(ctx: Ctx, place: str, level: int = 0) -> str:
    """Put down the object in your right hand on furniture, such as a shelf or a table.

    Walkie drives up to the furniture, raises the left arm out of the way, sets the
    object down on a free spot, and brings both arms home. It takes a minute or more.
    Tell the people near you before you call it. Returns a sentence that says whether
    the object was put down and on which level, and which ends with whether the arms are
    safe for driving.

    Args:
        place: The furniture to put it on, by the full name the person used, such as
            "shelf" or "kitchen table".
        level: Which level of a shelf, counted from the lowest, which is 1, as list_levels
            counts them. Leave it at 0 when any level will do: Walkie then uses one it
            reaches easily.
    """
    settings = _settings()
    # The furniture first: this lookup says when the memory is down, and a failed read of
    # what is held only counts as nothing held.
    furniture, tops = _furniture(ctx, place)
    held, grasp = _in_hand(ctx, settings)
    job = _Job(settings, grasp, _grip_m(ctx, settings), held, furniture, tops, level)
    highest = max(levels(tops).values())
    if not 0 <= level <= highest:
        count = "1 level" if highest == 1 else f"{highest} levels"
        raise StepError(
            ErrorCode.REFUSED,
            f"Refused: the {furniture.name} has {count}, counted from the lowest, which is 1.",
        )
    _drive_up(ctx, job)
    _with_arms(ctx, lambda: _look_and_line_up(ctx, job))
    return then_touch_off(ctx, f"the place of {job.label}", lambda: _put_down(ctx, job))


def list_levels(ctx: Ctx, place: str) -> dict[str, Any]:
    """List what Walkie saw on each level of a shelf or other furniture, lowest level first.

    Use it to choose the level for place_object, such as the one with the other snacks.
    It comes from the object memory, not from what is in view now, so go to the
    furniture first to see it. Returns an object with the keys furniture and levels.
    Each entry of levels has the keys level, objects and placing: level counts from the
    lowest, which is 1, and objects lists what Walkie saw there, each with the keys
    name, category and last_seen_s_ago. An empty list means Walkie saw nothing there,
    which is not a sure sign that the level is empty. placing is "possible" when
    place_object can put something there, "full" when Walkie knows no free spot there,
    and "out of reach" when its hand cannot get there.

    Args:
        place: The furniture whose levels to list, by its full name, such as "shelf".
    """
    settings = _settings()
    furniture, tops = _furniture(ctx, place)
    grasp = settings.grasps[settings.default_grasp]
    job = _Job(settings, grasp, _grip_m(ctx, settings), (), furniture, tops, 0)
    # The same side as _drive_up plans from, so that both agree on what is free.
    side = approach_place(ctx, furniture) or ctx.base.pose()
    around = _around(ctx, furniture)
    of = levels(tops)
    free = {of[plan.top] for plan in job.plans(around, side.x, side.y)}
    within_reach = {of[plan.top] for plan in job.plans((), side.x, side.y)}

    def entry(level: int) -> dict[str, Any]:
        seen = [
            thing
            for top in tops
            if of[top.key] == level
            for thing in standing_on(tops, top, around)
        ]
        if level in free:
            placing = "possible"
        else:
            placing = "full" if level in within_reach else "out of reach"
        return {
            "level": level,
            "objects": [
                {
                    "name": thing.name,
                    "category": thing.category,
                    "last_seen_s_ago": None
                    if thing.seen_s_ago is None
                    else round(thing.seen_s_ago),
                }
                for thing in seen
            ],
            "placing": placing,
        }

    return {
        "furniture": furniture.name,
        "levels": [entry(level) for level in range(1, max(of.values()) + 1)],
    }


def _settings() -> PickSettings:
    try:
        return load_pick_settings()
    except (OSError, ValueError) as error:
        logger.error("Cannot read the pick settings: %s", error)
        raise StepError(
            ErrorCode.INTERNAL,
            "Walkie's pick settings cannot be read, so it cannot put anything down.",
        ) from None


def _names(held: Sequence[RecalledObject]) -> str:
    return "the " + " and the ".join(found.name for found in held)


def _in_hand(ctx: Ctx, settings: PickSettings) -> tuple[tuple[RecalledObject, ...], Grasp]:
    """What the hand holds, by the memory and the gripper, and the grasp that holds it.

    The memory does not say which hand holds an object, so every object it holds is
    taken to be in the picking hand, as for a pick. A hand found empty lost it unnoticed,
    which is recorded. PRECONDITION_FAILED unless one level grasp holds everything.
    """
    arm = settings.arm
    held = held_objects(ctx)
    holds = hand_holds(ctx, arm, "before the place")
    if holds is None:
        raise StepError(
            ErrorCode.UNAVAILABLE,
            f"Walkie could not read its {arm} gripper, so it does not know whether it holds "
            "anything. Call get_arm_state, then call place_object again.",
        )
    if not holds:
        lost(ctx, held, arm)
        dropped = f" It no longer holds {_names(held)}." if held else ""
        raise StepError(
            ErrorCode.PRECONDITION_FAILED,
            f"Walkie's {arm} hand is empty, so there is nothing to put down.{dropped}",
        )
    if not held:
        raise StepError(
            ErrorCode.PRECONDITION_FAILED,
            f"Walkie's {arm} hand holds something, but Walkie does not remember picking it up, "
            f"so it cannot tell how to put it down. {handover_advice(arm)}",
        )
    grasps = [settings.grasp_for(found.label) for found in held]
    above = next(
        (found for found, grasp in zip(held, grasps, strict=True) if grasp.direction != "level"),
        None,
    )
    if above is not None:
        raise StepError(
            ErrorCode.PRECONDITION_FAILED,
            f"Walkie holds the {above.name} from above, and it can only put down what it holds "
            f"from the side. {handover_advice(arm)}",
        )
    return held, grasps[0]


def _grip_m(ctx: Ctx, settings: PickSettings) -> float:
    """How far above the object's bottom the hand holds it, as the pick noted it (held.note_grip).

    An unknown grip, as after a restart, is the settings' grip_height_m, and so is one too
    high to be true.
    """
    low, high = GRIP_M
    noted = ctx.grips.get(settings.arm)
    if noted is None or noted > high:
        logger.info(
            "The grip above the object's bottom is %s; taking %.2f m.",
            "unknown" if noted is None else f"noted as {noted:.3f} m",
            settings.place.grip_height_m,
        )
        return settings.place.grip_height_m
    return max(noted, low)


def _furniture(ctx: Ctx, place: str) -> tuple[RecalledObject, tuple[Surface, ...]]:
    """The furniture of that name nearest Walkie whose tops the memory holds, and those tops.

    REFUSED when `place` fits furniture of several names (_meant).
    """
    place = place.strip()
    if not place:
        raise StepError(
            ErrorCode.REFUSED, 'Refused: name the furniture, such as "shelf" or "kitchen table".'
        )
    here = ctx.base.pose()
    remembered = ctx.object_memory.search(place, limit=SEARCH_LIMIT, near=(here.x, here.y))
    if not remembered:
        raise StepError(
            ErrorCode.NOT_FOUND,
            f"Walkie remembers no {place}. Call recall_object to see what it remembers.",
        )
    meant = _meant(place, remembered)
    for found in meant:
        if found.x is None or found.y is None:
            continue
        tops = ctx.object_memory.surfaces(found.id)
        if tops:
            return found, tops
    raise StepError(
        ErrorCode.PRECONDITION_FAILED,
        f"Walkie does not know how high the {meant[0].name} is, so it cannot put anything on "
        "it. Tell the person, or ask for another piece of furniture.",
    )


def _meant(place: str, found: Sequence[RecalledObject]) -> Sequence[RecalledObject]:
    """The furniture among `found` that `place` means, all of one name (decision PK-94).

    An official name means only the furniture that has it. Any other word must fit
    furniture of a single name, or the nearest would be taken for the one that was meant:
    a bar, a desk and a kitchen table can all carry the detector's label "table". Furniture
    with only a label is told apart from the named kind, since the detector finds a second
    "shelf" on a bar. An older label counts only when nothing goes by the word now.
    """
    wanted = place.lower()
    own = [piece for piece in found if piece.named and piece.name.lower() == wanted]
    if own:
        return own
    called = [
        piece for piece in found if matches(wanted, piece.label) or matches(wanted, piece.name)
    ] or found
    names = dict.fromkeys(
        f"the {piece.name}" if piece.named else f"an unnamed {piece.name}" for piece in called
    )
    if len(names) == 1:
        return called
    *others, last = names
    raise StepError(
        ErrorCode.REFUSED,
        f'Refused: "{place}" fits {", ".join(others)} and {last}. Call again with the full name '
        "of the one the person meant, or ask them which.",
    )


def _around(ctx: Ctx, furniture: RecalledObject) -> list[RecalledObject]:
    """The remembered objects nearest the furniture, which may stand on it, without itself."""
    found = ctx.object_memory.search("", limit=STANDING_LIMIT, near=(furniture.x, furniture.y))
    return [thing for thing in found if thing.id != furniture.id]


def _free_spots(ctx: Ctx, job: _Job, x: float, y: float) -> list[PlacePlan]:
    """The free spots on the asked level, or on any, for a robot at (x, y), best first.

    PRECONDITION_FAILED without one. The message tells a full level from one out of reach,
    and names the levels that do have a free spot.
    """
    plans = job.plans(_around(ctx, job.furniture), x, y)
    of = levels(job.tops)
    asked = [plan for plan in plans if job.level in (0, of[plan.top])]
    if asked:
        return asked
    arm, where = job.settings.arm, job.where(job.level)
    if any(job.level in (0, of[plan.top]) for plan in job.plans((), x, y)):
        why = f"Walkie knows no free spot on {where} that its {arm} hand reaches."
    else:
        why = f"Walkie's {arm} hand cannot put anything on {where}: it is out of reach."
    others = sorted({of[plan.top] for plan in plans})
    if others:
        have = "Level {} has" if len(others) == 1 else "Levels {} have"
        why += (
            f" {have.format(' and '.join(map(str, others)))} a free spot: ask the person, or "
            "call place_object again with that level."
        )
    else:
        why += f" It still holds {job.label}: tell the person, or put it on other furniture."
    raise StepError(ErrorCode.PRECONDITION_FAILED, why)


def _drive_up(ctx: Ctx, job: _Job) -> None:
    """Drive to a stand-off pose of a free spot, over the named place when that is needed.

    It is when the spot is far, and when every straight way leads too close to the
    furniture, as from behind it. The furniture's named place, when it has one, also
    decides which edge Walkie works over: it lies on a side the robot can stand on, and
    from another room the nearest edge of a shelf may be the one against the wall.
    """
    here = ctx.base.pose()
    named = approach_place(ctx, job.furniture)
    side = here if named is None else named

    def far(plan: PlacePlan) -> bool:
        return distance(ctx.base.pose(), plan) > MAX_MOVE_M

    def straight(plan: PlacePlan) -> bool:
        return not far(plan) and way_clear(here, plan, job.tops, job.settings.edge_clear_m)

    tries = _tries(ctx, job, _free_spots(ctx, job, side.x, side.y))
    if named is None and far(tries[0]):
        raise StepError(
            ErrorCode.PRECONDITION_FAILED,
            f"The {job.furniture.name} is far away, and Walkie knows no named place within "
            f"{APPROACH_PLACE_MAX_M:g} m of it to drive to first.",
        )
    if named is not None and (far(tries[0]) or not any(map(straight, tries))):
        failed: GoalFailed | None = None
        try:
            ctx.base.go_to(named.name)
        except GoalFailed as error:
            failed = error
        # The camera may have seen a stool there on the way.
        tries = _tries(ctx, job, _free_spots(ctx, job, side.x, side.y))
        if failed is not None:
            if far(tries[0]):
                raise failed
            logger.info("The drive to %s failed close enough to go on: %s", named.name, failed)
    _line_up(ctx, job, tries)


def _look_and_line_up(ctx: Ctx, job: _Job) -> None:
    """Let the memory take in what the camera sees from here, then line up with a free spot.

    The base stays where it is unless the first spot is now taken or the drive ended
    further off than drive_to_one allows for. Nav2 calls a goal reached up to 0.10 m
    beside it, and the camera may find an object in the spot from there, so Walkie lines
    up again until a free spot is within reach. It finds that out before an arm moves,
    while the base may still drive (decision PK-96).
    """
    pause(ctx, LOOK_S, f"a look at the {job.furniture.name}")
    for left in reversed(range(LINE_UPS)):
        here = ctx.base.pose()
        _line_up(ctx, job, _tries(ctx, job, _free_spots(ctx, job, here.x, here.y)))
        try:
            _plan_from_here(ctx, job)
            return
        except StepError as error:
            if error.code is not ErrorCode.PRECONDITION_FAILED or not left:
                raise
            logger.info("Lining up with the %s once more.", job.furniture.name)


def _line_up(ctx: Ctx, job: _Job, tries: Sequence[PlacePlan]) -> None:
    """Drive to the stand-off pose of the first of `tries` that the base reaches."""
    drive_to_one(
        ctx,
        tries,
        job.furniture,
        f"put down {job.label} from",
        job.tops,
        job.settings.edge_clear_m,
    )


def _tries(ctx: Ctx, job: _Job, plans: Sequence[PlacePlan]) -> list[PlacePlan]:
    """The spots of `plans` that the drive tries, in order.

    Those that something stands in come last, before DRIVE_TRIES cuts the rest off.
    """
    return _apart(unblocked_first(ctx, plans, job.furniture))


def _apart(plans: Sequence[PlacePlan]) -> list[PlacePlan]:
    """The first DRIVE_TRIES of `plans` whose stand-off poses lie SPOTS_APART_M apart."""
    chosen: list[PlacePlan] = []
    for plan in plans:
        if all(
            math.hypot(plan.standoff_x - other.standoff_x, plan.standoff_y - other.standoff_y)
            >= SPOTS_APART_M
            for other in chosen
        ):
            chosen.append(plan)
    return chosen[:DRIVE_TRIES]


def _with_arms(ctx: Ctx, step: Callable[[], T], advice: str = "") -> T:
    """`step`'s value; its error gets `advice` and the arm sentence, unless it is a stop."""
    try:
        return step()
    except StepError as error:
        if error.code is ErrorCode.CANCELLED:
            raise
        raise answers.with_sentence(error, "", f"{advice}{ctx.arms.state().sentence()}") from None


def _put_down(ctx: Ctx, job: _Job) -> str:
    """Everything the arms do, from the stand-off pose. Returns the answer to the LLM."""
    settings, arm, label = job.settings, job.settings.arm, job.label
    clear_other_arm(ctx, arm, f"Walkie did not put down {label}")
    if hand_holds(ctx, arm, "before the reach") is False:
        lost(ctx, job.held, arm)
        raise _fell(ctx, job, "Bring both arms home with move_arm_to_pose. ")
    plan = _with_arms(
        ctx, lambda: _plan_from_here(ctx, job), "Bring both arms home with move_arm_to_pose. "
    )
    ctx.display.show_pick(plan, job.furniture, "planned before the reach")
    where = job.where(levels(job.tops)[plan.top])
    failed = f"The {arm} hand still holds {label}, but its move onto {where} failed: "
    inside = False
    try:
        _reach_front(ctx, job, plan, failed)
        inside = True
        # The hand passes close to the board it goes over, whose octomap voxels lie within
        # the padding of the fingers.
        reach(ctx, settings, plan.over, failed, cartesian=True, touch=True)
        reach(ctx, settings, plan.release, failed, cartesian=True, touch=True)
        _check_there(_off_by(ctx, job, plan.release))
    except GoalFailed as error:
        raise _gave_up(ctx, job, plan, where, inside, error) from None
    if hand_holds(ctx, arm, "before the release") is False:
        # Before the way home, which may fail and end the place there.
        lost(ctx, job.held, arm)
        _come_home(ctx, job, plan, f"Walkie dropped {label} on the way to {where}")
        raise _fell(ctx, job, "It brought both arms home. ")
    _let_go(ctx, job, plan, where)
    done = f"Walkie put down {label} on {where}"
    _come_home(ctx, job, plan, done)
    return f"Put down {label} on {where} and brought both arms home. {ctx.arms.state().sentence()}"


def _plan_from_here(ctx: Ctx, job: _Job) -> PlacePlan:
    """The best free spot within reach of where the base stands."""
    here = ctx.base.pose()
    problems: list[str] = []
    for plan in _free_spots(ctx, job, here.x, here.y):
        if not near(here, plan):
            continue
        problems = reach_problems(
            job.settings, job.grasp, plan, plan.spot, (here.x, here.y, here.yaw)
        )
        if not problems:
            return plan
    logger.warning(
        "No free spot on the %s within reach of (%.3f, %.3f, %.3f): %s.",
        job.furniture.name,
        here.x,
        here.y,
        here.yaw,
        "; ".join(problems) or "none has its stand-off pose there",
    )
    raise StepError(
        ErrorCode.PRECONDITION_FAILED,
        f"The free spots on the {job.furniture.name} are out of the {job.settings.arm} hand's "
        f"reach from where Walkie stopped, so it still holds {job.label}. To try again, call "
        "place_object once the arms are home.",
    )


def _reach_front(ctx: Ctx, job: _Job, plan: PlacePlan, failed: str) -> None:
    """Reach to in front of the top's edge, with a straight move to finish when one is needed.

    The whole-body reach moves the base too and takes up to a minute. When the robot
    corrects where it is on the map meanwhile, the hand ends beside the spot, which is
    fixed to the map (decision PK-87). A hand whose position cannot be read gets no
    straight move, since nobody knows how far that would go.
    """
    reach(ctx, job.settings, plan.front, failed, whole_body=True)
    off = _off_by(ctx, job, plan.front)
    if off is not None and off > HAND_TOLERANCE_M:
        logger.info("Lining the hand up with a straight move.")
        reach(ctx, job.settings, plan.front, failed, cartesian=True)
        off = _off_by(ctx, job, plan.front)
    _check_there(off)


def _off_by(ctx: Ctx, job: _Job, pose: HandPose) -> float | None:
    """How far the hand is from `pose`, in metres; None when its position cannot be read."""
    try:
        at = ctx.arms.hand_position(job.settings.arm, pose.frame_id)
    except StepError as error:
        if error.code is ErrorCode.CANCELLED:
            raise
        logger.warning("Could not read where the hand is: %s", error)
        return None
    off = math.dist(at, (pose.x, pose.y, pose.z))
    logger.info("The hand is %.3f m from where the move should have ended.", off)
    return off


def _check_there(off: float | None) -> None:
    """Raise GoalFailed unless `off`, as _off_by gives it, is within HAND_TOLERANCE_M.

    The move before it has ended either way, so the way back out may follow.
    """
    if off is None or off > HAND_TOLERANCE_M:
        raise GoalFailed(
            ErrorCode.SKILL_FAILED,
            "the hand is not where its move should have ended"
            if off is not None
            else "Walkie could not read where its hand is",
        )


def _let_go(ctx: Ctx, job: _Job, plan: PlacePlan, where: str) -> None:
    """Open the hand and record the object as placed.

    A gripper known not to have opened is taken back out, with whatever it holds.
    """
    arm, label = job.settings.arm, job.label
    try:
        outcome = ctx.arms.gripper(arm, "open").outcome
    except GoalFailed as error:
        logger.warning("The %s gripper did not open over %s: %s", arm, where, error)
        outcome = "failed"
    except StepError as error:
        raise type(error)(
            error.code,
            f"The {arm} hand is over {where}, and Walkie cannot tell whether it let go of "
            f"{label}: {error.message}",
        ) from None
    if outcome != "moved":
        stuck = f"The {arm} gripper did not open over {where}"
        _come_home(ctx, job, plan, stuck)
        raise StepError(
            ErrorCode.SKILL_FAILED,
            f"{stuck}, and Walkie brought both arms home. Call get_arm_state to see whether it "
            f"still holds {label}. {ctx.arms.state().sentence()}",
        )
    ctx.grips.pop(arm, None)
    for found in job.held:
        record(ctx, found.id, "place_succeeded", arm)


def _come_home(ctx: Ctx, job: _Job, plan: PlacePlan, outcome: str) -> None:
    """Take the hand straight back out of the furniture, then bring both arms home.

    `outcome` starts the message of a failure. The hand first goes home without the
    fingers' octomap allowance, so that it keeps clear of a board above, and with it only
    when MoveIt refuses that, as it does while the octomap still has voxels at the hand.
    """
    settings = job.settings
    reach(
        ctx, settings, plan.out, f"{outcome}, but its hand could not come back out: ",
        cartesian=True, touch=True,
    )
    _go_home(ctx, settings, f"{outcome}, but the move of the arms home failed: ")


def _go_home(ctx: Ctx, settings: PickSettings, prefix: str) -> None:
    try:
        go_home(ctx, settings, prefix, touch=False)
    except GoalFailed as error:
        logger.info("Going home again with the fingers allowed to touch the octomap: %s", error)
        go_home(ctx, settings, prefix)


def _gave_up(
    ctx: Ctx, job: _Job, plan: PlacePlan, where: str, inside: bool, error: GoalFailed
) -> StepError:
    """The error for a move that ended without success, once both arms are home again.

    `inside` says that the hand may be past the furniture's edge. It then goes straight
    back to in front of it, unless it never left.
    """
    settings, arm, label = job.settings, job.settings.arm, job.label
    logger.warning("Gave up putting %s on %s: %s", label, where, error)
    outcome = f"Walkie could not put {label} on {where}"
    if inside:
        off = _off_by(ctx, job, plan.front)
        if off is None or off > HAND_TOLERANCE_M:
            reach(
                ctx, settings, plan.front,
                f"{outcome}, and its hand is still in there with {label}: ",
                cartesian=True, touch=True,
            )
    _go_home(ctx, settings, f"{outcome}, and the move of the arms home failed: ")
    if hand_holds(ctx, arm, "after the failed place") is False:
        lost(ctx, job.held, arm)
        return _fell(ctx, job, "It brought both arms home. ")
    return StepError(
        ErrorCode.SKILL_FAILED,
        f"{outcome}: the {arm} arm did not get there. It still holds {label} and brought both "
        f"arms home. Call place_object to try once more, or tell the person. "
        f"{ctx.arms.state().sentence()}",
    )


def _fell(ctx: Ctx, job: _Job, then: str) -> StepError:
    """The error for a hand found empty before it opened."""
    arm, label = job.settings.arm, job.label
    return StepError(
        ErrorCode.SKILL_FAILED,
        f"Walkie dropped {label} before it could put it on the {job.furniture.name}: its {arm} "
        f"hand is empty. {then}Call find_objects to look for it. {ctx.arms.state().sentence()}",
    )
