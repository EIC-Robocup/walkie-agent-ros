"""pick_object over FakeRobot with arm poses and a stand-in object memory (decision PK-4)."""

import math
import re
from collections.abc import Callable
from dataclasses import replace
from types import MappingProxyType

import pytest

from conftest import PROJECT_ROOT
from test_object_memory_atomics import WORLD, Clock, Remembers, stood_at
from walkie_agent.arm.pick import (
    HandPose,
    PickPlan,
    heading_from,
    load_pick_settings,
    plan_pick,
    width_across_fingers,
)
from walkie_agent.arm.poses import load_arm_poses
from walkie_agent.arm.state import NOT_SAFE_SENTENCE, SAFE_SENTENCE
from walkie_agent.capabilities import (
    Ctx,
    Grip,
    GripperReading,
    NoDisplay,
    Pose2D,
    RecalledObject,
    Surface,
)
from walkie_agent.capabilities.fake import HELD_FINGER_M, FakeRobot
from walkie_agent.errors import ErrorCode, GoalFailed, GoalNotStarted, StepError
from walkie_agent.tools.atomic import arm_moves, grasp, pick_object
from walkie_agent.tools.atomic.held import note_grip
from walkie_agent.tools.atomic.navigation import VIEWPOINT_MAX_M

ABORTED = "Nav2 aborted the goal."
READS = frozenset(("base.pose", "base.places", "base.pose_at", "arms.hand_position"))


@pytest.fixture(autouse=True)
def project_dir(monkeypatch):
    # pick_object reads config/pick.toml from the working directory, as main.py does.
    monkeypatch.chdir(PROJECT_ROOT)


@pytest.fixture(autouse=True)
def a_short_replan(monkeypatch):
    monkeypatch.setattr(arm_moves, "REPLAN_S", 0.01)


@pytest.fixture(scope="module")
def arm_poses():
    return load_arm_poses(
        PROJECT_ROOT / "config" / "arm_poses.toml", PROJECT_ROOT / "config" / "robot_model.toml"
    )


def remembered(
    name: str = "water bottle",
    *,
    object_id: str = "7",
    x: float | None = 1.0,
    y: float | None = 0.0,
    z: float | None = 0.75,
    room: str | None = "kitchen room",
    size: tuple[float, float, float] | None = None,
    yaw: float | None = None,
    label: str = "bottle",
    # Seen a second ago by default: a sighting fresh enough to reach for after the drive.
    seen_s_ago: float | None = 1.0,
    seen_at: float | None = None,
) -> RecalledObject:
    return RecalledObject(
        id=object_id,
        name=name,
        label=label,
        category="drink",
        room=room,
        on="kitchen table 3",
        state="present",
        seen_s_ago=seen_s_ago,
        x=x,
        y=y,
        z=z,
        size=size,
        yaw=yaw,
        seen_at=seen_at,
    )


def picking(arm_poses, *objects: RecalledObject, holds: bool = True, clock: Clock | None = None):
    """A FakeRobot at the kitchen room's (0, 0), facing +x, and a ctx with every capability."""
    robot = FakeRobot(WORLD, arm_poses=arm_poses, clock=clock or Clock())
    if holds:
        robot.grasping.add("right")
    ctx = Ctx(
        cancel=robot.cancel,
        base=robot,
        speech=robot,
        vision=robot,
        arms=robot,
        object_memory=Remembers(*objects),
    )
    return robot, ctx


def verbs(robot: FakeRobot) -> list[str]:
    """The verbs that move or command something, without the base's reads."""
    return [call["verb"] for call in robot.calls if call["verb"] not in READS]


def reaches(robot: FakeRobot) -> list[tuple[bool, bool, bool, float]]:
    return [
        (
            call["args"]["whole_body"],
            call["args"]["cartesian"],
            call["args"]["touch"],
            call["args"]["timeout_s"],
        )
        for call in robot.calls
        if call["verb"] == "arms.reach"
    ]


def refusals(robot: FakeRobot) -> list[str | None]:
    """Each reach's error code; FakeRobot sends no goal for a reach whose check refused."""
    return [call["error"] for call in robot.calls if call["verb"] == "arms.reach"]


def at_stand_off(robot: FakeRobot, x: float, y: float, grasp_name: str = "side") -> None:
    """The base stands at the grasp's stand-off pose of the object at (x, y), facing its heading."""
    here = robot.pose()
    grasp = load_pick_settings().grasps[grasp_name]
    distance = math.hypot(grasp.standoff_m, grasp.standoff_left_m)
    assert math.hypot(x - here.x, y - here.y) == pytest.approx(distance)
    assert heading_from(grasp, here.x, here.y, x, y) == pytest.approx(here.yaw)


def side_plan(x: float, y: float, z: float, heading: float, approach: float):
    """The plan pick_object makes for a bottle, which takes the side grasp."""
    settings = load_pick_settings()
    return plan_pick(settings, settings.grasp_for("bottle"), x, y, z, heading, approach)


def fail_on_call(
    monkeypatch,
    robot: FakeRobot,
    verb: str,
    nth: int,
    error: StepError,
    *,
    after_running: bool = False,
    times: int = 1,
) -> Callable[[], list[str]]:
    """Make `times` calls of robot.<verb>, from the nth on, raise `error`; the others run.

    A failing call raises before it runs, or, with `after_running`, once it has run.
    Returns a function that gives every verb logged after the last of them raised, the
    base's reads included.
    """
    original = getattr(robot, verb)
    count = 0
    raised_at: int | None = None

    def flaky(*args, **kwargs):
        nonlocal count, raised_at
        count += 1
        if nth <= count < nth + times:
            if after_running:
                original(*args, **kwargs)
            raised_at = len(robot.calls)
            raise error
        return original(*args, **kwargs)

    def logged_since() -> list[str]:
        assert raised_at is not None, f"robot.{verb} was not called {nth} times"
        return [call["verb"] for call in robot.calls[raised_at:]]

    monkeypatch.setattr(robot, verb, flaky)
    return logged_since


def hand_targets(monkeypatch, robot: FakeRobot) -> list[HandPose]:
    """The pose of every arms.reach call from now on, in order."""
    original = robot.reach
    poses: list[HandPose] = []

    def recording(arm, pose, **kwargs):
        poses.append(pose)
        return original(arm, pose, **kwargs)

    monkeypatch.setattr(robot, "reach", recording)
    return poses


def fails(ctx: Ctx, name: str = "water bottle") -> StepError:
    with pytest.raises(StepError) as raised:
        pick_object(ctx, name)
    return raised.value


def read_again(monkeypatch, ctx: Ctx, *answers: RecalledObject | StepError) -> list[str]:
    """Make each read of an object by its id give the next of `answers`, the last for good.

    A StepError is raised. Returns the ids read, in order.
    """
    reads: list[str] = []

    def again(object_id, **kwargs):
        reads.append(object_id)
        answer = answers[min(len(reads), len(answers)) - 1]
        if isinstance(answer, StepError):
            raise answer
        return answer

    monkeypatch.setattr(ctx.object_memory, "get", again)
    return reads


def after_call(monkeypatch, robot: FakeRobot, verb: str, nth: int, then) -> None:
    """Run then() right after the nth call of robot.<verb> returns, as if during that motion."""
    original = getattr(robot, verb)
    count = 0

    def changing(*args, **kwargs):
        nonlocal count
        count += 1
        result = original(*args, **kwargs)
        if count == nth:
            then()
        return result

    monkeypatch.setattr(robot, verb, changing)


def pick_settings(monkeypatch, side: dict | None = None, **changes) -> None:
    """Pick with config/pick.toml's numbers but `changes`, `side` in the side grasp, and
    read the memory often."""
    settings = load_pick_settings(PROJECT_ROOT / "config" / "pick.toml")
    if side:
        grasps = {**settings.grasps, "side": replace(settings.grasps["side"], **side)}
        changes["grasps"] = MappingProxyType(grasps)
    settings = replace(settings, **changes)
    monkeypatch.setattr(grasp, "load_pick_settings", lambda: settings)
    monkeypatch.setattr(grasp, "SIGHTING_POLL_S", 0.01)


# The pick


def test_a_pick_drives_to_the_stand_off_reaches_closes_and_lifts(arm_poses):
    robot, ctx = picking(arm_poses, remembered())

    answer = pick_object(ctx, "water bottle")

    assert answer == (
        "Picked up the water bottle with the right hand, lifted it and brought both arms "
        f"home. {SAFE_SENTENCE}"
    )
    assert verbs(robot) == [
        "base.move_relative",
        "arms.move_to",
        "arms.move_to",
        "arms.gripper",
        "arms.reach",
        "arms.reach",
        "arms.gripper",
        "arms.reach",
        "arms.reach",
        "arms.move_to",
        "arms.move_to",
        "arms.read",
        "arms.restore_touch",
    ]
    assert robot.touch is False
    # 0.65 m back from the object and 0.20 m to the left of the right hand's line to
    # it, which is the line the robot stood on.
    move = next(call for call in robot.calls if call["verb"] == "base.move_relative")
    heading = math.asin(0.20)
    assert move["args"]["turn_deg"] == pytest.approx(math.degrees(heading))
    at_stand_off(robot, 1.0, 0.0)
    grippers = [call["args"]["state"] for call in robot.calls if call["verb"] == "arms.gripper"]
    assert grippers == ["open", "close"]
    # The whole-body reach to the pre-grasp pose, then the straight approach, lift and
    # move clear of the surface, on which the fingers may touch the octomap.
    assert reaches(robot) == [
        (True, False, False, 90.0),
        (False, True, True, 30.0),
        (False, True, True, 30.0),
        (False, True, True, 30.0),
    ]
    # Once the base stands still, the right hand goes up with the lift, above the seat of a
    # chair beside the table, and the left arm goes up out of the way; the right picks.
    # Then the right arm goes home with the lift raised to its home height, keeping
    # the fingers' allowance, and the left arm goes home, which ends it.
    moves = [call["args"] for call in robot.calls if call["verb"] == "arms.move_to"]
    assert moves == [
        {"pose": "home", "arm": "right", "lift_m": 0.7435},
        {"pose": "standby", "arm": "left"},
        {"pose": "home", "arm": "right", "lift_m": 0.7435, "touch": True},
        {"pose": "home", "arm": "left"},
    ]
    # Every reach and gripper goal is the right arm's; the read after the move home
    # reads both arms.
    arms = {
        call["args"]["arm"]
        for call in robot.calls
        if call["verb"].startswith("arms.")
        and call["verb"] not in ("arms.move_to", "arms.read", "arms.restore_touch")
    }
    assert arms == {"right"}


class Drawings:
    """A ctx.display that keeps each drawing with the verbs the robot had run before it."""

    def __init__(self, robot: FakeRobot) -> None:
        self.robot = robot
        self.shown: list[tuple[str, PickPlan, RecalledObject, list[str]]] = []

    def show_pick(self, plan: PickPlan, target: RecalledObject, stage: str) -> None:
        self.shown.append((stage, plan, target, verbs(self.robot)))


def test_each_plan_is_drawn_before_the_move_it_plans(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    drawings = Drawings(robot)
    ctx = replace(ctx, display=drawings)
    targets = hand_targets(monkeypatch, robot)

    pick_object(ctx, "water bottle")

    stages = [stage for stage, *_ in drawings.shown]
    assert stages == [
        "driving to the stand-off",
        "planned after the drive",
        "planned before the reach",
    ]
    assert all(target == remembered() for _, _, target, _ in drawings.shown)
    drive, after, reach = drawings.shown
    _, drive_plan, _, before_drive = drive
    after_drive = after[3]
    _, reach_plan, _, before_reach = reach
    # The stand-off goes up before the base moves, and the base stops on it.
    assert before_drive == []
    here = robot.pose()
    assert (drive_plan.standoff_x, drive_plan.standoff_y, drive_plan.heading) == pytest.approx(
        (here.x, here.y, here.yaw)
    )
    assert after_drive == ["base.move_relative"]
    # The last drawing is the plan whose hand poses the arm then takes.
    assert "arms.reach" not in before_reach
    assert targets == list(dict(reach_plan.hand_poses()).values())


def test_a_plan_refused_as_out_of_reach_is_still_drawn(arm_poses):
    robot, ctx = picking(arm_poses, remembered(z=1.40))
    drawings = Drawings(robot)

    fails(replace(ctx, display=drawings))

    assert [stage for stage, *_ in drawings.shown] == [
        "driving to the stand-off",
        "planned after the drive",
    ]


def test_a_ctx_draws_nothing_unless_given_a_display():
    assert isinstance(Ctx(cancel=None, base=None, speech=None, vision=None).display, NoDisplay)


def test_an_apple_is_grasped_from_above(arm_poses, monkeypatch):
    # config/pick.toml lists the detector label "apple" for the top grasp.
    robot, ctx = picking(arm_poses, remembered("apple", label="apple"))
    targets = hand_targets(monkeypatch, robot)

    answer = pick_object(ctx, "apple")

    assert answer == (
        "Picked up the apple with the right hand, lifted it and brought both arms home. "
        f"{SAFE_SENTENCE}"
    )
    at_stand_off(robot, 1.0, 0.0, "top")
    here = robot.pose()
    settings = load_pick_settings()
    approach = math.atan2(-here.y, 1.0 - here.x)
    plan = plan_pick(settings, settings.grasps["top"], 1.0, 0.0, 0.75, here.yaw, approach)
    assert targets == list(dict(plan.hand_poses()).values())
    # The hand stands over the centre with the fingers down, and moves straight down
    # onto it: 0.07 m above the centre at the grasp, 0.14 m higher before it.
    pregrasp, grasp_pose, lift, _ = targets
    for pose in (pregrasp, grasp_pose, lift):
        assert (pose.x, pose.y) == pytest.approx((1.0, 0.0))
        assert (pose.roll, pose.pitch) == (math.pi, 0.0)
    assert (pregrasp.z, grasp_pose.z, lift.z) == pytest.approx((0.96, 0.82, 0.92))
    assert reaches(robot)[:2] == [(True, False, False, 90.0), (False, True, True, 30.0)]


@pytest.mark.parametrize(
    ("name", "label", "grasp_name"),
    [
        # The label is read as the detector gives it, whatever its case or spaces.
        ("red fruit", " Apple ", "top"),
        # A label pick.toml does not list takes the default grasp, whatever the name.
        ("apple", "cup", "side"),
    ],
)
def test_the_grasp_follows_the_detector_label_not_the_name(
    arm_poses, monkeypatch, name, label, grasp_name
):
    robot, ctx = picking(arm_poses, remembered(name, label=label))
    targets = hand_targets(monkeypatch, robot)

    pick_object(ctx, name)

    at_stand_off(robot, 1.0, 0.0, grasp_name)
    pregrasp, grasp_pose = targets[:2]
    if grasp_name == "top":
        # Fingers down, moving straight down onto the object.
        assert (pregrasp.roll, pregrasp.pitch) == (math.pi, 0.0)
        assert (pregrasp.x, pregrasp.y) == pytest.approx((grasp_pose.x, grasp_pose.y))
        assert pregrasp.z > grasp_pose.z
    else:
        # Fingers level, moving in level from the side.
        assert (pregrasp.roll, pregrasp.pitch) == pytest.approx((0.0, -math.pi / 2))
        assert pregrasp.z == pytest.approx(grasp_pose.z)
        back_off = math.hypot(pregrasp.x - 1.0, pregrasp.y)
        assert back_off > math.hypot(grasp_pose.x - 1.0, grasp_pose.y)


def test_the_answer_holds_no_number_of_the_geometry(arm_poses):
    _, ctx = picking(arm_poses, remembered(x=2.37, y=-1.21, z=0.83))

    assert not re.search(r"\d", pick_object(ctx, "water bottle"))


def test_the_first_match_with_a_full_position_is_picked(arm_poses):
    robot, ctx = picking(
        arm_poses,
        remembered(object_id="3", z=None),
        remembered(object_id="7", x=0.0, y=1.0),
    )

    pick_object(ctx, "water bottle")

    # The second one, to the left: the base turns a quarter turn and a little more, to
    # face it with the right hand.
    move = next(call for call in robot.calls if call["verb"] == "base.move_relative")
    assert move["args"]["turn_deg"] == pytest.approx(90.0 + math.degrees(math.asin(0.20)))
    at_stand_off(robot, 0.0, 1.0)
    # First whether a hand holds something, then the object by its name, then what stands
    # around it.
    assert ctx.object_memory.calls[:3] == [
        ("search", "", 10, None, ("held",)),
        ("search", "water bottle", 10, (0.0, 0.0), ("present",)),
        ("search", "", 50, (0.0, 1.0), ("present",)),
    ]
    # Read again after the drive, before the reach and before the approach.
    assert ctx.object_memory.calls[3:6] == [("get", "7")] * 3
    assert ctx.object_memory.calls[6:] == [
        ("set_state", "7", "grasp_succeeded", "openarm_right_hand_tcp")
    ]


@pytest.mark.parametrize(
    ("forward_m", "picked"),
    [(0.0, (0.0, 1.5)), (1.0, (2.0, 0.0))],
    ids=["from-the-start", "after-a-move"],
)
def test_of_two_objects_of_the_name_the_one_nearest_the_robot_is_picked(
    arm_poses, forward_m, picked
):
    robot, ctx = picking(
        arm_poses,
        remembered(object_id="3", x=2.0, y=0.0),
        remembered(object_id="7", x=0.0, y=1.5),
    )
    if forward_m:
        robot.move_relative(forward_m=forward_m)

    pick_object(ctx, "water bottle")

    at_stand_off(robot, *picked)


def test_an_object_seen_lately_is_picked_before_a_nearer_one_not_seen_lately(arm_poses):
    # The memory last saw the nearer bottle 40 s ago: a track left behind, such as one
    # that followed a bottle into the hand during an earlier pick.
    robot, ctx = picking(
        arm_poses,
        remembered(object_id="3", x=0.0, y=1.5, seen_s_ago=40.0),
        remembered(object_id="7", x=2.0, y=0.0),
    )

    pick_object(ctx, "water bottle")

    at_stand_off(robot, 2.0, 0.0)
    assert ("get", "3") not in ctx.object_memory.calls


def test_of_objects_none_seen_lately_the_nearest_is_driven_to(arm_poses, monkeypatch):
    pick_settings(monkeypatch, observation_wait_s=0.2)
    robot, ctx = picking(
        arm_poses,
        remembered(object_id="3", x=2.0, y=0.0, seen_s_ago=40.0),
        remembered(object_id="7", x=0.0, y=1.5, seen_s_ago=None),
    )

    error = fails(ctx)

    # Driven to, then refused for want of a new sighting before any arm goal.
    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert "has not seen it in the last few seconds" in error.message
    at_stand_off(robot, 0.0, 1.5)
    assert ("get", "3") not in ctx.object_memory.calls
    assert verbs(robot) == ["base.move_relative"]


def test_the_reach_goes_to_where_the_memory_holds_the_object_after_the_drive(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, remembered())
    original = ctx.object_memory.get

    def moved(object_id, **kwargs):
        # Seen again from the stand-off pose: 3 cm further and 5 cm lower.
        found = original(object_id, **kwargs)
        return replace(found, x=found.x + 0.03, z=found.z - 0.05)

    monkeypatch.setattr(ctx.object_memory, "get", moved)
    targets = hand_targets(monkeypatch, robot)

    pick_object(ctx, "water bottle")

    here = robot.pose()
    plan = side_plan(1.03, 0.0, 0.70, here.yaw, math.atan2(-here.y, 1.03 - here.x))
    assert targets[1] == plan.grasp


# Seeing the object again after the drive


@pytest.mark.parametrize(
    ("answer", "code", "words"),
    [
        (
            StepError(ErrorCode.NOT_FOUND, "Walkie remembers no object 7."),
            ErrorCode.NOT_FOUND,
            "Walkie's memory no longer holds the water bottle, so it did not reach for it. "
            "Call find_objects to look for it again.",
        ),
        (
            replace(remembered(), state="held"),
            ErrorCode.PRECONDITION_FAILED,
            "Walkie's memory now holds the water bottle as held, so it did not reach for it. "
            "Call find_objects to look again.",
        ),
        (
            replace(remembered(), state="missing"),
            ErrorCode.PRECONDITION_FAILED,
            "Walkie's memory now holds the water bottle as missing, so it did not reach for "
            "it. Call find_objects to look again.",
        ),
        (
            replace(remembered(), z=None),
            ErrorCode.PRECONDITION_FAILED,
            "Walkie's memory no longer holds exactly where the water bottle is, so it did not "
            "reach for it. Call find_objects to look again.",
        ),
    ],
    ids=["forgotten", "held", "missing", "no-position"],
)
def test_an_object_gone_held_or_without_a_position_after_the_drive_is_not_reached_for(
    arm_poses, monkeypatch, answer, code, words
):
    robot, ctx = picking(arm_poses, remembered())
    reads = read_again(monkeypatch, ctx, answer)

    error = fails(ctx)

    assert error.code is code
    assert error.message == f"{words} {SAFE_SENTENCE}"
    assert reads == ["7"]
    assert verbs(robot) == ["base.move_relative"]
    assert robot.touch is False


@pytest.mark.parametrize("code", [ErrorCode.UNAVAILABLE, ErrorCode.TIMEOUT, ErrorCode.INTERNAL])
def test_a_memory_that_cannot_be_read_after_the_drive_sends_no_reach_and_may_be_retried(
    arm_poses, monkeypatch, code
):
    robot, ctx = picking(arm_poses, remembered())
    reads = read_again(monkeypatch, ctx, StepError(code, "The object memory did not answer."))

    error = fails(ctx)

    # Never NOT_FOUND, which would say the object is gone, and never a reach at the
    # position read before the drive.
    assert error.code is ErrorCode.UNAVAILABLE
    assert error.message == (
        "Walkie could not read its object memory after driving up to the water bottle, so "
        f"it did not reach for it. Call pick_object again. {SAFE_SENTENCE}"
    )
    assert reads == ["7"]
    assert verbs(robot) == ["base.move_relative"]


def test_a_stop_during_the_read_after_the_drive_is_raised_as_it_is(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    stopped = StepError(ErrorCode.CANCELLED, "Cancelled the read of object 7: a stop is in effect.")
    read_again(monkeypatch, ctx, stopped)

    assert fails(ctx) is stopped
    assert verbs(robot) == ["base.move_relative"]


@pytest.mark.parametrize("seen_s_ago", [30.0, None], ids=["old", "unknown"])
def test_an_object_not_seen_lately_is_waited_for_then_refused_without_a_reach(
    arm_poses, monkeypatch, seen_s_ago
):
    pick_settings(monkeypatch, observation_wait_s=0.2)
    robot, ctx = picking(arm_poses, remembered())
    reads = read_again(monkeypatch, ctx, replace(remembered(), seen_s_ago=seen_s_ago))

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "Walkie stands by the water bottle but has not seen it in the last few seconds, so "
        "it did not reach for it: it may have moved or be out of view. Call find_objects to "
        f"look again. {SAFE_SENTENCE}"
    )
    assert len(reads) > 1, "the memory is read again while the atomic waits"
    assert verbs(robot) == ["base.move_relative"]


def test_a_new_sighting_during_the_wait_is_the_one_reached_for(arm_poses, monkeypatch):
    pick_settings(monkeypatch, observation_wait_s=5.0)
    robot, ctx = picking(arm_poses, remembered())
    reads = read_again(
        monkeypatch,
        ctx,
        replace(remembered(), seen_s_ago=8.0),
        replace(remembered(), seen_s_ago=8.5),
        # Exactly max_observation_age_s old still counts as fresh.
        replace(remembered(), x=1.02, seen_s_ago=5.0),
    )
    targets = hand_targets(monkeypatch, robot)

    pick_object(ctx, "water bottle")

    # Three reads after the drive, then one before the reach and one before the approach.
    assert len(reads) == 5
    here = robot.pose()
    plan = side_plan(1.02, 0.0, 0.75, here.yaw, math.atan2(-here.y, 1.02 - here.x))
    assert targets[1] == plan.grasp


def test_an_object_that_moved_too_far_during_the_drive_asks_for_a_new_pick(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, remembered())
    # 0.16 m to the side of where the drive aimed, past max_target_shift_m.
    read_again(monkeypatch, ctx, replace(remembered(), y=-0.16))

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "The water bottle moved while Walkie drove up to it, so it did not reach for it. "
        f"Call pick_object again to approach it where it is now. {SAFE_SENTENCE}"
    )
    assert verbs(robot) == ["base.move_relative"]


# Seeing the object again before the reach and before the approach

HOME_FIRST = "Bring both arms home with move_arm_to_pose, then"


def changed(ctx: Ctx, **changes) -> None:
    """The memory now holds object 7 with `changes`, or no longer holds it with none."""
    memory = ctx.object_memory
    if changes:
        memory.objects["7"] = replace(memory.objects["7"], **changes)
    else:
        del memory.objects["7"]


@pytest.mark.parametrize(
    ("changes", "code", "words"),
    [
        (
            {},
            ErrorCode.NOT_FOUND,
            "Walkie's memory no longer holds the water bottle, so it did not reach for it. "
            f"{HOME_FIRST} call find_objects to look for it again.",
        ),
        (
            {"state": "held"},
            ErrorCode.PRECONDITION_FAILED,
            "Walkie's memory now holds the water bottle as held, so it did not reach for it. "
            f"{HOME_FIRST} call find_objects to look again.",
        ),
        (
            {"y": -0.16},
            ErrorCode.PRECONDITION_FAILED,
            "The water bottle moved while Walkie readied its arms, so it did not reach for it. "
            f"{HOME_FIRST} call pick_object again to approach it where it is now.",
        ),
    ],
    ids=["vanished", "held", "moved"],
)
def test_an_object_gone_or_moved_while_the_other_arm_moves_gets_no_reach(
    arm_poses, monkeypatch, changes, code, words
):
    robot, ctx = picking(arm_poses, remembered())
    # Taken or moved while the left arm goes to standby.
    after_call(monkeypatch, robot, "move_to", 2, lambda: changed(ctx, **changes))

    error = fails(ctx)

    assert error.code is code
    assert error.message == f"{words} {NOT_SAFE_SENTENCE}"
    # No pre-grasp goal, nor any other motion after the open.
    assert reaches(robot) == []
    assert verbs(robot) == [
        "base.move_relative",
        "arms.move_to",
        "arms.move_to",
        "arms.gripper",
        "arms.restore_touch",
    ]
    assert robot.touch is False


def test_a_sighting_that_ages_past_the_limit_before_the_reach_gets_no_reach(
    arm_poses, monkeypatch
):
    pick_settings(monkeypatch, observation_wait_s=0.2)
    robot, ctx = picking(arm_poses, remembered())
    # Fresh after the drive; while the left arm moves, nothing sees the object again.
    after_call(monkeypatch, robot, "move_to", 2, lambda: changed(ctx, seen_s_ago=5.5))

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "Walkie stands by the water bottle but has not seen it in the last few seconds, so "
        f"it did not reach for it: it may have moved or be out of view. {HOME_FIRST} call "
        f"find_objects to look again. {NOT_SAFE_SENTENCE}"
    )
    # After the drive once, then again and again while the atomic waited.
    assert ctx.object_memory.calls.count(("get", "7")) > 2
    assert reaches(robot) == []


def test_a_sighting_during_the_wait_before_the_reach_is_reached_for(arm_poses, monkeypatch):
    pick_settings(monkeypatch, observation_wait_s=5.0)
    robot, ctx = picking(arm_poses, remembered())
    reads = read_again(
        monkeypatch,
        ctx,
        remembered(),
        replace(remembered(), seen_s_ago=6.0),
        # A new sighting, 4 cm further than after the drive.
        replace(remembered(), x=1.04, seen_s_ago=0.5),
    )
    targets = hand_targets(monkeypatch, robot)

    pick_object(ctx, "water bottle")

    # One read after the drive, two before the reach and one before the approach.
    assert len(reads) == 4
    here = robot.pose()
    plan = side_plan(1.04, 0.0, 0.75, here.yaw, math.atan2(-here.y, 1.04 - here.x))
    assert targets[:2] == [plan.pregrasp, plan.grasp]


def test_an_object_lowered_out_of_the_envelope_before_the_reach_gets_no_reach(
    arm_poses, monkeypatch
):
    # 0.60 m high after the drive, then seen 0.50 m high, under the envelope's 0.55 m.
    robot, ctx = picking(arm_poses, remembered(z=0.60))
    after_call(monkeypatch, robot, "move_to", 2, lambda: changed(ctx, z=0.50))

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "The water bottle is too low for the right hand to pick up, so Walkie did not reach "
        f"for it. Bring both arms home with move_arm_to_pose. {NOT_SAFE_SENTENCE}"
    )
    assert reaches(robot) == []


@pytest.mark.parametrize(
    ("changes", "code", "words"),
    [
        (
            {},
            ErrorCode.NOT_FOUND,
            "Walkie's memory no longer holds the water bottle, so it did not move the hand in "
            f"to grasp it. {HOME_FIRST} call find_objects to look for it again.",
        ),
        (
            {"state": "held"},
            ErrorCode.PRECONDITION_FAILED,
            "Walkie's memory now holds the water bottle as held, so it did not move the hand "
            f"in to grasp it. {HOME_FIRST} call find_objects to look again.",
        ),
        (
            {"state": "missing"},
            ErrorCode.PRECONDITION_FAILED,
            "Walkie's memory now holds the water bottle as missing, so it did not move the "
            f"hand in to grasp it. {HOME_FIRST} call find_objects to look again.",
        ),
        (
            {"x": 1.16},
            ErrorCode.PRECONDITION_FAILED,
            "The water bottle moved while Walkie reached toward it, so it did not move the "
            f"hand in to grasp it. {HOME_FIRST} call pick_object again to approach it where "
            "it is now.",
        ),
    ],
    ids=["vanished", "held", "missing", "moved"],
)
def test_an_object_gone_or_moved_during_the_reach_gets_no_approach(
    arm_poses, monkeypatch, changes, code, words
):
    robot, ctx = picking(arm_poses, remembered())
    # Taken or moved while the whole-body reach brings the hand to the pre-grasp pose.
    after_call(monkeypatch, robot, "reach", 1, lambda: changed(ctx, **changes))

    error = fails(ctx)

    assert error.code is code
    assert error.message == f"{words} {NOT_SAFE_SENTENCE}"
    # The pre-grasp reach, then the approach refused by its check before its goal: no
    # close or any other motion after it.
    assert reaches(robot) == [(True, False, False, 90.0), (False, True, True, 30.0)]
    assert refusals(robot) == [None, str(code)]
    assert verbs(robot)[-2:] == ["arms.reach", "arms.restore_touch"]
    assert robot.touch is False


def test_a_sighting_that_ages_past_the_limit_during_the_reach_gets_no_approach(
    arm_poses, monkeypatch
):
    pick_settings(monkeypatch, observation_wait_s=0.2)
    robot, ctx = picking(arm_poses, remembered())
    after_call(monkeypatch, robot, "reach", 1, lambda: changed(ctx, seen_s_ago=30.0))

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message.startswith(
        "Walkie stands by the water bottle but has not seen it in the last few seconds, so "
        "it did not move the hand in to grasp it"
    )
    assert reaches(robot) == [(True, False, False, 90.0), (False, True, True, 30.0)]
    assert refusals(robot) == [None, str(ErrorCode.PRECONDITION_FAILED)]


def test_the_approach_keeps_the_plan_of_the_reach_when_the_object_shifts_a_little(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, remembered())
    # Seen 5 cm further while the hand reached: within max_target_shift_m.
    after_call(monkeypatch, robot, "reach", 1, lambda: changed(ctx, x=1.05))
    targets = hand_targets(monkeypatch, robot)

    pick_object(ctx, "water bottle")

    # The straight approach goes from the pre-grasp pose along the reach's own line.
    here = robot.pose()
    plan = side_plan(1.0, 0.0, 0.75, here.yaw, math.atan2(-here.y, 1.0 - here.x))
    assert targets[:2] == [plan.pregrasp, plan.grasp]


# The reach envelope


def test_an_object_the_memory_lowered_below_the_envelope_is_not_reached_for(
    arm_poses, monkeypatch
):
    # The drive aimed at a centre 0.60 m high; seen from close by, it is 0.48 m.
    robot, ctx = picking(arm_poses, remembered(z=0.60))
    read_again(monkeypatch, ctx, replace(remembered(), z=0.48))

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "The water bottle is too low for the right hand to pick up, so Walkie did not reach "
        f"for it. {SAFE_SENTENCE}"
    )
    assert verbs(robot) == ["base.move_relative"]


def test_an_object_too_high_from_the_start_is_driven_to_but_not_reached_for(arm_poses):
    robot, ctx = picking(arm_poses, remembered(z=1.40))

    error = fails(ctx)

    assert error.message.startswith("The water bottle is too high for the right hand")
    assert verbs(robot) == ["base.move_relative"]


def test_an_apple_whose_top_grasp_poses_stand_too_high_is_too_high(arm_poses):
    # 1.12 m is inside the object heights [0.55, 1.15], but the top grasp's pre-grasp
    # pose stands 0.21 m above it, at 1.33, over the hand's 1.30.
    robot, ctx = picking(arm_poses, remembered("apple", label="apple", z=1.12))

    error = fails(ctx, "apple")

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message.startswith(
        "The apple is too high for the right hand to pick up, so Walkie did not reach for it."
    )
    assert "call pick_object again" not in error.message.lower()
    assert verbs(robot) == ["base.move_relative"]


def test_an_object_the_memory_moved_out_of_reach_asks_for_a_new_pick(arm_poses, monkeypatch):
    # An envelope that ends 0.75 m from the base; the object, 0.68 m from the stand-off
    # pose, is seen 0.10 m further away after the drive.
    pick_settings(monkeypatch, side={"max_reach_m": 0.75})
    robot, ctx = picking(arm_poses, remembered())
    read_again(monkeypatch, ctx, replace(remembered(), x=1.10))

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "The water bottle is out of the right hand's reach from where Walkie stopped, so it "
        f"did not reach for it. Call pick_object again to approach it afresh. {SAFE_SENTENCE}"
    )
    assert verbs(robot) == ["base.move_relative"]


def test_a_robot_already_at_the_stand_off_does_not_drive(arm_poses):
    robot, ctx = picking(arm_poses, remembered(x=0.65, y=-0.20))

    pick_object(ctx, "water bottle")

    assert "base.move_relative" not in verbs(robot)
    assert verbs(robot)[:3] == ["arms.move_to", "arms.move_to", "arms.gripper"]


def test_a_far_object_is_driven_to_by_its_nearest_place_first(arm_poses):
    # The sofa is at (10, 2) facing +x: the bottle is 1 m behind it.
    robot, ctx = picking(arm_poses, remembered(x=9.0, y=2.0, room="living room"))

    pick_object(ctx, "water bottle")

    assert verbs(robot)[:2] == ["base.go_to", "base.move_relative"]
    assert robot.calls[[c["verb"] for c in robot.calls].index("base.go_to")]["args"]["place"] == (
        "sofa"
    )
    # It turns round to face the bottle from the sofa's side.
    move = next(call for call in robot.calls if call["verb"] == "base.move_relative")
    assert abs(move["args"]["turn_deg"]) > 150.0
    at_stand_off(robot, 9.0, 2.0)
    assert robot.pose().x > 9.0


@pytest.mark.parametrize(("arrives", "goes_on"), [(True, True), (False, False)])
def test_a_failed_drive_to_the_place_goes_on_only_when_it_ended_near_enough(
    arm_poses, monkeypatch, arrives, goes_on
):
    robot, ctx = picking(arm_poses, remembered(x=9.0, y=2.0, room="living room"))
    original = robot.go_to
    aborted = GoalFailed(ErrorCode.SKILL_FAILED, ABORTED)

    def short(place, **kwargs):
        # Nav2 aborts the drive, either at the sofa or before the base moved.
        if arrives:
            original(place, **kwargs)
        raise aborted

    monkeypatch.setattr(robot, "go_to", short)

    if goes_on:
        pick_object(ctx, "water bottle")
        at_stand_off(robot, 9.0, 2.0)
    else:
        assert fails(ctx) is aborted
        # The stand-in drive is not logged, and nothing else moved.
        assert verbs(robot) == []


def test_a_far_object_with_no_place_near_it_is_not_driven_to(arm_poses):
    robot, ctx = picking(arm_poses, remembered(x=20.0, y=20.0, room=None))

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "The water bottle is far away, and Walkie knows no named place within 2 m of it "
        "to drive to first."
    )
    assert verbs(robot) == []


# Where Walkie last saw the object (decision PK-79)


def seen_from_side(arm_poses, x: float, y: float, viewpoint: Pose2D, **options):
    """A pick of a bottle at (x, y) that Walkie last saw from `viewpoint`, at 111 s.

    The robot stood at the viewpoint from 110 s, then drove back to the kitchen room's
    (0, 0), facing +x.
    """
    clock = Clock()
    robot, ctx = picking(arm_poses, remembered(x=x, y=y, seen_at=111.0, **options), clock=clock)
    stood_at(robot, clock, viewpoint, at_s=110.0, then="kitchen room")
    return robot, ctx


def spy_on_go_to_pose(monkeypatch, robot: FakeRobot) -> list[Pose2D]:
    """The goal of each go_to_pose, which the call log keeps only as text."""
    drive = robot.go_to_pose
    goals: list[Pose2D] = []

    def spy(pose, **kwargs):
        goals.append(pose)
        return drive(pose, **kwargs)

    monkeypatch.setattr(robot, "go_to_pose", spy)
    return goals


def test_the_stand_off_is_on_the_side_walkie_last_saw_the_object_from(arm_poses):
    # The robot stands on the bottle's -x side; Walkie saw it from its +x side.
    robot, ctx = seen_from_side(arm_poses, 1.0, 0.0, Pose2D(2.2, 0.0, math.pi))

    pick_object(ctx, "water bottle")

    assert verbs(robot)[0] == "base.move_relative"
    assert not {"base.go_to", "base.go_to_pose"} & set(verbs(robot))
    at_stand_off(robot, 1.0, 0.0)
    assert robot.pose().x > 1.0


def test_a_far_object_is_driven_to_where_walkie_last_saw_it_first(arm_poses, monkeypatch):
    # The bottle is 1 m behind the sofa, which faces +x; Walkie saw it from 1.5 m to
    # its +y side.
    robot, ctx = seen_from_side(arm_poses, 9.0, 2.0, Pose2D(9.0, 3.5, 0.0), room="living room")
    goals = spy_on_go_to_pose(monkeypatch, robot)

    pick_object(ctx, "water bottle")

    assert verbs(robot)[:2] == ["base.go_to_pose", "base.move_relative"]
    assert goals == [Pose2D(9.0, 3.5, -math.pi / 2)]
    assert "base.go_to" not in verbs(robot)
    assert "base.places" not in [call["verb"] for call in robot.calls]
    at_stand_off(robot, 9.0, 2.0)
    assert robot.pose().y > 2.0


def test_a_far_object_with_no_place_near_it_is_driven_to_where_walkie_last_saw_it(arm_poses):
    robot, ctx = seen_from_side(arm_poses, 20.0, 20.0, Pose2D(20.0, 21.5, 0.0), room=None)

    pick_object(ctx, "water bottle")

    assert verbs(robot)[:2] == ["base.go_to_pose", "base.move_relative"]
    at_stand_off(robot, 20.0, 20.0)
    assert robot.pose().y > 20.0


def aborting_go_to_pose(monkeypatch, robot: FakeRobot, *, arrives: bool) -> GoalFailed:
    """Make every go_to_pose fail as Nav2 aborts it, at its goal or before the base moved.

    The stand-in drive is not logged.
    """
    original = robot.go_to_pose
    aborted = GoalFailed(ErrorCode.SKILL_FAILED, ABORTED)

    def short(pose, **kwargs):
        if arrives:
            original(pose, **kwargs)
        raise aborted

    monkeypatch.setattr(robot, "go_to_pose", short)
    return aborted


def test_a_failed_drive_back_that_ended_near_enough_goes_on(arm_poses, monkeypatch):
    robot, ctx = seen_from_side(arm_poses, 9.0, 2.0, Pose2D(9.0, 3.5, 0.0), room="living room")
    aborting_go_to_pose(monkeypatch, robot, arrives=True)

    pick_object(ctx, "water bottle")

    assert "base.go_to" not in verbs(robot)
    at_stand_off(robot, 9.0, 2.0)
    assert robot.pose().y > 2.0


def test_a_failed_drive_back_that_ended_far_off_drives_to_the_nearest_place(
    arm_poses, monkeypatch
):
    # A chair now stands where Walkie saw the bottle from; the sofa is still free.
    robot, ctx = seen_from_side(arm_poses, 9.0, 2.0, Pose2D(9.0, 3.5, 0.0), room="living room")
    aborting_go_to_pose(monkeypatch, robot, arrives=False)

    pick_object(ctx, "water bottle")

    assert verbs(robot)[:2] == ["base.go_to", "base.move_relative"]
    assert next(c for c in robot.calls if c["verb"] == "base.go_to")["args"]["place"] == "sofa"
    # The headings still come from the viewpoint's side.
    at_stand_off(robot, 9.0, 2.0)
    assert robot.pose().y > 2.0


def test_a_failed_drive_back_far_off_with_no_place_near_is_raised(arm_poses, monkeypatch):
    robot, ctx = seen_from_side(arm_poses, 20.0, 20.0, Pose2D(20.0, 21.5, 0.0), room=None)
    aborted = aborting_go_to_pose(monkeypatch, robot, arrives=False)

    assert fails(ctx) is aborted
    assert verbs(robot) == []


def test_a_drive_back_whose_state_is_unknown_is_raised_and_nothing_else_drives(
    arm_poses, monkeypatch
):
    # The base may still be driving, so neither its pose nor a next goal is any use.
    robot, ctx = seen_from_side(arm_poses, 9.0, 2.0, Pose2D(9.0, 3.5, 0.0), room="living room")
    unknown = StepError(ErrorCode.SKILL_FAILED, "Lost track of the drive back.")
    since = fail_on_call(monkeypatch, robot, "go_to_pose", 1, unknown, after_running=True)

    assert fails(ctx) is unknown
    assert since() == []
    assert verbs(robot) == ["base.go_to_pose"]


def test_a_drive_to_the_nearest_place_whose_state_is_unknown_is_raised_and_nothing_else_drives(
    arm_poses, monkeypatch
):
    # The base reached the sofa, one move from the stand-off, but that is not known.
    robot, ctx = seen_from_side(
        arm_poses, 9.0, 2.0, Pose2D(9.0, 2.0 + VIEWPOINT_MAX_M + 0.5, 0.0), room="living room"
    )
    unknown = StepError(ErrorCode.SKILL_FAILED, "Lost track of the drive to the sofa.")
    since = fail_on_call(monkeypatch, robot, "go_to", 1, unknown, after_running=True)

    assert fails(ctx) is unknown
    assert since() == []
    assert verbs(robot) == ["base.go_to"]


def test_a_glance_from_further_than_viewpoint_max_m_drives_to_the_nearest_place(arm_poses):
    robot, ctx = seen_from_side(
        arm_poses, 9.0, 2.0, Pose2D(9.0, 2.0 + VIEWPOINT_MAX_M + 0.5, 0.0), room="living room"
    )

    pick_object(ctx, "water bottle")

    # As with no viewpoint: the sofa first, and the headings from where the robot stood.
    assert verbs(robot)[:2] == ["base.go_to", "base.move_relative"]
    assert "base.go_to_pose" not in verbs(robot)
    at_stand_off(robot, 9.0, 2.0)
    assert robot.pose().x > 9.0


def test_a_viewpoint_whose_first_stand_off_is_beyond_one_move_is_not_driven_to(arm_poses):
    # A bottle lying along x, seen from 2.95 m to its +y side. The fingers must close
    # across its 5 cm, so the first stand-off is to its side, 3.03 m from the viewpoint.
    robot, ctx = seen_from_side(
        arm_poses,
        9.0,
        2.0,
        Pose2D(9.0, 4.95, 0.0),
        room="living room",
        size=(0.30, 0.05, 0.20),
        yaw=0.0,
    )

    pick_object(ctx, "water bottle")

    assert verbs(robot)[:2] == ["base.go_to", "base.move_relative"]
    assert "base.go_to_pose" not in verbs(robot)
    at_stand_off(robot, 9.0, 2.0)


# Driving to the stand-off


def test_a_failed_drive_tries_the_next_heading(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    aborted = GoalFailed(ErrorCode.SKILL_FAILED, ABORTED)
    fail_on_call(monkeypatch, robot, "move_relative", 1, aborted)

    pick_object(ctx, "water bottle")

    # The first heading's drive raised before the fake logged it; the second is 30
    # degrees round, and the base ends at its stand-off pose.
    move = next(call for call in robot.calls if call["verb"] == "base.move_relative")
    first = math.degrees(math.asin(0.20))
    assert move["args"]["turn_deg"] == pytest.approx(first + 30.0)
    assert math.degrees(robot.pose().yaw) == pytest.approx(first + 30.0)
    at_stand_off(robot, 1.0, 0.0)


def test_a_drive_to_a_stand_off_whose_state_is_unknown_is_raised_and_no_next_heading_tried(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, remembered())
    unknown = StepError(ErrorCode.SKILL_FAILED, "Lost track of the drive.")
    since = fail_on_call(monkeypatch, robot, "move_relative", 1, unknown, after_running=True)

    assert fails(ctx) is unknown
    assert since() == []
    assert verbs(robot).count("base.move_relative") == 1


def test_the_hand_moves_in_along_the_line_from_where_the_base_stopped(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    drive, reach = robot.move_relative, robot.reach
    targets = []

    def overshoot(forward_m=0.0, left_m=0.0, turn_deg=0.0, **kwargs):
        # The base stops 0.10 m past its goal, as Nav2 did in the Chula simulation.
        return drive(forward_m + 0.10, left_m, turn_deg, **kwargs)

    def record(arm, pose, **kwargs):
        targets.append(pose)
        return reach(arm, pose, **kwargs)

    monkeypatch.setattr(robot, "move_relative", overshoot)
    monkeypatch.setattr(robot, "reach", record)

    pick_object(ctx, "water bottle")

    here = robot.pose()
    approach = math.atan2(0.0 - here.y, 1.0 - here.x)
    side = load_pick_settings().grasps["side"]
    grasp_back = side.grasp_back_m
    pregrasp_back = side.grasp_back_m + side.pregrasp_back_m
    pregrasp, grasp, lift, clear = targets
    assert grasp.x == pytest.approx(1.0 - grasp_back * math.cos(approach))
    assert grasp.y == pytest.approx(-grasp_back * math.sin(approach))
    assert pregrasp.x == pytest.approx(1.0 - pregrasp_back * math.cos(approach))
    assert pregrasp.y == pytest.approx(-pregrasp_back * math.sin(approach))
    for pose in targets:
        assert pose.yaw == pytest.approx(approach + math.pi)
    assert (lift.x, lift.y) == (grasp.x, grasp.y)
    # 0.30 m ahead of where the base stopped and 0.35 m to its right.
    cos, sin = math.cos(here.yaw), math.sin(here.yaw)
    assert clear.x == pytest.approx(here.x + 0.30 * cos + 0.35 * sin)
    assert clear.y == pytest.approx(here.y + 0.30 * sin - 0.35 * cos)
    assert clear.z == lift.z


@pytest.mark.parametrize(("short_m", "tries"), [(0.04, 1), (0.30, 2)], ids=["near", "far"])
def test_a_failed_drive_that_stopped_near_its_stand_off_goes_on_from_there(
    arm_poses, monkeypatch, short_m, tries
):
    robot, ctx = picking(arm_poses, remembered())
    drive = robot.move_relative
    calls = []

    def stops_short(forward_m=0.0, left_m=0.0, turn_deg=0.0, **kwargs):
        # The first drive stops short of its goal and Nav2 aborts it, as beside the
        # Chula bar; any later one arrives.
        calls.append(forward_m)
        if len(calls) > 1:
            return drive(forward_m, left_m, turn_deg, **kwargs)
        scale = 1.0 - short_m / math.hypot(forward_m, left_m)
        drive(forward_m * scale, left_m * scale, turn_deg, **kwargs)
        raise GoalFailed(ErrorCode.SKILL_FAILED, ABORTED)

    monkeypatch.setattr(robot, "move_relative", stops_short)

    answer = pick_object(ctx, "water bottle")

    assert answer.startswith("Picked up the water bottle")
    assert len(calls) == tries


def test_a_pick_that_reaches_no_stand_off_says_how_many_tries(arm_poses):
    robot, ctx = picking(arm_poses, remembered())
    robot.faults["base.move_relative"] = GoalFailed(ErrorCode.SKILL_FAILED, ABORTED)

    error = fails(ctx)

    assert error.code is ErrorCode.SKILL_FAILED
    assert error.message == (
        "Walkie could not reach a spot to pick up the water bottle from, after 8 tries. "
        "The last one: Nav2 aborted the goal."
    )
    assert verbs(robot) == ["base.move_relative"] * 8


# Keeping out from under the furniture (decision PK-84)


def on_a_table(arm_poses, xs, ys, **position):
    """A pick of a bottle at `position` on a table whose top spans `xs` and `ys`."""
    robot, ctx = picking(arm_poses, replace(remembered(**position), on_id="3"))
    (left, right), (front, back) = xs, ys
    corners = ((left, front), (right, front), (right, back), (left, back))
    table = Surface("table_top", 0.62, corners)
    ctx.object_memory.tops["3"] = (table,)
    return robot, ctx, table


def ways(monkeypatch, robot: FakeRobot, table: Surface) -> list[float]:
    """How close to the table the straight way of each move_relative from now on comes."""
    original = robot.move_relative
    closest: list[float] = []

    def recording(*args, **kwargs):
        start = robot.pose()
        result = original(*args, **kwargs)
        end = robot.pose()
        closest.append(
            min(
                table.distance_to(
                    start.x + (end.x - start.x) * step / 100,
                    start.y + (end.y - start.y) * step / 100,
                )
                for step in range(101)
            )
        )
        return result

    monkeypatch.setattr(robot, "move_relative", recording)
    return closest


def test_a_stand_off_under_the_table_gives_way_to_one_clear_of_it(arm_poses, monkeypatch):
    # The bottle stands 0.2 m from the table's long edge, and the line from the robot to
    # it crosses the table's corner.
    robot, ctx, table = on_a_table(arm_poses, (0.6, 2.2), (0.35, 1.85), x=1.3, y=0.55)
    closest = ways(monkeypatch, robot, table)

    answer = pick_object(ctx, "water bottle")

    assert answer.startswith("Picked up the water bottle")
    at_stand_off(robot, 1.3, 0.55)
    assert len(closest) == 1
    assert closest[0] >= 0.30


def test_an_object_too_deep_in_a_table_is_refused_before_anything_moves(arm_poses):
    robot, ctx, _ = on_a_table(arm_poses, (0.5, 2.0), (-0.75, 0.75), x=1.25)

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "The water bottle stands too far in from the edge of the furniture for Walkie to "
        "reach. Ask the person to put it closer to the edge."
    )
    assert verbs(robot) == []


def test_a_stand_off_across_the_table_is_not_driven_to(arm_poses):
    # Only the table's far side is close enough to the bottle, and Nav2, which does not
    # know the table, would drive straight under it.
    robot, ctx, _ = on_a_table(arm_poses, (0.5, 1.5), (-0.6, 0.6), x=1.35)

    error = fails(ctx)

    assert error.code is ErrorCode.SKILL_FAILED
    assert error.message == (
        "Walkie could not reach a spot to pick up the water bottle from, after 1 try. "
        "The last one: the way there leads too close to the furniture."
    )
    assert verbs(robot) == []


def test_a_robot_already_close_to_the_table_drives_away_from_it(arm_poses, monkeypatch):
    robot, ctx, table = on_a_table(arm_poses, (0.1, 2.0), (0.1, 1.5), x=1.0, y=0.3)
    start = table.distance_to(0.0, 0.0)
    closest = ways(monkeypatch, robot, table)

    answer = pick_object(ctx, "water bottle")

    assert answer.startswith("Picked up the water bottle")
    assert start < 0.30
    assert closest[0] == pytest.approx(start, abs=0.01)


def test_a_robot_touching_the_table_does_not_drive_under_it(arm_poses):
    # The stand-off is across the table, and the base stands 5 mm from its edge.
    robot, ctx, _ = on_a_table(arm_poses, (0.005, 1.5), (-0.6, 0.6), x=1.35)

    error = fails(ctx)

    assert error.message.endswith("the way there leads too close to the furniture.")
    assert verbs(robot) == []


def test_a_memory_that_cannot_give_the_table_stops_the_pick_before_the_drive(
    arm_poses, monkeypatch
):
    robot, ctx, _ = on_a_table(arm_poses, (0.8, 2.0), (-0.6, 0.6), x=1.0)
    lost = StepError(ErrorCode.TIMEOUT, "The object memory did not answer in time.")
    fail_on_call(monkeypatch, ctx.object_memory, "surfaces", 1, lost)

    error = fails(ctx)

    assert error.code is ErrorCode.UNAVAILABLE
    assert error.message == (
        "Walkie could not read from its object memory what the water bottle stands on, so it "
        "did not drive there. Call pick_object again."
    )
    assert verbs(robot) == []


def chair_at(x: float, y: float) -> RecalledObject:
    return remembered("chair", object_id="8", label="chair", x=x, y=y, size=(0.4, 0.4, 0.9))


def base_after(robot: FakeRobot, ctx: Ctx) -> Pose2D:
    assert pick_object(ctx, "water bottle").startswith("Picked up the water bottle")
    assert verbs(robot).count("base.move_relative") == 1
    return robot.pose()


def test_a_stand_off_where_a_chair_stands_gives_way_to_the_next(arm_poses):
    alone = base_after(*picking(arm_poses, remembered(x=2.0)))
    robot, ctx = picking(arm_poses, remembered(x=2.0), chair_at(alone.x, alone.y))

    there = base_after(robot, ctx)

    at_stand_off(robot, 2.0, 0.0)
    # Half a chair and half the base's width away at least.
    assert math.hypot(there.x - alone.x, there.y - alone.y) >= 0.20 + 0.24


def test_a_stand_off_with_little_room_beside_a_chair_gives_way_to_one_with_more(arm_poses):
    alone = base_after(*picking(arm_poses, remembered(x=2.0)))
    # Half the chair, half the base's width and `room` metres to the base's left.
    beside = [chair_at(alone.x, alone.y + 0.20 + 0.26 + room) for room in (0.03, 0.30)]

    tight, roomy = (
        base_after(*picking(arm_poses, remembered(x=2.0), chair)) for chair in beside
    )

    assert roomy == alone
    assert tight.y < alone.y - 0.10


def test_a_heading_between_the_first_ones_takes_the_base_between_two_stools(arm_poses):
    # The Chula kitchen table and the stools on its north side, from the table's named place.
    # The base fits between them only at a heading that no step of 30 degrees gives.
    robot, ctx, _ = on_a_table(arm_poses, (0.625, 2.275), (-5.79, -4.89), x=1.2, y=-5.12)
    for number, x in (("20", 0.95), ("21", 1.91)):
        ctx.object_memory.objects[number] = remembered(
            "stool", object_id=number, label="chair", x=x, y=-4.53, size=(0.31, 0.31, 0.49)
        )
    robot.go_to_pose(Pose2D(1.7023, -3.957, -1.556))

    there = base_after(robot, ctx)

    at_stand_off(robot, 1.2, -5.12)
    assert 0.95 + 0.155 + 0.24 < there.x < 1.91 - 0.155 - 0.24


def cup(z: float, **overrides) -> RecalledObject:
    """A cup in the memory whose middle is `z` above the floor."""
    return remembered(
        "cup", object_id="9", **{"label": "cup", "size": (0.08, 0.08, 0.10), "z": z, **overrides}
    )


@pytest.mark.parametrize(
    ("beside", "moves"),
    [
        (replace(cup(0.50), on_id="3"), False),
        (cup(0.80), False),
        (cup(0.05), True),
    ],
    ids=["on a low table", "as high as a table", "on the floor"],
)
def test_only_what_the_base_can_touch_takes_its_room(arm_poses, beside, moves):
    alone = base_after(*picking(arm_poses, remembered(x=2.0)))
    thing = replace(beside, x=alone.x, y=alone.y)

    there = base_after(*picking(arm_poses, remembered(x=2.0), thing))

    assert (there != alone) is moves


def test_a_seat_seen_without_its_legs_takes_the_bases_room(arm_poses):
    alone = base_after(*picking(arm_poses, remembered(x=2.0)))
    seat = replace(chair_at(alone.x, alone.y), z=0.45, size=(0.4, 0.4, 0.06))

    assert base_after(*picking(arm_poses, remembered(x=2.0), seat)) != alone


def test_without_a_known_top_the_far_side_comes_last(arm_poses):
    # Nothing says that the bottle stands on a table, so nothing would keep the way to its
    # far side from leading under one. A bench takes the room at every near stand-off.
    bench = replace(chair_at(1.3, 0.0), size=(0.1, 3.0, 0.9))

    there = base_after(*picking(arm_poses, remembered(x=2.0), bench))

    assert there.x < 2.0


def test_a_memory_that_cannot_say_what_stands_around_does_not_stop_the_pick(
    arm_poses, monkeypatch
):
    alone = base_after(*picking(arm_poses, remembered(x=2.0)))
    robot, ctx = picking(arm_poses, remembered(x=2.0), chair_at(alone.x, alone.y))
    # The first two searches are for the object in the hand and for the bottle.
    lost = StepError(ErrorCode.TIMEOUT, "The object memory did not answer in time.")
    fail_on_call(monkeypatch, ctx.object_memory, "search", 3, lost)

    assert base_after(robot, ctx) == alone


# 60 s is what a relative move gets on the robot, where Nav2 tries for minutes.
TIMED_OUT = "Timed out: the move did not finish within 60 s."
MOVE_THE_CHAIR = (
    "The chair is too close to where Walkie has to stand. Ask the person to move it away, "
    "then try again."
)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        (
            GoalFailed(ErrorCode.SKILL_FAILED, ABORTED),
            "Walkie could not reach a spot to pick up the water bottle from, after 1 try. "
            + MOVE_THE_CHAIR,
        ),
        (StepError(ErrorCode.TIMEOUT, TIMED_OUT), f"{TIMED_OUT} {MOVE_THE_CHAIR}"),
    ],
    ids=["aborted", "out of time"],
)
def test_a_chair_in_every_stand_off_is_named_after_one_drive(arm_poses, fault, message):
    # So wide that the base fits nowhere around the bottle.
    everywhere = replace(chair_at(2.0, 0.0), size=(2.0, 2.0, 0.9))
    robot, ctx = picking(arm_poses, remembered(x=2.0), everywhere)
    robot.faults["base.move_relative"] = fault

    error = fails(ctx)

    assert (error.code, error.message) == (fault.code, message)
    assert verbs(robot) == ["base.move_relative"]


def test_a_chair_seen_during_the_drive_does_not_end_the_search_for_a_free_stand_off(
    arm_poses, monkeypatch
):
    alone = base_after(*picking(arm_poses, remembered(x=2.0)))
    robot, ctx = picking(arm_poses, remembered(x=2.0))
    original, chair = robot.move_relative, chair_at(alone.x, alone.y)
    drives = []

    def blocked_once(*args, **kwargs):
        drives.append(args)
        if len(drives) > 1:
            return original(*args, **kwargs)
        ctx.object_memory.objects[chair.id] = chair
        raise GoalFailed(ErrorCode.SKILL_FAILED, ABORTED)

    monkeypatch.setattr(robot, "move_relative", blocked_once)

    assert pick_object(ctx, "water bottle").startswith("Picked up the water bottle")
    assert len(drives) > 1


def drives_to(monkeypatch, robot: FakeRobot, reached: Callable[[Pose2D], bool]) -> list[Pose2D]:
    """The goal of each relative move from now on; one that is not `reached` fails."""
    goals: list[Pose2D] = []
    original = robot.move_relative

    def drive(forward_m, left_m, turn_deg, **kwargs):
        here = robot.pose()
        cos, sin = math.cos(here.yaw), math.sin(here.yaw)
        goals.append(
            Pose2D(
                here.x + forward_m * cos - left_m * sin,
                here.y + forward_m * sin + left_m * cos,
                here.yaw + math.radians(turn_deg),
            )
        )
        if not reached(goals[-1]):
            raise GoalFailed(ErrorCode.SKILL_FAILED, ABORTED)
        return original(forward_m, left_m, turn_deg, **kwargs)

    monkeypatch.setattr(robot, "move_relative", drive)
    return goals


def apart(goal: Pose2D, other: Pose2D) -> float:
    return math.hypot(goal.x - other.x, goal.y - other.y)


def test_a_roomy_neighbour_is_tried_after_a_drive_that_failed_beside_a_chair(
    arm_poses, monkeypatch
):
    # The chair turns up beside the first stand-off during the drive there. It leaves the
    # one at 10 degrees, 0.12 m further on, all the room it needs, and nothing else works.
    alone = base_after(*picking(arm_poses, remembered(x=2.0)))
    robot, ctx = picking(arm_poses, remembered(x=2.0))
    beside = chair_at(alone.x, alone.y + 0.20 + 0.26 + 0.07)

    def reached(goal: Pose2D) -> bool:
        ctx.object_memory.objects[beside.id] = beside
        return 0.05 < apart(goal, alone) < 0.15

    drives_to(monkeypatch, robot, reached)

    assert pick_object(ctx, "water bottle").startswith("Picked up the water bottle")


def test_after_an_unexplained_failure_neither_a_neighbour_nor_a_blocked_spot_is_tried(
    arm_poses, monkeypatch
):
    # Two chairs leave room only at the first stand-off, at its neighbour 0.12 m away and
    # on the bottle's far side.
    chairs = [
        replace(chair_at(1.35, side * 0.85), id=number, size=(0.6, 0.6, 0.9))
        for number, side in (("20", 1), ("21", -1))
    ]
    robot, ctx = picking(arm_poses, remembered(x=2.0), *chairs)
    goals = drives_to(monkeypatch, robot, lambda goal: False)

    error = fails(ctx)

    assert error.message.endswith(MOVE_THE_CHAIR)
    assert [goal.x > 2.0 for goal in goals] == [False, True, True, True]


def test_a_drive_out_of_time_with_nothing_in_the_way_is_raised_as_it_is(arm_poses):
    robot, ctx = picking(arm_poses, remembered(x=2.0), chair_at(5.0, 5.0))
    late = StepError(ErrorCode.TIMEOUT, TIMED_OUT)
    robot.faults["base.move_relative"] = late

    assert fails(ctx) is late
    assert verbs(robot) == ["base.move_relative"]


def test_an_arm_out_stops_the_drive_without_another_try(arm_poses):
    robot, ctx = picking(arm_poses, remembered())
    robot.move_to("hands_up")

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert verbs(robot) == ["arms.move_to", "base.move_relative"]


def test_a_stop_ends_the_pick_without_another_try(arm_poses):
    robot, ctx = picking(arm_poses, remembered())
    robot.cancel.cancel()

    error = fails(ctx)

    assert error.code is ErrorCode.CANCELLED
    assert verbs(robot) == ["base.move_relative"]


# The grasp


def test_a_close_on_nothing_does_not_lift_and_brings_the_arms_home(arm_poses):
    robot, ctx = picking(arm_poses, remembered(), holds=False)

    error = fails(ctx)

    assert error.code is ErrorCode.SKILL_FAILED
    assert error.message == (
        "Walkie reached the water bottle, but the right hand closed on nothing, so it did "
        "not pick it up. It brought both arms home. The object may have moved: call "
        f"find_objects to look again. {SAFE_SENTENCE}"
    )
    assert len(reaches(robot)) == 2
    assert verbs(robot)[-3:] == ["arms.move_to", "arms.move_to", "arms.restore_touch"]


def test_a_close_on_nothing_whose_move_home_fails_says_both(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered(), holds=False)
    blocked = GoalFailed(ErrorCode.SKILL_FAILED, f"MoveIt found no path. {NOT_SAFE_SENTENCE}")
    fail_on_call(monkeypatch, robot, "move_to", 3, blocked)

    error = fails(ctx)

    assert isinstance(error, GoalFailed)
    assert error.message == (
        "Walkie reached the water bottle, but the right hand closed on nothing, so it did "
        "not pick it up, and the move of the arms home failed: MoveIt found no path. "
        f"{NOT_SAFE_SENTENCE}"
    )


def test_a_failed_move_home_after_the_lift_says_the_hand_holds_the_object(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, remembered())
    blocked = GoalFailed(ErrorCode.SKILL_FAILED, f"MoveIt found no path. {NOT_SAFE_SENTENCE}")
    fail_on_call(monkeypatch, robot, "move_to", 4, blocked)

    error = fails(ctx)

    assert isinstance(error, GoalFailed)
    assert error.message == (
        "The right hand holds the water bottle, but the move of the arms home failed: "
        f"MoveIt found no path. {NOT_SAFE_SENTENCE}"
    )


@pytest.mark.parametrize("refusals", [1, 2])
def test_a_move_home_with_the_object_that_never_started_is_sent_once_more(
    arm_poses, monkeypatch, refusals
):
    robot, ctx = picking(arm_poses, remembered())
    fail_on_call(monkeypatch, robot, "move_to", 3, no_path(), times=refusals)

    if refusals == 1:
        answer = pick_object(ctx, "water bottle")
        assert answer.startswith("Picked up the water bottle with the right hand")
        return
    error = fails(ctx)

    assert isinstance(error, GoalNotStarted)
    assert error.message == (
        "The right hand holds the water bottle, but the move of the arms home failed: "
        f"MoveIt found no path. {NOT_SAFE_SENTENCE}"
    )


@pytest.mark.parametrize(
    ("nth", "problem"),
    [
        (1, "it could not raise the right arm first."),
        (2, "it could not move the left arm out of the way first."),
    ],
    ids=["raise", "clear"],
)
def test_an_arm_that_cannot_get_ready_stops_the_pick(arm_poses, monkeypatch, nth, problem):
    robot, ctx = picking(arm_poses, remembered())
    blocked = GoalFailed(ErrorCode.SKILL_FAILED, f"MoveIt found no path. {SAFE_SENTENCE}")
    fail_on_call(monkeypatch, robot, "move_to", nth, blocked)

    error = fails(ctx)

    assert isinstance(error, GoalFailed)
    assert error.message == (
        f"Walkie did not reach for the water bottle: {problem} MoveIt found no path. "
        f"{SAFE_SENTENCE}"
    )
    assert reaches(robot) == []
    assert "arms.gripper" not in verbs(robot)


def test_a_failed_reach_says_which_step_failed_and_keeps_its_code(arm_poses):
    robot, ctx = picking(arm_poses, remembered())
    robot.faults["arms.reach"] = StepError(
        ErrorCode.SKILL_FAILED, f"MoveIt found no path. {SAFE_SENTENCE}"
    )

    error = fails(ctx)

    assert error.code is ErrorCode.SKILL_FAILED
    assert error.message == (
        f"The reach toward the water bottle failed: MoveIt found no path. {SAFE_SENTENCE}"
    )
    assert "close" not in [c["args"].get("state") for c in robot.calls]


def hand_beside(monkeypatch, robot: FakeRobot, *left_m: float) -> None:
    """Make the nth read of the hand's position the nth of `left_m` off, and later ones true."""
    original = robot.hand_position
    offsets = list(left_m)

    def read(arm, frame_id):
        x, y, z = original(arm, frame_id)
        return x, y + (offsets.pop(0) if offsets else 0.0), z

    monkeypatch.setattr(robot, "hand_position", read)


def test_a_hand_beside_the_pre_grasp_pose_gets_one_straight_move_to_it(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    targets = hand_targets(monkeypatch, robot)
    hand_beside(monkeypatch, robot, 0.04)

    assert pick_object(ctx, "water bottle").startswith("Picked up the water bottle")

    pregrasp, lined_up, *_ = targets
    assert lined_up == pregrasp
    assert len(targets) == 5
    # Straight and without the fingers' allowance: the hand must not touch the bottle yet.
    assert reaches(robot)[1] == (False, True, False, 30.0)


def test_a_hand_almost_at_the_pre_grasp_pose_goes_straight_in(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    hand_beside(monkeypatch, robot, 0.015)

    assert pick_object(ctx, "water bottle").startswith("Picked up the water bottle")
    assert len(reaches(robot)) == 4


def test_a_pick_goes_on_when_the_hand_cannot_be_read(arm_poses):
    robot, ctx = picking(arm_poses, remembered())
    robot.faults["arms.hand_position"] = StepError(ErrorCode.TIMEOUT, "No transform.")

    assert pick_object(ctx, "water bottle").startswith("Picked up the water bottle")
    # Nobody knows how far a straight move to the pre-grasp pose would go, so none is sent.
    assert len(reaches(robot)) == 4


def test_a_hand_far_from_the_pre_grasp_pose_is_left_there_for_a_person(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    hand_beside(monkeypatch, robot, 0.27)

    error = fails(ctx)

    assert (error.code, error.message) == (
        ErrorCode.SKILL_FAILED,
        "The reach toward the water bottle failed: the hand stopped 0.27 m away from where it "
        "should be, so something may have caught the arm. Ask a person to check the arm before "
        f"it moves again. {NOT_SAFE_SENTENCE}",
    )
    # The arm may hang on the furniture, so nothing moves after the reach.
    assert verbs(robot)[-2:] == ["arms.reach", "arms.restore_touch"]


def test_a_hand_still_beside_the_pre_grasp_pose_after_the_line_up_does_not_move_in(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, remembered())
    hand_beside(monkeypatch, robot, 0.06, 0.05)

    error = fails(ctx)

    assert type(error) is StepError
    assert (error.code, error.message) == (
        ErrorCode.SKILL_FAILED,
        "Walkie reached toward the water bottle, but its right hand stopped 0.05 m away from "
        "where it should be, so it did not move the hand in to grasp it. Bring both arms home "
        f"with move_arm_to_pose, then call pick_object again. {NOT_SAFE_SENTENCE}",
    )
    assert len(reaches(robot)) == 2
    assert verbs(robot)[-2:] == ["arms.reach", "arms.restore_touch"]


def test_a_line_up_that_ends_far_off_is_left_there_for_a_person(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    hand_beside(monkeypatch, robot, 0.06, 0.18)

    error = fails(ctx)

    assert error.code is ErrorCode.SKILL_FAILED
    assert "the hand stopped 0.18 m away from where it should be" in error.message
    assert "Ask a person to check the arm" in error.message
    assert len(reaches(robot)) == 2


def test_a_hand_close_enough_after_the_line_up_moves_in(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    hand_beside(monkeypatch, robot, 0.06, 0.025)

    assert pick_object(ctx, "water bottle").startswith("Picked up the water bottle")
    assert len(reaches(robot)) == 5


def test_an_arm_left_out_over_the_table_is_not_raised(arm_poses, monkeypatch):
    # The last pick failed with the hand out, and this one needs no drive.
    robot, ctx = picking(arm_poses, remembered())
    hand_beside(monkeypatch, robot, 0.06, 0.05)
    fails(ctx)
    moved = len(verbs(robot))

    error = fails(ctx)

    assert (error.code, error.message) == (
        ErrorCode.PRECONDITION_FAILED,
        "Walkie did not reach for the water bottle: its arms may be out over the furniture, "
        "and raising one could catch on it. Bring both arms home with move_arm_to_pose, then "
        f"call pick_object again. {NOT_SAFE_SENTENCE}",
    )
    assert verbs(robot)[moved:] == ["arms.restore_touch"]


def kept_clear_of(robot: FakeRobot) -> list[str | None]:
    """The furniture top that each reach was told to keep out of, as the call log has it."""
    return [call["args"]["clear_of"] for call in robot.calls if call["verb"] == "arms.reach"]


def test_only_the_whole_body_reach_keeps_out_of_the_top_under_the_object(arm_poses):
    robot, ctx = picking(arm_poses, replace(remembered(), on_id="3"))
    # The top it stands on lies between a board near the floor and one above it.
    ctx.object_memory.tops["3"] = (top(0.30), top(0.62), top(1.02))

    pick_object(ctx, "water bottle")

    # The straight moves pass close over the top, inside the margin around it.
    assert kept_clear_of(robot) == [repr(top(0.62)), None, None, None]


def test_the_reach_keeps_out_of_a_top_whose_edge_the_object_seems_to_lie_past(arm_poses):
    # The robot corrected where it is on the map since the memory measured the table.
    bottle = replace(remembered(), on_id="3")
    robot, ctx = picking(arm_poses, bottle)
    near, far = bottle.x + 0.04, bottle.x + 1.0
    edge = Surface("table_top", 0.62, ((near, -1.0), (far, -1.0), (far, 1.0), (near, 1.0)))
    ctx.object_memory.tops["3"] = (edge,)

    pick_object(ctx, "water bottle")

    assert kept_clear_of(robot) == [repr(edge), None, None, None]


def test_the_reach_keeps_out_of_a_top_the_memory_learns_of_during_the_drive(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, remembered())
    ctx.object_memory.tops["3"] = (top(0.62),)
    read_again(monkeypatch, ctx, remembered(), replace(remembered(), on_id="3"))

    pick_object(ctx, "water bottle")

    assert kept_clear_of(robot) == [repr(top(0.62)), None, None, None]


def test_the_reach_keeps_out_of_the_top_the_memory_named_before_the_drive(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, replace(remembered(), on_id="3"))
    ctx.object_memory.tops["3"] = (top(0.62),)
    read_again(monkeypatch, ctx, remembered())

    pick_object(ctx, "water bottle")

    assert kept_clear_of(robot) == [repr(top(0.62)), None, None, None]


def test_a_memory_that_cannot_give_the_table_before_the_reach_stops_the_pick(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, replace(remembered(), on_id="3"))
    ctx.object_memory.tops["3"] = (top(0.62),)
    lost = StepError(ErrorCode.TIMEOUT, "The object memory did not answer in time.")
    fail_on_call(monkeypatch, ctx.object_memory, "surfaces", 2, lost)

    error = fails(ctx)

    assert (error.code, error.message) == (
        ErrorCode.UNAVAILABLE,
        "Walkie could not read from its object memory what the water bottle stands on, so it "
        "did not reach for it. Bring both arms home with move_arm_to_pose, then call "
        f"pick_object again. {NOT_SAFE_SENTENCE}",
    )
    assert reaches(robot) == []


@pytest.mark.parametrize(
    ("on_id", "tops"),
    [(None, ()), ("3", ()), ("3", (Surface("side", 0.62, ((2, 0), (3, 0), (3, 1), (2, 1))),))],
    ids=["on nothing known", "no measured top", "not near any top"],
)
def test_an_object_on_no_known_top_is_reached_for_with_nothing_to_keep_out_of(
    arm_poses, on_id, tops
):
    robot, ctx = picking(arm_poses, replace(remembered(), on_id=on_id))
    ctx.object_memory.tops["3"] = tops

    assert pick_object(ctx, "water bottle").startswith("Picked up the water bottle")
    assert kept_clear_of(robot) == [None] * 4


def test_a_hand_that_cannot_be_lined_up_does_not_move_in(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    hand_beside(monkeypatch, robot, 0.04)
    stopped = GoalFailed(ErrorCode.SKILL_FAILED, f"The commander aborted it. {NOT_SAFE_SENTENCE}")
    fail_on_call(monkeypatch, robot, "reach", 2, stopped)

    assert fails(ctx).message == (
        "The reach toward the water bottle failed: The commander aborted it. "
        f"{NOT_SAFE_SENTENCE}"
    )
    assert len(reaches(robot)) == 1


def test_a_stop_while_the_hand_is_read_sends_no_motion_after(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    after_call(monkeypatch, robot, "reach", 1, robot.cancel.cancel)

    assert fails(ctx).code is ErrorCode.CANCELLED
    assert len(reaches(robot)) == 1


def test_a_failed_lift_says_the_hand_holds_the_object(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    stopped = GoalFailed(ErrorCode.SKILL_FAILED, f"The commander aborted it. {NOT_SAFE_SENTENCE}")
    fail_on_call(monkeypatch, robot, "reach", 3, stopped)

    error = fails(ctx)

    assert isinstance(error, GoalFailed)
    assert error.message == (
        "The right hand holds the water bottle, but the lift failed: The commander aborted "
        f"it. {NOT_SAFE_SENTENCE}"
    )


def no_path() -> GoalNotStarted:
    return GoalNotStarted(ErrorCode.SKILL_FAILED, f"MoveIt found no path. {NOT_SAFE_SENTENCE}")


@pytest.mark.parametrize("nth", [2, 3, 4], ids=["approach", "lift", "clear"])
def test_a_straight_move_that_never_started_is_sent_again(arm_poses, monkeypatch, nth):
    robot, ctx = picking(arm_poses, remembered())
    tries = arm_moves.STRAIGHT_TRIES
    fail_on_call(monkeypatch, robot, "reach", nth, no_path(), times=tries - 1)
    targets = hand_targets(monkeypatch, robot)

    answer = pick_object(ctx, "water bottle")

    assert answer.startswith("Picked up the water bottle with the right hand")
    assert len(targets) == 4 + tries - 1
    assert len(set(targets[nth - 1 : nth - 1 + tries])) == 1


def test_a_straight_move_that_never_starts_fails_after_its_last_try(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    logged_since = fail_on_call(
        monkeypatch, robot, "reach", 3, no_path(), times=arm_moves.STRAIGHT_TRIES
    )

    error = fails(ctx)

    assert isinstance(error, GoalNotStarted)
    assert error.message == (
        "The right hand holds the water bottle, but the lift failed: MoveIt found no path. "
        f"{NOT_SAFE_SENTENCE}"
    )
    assert logged_since() == ["arms.restore_touch"]


@pytest.mark.parametrize(
    ("nth", "refused"),
    [
        (1, no_path()),
        (2, GoalFailed(ErrorCode.SKILL_FAILED, f"It aborted. {NOT_SAFE_SENTENCE}")),
    ],
    ids=["whole body", "stopped on the way"],
)
def test_no_other_failed_reach_is_sent_again(arm_poses, monkeypatch, nth, refused):
    robot, ctx = picking(arm_poses, remembered())
    fail_on_call(monkeypatch, robot, "reach", nth, refused)

    assert fails(ctx).message.endswith(refused.message)
    assert len(reaches(robot)) == nth - 1


def test_each_try_of_the_approach_wants_its_own_fresh_sighting(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    original = robot.reach

    def moved_after_the_refusal(arm, pose, *, ready=None, **kwargs):
        if ready is None or len(reaches(robot)) != 1:
            return original(arm, pose, ready=ready, **kwargs)
        ready()
        read_again(monkeypatch, ctx, remembered(x=1.3))
        monkeypatch.setattr(robot, "reach", original)
        raise no_path()

    monkeypatch.setattr(robot, "reach", moved_after_the_refusal)

    error = fails(ctx)

    assert error.message.startswith("The water bottle moved")
    assert refusals(robot) == [None, error.code.value]
    assert "close" not in [call["args"].get("state") for call in robot.calls]


def test_a_stop_between_two_tries_of_a_straight_move_ends_the_pick(arm_poses, monkeypatch):
    monkeypatch.setattr(arm_moves, "REPLAN_S", 30.0)
    robot, ctx = picking(arm_poses, remembered())

    def stopped(*args, **kwargs):
        robot.cancel.cancel()
        raise no_path()

    original = robot.reach
    monkeypatch.setattr(
        robot,
        "reach",
        lambda *args, **kwargs: (stopped if len(reaches(robot)) == 2 else original)(
            *args, **kwargs
        ),
    )

    assert fails(ctx).code is ErrorCode.CANCELLED
    assert len(reaches(robot)) == 2
    assert verbs(robot)[-1] == "arms.restore_touch"


def test_a_failed_move_clear_of_the_surface_says_the_hand_holds_the_object_and_stays(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, remembered())
    stopped = GoalFailed(ErrorCode.SKILL_FAILED, f"The commander aborted it. {NOT_SAFE_SENTENCE}")
    fail_on_call(monkeypatch, robot, "reach", 4, stopped)

    error = fails(ctx)

    assert isinstance(error, GoalFailed)
    assert error.message == (
        "The right hand holds the water bottle, but the move clear of the surface failed: The "
        f"commander aborted it. {NOT_SAFE_SENTENCE}"
    )
    # The move home would swing the held object over the surface, so it is not tried.
    moves = [call["args"] for call in robot.calls if call["verb"] == "arms.move_to"]
    assert [move["pose"] for move in moves] == ["home", "standby"]


# The hand read after the move home


def drop(robot: FakeRobot, arm: str = "right") -> None:
    """The object falls out of `arm`'s hand: the fingers close the rest of the way."""
    robot._finger_m[arm] = robot._require_arms().grippers.closed_position


LOST = (
    "Walkie lifted the water bottle with the right hand, but the hand was empty once both "
    "arms came home: it lost the water bottle after the lift. It may have fallen near where "
    "Walkie stood to pick it up: call find_objects to look for it."
)


@pytest.mark.parametrize(("verb", "nth"), [("reach", 4), ("move_to", 3)], ids=["clear", "home"])
def test_an_object_dropped_after_the_lift_is_reported_lost_not_picked(
    arm_poses, monkeypatch, verb, nth
):
    robot, ctx = picking(arm_poses, remembered())
    after_call(monkeypatch, robot, verb, nth, lambda: drop(robot))

    error = fails(ctx)

    assert type(error) is StepError and error.code is ErrorCode.SKILL_FAILED
    assert error.message == f"{LOST} {SAFE_SENTENCE}"
    # Both arms came home, the hand was read after, and the allowance was turned off.
    assert verbs(robot)[-4:] == [
        "arms.move_to",
        "arms.move_to",
        "arms.read",
        "arms.restore_touch",
    ]
    assert robot.touch is False


def test_a_hand_that_still_holds_the_object_after_the_move_home_is_a_pick(arm_poses):
    robot, ctx = picking(arm_poses, remembered())

    answer = pick_object(ctx, "water bottle")

    assert answer.startswith("Picked up the water bottle with the right hand")
    [read] = [call for call in robot.calls if call["verb"] == "arms.read"]
    assert read["error"] is None
    # The read comes after the arm that picked is home, the other arm too.
    assert verbs(robot)[-3:] == ["arms.move_to", "arms.read", "arms.restore_touch"]


def test_a_failed_read_after_the_move_home_keeps_its_code_and_says_the_object_may_be_lost(
    arm_poses,
):
    robot, ctx = picking(arm_poses, remembered())
    robot.faults["arms.read"] = StepError(
        ErrorCode.TIMEOUT, "The commander did not answer the read of both_arms."
    )

    error = fails(ctx)

    assert type(error) is StepError and error.code is ErrorCode.TIMEOUT
    assert error.message == (
        "Walkie lifted the water bottle with the right hand and brought both arms home, but "
        "could not read the right gripper after, so it may have lost the water bottle after "
        "the lift: The commander did not answer the read of both_arms. Call get_arm_state to "
        f"see whether the right hand still holds it. {SAFE_SENTENCE}"
    )
    assert verbs(robot)[-2:] == ["arms.read", "arms.restore_touch"]
    assert robot.touch is False


def test_a_picking_gripper_that_cannot_be_read_after_the_move_home_fails_the_pick(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, remembered())
    read = robot.read
    why = "The commander's reading of right_gripper lacks openarm_right_finger_joint1."

    def right_unread():
        reading = read()
        left = reading.grippers[0]
        unread = GripperReading("right", None, None, read_error=why, commanded="close")
        return replace(reading, grippers=(left, unread))

    monkeypatch.setattr(robot, "read", right_unread)

    error = fails(ctx)

    assert type(error) is StepError and error.code is ErrorCode.SKILL_FAILED
    assert error.message == (
        "Walkie lifted the water bottle with the right hand and brought both arms home, but "
        "could not read the right gripper after, so it may have lost the water bottle after "
        f"the lift: {why} Call get_arm_state to see whether the right hand still holds it. "
        f"{SAFE_SENTENCE}"
    )


# The finger allowance after the pick


@pytest.mark.parametrize(("nth", "step"), [(2, "approach"), (3, "lift"), (4, "clear")])
def test_a_failed_step_with_the_allowance_on_turns_it_off_and_moves_nothing_after(
    arm_poses, monkeypatch, nth, step
):
    robot, ctx = picking(arm_poses, remembered())
    original = robot.reach

    def fails_with_the_allowance_on(arm, pose, **kwargs):
        if len(reaches(robot)) == nth - 1:
            # The commander had turned the allowance on for this straight move.
            robot.touch = True
            raise GoalFailed(ErrorCode.SKILL_FAILED, f"It aborted. {NOT_SAFE_SENTENCE}")
        return original(arm, pose, **kwargs)

    monkeypatch.setattr(robot, "reach", fails_with_the_allowance_on)

    error = fails(ctx)

    assert isinstance(error, GoalFailed), step
    assert robot.touch is False
    assert verbs(robot)[-1] == "arms.restore_touch"
    assert verbs(robot).count("arms.restore_touch") == 1


def test_a_stop_mid_grasp_turns_the_allowance_off_with_no_motion_after(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    original = robot.reach

    def stopped_during_the_lift(arm, pose, **kwargs):
        if len(reaches(robot)) == 2:
            robot.cancel.cancel()
        return original(arm, pose, **kwargs)

    monkeypatch.setattr(robot, "reach", stopped_during_the_lift)

    error = fails(ctx)

    assert error.code is ErrorCode.CANCELLED
    # The approach left the allowance on; the reset goes through the stop.
    assert robot.touch is False
    # No move home or any other motion after the stopped lift.
    assert verbs(robot) == [
        "base.move_relative",
        "arms.move_to",
        "arms.move_to",
        "arms.gripper",
        "arms.reach",
        "arms.reach",
        "arms.gripper",
        "arms.reach",
        "arms.restore_touch",
    ]


def test_an_unexpected_error_mid_grasp_turns_the_allowance_off_and_is_raised(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, remembered())
    fail_on_call(monkeypatch, robot, "gripper", 2, RuntimeError("the fake broke"))
    robot.touch = True

    with pytest.raises(RuntimeError, match="the fake broke"):
        pick_object(ctx, "water bottle")

    assert robot.touch is False
    assert verbs(robot)[-1] == "arms.restore_touch"


RESET_FAILED = StepError(
    ErrorCode.TIMEOUT, "The commander's /bimanual_commander/set_parameters did not answer."
)
RESET_NOTE = (
    "Walkie could not turn off its fingers' allowance to touch what its cameras sense: The "
    "commander's /bimanual_commander/set_parameters did not answer. Its next motion of an arm "
    "or a gripper sets the allowance again first, and moves only if that works."
)


def test_a_failed_reset_after_a_pick_fails_the_pick_with_the_answer_kept(arm_poses):
    robot, ctx = picking(arm_poses, remembered())
    robot.faults["arms.restore_touch"] = RESET_FAILED

    error = fails(ctx)

    assert type(error) is StepError and error.code is ErrorCode.TIMEOUT
    assert error.message == (
        f"{RESET_NOTE} Picked up the water bottle with the right hand, lifted it and brought "
        f"both arms home. {SAFE_SENTENCE}"
    )
    assert verbs(robot)[-1] == "arms.restore_touch"


def test_a_failed_reset_after_a_failed_step_leads_its_message_and_keeps_its_code(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, remembered())
    stopped = GoalFailed(ErrorCode.SKILL_FAILED, f"The commander aborted it. {NOT_SAFE_SENTENCE}")
    fail_on_call(monkeypatch, robot, "reach", 3, stopped)
    robot.faults["arms.restore_touch"] = RESET_FAILED

    error = fails(ctx)

    assert isinstance(error, GoalFailed) and error.code is ErrorCode.SKILL_FAILED
    assert error.message == (
        f"{RESET_NOTE} The right hand holds the water bottle, but the lift failed: The "
        f"commander aborted it. {NOT_SAFE_SENTENCE}"
    )
    assert verbs(robot)[-1] == "arms.restore_touch"


def test_a_failed_reset_after_an_unexpected_error_is_a_note_on_it(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    fail_on_call(monkeypatch, robot, "gripper", 2, RuntimeError("the fake broke"))
    robot.faults["arms.restore_touch"] = RESET_FAILED

    with pytest.raises(RuntimeError, match="the fake broke") as raised:
        pick_object(ctx, "water bottle")

    assert raised.value.__notes__ == [RESET_NOTE]


def test_a_refusal_before_the_grasp_sends_no_reset(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    read_again(monkeypatch, ctx, replace(remembered(), state="held"))

    fails(ctx)

    # Nothing of this pick turned the allowance on.
    assert "arms.restore_touch" not in verbs(robot)


# What it cannot pick


def test_an_object_it_does_not_remember_is_not_found(arm_poses):
    robot, ctx = picking(arm_poses, remembered(name="cup"))

    error = fails(ctx, " water bottle ")

    assert error.code is ErrorCode.NOT_FOUND
    assert error.message == (
        "Walkie remembers no water bottle. Call recall_object to see what it remembers."
    )
    assert verbs(robot) == []


def test_an_object_with_no_height_cannot_be_reached(arm_poses):
    robot, ctx = picking(arm_poses, remembered(z=None), remembered(object_id="8", x=None))

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert "not exactly where it is" in error.message
    assert verbs(robot) == []


def test_an_empty_name_is_refused(arm_poses):
    _, ctx = picking(arm_poses, remembered())

    assert fails(ctx, "  ").code is ErrorCode.REFUSED


@pytest.mark.parametrize(
    "size",
    [(0.068, 0.068, 0.22), (0.076, 0.076, 0.12), None],
    ids=["bottle", "can", "no-size"],
)
def test_an_object_that_fits_the_open_hand_is_picked(arm_poses, size):
    _, ctx = picking(arm_poses, remembered(size=size))

    assert pick_object(ctx, "water bottle").startswith("Picked up the water bottle")


def test_an_object_wider_than_the_open_hand_is_refused_before_the_drive(arm_poses):
    # A mug: its handle makes the box long one way, and its body is 0.082 m across.
    robot, ctx = picking(arm_poses, remembered(name="mug", size=(0.12, 0.082, 0.10)))

    error = fails(ctx, "mug")

    assert type(error) is StepError and error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "The mug is 0.082 m wide, and the right hand cannot open that wide, so Walkie did "
        "not try to pick it up. Tell the person it cannot pick it up."
    )
    assert verbs(robot) == []


@pytest.mark.parametrize("yaw", [0.0, None], ids=["with-yaw", "no-yaw"])
@pytest.mark.parametrize(
    ("size", "picked"),
    [((0.065, 0.060, 0.20), True), ((0.137, 0.120, 0.20), False)],
    ids=["narrow-when-seen-again", "still-wide"],
)
def test_a_wide_box_not_seen_lately_is_measured_again_after_the_drive(
    arm_poses, monkeypatch, size, picked, yaw
):
    # The box was measured 40 s ago, perhaps with the fingers in view, so it waits
    # for the fresh sighting after the drive.
    stale = remembered(size=(0.137, 0.120, 0.20), yaw=yaw, seen_s_ago=40.0)
    robot, ctx = picking(arm_poses, stale)
    read_again(monkeypatch, ctx, replace(stale, size=size, seen_s_ago=1.0))

    if picked:
        assert pick_object(ctx, "water bottle").startswith("Picked up the water bottle")
        return
    error = fails(ctx)

    # Wider than the open hand both ways, with a yaw or not: no other try would fit it.
    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "The water bottle is 0.120 m wide, and the right hand cannot open that wide, so "
        f"Walkie did not reach for it. {SAFE_SENTENCE}"
    )
    assert verbs(robot) == ["base.move_relative"]


def test_a_stale_box_wide_both_ways_is_driven_to_as_if_it_had_no_box(arm_poses, monkeypatch):
    # No heading fits a box this wide, so the drive keeps the robot's own line to it,
    # as for an object with no box, rather than only the two headings across a side.
    pick_settings(monkeypatch, observation_wait_s=0.2)
    drives = []
    for size in (None, (0.137, 0.120, 0.20)):
        robot, ctx = picking(arm_poses, remembered(size=size, yaw=0.0, seen_s_ago=40.0))
        # Not seen again after the drive, so each pick ends there.
        assert "has not seen it in the last few seconds" in fails(ctx).message
        drives.append(
            [call["args"] for call in robot.calls if call["verb"] == "base.move_relative"]
        )

    assert drives[1] == drives[0]


def test_a_long_object_is_approached_along_its_length_and_gripped_across_it(
    arm_poses, monkeypatch
):
    # A box 0.14 m long lying along y: from the robot's own line to it, along x, the
    # hand would close across its length.
    size = (0.14, 0.068, 0.22)
    robot, ctx = picking(arm_poses, remembered(size=size, yaw=math.pi / 2))
    targets = hand_targets(monkeypatch, robot)

    assert pick_object(ctx, "water bottle").startswith("Picked up the water bottle")

    assert len(targets) == 4
    for pose in targets:
        assert width_across_fingers(size, math.pi / 2, pose.yaw) == pytest.approx(0.068)


def test_a_drive_that_stops_where_the_fingers_meet_a_long_object_end_to_end_gets_no_reach(
    arm_poses, monkeypatch
):
    # A box 0.30 m long lying along y: the fingers fit across it only within about 12
    # degrees of square to its length. The base stops 0.20 m along x from its goal,
    # which turns the hand's line to the object by about 16 degrees.
    size = (0.30, 0.05, 0.10)
    robot, ctx = picking(arm_poses, remembered(size=size, yaw=math.pi / 2))
    drive = robot.move_relative

    def aside(forward_m=0.0, left_m=0.0, turn_deg=0.0, **kwargs):
        return drive(forward_m + 0.20, left_m, turn_deg, **kwargs)

    monkeypatch.setattr(robot, "move_relative", aside)

    error = fails(ctx)

    here = robot.pose()
    approach = math.atan2(0.0 - here.y, 1.0 - here.x)
    width = width_across_fingers(size, math.pi / 2, approach + math.pi)
    assert width > 0.078
    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "From where Walkie stopped, the right hand would close across the water bottle "
        f"where it is {width:.3f} m wide, wider than the hand opens, so Walkie did not "
        f"reach for it. Call pick_object again to approach it afresh. {SAFE_SENTENCE}"
    )
    assert verbs(robot) == ["base.move_relative"]


def test_unreadable_settings_stop_the_pick_before_anything_moves(arm_poses, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    robot, ctx = picking(arm_poses, remembered())

    error = fails(ctx)

    assert error.code is ErrorCode.INTERNAL
    assert error.message == "Walkie's pick settings cannot be read, so it cannot pick."
    assert robot.calls == []


# -- What the hand holds, as the object memory records it (decision PK-70) -------------

RIGHT_HAND = "openarm_right_hand_tcp"
HANDOVER = (
    "To give it to a person, move the right arm to the hands_up pose and open the gripper "
    "once they hold it."
)
FULL_HAND = f"To put it down, call place_object. {HANDOVER}"


def holding(arm_poses, held: RecalledObject, *, in_hand: bool = True):
    """A pick of the water bottle while the memory holds `held` in the right hand.

    With `in_hand` the right fingers rest where a close on an object stops them.
    """
    robot, ctx = picking(arm_poses, remembered(), replace(held, state="held"))
    ctx.object_memory.holders[held.id] = RIGHT_HAND
    if in_hand:
        robot._finger_m["right"] = HELD_FINGER_M
    return robot, ctx


CUP = remembered("cup", object_id="9", label="cup")


def test_a_pick_while_the_hand_holds_another_object_is_refused_before_anything_moves(
    arm_poses,
):
    robot, ctx = holding(arm_poses, CUP)

    error = fails(ctx)

    assert type(error) is StepError and error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "Walkie's right hand already holds the cup, and opening it to pick up the water "
        f"bottle would drop it. {FULL_HAND}"
    )
    # Only the gripper was read, and the memory still holds the cup in the hand.
    assert verbs(robot) == ["arms.read"]
    assert [call[0] for call in ctx.object_memory.calls] == ["search"]
    assert ctx.object_memory.objects["9"].state == "held"


def test_a_pick_of_the_object_already_in_the_hand_says_how_to_let_go_of_it(arm_poses):
    robot, ctx = holding(arm_poses, remembered(object_id="12"))

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        f"Walkie is already holding the water bottle in its right hand. {FULL_HAND}"
    )
    assert verbs(robot) == ["arms.read"]


def test_a_gripper_that_cannot_be_read_with_an_object_held_refuses_the_pick(arm_poses):
    robot, ctx = holding(arm_poses, CUP)
    robot.faults["arms.read"] = StepError(
        ErrorCode.TIMEOUT, "The commander did not answer the read of both_arms."
    )

    error = fails(ctx)

    # Opening a hand that may hold the cup could drop it.
    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message.startswith("Walkie's right hand already holds the cup")
    assert ctx.object_memory.objects["9"].state == "held"


def test_a_gripper_whose_finger_cannot_be_read_with_an_object_held_refuses_the_pick(
    arm_poses, monkeypatch
):
    robot, ctx = holding(arm_poses, CUP, in_hand=False)
    read = robot.read

    def unread_fingers():
        # As RosArms reports a gripper joint missing from the reading.
        reading = read()
        grippers = tuple(replace(g, in_grasp_band=None) for g in reading.grippers)
        return replace(reading, grippers=grippers)

    monkeypatch.setattr(robot, "read", unread_fingers)

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message.startswith("Walkie's right hand already holds the cup")
    assert ctx.object_memory.objects["9"].state == "held"


def test_a_blank_name_is_refused_before_the_hand_is_checked(arm_poses):
    robot, ctx = holding(arm_poses, CUP)

    error = fails(ctx, "   ")

    assert (error.code, error.message) == (
        ErrorCode.REFUSED,
        "Refused: name the object to pick up.",
    )
    assert verbs(robot) == []
    assert ctx.object_memory.calls == []


def test_an_object_held_in_the_other_hand_stays_held_and_the_pick_goes_on(arm_poses):
    robot, ctx = holding(arm_poses, CUP, in_hand=False)
    ctx.object_memory.holders["9"] = "openarm_left_hand_tcp"

    answer = pick_object(ctx, "water bottle")

    # The memory refuses the right hand's record for the left hand's cup.
    assert answer.startswith("Picked up the water bottle with the right hand")
    memory = ctx.object_memory
    assert memory.calls[1] == ("set_state", "9", "grip_lost", RIGHT_HAND)
    assert memory.objects["9"].state == "held"
    assert memory.holders["9"] == "openarm_left_hand_tcp"
    assert memory.objects["7"].state == "held"


def test_a_stop_during_the_gripper_read_ends_the_pick(arm_poses):
    robot, ctx = holding(arm_poses, CUP)
    robot.faults["arms.read"] = StepError(
        ErrorCode.CANCELLED, "Cancelled the read of the arms: a stop is in effect."
    )

    error = fails(ctx)

    assert error.code is ErrorCode.CANCELLED
    assert verbs(robot) == ["arms.read"]


def test_an_object_held_in_an_empty_hand_is_recorded_lost_and_the_pick_goes_on(arm_poses):
    robot, ctx = holding(arm_poses, CUP, in_hand=False)

    answer = pick_object(ctx, "water bottle")

    assert answer.startswith("Picked up the water bottle with the right hand")
    memory = ctx.object_memory
    assert memory.calls[:3] == [
        ("search", "", 10, None, ("held",)),
        ("set_state", "9", "grip_lost", RIGHT_HAND),
        ("search", "water bottle", 10, (0.0, 0.0), ("present",)),
    ]
    assert memory.objects["9"].state == "missing"
    assert memory.objects["7"].state == "held"


def test_the_memory_records_the_object_held_after_the_close_and_before_the_lift(
    arm_poses, monkeypatch
):
    robot, ctx = picking(arm_poses, remembered())
    memory = ctx.object_memory
    record = memory.set_state
    before: list[list[str]] = []

    def recording(*args, **kwargs):
        before.append(verbs(robot))
        return record(*args, **kwargs)

    monkeypatch.setattr(memory, "set_state", recording)

    pick_object(ctx, "water bottle")

    [moved] = before
    # The close is the last motion before the record, and the lift the next one after.
    assert moved[-1] == "arms.gripper"
    assert verbs(robot)[len(moved)] == "arms.reach"
    assert memory.calls[-1] == ("set_state", "7", "grasp_succeeded", RIGHT_HAND)
    assert memory.objects["7"].state == "held"
    assert memory.holders["7"] == RIGHT_HAND


@pytest.mark.parametrize(
    "error",
    [
        StepError(ErrorCode.UNAVAILABLE, "Object memory is unavailable: no such operation."),
        StepError(ErrorCode.INTERNAL, "Object memory answered INVALID: bad revision."),
        StepError(ErrorCode.TIMEOUT, "The object memory did not answer in time."),
    ],
    ids=["unavailable", "internal", "timeout"],
)
def test_a_memory_that_cannot_record_the_grasp_does_not_stop_the_pick(arm_poses, error):
    robot, ctx = picking(arm_poses, remembered())
    ctx.object_memory.set_error = error

    answer = pick_object(ctx, "water bottle")

    assert answer.startswith("Picked up the water bottle with the right hand")
    assert ctx.object_memory.objects["7"].state == "present"


def test_an_object_dropped_after_the_lift_is_recorded_lost(arm_poses, monkeypatch):
    robot, ctx = picking(arm_poses, remembered())
    after_call(monkeypatch, robot, "move_to", 3, lambda: drop(robot))

    error = fails(ctx)

    assert error.code is ErrorCode.SKILL_FAILED
    assert ctx.object_memory.calls[-2:] == [
        ("set_state", "7", "grasp_succeeded", RIGHT_HAND),
        ("set_state", "7", "grip_lost", RIGHT_HAND),
    ]
    assert ctx.object_memory.objects["7"].state == "missing"
    assert ctx.grips == {}


def top(z: float, x: float = 1.0, y: float = 0.0) -> Surface:
    """A square top, 0.6 m wide, with its centre at (x, y)."""
    corners = ((x - 0.3, y - 0.3), (x + 0.3, y - 0.3), (x + 0.3, y + 0.3), (x - 0.3, y + 0.3))
    return Surface(f"top_{z}", z, corners)


def test_a_pick_notes_how_far_above_the_objects_bottom_the_hand_holds_it(arm_poses):
    # The bottle's centre is 0.75 m high, and the side grasp takes it there.
    _, ctx = picking(arm_poses, replace(remembered(), on_id="3"))
    ctx.object_memory.tops["3"] = (
        top(0.30),
        # The board it stands on, under one it does not stand over and one above it.
        top(0.62),
        top(0.70, x=2.0),
        top(1.02),
    )

    pick_object(ctx, "water bottle")

    assert ctx.grips == {"right": Grip(pytest.approx(0.13))}


def test_an_object_that_lies_just_past_the_edge_of_its_top_stands_on_it(arm_poses):
    # The memory measured the top and the bottle at different times, 5 cm apart.
    size = (0.07, 0.07, 0.24)
    _, ctx = picking(arm_poses, replace(remembered(z=0.74, size=size), on_id="3"))
    ctx.object_memory.tops["3"] = (top(0.62, x=1.35),)

    pick_object(ctx, "water bottle")

    assert ctx.grips == {"right": Grip(pytest.approx(0.15), size)}


@pytest.mark.parametrize(
    ("on_id", "tops"),
    [(None, ()), ("3", ()), ("3", (top(0.62, x=2.0),))],
    ids=["on nothing known", "no measured top", "not near any top"],
)
def test_a_pick_that_cannot_tell_the_objects_bottom_still_notes_its_size(arm_poses, on_id, tops):
    size = (0.07, 0.07, 0.24)
    _, ctx = picking(arm_poses, replace(remembered(size=size), on_id=on_id))
    ctx.object_memory.tops["3"] = tops
    ctx.grips["right"] = Grip(0.2)

    answer = pick_object(ctx, "water bottle")

    assert answer.startswith("Picked up the water bottle with the right hand")
    assert ctx.grips == {"right": Grip(None, size)}


@pytest.mark.parametrize("side", [0.0, math.nan, math.inf])
def test_a_box_with_a_side_that_is_no_length_is_noted_as_no_size(arm_poses, side):
    _, ctx = picking(arm_poses, remembered())
    bottle = replace(remembered(), size=(0.07, 0.07, side))

    note_grip(ctx, "right", bottle, 0.75, top(0.62))

    assert ctx.grips == {"right": Grip(pytest.approx(0.13))}


def test_a_tall_object_is_taken_above_its_centre_and_the_note_says_so(arm_poses, monkeypatch):
    # A 0.24 m bottle on a top 0.62 m high: 0.65 of its height, 0.156 m, is above the
    # 0.15 m that keep the forearm clear of the table.
    robot, ctx = picking(
        arm_poses, replace(remembered(z=0.74, size=(0.07, 0.07, 0.24)), on_id="3")
    )
    ctx.object_memory.tops["3"] = (top(0.62),)
    targets = hand_targets(monkeypatch, robot)

    pick_object(ctx, "water bottle")

    pregrasp, taken, *_ = targets
    assert (pregrasp.z, taken.z) == pytest.approx((0.77, 0.77))
    # The size too, which the memory no longer gives once the hand holds the bottle.
    assert ctx.grips == {"right": Grip(pytest.approx(0.15), (0.07, 0.07, 0.24))}
