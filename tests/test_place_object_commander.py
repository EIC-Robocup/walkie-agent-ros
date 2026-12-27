"""place_object through RosArms and a real CommanderClient against FakeCommander over ROS.

tests/test_place_object.py covers the place's steps over FakeRobot. These tests cover what
only the commander can show: the goals and the hand pose it answers with, a straight move
that it reports as done although the hand stopped short, and its allow_gripper_vs_octomap
after the place. The base and the object memory are stand-ins, as in
tests/test_pick_object_commander.py.
"""

from dataclasses import replace

import pytest

from conftest import PROJECT_ROOT
from test_object_memory_atomics import Remembers
from test_pick_object import RIGHT_HAND
from test_place_object import BOARDS, BOTTLE, GRIP, PLACES, SHELF
from test_ros_arms import Spinner, wait_until
from walkie_agent.arm.poses import GRIPPER_GROUPS, load_arm_poses, load_robot_model
from walkie_agent.capabilities import Ctx
from walkie_agent.capabilities.fake import FakeRobot
from walkie_agent.errors import ErrorCode, StepError
from walkie_agent.ros import arms as arms_module
from walkie_agent.ros import commander as commander_module
from walkie_agent.ros.arms import RosArms
from walkie_agent.ros.commander import CommanderClient
from walkie_agent.sim.fake_commander import FakeCommander
from walkie_agent.tools.atomic import arm_moves, place, place_object

TOUCH = "allow_gripper_vs_octomap"
# The travel of one finger on the bottle: inside the commander's grasp band.
BOTTLE_WIDTH_M = 0.02


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """The project's config files, and no waits but the fake commander's own."""
    monkeypatch.chdir(PROJECT_ROOT)
    monkeypatch.setattr(commander_module, "TOUCH_SETTLE_S", 0.0)
    monkeypatch.setattr(arms_module, "STILL_POLL_S", 0.01)
    monkeypatch.setattr(place, "LOOK_S", 0.01)
    monkeypatch.setattr(arm_moves, "REPLAN_S", 0.01)


@pytest.fixture
def fake_commander(ros):
    model = load_robot_model(PROJECT_ROOT / "config" / "robot_model.toml")
    node = FakeCommander(model, move_time_s=0.05, gripper_time_s=0.02)
    node.object_widths[GRIPPER_GROUPS["right"]] = BOTTLE_WIDTH_M
    spinner = Spinner(node)
    yield node
    spinner.close()


@pytest.fixture
def ctx(connector, fake_commander):
    """Walkie at the kitchen table with the bottle in its right hand."""
    robot = FakeRobot({"places": PLACES, "objects": {}, "people": {}, "start": "table"})
    poses = load_arm_poses(
        PROJECT_ROOT / "config" / "arm_poses.toml", PROJECT_ROOT / "config" / "robot_model.toml"
    )
    client = CommanderClient(connector, robot.cancel, poses)
    assert wait_until(client.available), "The client never discovered the fake commander."
    arms = RosArms(client, robot.cancel, sim=True)
    arms.reset_touch_at_start()
    assert arms.gripper("right", "close").outcome == "holding"
    made = Ctx(
        cancel=robot.cancel,
        base=robot,
        speech=robot,
        vision=robot,
        arms=arms,
        object_memory=Remembers(
            SHELF, BOTTLE, holders={BOTTLE.id: RIGHT_HAND}, tops={SHELF.id: BOARDS}
        ),
    )
    made.grips["right"] = GRIP
    yield made
    client.destroy()


def right_gripper_goals(fake: FakeCommander) -> int:
    return [group for group, _ in fake.gripper_goals].count("right_gripper")


def test_a_place_ends_with_the_hand_open_the_arms_home_and_the_allowance_off(ctx, fake_commander):
    answer = place_object(ctx, "shelf")

    assert answer.startswith("Put down the bottle on level 3 of the shelf")
    # In front of the board, over it, down, and back out.
    assert len(fake_commander.pose_goals) == 4
    assert right_gripper_goals(fake_commander) == 2
    assert ctx.object_memory.objects[BOTTLE.id].state == "missing"
    assert fake_commander.get_parameter(TOUCH).value is False


def attached_at_goals(ctx, fake_commander, monkeypatch) -> list[list[str]]:
    """Give the bottle a size, and note what is attached to the hands as each pose goal goes."""
    monkeypatch.setattr(arms_module, "HELD_SETTLE_S", 0.01)
    ctx.grips["right"] = replace(GRIP, size=(0.07, 0.07, 0.21))
    attached = []
    real = ctx.arms._client.go_to_pose

    def go_to_pose(*args, **kwargs):
        attached.append(list(fake_commander.held_boxes))
        return real(*args, **kwargs)

    monkeypatch.setattr(ctx.arms._client, "go_to_pose", go_to_pose)
    return attached


def test_the_way_to_the_shelf_goes_without_the_object_when_there_is_no_way_with_it(
    ctx, fake_commander, monkeypatch
):
    attached = attached_at_goals(ctx, fake_commander, monkeypatch)
    # The lift group twice and then the whole-body group: one whole try of the reach.
    fake_commander.paths_refused = 3

    assert place_object(ctx, "shelf").startswith("Put down the bottle")

    held = ["right_gripper"]
    # Three refusals, the way there, over the board, down, and back out.
    assert attached == [held, held, held, [], held, [], []]


def test_the_object_is_a_part_of_the_hand_until_it_is_over_the_board(
    ctx, fake_commander, monkeypatch
):
    attached = attached_at_goals(ctx, fake_commander, monkeypatch)

    assert place_object(ctx, "shelf").startswith("Put down the bottle")

    # In front of the board, over it, down, and back out.
    assert attached == [["right_gripper"], ["right_gripper"], [], []]
    # The close of the pick, the two that attached the bottle, and the opening.
    assert right_gripper_goals(fake_commander) == 4
    assert fake_commander.get_parameter("grasp_scene_action").value == "none"


def before_reach(ctx, monkeypatch, changes) -> None:
    """Run changes[n]() right before the nth reach."""
    real = ctx.arms.reach
    count = 0

    def reach(*args, **kwargs):
        nonlocal count
        count += 1
        if count in changes:
            changes[count]()
        return real(*args, **kwargs)

    monkeypatch.setattr(ctx.arms, "reach", reach)


@pytest.mark.parametrize(
    ("short_from", "goals"), [(1, 2), (3, 4)], ids=["in front of the shelf", "on the way down"]
)
def test_a_hand_that_stops_short_of_a_move_reported_as_done_keeps_the_object(
    ctx, fake_commander, monkeypatch, short_from, goals
):
    # As after a straight move that covered 90 % of its way, which the commander calls a
    # success.
    def stop_short():
        fake_commander.hand_error_m = (0.0, 0.0, place.HAND_TOLERANCE_M + 0.01)

    before_reach(ctx, monkeypatch, {short_from: stop_short})

    with pytest.raises(StepError) as raised:
        place_object(ctx, "shelf")

    assert raised.value.code is ErrorCode.SKILL_FAILED
    assert raised.value.message.startswith("Walkie could not put the bottle on level 3")
    # In front of the shelf, one straight move to line the hand up. From inside the shelf
    # the hand first goes straight back to in front of it.
    assert len(fake_commander.pose_goals) == goals
    front, back = fake_commander.pose_goals[0], fake_commander.pose_goals[-1]
    assert (back.x, back.y, back.z) == (front.x, front.y, front.z)
    # The gripper only got the close that took the bottle.
    assert right_gripper_goals(fake_commander) == 1
    assert ctx.object_memory.objects[BOTTLE.id].state == "held"
    assert fake_commander.get_parameter(TOUCH).value is False


def test_a_hand_a_little_off_its_goal_still_lets_go(ctx, fake_commander):
    fake_commander.hand_error_m = (0.0, place.HAND_TOLERANCE_M - 0.01, 0.0)

    assert place_object(ctx, "shelf").startswith("Put down the bottle")


def test_a_refused_way_down_backs_out_with_the_object_and_the_allowance_off(
    ctx, fake_commander, monkeypatch
):
    def refuse():
        fake_commander.pose_failure = "Planning Failed"

    def allow():
        fake_commander.pose_failure = None

    tries = arm_moves.STRAIGHT_TRIES
    before_reach(ctx, monkeypatch, {3: refuse, 3 + tries: allow})

    with pytest.raises(StepError) as raised:
        place_object(ctx, "shelf")

    assert raised.value.message.startswith("Walkie could not put the bottle on level 3")
    front, _over, *refused, back = fake_commander.pose_goals
    assert len(refused) == tries
    assert (back.x, back.y, back.z) == (front.x, front.y, front.z)
    assert right_gripper_goals(fake_commander) == 1
    assert fake_commander.get_parameter(TOUCH).value is False


def test_a_stop_before_the_place_sends_no_goal(ctx, fake_commander):
    ctx.cancel.cancel()

    with pytest.raises(StepError) as raised:
        place_object(ctx, "shelf")

    assert raised.value.code is ErrorCode.CANCELLED
    assert fake_commander.pose_goals == []
