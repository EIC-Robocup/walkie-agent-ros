"""place_object and list_levels over FakeRobot with a stand-in object memory (PK-82, PK-83).

The furniture is the Chula simulation's: its shelf and its kitchen table, with the tops
of the object memory's seed and the named places of config/locations.chula_pat14_6.toml.
"""

import math
from dataclasses import replace

import pytest

from conftest import PROJECT_ROOT
from test_object_memory_atomics import Clock, Remembers
from test_pick_object import (
    ABORTED,
    HANDOVER,
    RIGHT_HAND,
    Drawings,
    after_call,
    fail_on_call,
    hand_targets,
    kept_clear_of,
    no_path,
    reaches,
    remembered,
    verbs,
)
from walkie_agent.arm.pick import load_pick_settings
from walkie_agent.arm.poses import load_arm_poses
from walkie_agent.arm.state import NOT_SAFE_SENTENCE, SAFE_SENTENCE
from walkie_agent.capabilities import (
    Ctx,
    Grip,
    HeldBox,
    Pose2D,
    RecalledObject,
    Surface,
    UnavailableObjectMemory,
)
from walkie_agent.capabilities.fake import HELD_FINGER_M, FakeRobot
from walkie_agent.errors import ErrorCode, GoalFailed, StepError
from walkie_agent.tools.atomic import arm_moves, list_levels, pick_object, place, place_object

PLACES = {
    "living room": {"x": 1.7629, "y": -1.483, "yaw": 0.0, "room": "living room"},
    "kitchen room": {"x": 1.3176, "y": -4.0123, "yaw": -1.5605, "room": "kitchen room"},
    "table": {"x": 1.7023, "y": -3.957, "yaw": -1.556, "room": "kitchen room"},
    "shelf": {"x": 2.4868, "y": -6.4086, "yaw": -1.5697, "room": "kitchen room"},
}
SHELF = replace(
    remembered("shelf", object_id="4", label="shelf", x=2.39, y=-7.34, z=None), named=True
)
SHELF_OUTLINE = ((1.75, -7.575), (3.03, -7.575), (3.03, -7.105), (1.75, -7.105))
BOARDS = tuple(
    Surface(f"shelf_level_{level}", z, SHELF_OUTLINE)
    for level, z in enumerate((0.12, 0.52, 0.92, 1.32, 1.72), start=1)
)
TABLE = replace(
    remembered("kitchen table", object_id="3", label="table", x=1.45, y=-5.34, z=None),
    named=True,
)
TABLE_TOP = Surface(
    "kitchen_table_top", 0.75, ((0.625, -5.79), (2.275, -5.79), (2.275, -4.89), (0.625, -4.89))
)
# At the table's far end, away from every drive to it.
LOW_BOARD = Surface(
    "kitchen_table_board", 0.30, ((0.7, -5.6), (0.9, -5.6), (0.9, -5.2), (0.7, -5.2))
)
STOOL = remembered("stool", object_id="6", label="stool", x=1.0, y=-3.0, z=None)
BOTTLE = replace(
    remembered("bottle", object_id="7", x=None, y=None, z=None), state="held", room=None
)
# How far above its bottom the hand holds the bottle, as the pick noted it.
GRIP_M = 0.117
GRIP = Grip(GRIP_M)
BOTH_HOME = "brought both arms home"


@pytest.fixture(autouse=True)
def project_dir(monkeypatch):
    # place_object reads config/pick.toml from the working directory, as main.py does.
    monkeypatch.chdir(PROJECT_ROOT)


@pytest.fixture(autouse=True)
def short_waits(monkeypatch):
    monkeypatch.setattr(place, "LOOK_S", 0.01)
    monkeypatch.setattr(arm_moves, "REPLAN_S", 0.01)


@pytest.fixture(scope="module")
def arm_poses():
    return load_arm_poses(
        PROJECT_ROOT / "config" / "arm_poses.toml", PROJECT_ROOT / "config" / "robot_model.toml"
    )


def carrying(
    arm_poses,
    *standing: RecalledObject,
    held: tuple[RecalledObject, ...] = (BOTTLE,),
    in_hand: bool = True,
    start: str = "table",
):
    """A FakeRobot at `start` with `held` in its right hand, and what the memory holds.

    `standing` are the objects that stand on the furniture. With `in_hand` the right
    fingers rest where a close on an object stops them.
    """
    robot = FakeRobot(
        {"places": PLACES, "objects": {}, "people": {}, "start": start},
        arm_poses=arm_poses,
        clock=Clock(),
    )
    if in_hand:
        robot._finger_m["right"] = HELD_FINGER_M
    memory = Remembers(
        SHELF,
        TABLE,
        STOOL,
        *held,
        *standing,
        holders={found.id: RIGHT_HAND for found in held},
        tops={SHELF.id: BOARDS, TABLE.id: (TABLE_TOP,)},
    )
    ctx = Ctx(
        cancel=robot.cancel,
        base=robot,
        speech=robot,
        vision=robot,
        arms=robot,
        object_memory=memory,
    )
    if held:
        ctx.grips["right"] = GRIP
    return robot, ctx


def row(z: float, first_id: int) -> list[RecalledObject]:
    """Cans that fill the shelf's board at height `z` from end to end."""
    return [
        remembered(
            "can",
            object_id=str(first_id + step),
            x=1.75 + 0.1 * step,
            y=-7.29,
            z=z + 0.06,
            size=(0.07, 0.07, 0.12),
        )
        for step in range(14)
    ]


def fails(ctx: Ctx, where: str = "shelf", level: int = 0) -> StepError:
    with pytest.raises(StepError) as raised:
        place_object(ctx, where, level)
    return raised.value


def states_sent(ctx: Ctx) -> list[tuple]:
    return [call[1:] for call in ctx.object_memory.calls if call[0] == "set_state"]


def grippers(robot: FakeRobot) -> list[str]:
    return [call["args"]["state"] for call in robot.calls if call["verb"] == "arms.gripper"]


def moves(robot: FakeRobot) -> list[dict]:
    return [call["args"] for call in robot.calls if call["verb"] == "arms.move_to"]


HOME_KEEPING_CLEAR = [
    {"pose": "home", "arm": "right", "lift_m": 0.7435, "touch": False},
    {"pose": "home", "arm": "left"},
]
HOME_TOUCHING = [
    {"pose": "home", "arm": "right", "lift_m": 0.7435, "touch": True},
    {"pose": "home", "arm": "left"},
]


# The place


def test_a_place_drives_up_reaches_in_lets_go_and_brings_both_arms_home(
    arm_poses, monkeypatch
):
    robot, ctx = carrying(arm_poses)
    targets = hand_targets(monkeypatch, robot)

    answer = place_object(ctx, "shelf")

    assert answer == (
        f"Put down the bottle on level 3 of the shelf and {BOTH_HOME}. {SAFE_SENTENCE}"
    )
    assert [verb for verb in verbs(robot) if verb not in ("arms.read", "arms.hand_position")] == [
        "base.move_relative",
        "arms.move_to",
        "arms.reach",
        "arms.reach",
        "arms.reach",
        "arms.gripper",
        "arms.reach",
        "arms.move_to",
        "arms.move_to",
        "arms.restore_touch",
    ]
    # The whole-body reach to in front of the board, then straight in, down and out, on
    # which the fingers may touch the octomap.
    assert reaches(robot) == [
        (True, False, False, 90.0),
        (False, True, True, 30.0),
        (False, True, True, 30.0),
        (False, True, True, 30.0),
    ]
    # The robot faces the shelf squarely, and the hand goes in square to it.
    here = robot.pose()
    assert here.yaw == pytest.approx(-math.pi / 2)
    assert here.y == pytest.approx(-7.105 - 0.15 + 0.69)
    front, over, release, out = targets
    assert {round(target.x, 6) for target in targets} == {round(here.x - 0.20, 6)}
    assert (over.y, over.z) == pytest.approx((-7.255 + 0.06, 0.92 + GRIP_M + 0.02 + 0.04))
    assert (release.y, release.z) == pytest.approx((over.y, 0.92 + GRIP_M + 0.02))
    assert (front.y, front.z) == pytest.approx((over.y + 0.22, over.z))
    assert (out.y, out.z) == pytest.approx((front.y, release.z))
    assert moves(robot) == [{"pose": "standby", "arm": "left"}, *HOME_KEEPING_CLEAR]
    assert grippers(robot) == ["open"]
    assert robot.touch is False


def test_a_place_is_recorded_and_the_hand_counts_as_free(arm_poses):
    _, ctx = carrying(arm_poses)

    place_object(ctx, "shelf")

    assert states_sent(ctx) == [("7", "place_succeeded", RIGHT_HAND)]
    assert ctx.object_memory.objects["7"].state == "missing"
    assert ctx.grips == {}


def test_a_memory_that_cannot_record_the_place_does_not_stop_the_way_home(arm_poses):
    robot, ctx = carrying(arm_poses)
    ctx.object_memory.set_error = StepError(ErrorCode.TIMEOUT, "The memory did not answer.")

    assert place_object(ctx, "shelf").endswith(SAFE_SENTENCE)
    assert moves(robot)[-2:] == HOME_KEEPING_CLEAR


def test_a_place_on_a_table_names_no_level(arm_poses, monkeypatch):
    robot, ctx = carrying(arm_poses)
    targets = hand_targets(monkeypatch, robot)

    answer = place_object(ctx, "kitchen table")

    assert answer == f"Put down the bottle on the kitchen table and {BOTH_HOME}. {SAFE_SENTENCE}"
    # Over the edge on the side of the table's named place, 0.15 m in.
    assert robot.pose().y == pytest.approx(-4.89 - 0.15 + 0.69)
    assert targets[2].z == pytest.approx(0.75 + GRIP_M + 0.02)


@pytest.mark.parametrize(
    ("noted", "above_the_top"),
    [(0.117, 0.117), (0.01, 0.04), (None, 0.14), (0.60, 0.14)],
    ids=["noted", "lower than the hand reaches", "unknown", "too high to be true"],
)
def test_the_hand_opens_at_the_height_the_pick_noted(
    arm_poses, monkeypatch, noted, above_the_top
):
    robot, ctx = carrying(arm_poses)
    ctx.grips.clear()
    if noted is not None:
        ctx.grips["right"] = Grip(noted)
    targets = hand_targets(monkeypatch, robot)

    place_object(ctx, "kitchen table")

    assert targets[2].z == pytest.approx(0.75 + above_the_top + 0.02)


def test_the_plan_is_drawn_before_the_drive_and_before_the_reach(arm_poses):
    robot, ctx = carrying(arm_poses)
    drawings = Drawings(robot)

    place_object(replace(ctx, display=drawings), "shelf")

    stages = [(stage, target.name) for stage, _, target, _ in drawings.shown]
    assert stages == [
        ("driving to the stand-off", "shelf"),
        ("planned before the reach", "shelf"),
    ]
    assert "arms.reach" not in drawings.shown[-1][3]


# The level


@pytest.mark.parametrize(("level", "z"), [(2, 0.52), (3, 0.92)])
def test_the_level_asked_for_is_the_one_used(arm_poses, monkeypatch, level, z):
    robot, ctx = carrying(arm_poses)
    targets = hand_targets(monkeypatch, robot)

    answer = place_object(ctx, "shelf", level)

    assert answer.startswith(f"Put down the bottle on level {level} of the shelf")
    assert targets[2].z == pytest.approx(z + GRIP_M + 0.02)


@pytest.mark.parametrize("level", [1, 4, 5])
def test_a_level_out_of_reach_is_refused_with_the_ones_that_work(arm_poses, level):
    robot, ctx = carrying(arm_poses)

    error = fails(ctx, level=level)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        f"Walkie's right hand cannot put anything on level {level} of the shelf: it is out of "
        "reach. Levels 2 and 3 have a free spot: ask the person, or call place_object again "
        "with that level."
    )
    assert verbs(robot) == ["arms.read"]


def test_a_full_level_is_refused_and_never_swapped_for_another(arm_poses):
    robot, ctx = carrying(arm_poses, *row(0.92, 100))

    error = fails(ctx, level=3)

    assert error.message == (
        "Walkie knows no free spot on level 3 of the shelf that its right hand reaches. Level 2 "
        "has a free spot: ask the person, or call place_object again with that level."
    )
    assert verbs(robot) == ["arms.read"]
    # Without a level Walkie takes the one that is left.
    assert "on level 2 of the shelf" in place_object(ctx, "shelf")


def test_a_shelf_with_no_free_level_says_that_walkie_still_holds_the_object(arm_poses):
    robot, ctx = carrying(arm_poses, *row(0.92, 100), *row(0.52, 200))

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "Walkie knows no free spot on the shelf that its right hand reaches. It still holds the "
        "bottle: tell the person, or put it on other furniture."
    )
    assert verbs(robot) == ["arms.read"]


@pytest.mark.parametrize(
    ("where", "level", "has"),
    [("shelf", 6, "5 levels"), ("shelf", -1, "5 levels"), ("kitchen table", 2, "1 level")],
)
def test_a_level_the_furniture_does_not_have_is_refused(arm_poses, where, level, has):
    robot, ctx = carrying(arm_poses)

    error = fails(ctx, where, level)

    assert error.code is ErrorCode.REFUSED
    assert error.message == (
        f"Refused: the {where} has {has}, counted from the lowest, which is 1."
    )
    assert verbs(robot) == ["arms.read"]


# The list of the levels


def on_board(level: int, name: str, object_id: str, **overrides) -> RecalledObject:
    """A thing that stands in the middle of the shelf's board `level`."""
    z = BOARDS[level - 1].z + 0.06
    fields = {"x": 2.39, "y": -7.29, "z": z, "size": (0.07, 0.07, 0.12), **overrides}
    return remembered(name, object_id=object_id, **fields)


def test_the_levels_are_listed_from_the_lowest_with_what_was_seen_on_each(arm_poses):
    chips = replace(on_board(2, "chips bag", "20", seen_s_ago=12.6), category="snack")
    can = replace(on_board(4, "pringles can", "21"), category="snack")
    apple = replace(on_board(3, "apple", "22", x=2.06, seen_s_ago=None), category="fruit")
    robot, ctx = carrying(arm_poses, can, chips, apple)

    answer = list_levels(ctx, "shelf")

    assert answer == {
        "furniture": "shelf",
        "levels": [
            {"level": 1, "objects": [], "placing": "out of reach"},
            {
                "level": 2,
                "objects": [{"name": "chips bag", "category": "snack", "last_seen_s_ago": 13}],
                "placing": "possible",
            },
            {
                "level": 3,
                "objects": [{"name": "apple", "category": "fruit", "last_seen_s_ago": None}],
                "placing": "possible",
            },
            {
                "level": 4,
                "objects": [{"name": "pringles can", "category": "snack", "last_seen_s_ago": 1}],
                "placing": "out of reach",
            },
            {"level": 5, "objects": [], "placing": "out of reach"},
        ],
    }
    # Listing moves nothing.
    assert verbs(robot) == []


def test_the_list_agrees_with_what_a_place_on_each_level_answers(arm_poses):
    placing = {
        entry["level"]: entry["placing"]
        for entry in list_levels(carrying(arm_poses, *row(0.92, 100))[1], "shelf")["levels"]
    }

    assert placing == {
        1: "out of reach", 2: "possible", 3: "full", 4: "out of reach", 5: "out of reach"
    }
    for level, listed in placing.items():
        _, ctx = carrying(arm_poses, *row(0.92, 100))
        if listed == "possible":
            assert f"on level {level} of the shelf" in place_object(ctx, "shelf", level)
        else:
            refused = {"full": "knows no free spot", "out of reach": "it is out of reach"}
            assert refused[listed] in fails(ctx, level=level).message


def test_the_levels_can_be_listed_with_an_empty_hand(arm_poses):
    _, ctx = carrying(arm_poses, held=(), in_hand=False)

    listed = list_levels(ctx, "shelf")["levels"]

    assert [entry["placing"] for entry in listed].count("possible") == 2


def test_a_table_is_listed_as_one_level(arm_poses):
    cup = remembered("cup", object_id="30", x=1.0, y=-5.3, z=0.80, size=(0.08, 0.08, 0.1))
    _, ctx = carrying(arm_poses, cup, on_board(2, "chips bag", "20"))

    answer = list_levels(ctx, " kitchen table ")

    assert answer["furniture"] == "kitchen table"
    (only,) = answer["levels"]
    assert (only["level"], only["placing"]) == (1, "possible")
    assert [seen["name"] for seen in only["objects"]] == ["cup"]


def test_the_list_is_for_the_side_a_place_drives_to(arm_poses):
    # The table's named place is on its north side, where cans fill the edge. The robot
    # stands on the south side, where the edge is free.
    cans = [replace(can, y=-5.04, z=0.81) for can in row(0.92, 100)]
    more = [replace(can, id=str(200 + n), x=can.x - 1.1) for n, can in enumerate(cans)]
    robot, ctx = carrying(arm_poses, *cans, *more)
    robot.go_to_pose(Pose2D(1.7, -6.3, math.pi / 2))

    (only,) = list_levels(ctx, "kitchen table")["levels"]

    assert only["placing"] == "full"


@pytest.mark.parametrize(
    ("where", "code", "says"),
    [
        ("cupboard", ErrorCode.NOT_FOUND, "Walkie remembers no cupboard."),
        ("stool", ErrorCode.PRECONDITION_FAILED, "does not know how high the stool is"),
        ("  ", ErrorCode.REFUSED, "Refused: name the furniture"),
    ],
)
@pytest.mark.parametrize("tool", [list_levels, place_object])
def test_furniture_walkie_does_not_know_is_told_the_same_way_by_both_tools(
    arm_poses, tool, where, code, says
):
    _, ctx = carrying(arm_poses)

    with pytest.raises(StepError) as raised:
        tool(ctx, where)

    assert raised.value.code is code
    assert says in raised.value.message


# What stands there


def test_the_furniture_does_not_stand_in_its_own_way(arm_poses):
    _, ctx = carrying(arm_poses)
    ctx.object_memory.objects[SHELF.id] = replace(SHELF, size=(1.28, 0.47, 1.8))

    assert place_object(ctx, "shelf").startswith("Put down the bottle on level 3 of the shelf")


def test_an_object_seen_from_in_front_of_the_shelf_moves_the_spot_and_the_base(
    arm_poses, monkeypatch
):
    robot, ctx = carrying(arm_poses)
    targets = hand_targets(monkeypatch, robot)

    def seen():
        ahead = robot.pose().x - 0.20
        can = remembered("can", object_id="50", x=ahead, y=-7.25, z=1.0, size=(0.07, 0.07, 0.12))
        ctx.object_memory.objects["50"] = can

    after_call(monkeypatch, robot, "move_relative", 1, seen)

    place_object(ctx, "shelf", 3)

    can = ctx.object_memory.objects["50"]
    assert verbs(robot).count("base.move_relative") == 2
    assert abs(targets[2].x - can.x) >= 0.15
    assert robot.pose().x - 0.20 == pytest.approx(targets[2].x)


def test_a_level_taken_during_the_drive_ends_the_place_with_the_arms_state(
    arm_poses, monkeypatch
):
    robot, ctx = carrying(arm_poses)
    after_call(
        monkeypatch,
        robot,
        "move_relative",
        1,
        lambda: ctx.object_memory.objects.update({can.id: can for can in row(0.92, 100)}),
    )

    error = fails(ctx, level=3)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message.startswith("Walkie knows no free spot on level 3 of the shelf")
    assert error.message.endswith(SAFE_SENTENCE)
    assert "arms.move_to" not in verbs(robot)


# The drive


def test_from_another_room_walkie_drives_to_the_furnitures_named_place_first(arm_poses):
    robot, ctx = carrying(arm_poses, start="living room")

    place_object(ctx, "shelf")

    drives = [call for call in robot.calls if call["verb"] in ("base.go_to", "base.move_relative")]
    assert [call["verb"] for call in drives] == ["base.go_to", "base.move_relative"]
    assert drives[0]["args"]["place"] == "shelf"


def test_furniture_far_away_with_no_named_place_near_it_is_refused(arm_poses):
    robot, ctx = carrying(arm_poses, start="living room")
    far = replace(SHELF, id="40", name="cupboard", x=2.39, y=-12.0)
    ctx.object_memory.objects["40"] = far
    ctx.object_memory.tops["40"] = tuple(
        replace(board, outline=tuple((x, y - 4.66) for x, y in board.outline)) for board in BOARDS
    )

    error = fails(ctx, "cupboard")

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "The cupboard is far away, and Walkie knows no named place within 2 m of it to drive to "
        "first."
    )
    assert verbs(robot) == ["arms.read"]


def test_a_spot_nav2_cannot_reach_gives_way_to_one_well_apart_from_it(
    arm_poses, monkeypatch
):
    robot, ctx = carrying(arm_poses)
    targets = hand_targets(monkeypatch, robot)
    straight_ahead = PLACES["shelf"]["x"] - 0.20
    fail_on_call(
        monkeypatch, robot, "move_relative", 1, GoalFailed(ErrorCode.SKILL_FAILED, ABORTED)
    )

    place_object(ctx, "shelf")

    assert abs(targets[2].x - straight_ahead) >= 0.15 - 1e-9


def stops_short(monkeypatch, robot: FakeRobot, by_m: float) -> list[bool]:
    """End every relative move `by_m` before its goal, and tell which ones moved the base.

    Nav2 does so: it calls a goal reached as soon as the base is within its tolerance,
    so a goal closer than that moves nothing.
    """
    moved: list[bool] = []
    original = robot.move_relative

    def short(forward_m, left_m, turn_deg, **kwargs):
        way = math.hypot(forward_m, left_m)
        moved.append(way > by_m)
        if way <= by_m:
            return robot.pose()
        share = (way - by_m) / way
        return original(forward_m * share, left_m * share, turn_deg, **kwargs)

    monkeypatch.setattr(robot, "move_relative", short)
    return moved


@pytest.mark.parametrize("by_m", [0.03, 0.06, 0.08, 0.095])
@pytest.mark.parametrize("start_x", [1.60, 1.70, 1.80, 1.90])
def test_a_base_that_stops_beside_its_goal_still_finds_a_free_spot(
    arm_poses, monkeypatch, start_x, by_m
):
    # The can and the apple leave 0.02 m of the edge between them, and more on the right.
    can = remembered("can", object_id="50", x=1.64, y=-5.10, z=0.86, size=(0.08, 0.08, 0.23))
    apple = remembered("apple", object_id="51", x=1.26, y=-5.10, z=0.79, size=(0.08, 0.08, 0.08))
    robot, ctx = carrying(arm_poses, can, apple)
    robot.go_to_pose(Pose2D(start_x, -4.0, -math.pi / 2))
    stops_short(monkeypatch, robot, by_m)

    assert place_object(ctx, "kitchen table").startswith("Put down the bottle on")


def test_a_base_that_stops_beside_its_goal_stays_there_when_a_spot_is_in_reach(
    arm_poses, monkeypatch
):
    robot, ctx = carrying(arm_poses)
    moved = stops_short(monkeypatch, robot, 0.07)

    place_object(ctx, "kitchen table")

    assert moved == [True]


def test_a_spot_taken_once_more_moves_the_base_once_more(arm_poses, monkeypatch):
    # A can appears where the bottle would go after the first drive, and another one after
    # the second.
    robot, ctx = carrying(arm_poses)
    targets = hand_targets(monkeypatch, robot)

    def seen(object_id: str) -> None:
        ctx.object_memory.objects[object_id] = remembered(
            "can", object_id=object_id, x=robot.pose().x - 0.20, y=-7.25, z=1.0,
            size=(0.07, 0.07, 0.12),
        )

    after_call(monkeypatch, robot, "move_relative", 2, lambda: seen("51"))
    after_call(monkeypatch, robot, "move_relative", 1, lambda: seen("50"))

    place_object(ctx, "shelf", 3)

    assert verbs(robot).count("base.move_relative") == 3
    cans = [ctx.object_memory.objects[object_id] for object_id in ("50", "51")]
    assert min(abs(targets[2].x - can.x) for can in cans) >= 0.15


def test_a_base_that_never_gets_to_a_spot_is_told_before_an_arm_moves(arm_poses, monkeypatch):
    robot, ctx = carrying(arm_poses)
    moved = stops_short(monkeypatch, robot, 0.30)

    error = fails(ctx, "kitchen table")

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message.startswith("The free spots on the kitchen table are out of the right")
    assert error.message.endswith(SAFE_SENTENCE)
    assert "arms.move_to" not in verbs(robot)
    # The drive up, and then as often as place_object lines up.
    assert moved == [True] + place.LINE_UPS * [False]


def test_from_behind_the_furniture_walkie_drives_to_its_named_place_first(arm_poses):
    # The table's named place is on its north side, and the robot stands on its south side,
    # near enough for one move but with the table in between.
    robot, ctx = carrying(arm_poses)
    robot.go_to_pose(Pose2D(1.7, -6.3, math.pi / 2))
    before = len(robot.calls)

    place_object(ctx, "kitchen table")

    drives = [
        call
        for call in robot.calls[before:]
        if call["verb"] in ("base.go_to", "base.move_relative")
    ]
    assert [call["verb"] for call in drives] == ["base.go_to", "base.move_relative"]
    assert drives[0]["args"]["place"] == "table"


@pytest.mark.parametrize(
    "tops", [(TABLE_TOP,), (LOW_BOARD, TABLE_TOP)], ids=["one top", "a small board below it"]
)
def test_a_way_across_the_furniture_is_not_driven(arm_poses, monkeypatch, tops):
    # The table's named place is on its north side, and the robot stands on its south side,
    # where the drive to the named place leaves it.
    robot, ctx = carrying(arm_poses)
    ctx.object_memory.tops[TABLE.id] = tops
    robot.go_to_pose(Pose2D(1.7, -6.3, math.pi / 2))
    fail_on_call(monkeypatch, robot, "go_to", 1, GoalFailed(ErrorCode.SKILL_FAILED, ABORTED))
    before = len(robot.calls)

    error = fails(ctx, "kitchen table")

    assert error.code is ErrorCode.SKILL_FAILED
    assert error.message.startswith("Walkie could not reach a spot to put down the bottle from")
    assert error.message.endswith("The last one: the way there leads too close to the furniture.")
    assert "base.move_relative" not in [call["verb"] for call in robot.calls[before:]]


MOVE_THE_STOOL = (
    "The stool is too close to where Walkie has to stand. Ask the person to move it away, "
    "then try again."
)


def seat(object_id: str, x: float, **overrides) -> RecalledObject:
    """One of the Chula stools on the table's north side, as the memory's seed holds it."""
    return remembered(
        "stool",
        object_id=object_id,
        label="chair",
        x=x,
        z=0.25,
        **{"y": -4.53, "size": (0.31, 0.31, 0.49), "yaw": 0.0, **overrides},
    )


def test_the_middle_between_two_stools_goes_before_the_nearest_spot_on_a_stool(arm_poses):
    # From the table's named place the first spot has the base at x = 1.70, on the second
    # stool. The base, 0.48 m wide, fits only between the two, which leave 0.65 m.
    robot, ctx = carrying(arm_poses, seat("20", 0.95), seat("21", 1.91))

    place_object(ctx, "kitchen table")

    assert verbs(robot).count("base.move_relative") == 1
    assert robot.pose().x == pytest.approx((0.95 + 1.91) / 2, abs=0.02)


def test_a_drive_out_of_time_in_a_narrow_gap_asks_to_move_the_stool(arm_poses):
    robot, ctx = carrying(arm_poses, seat("20", 0.95), seat("21", 1.91))
    late = StepError(ErrorCode.TIMEOUT, "Timed out: the move did not finish within 60 s.")
    robot.faults["base.move_relative"] = late

    error = fails(ctx, "kitchen table")

    assert (error.code, error.message) == (late.code, f"{late.message} {MOVE_THE_STOOL}")


def test_a_turned_box_takes_the_room_that_it_covers_turned(arm_poses):
    # A bench beside the first spot, 0.9 m long. Along the table's edge it reaches into the
    # base's place, and square to the edge it stands clear of it.
    def stands_at(yaw: float) -> float:
        robot, ctx = carrying(arm_poses, seat("20", 1.2, size=(0.9, 0.2, 0.45), yaw=yaw))
        place_object(ctx, "kitchen table")
        return robot.pose().x

    assert stands_at(math.pi / 2) == pytest.approx(1.70, abs=0.01)
    assert stands_at(0.0) > 1.2 + 0.45 + 0.24


def test_a_box_at_an_angle_takes_the_room_on_the_side_it_leans_to(arm_poses):
    # A narrow bench north of the first spot. Turned one way, its end by the table leans
    # away from the base's place, and turned the other way it leans into it.
    def stands_at(yaw_deg: float) -> float:
        bench = seat("20", 1.25, y=-4.0, size=(0.9, 0.1, 0.45), yaw=math.radians(yaw_deg))
        robot, ctx = carrying(arm_poses, bench)
        place_object(ctx, "kitchen table")
        return robot.pose().x

    assert stands_at(45.0) == pytest.approx(1.70, abs=0.01)
    assert stands_at(-45.0) > 1.9


def test_a_stool_seen_on_the_way_to_the_named_place_is_not_driven_to(arm_poses, monkeypatch):
    robot, ctx = carrying(arm_poses)
    robot.go_to_pose(Pose2D(1.7, -1.0, -math.pi / 2))
    stool = seat("21", 1.91)

    def seen() -> None:
        ctx.object_memory.objects[stool.id] = stool

    after_call(monkeypatch, robot, "go_to", 1, seen)

    place_object(ctx, "kitchen table")

    assert verbs(robot).count("base.move_relative") == 1
    assert robot.pose().x <= 1.91 - 0.155 - 0.24


def test_a_free_spot_too_far_for_one_move_is_driven_to_over_the_named_place(arm_poses):
    # The stool stands on the spots within one move, and the free ones are 3.01 m away.
    robot, ctx = carrying(arm_poses, seat("21", 1.91))
    robot.go_to_pose(Pose2D(4.5, -4.35, math.pi))
    before = len(robot.calls)

    place_object(ctx, "kitchen table")

    drives = [
        call["verb"]
        for call in robot.calls[before:]
        if call["verb"] in ("base.go_to", "base.move_relative")
    ]
    assert drives == ["base.go_to", "base.move_relative"]
    assert robot.pose().x <= 1.91 - 0.155 - 0.24


def test_a_spot_the_memory_calls_blocked_is_still_tried_when_there_is_no_other(arm_poses):
    # The memory may hold a chair where none stands any more.
    robot, ctx = carrying(arm_poses, *(seat(str(20 + n), 0.5 + 0.4 * n) for n in range(6)))

    assert place_object(ctx, "kitchen table").startswith("Put down the bottle")

    assert verbs(robot).count("base.move_relative") == 1


def test_the_stool_that_leaves_no_spot_is_named_after_one_drive(arm_poses):
    robot, ctx = carrying(arm_poses, *(seat(str(20 + n), 0.5 + 0.4 * n) for n in range(6)))
    robot.faults["base.move_relative"] = GoalFailed(ErrorCode.SKILL_FAILED, ABORTED)

    error = fails(ctx, "kitchen table")

    assert error.code is ErrorCode.SKILL_FAILED
    assert error.message == (
        f"Walkie could not reach a spot to put down the bottle from, after 1 try. {MOVE_THE_STOOL}"
    )
    assert verbs(robot) == ["arms.read", "base.move_relative"]


def test_the_base_does_not_leave_the_spot_it_stands_on_for_a_remembered_chair(arm_poses):
    robot, ctx = carrying(arm_poses, seat("20", 0.95), seat("21", 1.91))
    robot.go_to_pose(Pose2D(1.7, -4.35, -math.pi / 2))
    before = len(robot.calls)

    place_object(ctx, "kitchen table")

    assert "base.move_relative" not in [call["verb"] for call in robot.calls[before:]]


def test_a_base_almost_at_a_spot_beside_a_stool_drives_to_one_with_room(arm_poses):
    # It stands 0.07 m from its spot, which a drive would have to cover, and the stool
    # stands in it.
    robot, ctx = carrying(arm_poses, seat("21", 1.91))
    robot.go_to_pose(Pose2D(1.7, -4.28, -math.pi / 2))

    place_object(ctx, "kitchen table")

    assert robot.pose().x <= 1.91 - 0.155 - 0.24


# What the hand holds


def test_an_empty_hand_is_told_and_the_lost_object_recorded(arm_poses):
    robot, ctx = carrying(arm_poses, in_hand=False)

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "Walkie's right hand is empty, so there is nothing to put down. It no longer holds the "
        "bottle."
    )
    assert states_sent(ctx) == [("7", "grip_lost", RIGHT_HAND)]
    assert ctx.grips == {}
    assert verbs(robot) == ["arms.read"]


def test_a_hand_that_never_held_anything_is_told_without_a_record(arm_poses):
    _, ctx = carrying(arm_poses, held=(), in_hand=False)

    assert fails(ctx).message == (
        "Walkie's right hand is empty, so there is nothing to put down."
    )
    assert states_sent(ctx) == []


def test_an_object_walkie_did_not_pick_up_is_not_put_down_but_may_be_handed_over(arm_poses):
    robot, ctx = carrying(arm_poses, held=())

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "Walkie's right hand holds something, but Walkie does not remember picking it up, so it "
        f"cannot tell how to put it down. {HANDOVER}"
    )
    assert verbs(robot) == ["arms.read"]


def test_an_object_held_from_above_is_refused(arm_poses):
    apple = replace(BOTTLE, name="apple", label="apple")
    robot, ctx = carrying(arm_poses, held=(apple,))

    error = fails(ctx)

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message == (
        "Walkie holds the apple from above, and it can only put down what it holds from the "
        f"side. {HANDOVER}"
    )
    assert verbs(robot) == ["arms.read"]


def test_a_gripper_that_cannot_be_read_stops_the_place_before_the_drive(arm_poses):
    robot, ctx = carrying(arm_poses)
    robot.faults["arms.read"] = StepError(ErrorCode.TIMEOUT, "The commander did not answer.")

    error = fails(ctx)

    assert error.code is ErrorCode.UNAVAILABLE
    assert "get_arm_state" in error.message
    assert states_sent(ctx) == []
    assert "base.move_relative" not in verbs(robot)


# The furniture


def test_a_blank_name_is_refused(arm_poses):
    robot, ctx = carrying(arm_poses)

    assert fails(ctx, "  ").code is ErrorCode.REFUSED
    assert robot.calls == []


def test_furniture_the_memory_does_not_know_is_not_found(arm_poses):
    _, ctx = carrying(arm_poses)

    error = fails(ctx, "dishwasher")

    assert error.code is ErrorCode.NOT_FOUND
    assert error.message == (
        "Walkie remembers no dishwasher. Call recall_object to see what it remembers."
    )


def test_furniture_whose_height_was_never_measured_is_refused(arm_poses):
    robot, ctx = carrying(arm_poses)

    error = fails(ctx, "stool")

    assert error.code is ErrorCode.PRECONDITION_FAILED
    assert error.message.startswith("Walkie does not know how high the stool is")
    assert verbs(robot) == []


# The other three pieces of the Chula seed that the detector calls "table".
OTHER_TABLES = tuple(
    replace(
        remembered(name, object_id=object_id, label="table", x=x, y=y, z=None), named=True
    )
    for name, object_id, x, y in (
        ("bar", "1", 0.23, -7.25),
        ("coffee table", "2", 2.71, -1.67),
        ("tv desk", "9", 0.97, -0.38),
    )
)


def furnish(ctx: Ctx, *pieces: RecalledObject) -> None:
    """Add furniture to the memory, each piece with one top 0.75 m high around its centre."""
    for piece in pieces:
        corners = ((-0.4, -0.4), (0.4, -0.4), (0.4, 0.4), (-0.4, 0.4))
        outline = tuple((piece.x + dx, piece.y + dy) for dx, dy in corners)
        ctx.object_memory.objects[piece.id] = piece
        ctx.object_memory.tops[piece.id] = (Surface(f"top_{piece.id}", 0.75, outline),)


def nameless(label: str, object_id: str, x: float, y: float) -> RecalledObject:
    """Furniture that the detector found and nobody named, so its name is its label."""
    return remembered(label, object_id=object_id, label=label, x=x, y=y, z=None)


@pytest.mark.parametrize("tool", [list_levels, place_object])
def test_a_word_that_fits_furniture_of_several_names_is_refused_with_the_names(arm_poses, tool):
    # Asked for "table", Walkie once put a bottle for the kitchen table on the nearer bar.
    robot, ctx = carrying(arm_poses, start="shelf")
    furnish(ctx, *OTHER_TABLES)

    with pytest.raises(StepError) as raised:
        tool(ctx, "Table")

    assert raised.value.code is ErrorCode.REFUSED
    assert raised.value.message == (
        'Refused: "Table" fits the kitchen table, the bar, the coffee table and the tv desk. '
        "Call again with the full name of the one the person meant, or ask them which."
    )
    assert verbs(robot) == []


@pytest.mark.parametrize("where", ["kitchen table", "Kitchen Table"])
def test_the_full_name_finds_the_furniture_among_others_of_its_kind(arm_poses, where):
    _, ctx = carrying(arm_poses, start="shelf")
    furnish(ctx, *OTHER_TABLES)

    assert list_levels(ctx, where)["furniture"] == "kitchen table"


def test_a_word_that_fits_furniture_of_one_name_is_enough(arm_poses):
    _, ctx = carrying(arm_poses)

    assert list_levels(ctx, "table")["furniture"] == "kitchen table"


def test_a_shelf_nobody_named_does_not_pass_for_the_one_named_shelf(arm_poses):
    # A run in the Chula simulation kept a second "shelf", which the detector saw on the bar.
    robot, ctx = carrying(arm_poses)
    furnish(ctx, nameless("shelf", "70", -0.09, -7.41))
    robot.go_to_pose(Pose2D(0.2, -6.4, -math.pi / 2))

    assert len(list_levels(ctx, "shelf")["levels"]) == len(BOARDS)


def test_a_table_nobody_named_does_not_stand_in_for_the_named_ones(arm_poses):
    robot, ctx = carrying(arm_poses)
    furnish(ctx, nameless("table", "35", 1.7, -3.0))

    error = fails(ctx, "table")

    assert error.code is ErrorCode.REFUSED
    assert "fits an unnamed table and the kitchen table." in error.message
    assert verbs(robot) == []


def test_among_furniture_nobody_named_the_nearest_is_meant(arm_poses):
    _, ctx = carrying(arm_poses)
    del ctx.object_memory.objects[TABLE.id]
    far, close = nameless("table", "51", 0.3, -7.3), nameless("table", "35", 1.7, -5.4)
    furnish(ctx, far, close)

    list_levels(ctx, "table")

    assert ("surfaces", close.id) in ctx.object_memory.calls
    assert ("surfaces", far.id) not in ctx.object_memory.calls


def test_furniture_the_detector_once_called_a_table_does_not_make_the_word_unclear(arm_poses):
    # The detector called the simulated sofa a table in 286 of 1052 sightings.
    _, ctx = carrying(arm_poses)
    sofa = nameless("sofa", "35", 1.7, -3.0)
    furnish(ctx, sofa)
    ctx.object_memory.aliases[sofa.id] = ("table",)

    assert list_levels(ctx, "table")["furniture"] == "kitchen table"


def test_without_an_object_memory_the_place_says_so(arm_poses):
    _, ctx = carrying(arm_poses)

    error = fails(replace(ctx, object_memory=UnavailableObjectMemory()))

    assert error.code is ErrorCode.UNAVAILABLE


def test_unreadable_settings_stop_the_place_before_anything_moves(
    arm_poses, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    robot, ctx = carrying(arm_poses)

    error = fails(ctx)

    assert error.code is ErrorCode.INTERNAL
    assert robot.calls == []


# A move that fails


GAVE_UP = (
    "Walkie could not put the bottle on level 3 of the shelf: the right arm did not get there. "
    f"It still holds the bottle and {BOTH_HOME}. Call place_object to try once more, or tell "
    f"the person. {SAFE_SENTENCE}"
)


def refused_goal() -> GoalFailed:
    return GoalFailed(ErrorCode.SKILL_FAILED, "Planning Failed")


def test_a_reach_that_never_got_in_front_of_the_shelf_just_goes_home(
    arm_poses, monkeypatch
):
    robot, ctx = carrying(arm_poses)
    fail_on_call(monkeypatch, robot, "reach", 1, refused_goal())

    error = fails(ctx)

    assert (error.code, error.message) == (ErrorCode.SKILL_FAILED, GAVE_UP)
    assert reaches(robot) == []
    assert moves(robot)[1:] == HOME_KEEPING_CLEAR
    assert grippers(robot) == []
    assert states_sent(ctx) == []
    assert ctx.grips == {"right": GRIP}


def test_a_straight_move_in_that_never_started_needs_no_way_out(
    arm_poses, monkeypatch
):
    robot, ctx = carrying(arm_poses)
    fail_on_call(monkeypatch, robot, "reach", 2, refused_goal())

    assert fails(ctx).message == GAVE_UP
    assert len(reaches(robot)) == 1
    assert moves(robot)[1:] == HOME_KEEPING_CLEAR


def test_a_failure_inside_the_shelf_backs_straight_out_with_the_object(
    arm_poses, monkeypatch
):
    robot, ctx = carrying(arm_poses)
    targets = hand_targets(monkeypatch, robot)
    fail_on_call(monkeypatch, robot, "reach", 3, refused_goal())

    assert fails(ctx).message == GAVE_UP
    front, _over, back = targets
    assert back == front
    assert reaches(robot)[-1] == (False, True, True, 30.0)
    assert moves(robot)[1:] == HOME_KEEPING_CLEAR
    assert grippers(robot) == []


def hand_off_on(monkeypatch, robot, *reads: int, by_m: float = 0.05) -> None:
    """Make the nth reads of the hand's position, for n in `reads`, `by_m` off."""
    real = robot.hand_position
    count = 0

    def read(arm, frame_id):
        nonlocal count
        count += 1
        x, y, z = real(arm, frame_id)
        return (x, y + by_m, z) if count in reads else (x, y, z)

    monkeypatch.setattr(robot, "hand_position", read)


# In front of the board, the hand is read again after one straight move to line it up.
@pytest.mark.parametrize("reads", [(1, 2), (2,)], ids=["in front", "over the board"])
def test_a_hand_that_stopped_short_never_opens(arm_poses, monkeypatch, reads):
    robot, ctx = carrying(arm_poses)
    hand_off_on(monkeypatch, robot, *reads)

    assert fails(ctx).message == GAVE_UP
    assert grippers(robot) == []


def test_a_hand_beside_the_spot_in_front_gets_one_straight_move_to_it(arm_poses, monkeypatch):
    robot, ctx = carrying(arm_poses)
    targets = hand_targets(monkeypatch, robot)
    hand_off_on(monkeypatch, robot, 1)

    assert place_object(ctx, "shelf").startswith("Put down the bottle")

    front, lined_up, *_ = targets
    assert lined_up == front
    # Straight and without the fingers' allowance: the hand is still in front of the shelf.
    assert reaches(robot)[1] == (False, True, False, 30.0)
    assert len(targets) == 5


def test_only_the_whole_body_reach_keeps_out_of_the_top_the_object_goes_on(arm_poses):
    robot, ctx = carrying(arm_poses)

    place_object(ctx, "shelf")

    # The straight moves carry the object over the board, inside the margin around it.
    assert kept_clear_of(robot) == [repr(BOARDS[2]), None, None, None]


def taken_along(monkeypatch, robot: FakeRobot, *refused: int) -> list[HeldBox | None]:
    """The held object that every reach from now on takes along, in order.

    The nth reach of each n in `refused` finds no path.
    """
    original = robot.reach
    boxes: list[HeldBox | None] = []

    def recording(*args, **kwargs):
        boxes.append(kwargs["holding"])
        if len(boxes) in refused:
            raise no_path()
        return original(*args, **kwargs)

    monkeypatch.setattr(robot, "reach", recording)
    return boxes


@pytest.mark.parametrize(
    ("size", "grip_m", "width_m", "half_height_m"),
    [
        ((0.07, 0.066, 0.21), 0.117, 0.07, 0.093),
        # Held below its middle: the box ends as far above the grip as the bottom is below.
        ((0.066, 0.07, 0.25), 0.10, 0.07, 0.10),
        # Wider than any object the hand can hold, so the memory's size is off.
        ((0.12, 0.09, 0.21), 0.117, 0.078, 0.093),
        # The settings' grip height, 0.14 m, stands in for one not known or not true.
        ((0.07, 0.07, 0.21), None, 0.07, 0.07),
        ((0.07, 0.07, 0.21), 0.60, 0.07, 0.07),
    ],
    ids=[
        "held above its middle", "held below its middle", "too wide",
        "grip height not known", "grip too high to be true",
    ],
)
def test_the_way_to_the_shelf_and_the_straight_move_in_take_the_object_along(
    arm_poses, monkeypatch, size, grip_m, width_m, half_height_m
):
    robot, ctx = carrying(arm_poses)
    ctx.grips["right"] = Grip(grip_m, size)
    boxes = taken_along(monkeypatch, robot)

    place_object(ctx, "shelf")

    in_front, box, *after = boxes
    # The way down goes without the box: the object's lower part is sensed below it.
    assert (in_front, after) == (box, [None, None])
    ahead_m = load_pick_settings().grasps["side"].grasp_back_m
    assert (box.ahead_m, box.width_m) == (ahead_m, width_m)
    assert box.half_height_m == pytest.approx(half_height_m)


def test_the_size_that_the_pick_saw_reaches_the_moves_of_the_place(arm_poses, monkeypatch):
    # The memory gives no box for the bottle anymore once the hand holds it.
    bottle = replace(
        remembered("bottle", x=1.45, y=-5.04, z=0.855, size=(0.07, 0.066, 0.21)), on_id=TABLE.id
    )
    robot, ctx = carrying(arm_poses, bottle, held=(), in_hand=False)
    robot.grasping.add("right")
    assert pick_object(ctx, "bottle").startswith("Picked up the bottle")
    assert ctx.object_memory.objects[bottle.id].size is None
    boxes = taken_along(monkeypatch, robot)

    assert place_object(ctx, "shelf").startswith("Put down the bottle")

    in_front, box, *_ = boxes
    assert in_front == box
    # The pick takes it at 0.65 of its height.
    assert (box.width_m, box.half_height_m) == pytest.approx((0.07, 0.35 * 0.21))


@pytest.mark.parametrize(
    "grip",
    [GRIP, Grip(GRIP_M, (0.07, 0.07, 0.10))],
    ids=["size not known", "ends below the grip"],
)
def test_an_object_whose_box_is_not_known_is_pushed_in_without_one(arm_poses, monkeypatch, grip):
    robot, ctx = carrying(arm_poses)
    ctx.grips["right"] = grip
    boxes = taken_along(monkeypatch, robot)

    place_object(ctx, "shelf")

    assert boxes == [None] * 4


def test_the_move_that_lines_the_hand_up_takes_the_object_along_too(arm_poses, monkeypatch):
    robot, ctx = carrying(arm_poses)
    ctx.grips["right"] = Grip(GRIP_M, (0.07, 0.07, 0.21))
    boxes = taken_along(monkeypatch, robot)
    hand_off_on(monkeypatch, robot, 1)

    place_object(ctx, "shelf")

    in_front, lined_up, over, *after = boxes
    assert in_front == lined_up == over is not None
    assert after == [None, None]


def test_the_way_to_the_shelf_is_tried_once_more_without_the_object(arm_poses, monkeypatch):
    robot, ctx = carrying(arm_poses)
    ctx.grips["right"] = Grip(GRIP_M, (0.07, 0.07, 0.21))
    targets = hand_targets(monkeypatch, robot)
    boxes = taken_along(monkeypatch, robot, 1)

    assert place_object(ctx, "shelf").startswith("Put down the bottle")

    first, again, over, *after = boxes
    assert first == over is not None
    assert [again, *after] == [None, None, None]
    # The refused reach never got to the robot, so these are the four that went out.
    assert len(targets) == 4
    assert reaches(robot)[0][0] is True


@pytest.mark.parametrize(
    ("size", "refused", "tries"),
    [((0.07, 0.07, 0.21), (1, 2), 2), (None, (1,), 1)],
    ids=["with the object, then without", "size not known"],
)
def test_a_shelf_that_no_way_leads_to_ends_the_place(
    arm_poses, monkeypatch, size, refused, tries
):
    robot, ctx = carrying(arm_poses)
    ctx.grips["right"] = Grip(GRIP_M, size)
    boxes = taken_along(monkeypatch, robot, *refused)

    assert fails(ctx).code is ErrorCode.SKILL_FAILED

    assert len(boxes) == tries
    assert grippers(robot) == []


def test_the_last_try_of_the_straight_move_in_goes_without_the_object(arm_poses, monkeypatch):
    robot, ctx = carrying(arm_poses)
    ctx.grips["right"] = Grip(GRIP_M, (0.07, 0.07, 0.21))
    boxes = taken_along(monkeypatch, robot, *range(2, 1 + arm_moves.STRAIGHT_TRIES))

    assert place_object(ctx, "shelf").startswith("Put down the bottle")

    way_in = boxes[1 : 1 + arm_moves.STRAIGHT_TRIES]
    assert [box is None for box in way_in] == [False] * (arm_moves.STRAIGHT_TRIES - 1) + [True]


def test_a_hand_far_from_the_spot_in_front_is_left_there_for_a_person(arm_poses, monkeypatch):
    robot, ctx = carrying(arm_poses)
    hand_off_on(monkeypatch, robot, 1, by_m=0.27)

    error = fails(ctx)

    assert (error.code, error.message) == (
        ErrorCode.SKILL_FAILED,
        "The right hand still holds the bottle, but its move onto level 3 of the shelf failed: "
        "the hand stopped 0.27 m away from where it should be, so something may have caught the "
        f"arm. Ask a person to check the arm before it moves again. {NOT_SAFE_SENTENCE}",
    )
    # Not taken home as after another failed move, since the arm may hang on the furniture.
    assert verbs(robot)[-2:] == ["arms.reach", "arms.restore_touch"]


def test_a_hand_whose_place_cannot_be_read_never_opens(arm_poses):
    robot, ctx = carrying(arm_poses)
    robot.faults["arms.hand_position"] = StepError(ErrorCode.TIMEOUT, "No transform.")

    assert fails(ctx).message == GAVE_UP
    assert grippers(robot) == []
    # Nobody knows how far a straight move would go, so none follows the first reach.
    assert reaches(robot) == [(True, False, False, 90.0)]
    # Each failed read can take the commander client's whole timeout, so there is only one.
    assert [call["verb"] for call in robot.calls].count("arms.hand_position") == 1


@pytest.mark.parametrize("nth", [1, 2, 3])
def test_after_a_goal_whose_state_is_unknown_nothing_more_moves(arm_poses, monkeypatch, nth):
    robot, ctx = carrying(arm_poses)
    lost = StepError(ErrorCode.TIMEOUT, f"The goal may still run. {NOT_SAFE_SENTENCE}")
    logged_since = fail_on_call(monkeypatch, robot, "reach", nth, lost)

    error = fails(ctx)

    assert error.code is ErrorCode.TIMEOUT
    assert error.message == (
        "The right hand still holds the bottle, but its move onto level 3 of the shelf failed: "
        f"The goal may still run. {NOT_SAFE_SENTENCE}"
    )
    assert logged_since() == ["arms.restore_touch"]


def test_a_stop_during_the_way_in_sends_no_motion_after(arm_poses, monkeypatch):
    robot, ctx = carrying(arm_poses)
    after_call(monkeypatch, robot, "reach", 2, robot.cancel.cancel)

    error = fails(ctx)

    assert error.code is ErrorCode.CANCELLED
    assert len(reaches(robot)) == 3 and robot.calls[-1]["verb"] == "arms.restore_touch"
    assert grippers(robot) == []
    assert len(moves(robot)) == 1


def test_a_left_arm_that_cannot_make_room_stops_the_place(arm_poses, monkeypatch):
    robot, ctx = carrying(arm_poses)
    fail_on_call(monkeypatch, robot, "move_to", 1, refused_goal())

    error = fails(ctx)

    assert error.message.startswith(
        "Walkie did not put down the bottle: it could not move the left arm out of the way first."
    )
    assert reaches(robot) == []


# The hand opens


def test_a_gripper_that_does_not_open_comes_back_out(arm_poses, monkeypatch):
    robot, ctx = carrying(arm_poses)
    fail_on_call(monkeypatch, robot, "gripper", 1, refused_goal())

    error = fails(ctx)

    assert error.code is ErrorCode.SKILL_FAILED
    assert error.message == (
        "The right gripper did not open over level 3 of the shelf, and Walkie brought both arms "
        "home. Call get_arm_state to see whether it still holds the bottle. "
        f"{SAFE_SENTENCE}"
    )
    assert len(reaches(robot)) == 4
    assert states_sent(ctx) == []


def test_a_gripper_whose_opening_is_unknown_leaves_the_hand_where_it_is(
    arm_poses, monkeypatch
):
    robot, ctx = carrying(arm_poses)
    unknown = StepError(ErrorCode.TIMEOUT, f"No answer. {NOT_SAFE_SENTENCE}")
    logged_since = fail_on_call(monkeypatch, robot, "gripper", 1, unknown)

    error = fails(ctx)

    assert error.message == (
        "The right hand is over level 3 of the shelf, and Walkie cannot tell whether it let go "
        f"of the bottle: No answer. {NOT_SAFE_SENTENCE}"
    )
    assert logged_since() == ["arms.restore_touch"]


@pytest.mark.parametrize("nth", [1, 3], ids=["before the board", "over the board"])
def test_an_object_dropped_on_the_way_is_not_reported_as_placed(arm_poses, monkeypatch, nth):
    robot, ctx = carrying(arm_poses)

    def drop():
        robot._finger_m["right"] = 0.0

    after_call(monkeypatch, robot, "reach", nth, drop)

    error = fails(ctx)

    assert error.code is ErrorCode.SKILL_FAILED
    assert error.message == (
        "Walkie dropped the bottle before it could put it on the shelf: its right hand is empty. "
        f"It brought both arms home. Call find_objects to look for it. {SAFE_SENTENCE}"
    )
    assert states_sent(ctx) == [("7", "grip_lost", RIGHT_HAND)]
    assert grippers(robot) == []


def test_a_dropped_object_is_recorded_even_when_the_hand_cannot_come_back_out(
    arm_poses, monkeypatch
):
    robot, ctx = carrying(arm_poses)
    blocked = GoalFailed(ErrorCode.SKILL_FAILED, f"Planning Failed. {NOT_SAFE_SENTENCE}")
    fail_on_call(monkeypatch, robot, "reach", 4, blocked)

    def drop():
        robot._finger_m["right"] = 0.0

    after_call(monkeypatch, robot, "reach", 3, drop)

    error = fails(ctx)

    assert error.message == (
        "Walkie dropped the bottle on the way to level 3 of the shelf, but its hand could not "
        f"come back out: Planning Failed. {NOT_SAFE_SENTENCE}"
    )
    assert states_sent(ctx) == [("7", "grip_lost", RIGHT_HAND)]
    assert ctx.grips == {}


def test_an_object_dropped_during_the_drive_gets_no_reach(arm_poses, monkeypatch):
    robot, ctx = carrying(arm_poses)

    def drop():
        robot._finger_m["right"] = 0.0

    after_call(monkeypatch, robot, "move_relative", 1, drop)

    error = fails(ctx)

    assert error.message.startswith("Walkie dropped the bottle before it could put it")
    assert "Bring both arms home with move_arm_to_pose. " in error.message
    assert error.message.endswith(NOT_SAFE_SENTENCE)
    assert reaches(robot) == []
    assert states_sent(ctx) == [("7", "grip_lost", RIGHT_HAND)]


def test_an_object_dropped_on_the_way_home_from_a_failed_place_is_recorded(
    arm_poses, monkeypatch
):
    robot, ctx = carrying(arm_poses)
    fail_on_call(monkeypatch, robot, "reach", 3, refused_goal())

    def drop():
        robot._finger_m["right"] = 0.0

    after_call(monkeypatch, robot, "move_to", 2, drop)

    assert fails(ctx).message == (
        "Walkie dropped the bottle before it could put it on the shelf: its right hand is empty. "
        f"It brought both arms home. Call find_objects to look for it. {SAFE_SENTENCE}"
    )
    assert states_sent(ctx) == [("7", "grip_lost", RIGHT_HAND)]


# The way home


def test_a_move_home_refused_at_the_shelf_is_tried_again_with_the_fingers_allowance(
    arm_poses, monkeypatch
):
    robot, ctx = carrying(arm_poses)
    fail_on_call(monkeypatch, robot, "move_to", 2, refused_goal())

    assert place_object(ctx, "shelf").endswith(SAFE_SENTENCE)
    assert moves(robot)[1:] == HOME_TOUCHING
    assert robot.touch is False


def test_a_hand_that_cannot_come_back_out_says_that_the_object_is_down(
    arm_poses, monkeypatch
):
    robot, ctx = carrying(arm_poses)
    blocked = GoalFailed(ErrorCode.SKILL_FAILED, f"Planning Failed. {NOT_SAFE_SENTENCE}")
    fail_on_call(monkeypatch, robot, "reach", 4, blocked)

    error = fails(ctx)

    assert error.message == (
        "Walkie put down the bottle on level 3 of the shelf, but its hand could not come back "
        f"out: Planning Failed. {NOT_SAFE_SENTENCE}"
    )
    assert states_sent(ctx) == [("7", "place_succeeded", RIGHT_HAND)]
