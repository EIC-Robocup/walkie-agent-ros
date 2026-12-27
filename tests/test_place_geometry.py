"""The geometry of a place (decision PK-82), in walkie_agent.arm.place."""

import math

import pytest

from conftest import PROJECT_ROOT
from walkie_agent.arm.pick import (
    DEFAULT_PICK_PATH,
    NEAR_STANDOFF_M,
    load_pick_settings,
    reach_problems,
)
from walkie_agent.arm.place import levels, plan_places, top_under
from walkie_agent.capabilities.records import RecalledObject, Surface

SETTINGS = load_pick_settings(PROJECT_ROOT / DEFAULT_PICK_PATH)
SIDE = SETTINGS.grasps["side"]
# The Chula simulation's shelf: its outline and boards, as the object memory's seed holds
# them. Its open front is the -7.105 side, and the robot comes from the north, at the
# place named "shelf". A can picked at its centre is held 0.117 m above its bottom.
SHELF = ((1.75, -7.575), (3.03, -7.575), (3.03, -7.105), (1.75, -7.105))
BOARDS = tuple(
    Surface(key, z, SHELF)
    for key, z in (
        ("shelf_level_1", 0.12),
        ("shelf_level_2", 0.52),
        ("shelf_level_3", 0.92),
        ("shelf_level_4", 1.32),
        ("shelf_top", 1.72),
    )
)
NORTH = (2.4868, -6.4086)
# The same world's kitchen table and the place named "table" on its north side.
KITCHEN_TABLE = (
    Surface(
        "kitchen_table_top",
        0.75,
        ((0.625, -5.79), (2.275, -5.79), (2.275, -4.89), (0.625, -4.89)),
    ),
)
AT_THE_TABLE = (1.7023, -3.957)
GRIP_M = 0.117


def thing(x, y, z, size=(0.08, 0.08, 0.08)) -> RecalledObject:
    return RecalledObject(
        id="9",
        name="apple",
        label="apple",
        category="fruit",
        room="kitchen",
        on=None,
        state="present",
        seen_s_ago=1.0,
        x=x,
        y=y,
        z=z,
        size=size,
        yaw=0.0,
    )


def places(tops=BOARDS, objects=(), robot=NORTH, grip_m=GRIP_M):
    return plan_places(SETTINGS, SIDE, tops, objects, *robot, grip_m)


def table(z=0.75, outline=((0.0, 0.0), (1.0, 0.0), (1.0, 0.6), (0.0, 0.6))) -> tuple[Surface]:
    return (Surface("table_top", z, outline),)


def near(a: float, b: float) -> bool:
    return math.isclose(a, b, abs_tol=1e-6)


@pytest.mark.parametrize(
    ("point", "distance"),
    [
        ((0.5, 0.3), 0.0),
        ((0.5, -0.25), 0.25),
        ((1.4, 0.3), 0.40),
        ((-0.3, 1.0), 0.50),
    ],
    ids=["over it", "beside an edge", "beyond the end", "off a corner"],
)
def test_a_top_says_how_far_outside_it_a_point_lies(point, distance):
    (top,) = table()

    assert top.distance_to(*point) == pytest.approx(distance)


def test_the_levels_of_a_shelf_count_up_from_the_lowest_board():
    assert levels(tuple(reversed(BOARDS))) == {
        "shelf_level_1": 1,
        "shelf_level_2": 2,
        "shelf_level_3": 3,
        "shelf_level_4": 4,
        "shelf_top": 5,
    }


def test_tops_at_nearly_one_height_share_a_level():
    corners = ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5))
    desk = (Surface("left", 0.75, corners), Surface("right", 0.76, corners))

    assert levels(desk) == {"left": 1, "right": 1}
    assert levels((*desk, Surface("riser", 0.90, corners))) == {"left": 1, "right": 1, "riser": 2}
    assert levels(()) == {}


def test_the_chula_shelf_gets_the_board_at_chest_height_and_a_spot_straight_ahead():
    plan = places()[0]

    assert plan.top == "shelf_level_3"
    # 0.15 m in from the front edge, ahead of the right hand of a robot at NORTH, and let
    # go with the can's bottom 0.02 m above the board.
    assert plan.spot == pytest.approx((2.4868 - 0.20, -7.105 - 0.15, 0.92 + 0.117 + 0.02))
    assert (plan.standoff_x, plan.standoff_y) == pytest.approx((2.4868, -7.255 + 0.69))
    assert plan.heading == pytest.approx(-math.pi / 2)


def test_the_hand_goes_straight_in_above_the_spot_down_and_straight_back_out():
    plan = places()[0]
    x, y, z = plan.spot

    assert [name for name, _ in plan.hand_poses()] == ["front", "over", "release", "out"]
    # The hand link stays 0.06 m behind the object's centre, and faces into the shelf.
    for pose, back_m, up_m in (
        (plan.front, 0.28, 0.04),
        (plan.over, 0.06, 0.04),
        (plan.release, 0.06, 0.0),
        (plan.out, 0.28, 0.0),
    ):
        assert (pose.x, pose.y, pose.z) == pytest.approx((x, y + back_m, z + up_m))
        assert (pose.roll, pose.pitch, pose.frame_id) == (0.0, -math.pi / 2, "map")
        # The side grasp's yaw is half a turn from the way the fingers point.
        assert near(math.remainder(pose.yaw + math.pi - plan.heading, math.tau), 0.0)


def test_only_the_boards_the_hand_reaches_are_used_nearest_the_middle_of_its_range_first():
    tops = [plan.top for plan in places()]

    assert set(tops) == {"shelf_level_2", "shelf_level_3"}
    assert tops == sorted(tops, reverse=True)


@pytest.mark.parametrize(
    ("tops", "robot"), [(BOARDS, NORTH), (KITCHEN_TABLE, AT_THE_TABLE)], ids=["shelf", "table"]
)
def test_every_place_is_in_reach_from_wherever_the_drive_may_stop(tops, robot):
    plans = places(tops, robot=robot)
    assert plans
    # The spot lies ahead of the base and to its right, so the farthest a base can stop from
    # it is a diagonal one.
    ways = [step * math.tau / 16 for step in range(16)]
    offs = [(0.0, 0.0)] + [
        (NEAR_STANDOFF_M * math.cos(way), NEAR_STANDOFF_M * math.sin(way)) for way in ways
    ]
    for plan in plans:
        for off_x, off_y in offs:
            base = (plan.standoff_x + off_x, plan.standoff_y + off_y, plan.heading)

            assert reach_problems(SETTINGS, SIDE, plan, plan.spot, base) == []


def test_a_place_whose_stand_off_is_under_another_top_is_left_out():
    # A low bench along the west half of the table's south side, where the robot would stand.
    (top,) = table(outline=((0.0, 0.0), (2.0, 0.0), (2.0, 0.6), (0.0, 0.6)))
    bench = Surface("bench", 0.20, ((0.0, -0.9), (0.8, -0.9), (0.8, -0.2), (0.0, -0.2)))
    robot = (1.0, -2.0)

    clear = places((top, bench), robot=robot)

    assert {plan.top for plan in clear} == {"table_top"}
    assert min(plan.standoff_x for plan in clear) >= 0.8 + 0.30
    assert min(plan.standoff_x for plan in places((top,), robot=robot)) < 0.8


def test_the_spots_of_a_board_start_at_the_robots_line_and_stay_off_its_ends():
    xs = [plan.spot[0] for plan in places() if plan.top == "shelf_level_3"]

    assert [abs(x - xs[0]) for x in xs] == sorted(abs(x - xs[0]) for x in xs)
    assert len(xs) == len(set(xs)) > 10
    assert min(xs) >= 1.75 + 0.25 and max(xs) <= 3.03 - 0.25


def test_a_robot_off_to_the_side_gets_the_end_of_the_board_nearest_it():
    assert places(robot=(3.5, -6.4))[0].spot[0] == pytest.approx(3.03 - 0.25)
    assert places(robot=(1.5, -6.4))[0].spot[0] == pytest.approx(1.75 + 0.25)


@pytest.mark.parametrize(
    ("robot", "heading_deg", "spot"),
    [
        ((0.5, -2.0), 90.0, (0.5 + 0.20, 0.15)),
        ((0.5, 2.0), -90.0, (0.5 - 0.20, 0.6 - 0.15)),
        ((-2.0, 0.3), 0.0, (0.15, 0.25)),
        ((3.0, 0.3), 180.0, (1.0 - 0.15, 0.6 - 0.25)),
    ],
    ids=["south", "north", "west", "east"],
)
def test_a_table_is_approached_over_the_edge_the_robot_comes_from(robot, heading_deg, spot):
    plan = places(table(), robot=robot)[0]

    assert near(math.remainder(plan.heading - math.radians(heading_deg), math.tau), 0.0)
    assert plan.spot[:2] == pytest.approx(spot)


def test_an_edge_with_no_room_for_both_margins_is_used_at_its_middle():
    stool = table(outline=((0.0, 0.0), (0.4, 0.0), (0.4, 0.4), (0.0, 0.4)))

    assert [plan.spot[:2] for plan in places(stool, robot=(0.1, -2.0))] == [
        pytest.approx((0.2, 0.15))
    ]


def test_the_corners_may_run_either_way_round_and_the_furniture_may_stand_at_any_angle():
    turn = math.radians(35.0)
    cos, sin = math.cos(turn), math.sin(turn)

    def turned(x, y):
        return (x * cos - y * sin, x * sin + y * cos)

    straight = places(table(), robot=(0.5, -2.0))
    outline = tuple(turned(x, y) for x, y in reversed(table()[0].outline))

    plans = places(table(outline=outline), robot=turned(0.5, -2.0))

    assert len(plans) == len(straight)
    for plan, before in zip(plans, straight, strict=True):
        assert plan.spot[:2] == pytest.approx(turned(*before.spot[:2]))
        assert (plan.over.x, plan.over.y) == pytest.approx(turned(before.over.x, before.over.y))
        assert near(math.remainder(plan.heading - before.heading - turn, math.tau), 0.0)


def test_a_narrow_top_is_used_at_the_middle_of_its_depth():
    ledge = table(outline=((0.0, 0.0), (1.0, 0.0), (1.0, 0.16), (0.0, 0.16)))

    assert places(ledge, robot=(0.5, -2.0))[0].spot[1] == pytest.approx(0.08)


def test_a_spot_next_to_a_remembered_object_is_passed_over_for_the_nearest_free_one():
    first = places()[0].spot
    # As wide as the hand's own can: 0.04 m from its centre to its side.
    can = thing(first[0], first[1] - 0.05, 0.92 + 0.12, (0.08, 0.08, 0.23))

    plans = places(objects=(can,))

    assert plans[0].top == "shelf_level_3"
    gaps = [math.dist(plan.spot[:2], (can.x, can.y)) for plan in plans if plan.top == plans[0].top]
    assert min(gaps) >= 0.15 + 0.04
    assert abs(plans[0].spot[0] - first[0]) == pytest.approx(0.19)
    # The board below is free all along.
    below = [plan for plan in plans if plan.top == "shelf_level_2"]
    assert below == [plan for plan in places() if plan.top == "shelf_level_2"]


@pytest.mark.parametrize("off_m", [-0.10, -0.063, -0.037, 0.0, 0.028, 0.051, 0.10])
def test_a_narrow_gap_between_two_objects_is_found_from_wherever_the_robot_stops(off_m):
    # A can and an apple on the kitchen table leave 0.02 m of its edge, from x = 1.44 to 1.46.
    can = thing(1.64, -5.10, 0.86, (0.08, 0.08, 0.23))
    apple = thing(1.26, -5.10, 0.79)

    plans = places(KITCHEN_TABLE, (can, apple), robot=(1.65 + off_m, -4.30))

    assert any(1.44 <= plan.spot[0] <= 1.46 for plan in plans)


def test_an_object_on_the_lower_half_of_a_desk_blocks_its_spot():
    # The right half is higher, but it is no ceiling over what stands on the left one.
    left = Surface("left", 0.75, ((0.0, 0.0), (0.5, 0.0), (0.5, 0.6), (0.0, 0.6)))
    right = Surface("right", 0.76, ((0.5, 0.0), (1.0, 0.0), (1.0, 0.6), (0.5, 0.6)))
    bottle = thing(0.25, 0.12, 0.87)

    def tops(objects=()) -> set[str]:
        return {plan.top for plan in places((left, right), objects, robot=(0.5, -2.0))}

    assert tops() == {"left", "right"}
    assert tops((bottle,)) == {"right"}


@pytest.mark.parametrize(
    ("z", "size", "boards_blocked"),
    [
        (0.92 - 0.03, (0.08, 0.08, 0.08), {"shelf_level_3"}),
        (None, (0.08, 0.08, 0.08), {"shelf_level_2", "shelf_level_3"}),
        (0.96, None, {"shelf_level_3"}),
        (1.40, (0.08, 0.08, 0.08), set()),
    ],
    ids=["seen-a-little-low", "no-height", "no-box", "on-a-board-above"],
)
def test_an_object_blocks_the_board_it_stands_on(z, size, boards_blocked):
    free = {plan.top: plan.spot for plan in reversed(places())}
    x, y, _ = free["shelf_level_3"]

    now = {plan.top: plan.spot for plan in reversed(places(objects=(thing(x, y, z, size),)))}

    assert {top for top in free if now[top] != free[top]} == boards_blocked


def test_an_object_beside_the_furniture_or_with_no_position_blocks_nothing():
    x, y, _ = places()[0].spot

    beside = thing(x, y + 0.16, 0.96)
    assert places(objects=(beside, thing(None, None, 0.96))) == places()


def test_a_full_board_leaves_the_other_and_two_full_boards_leave_nothing():
    row = [1.75 + 0.1 * step for step in range(14)]
    upper = [thing(x, -7.29, 0.96) for x in row]
    lower = [thing(x, -7.29, 0.56) for x in row]

    assert {plan.top for plan in places(objects=upper)} == {"shelf_level_2"}
    assert places(objects=upper + lower) == []


def test_a_board_with_too_little_room_above_it_is_left_out_where_the_next_one_covers_it():
    # The hand goes in 0.177 m above the lower top and needs 0.18 m above it.
    half = ((0.0, 0.0), (0.5, 0.0), (0.5, 0.6), (0.0, 0.6))
    lower = table(0.60)[0]

    plans = places((lower, Surface("cover", 0.60 + 0.35, half)), robot=(0.5, -2.0))

    assert {plan.top for plan in plans if plan.spot[0] < 0.5} == {"cover"}
    assert any(plan.top == "table_top" and plan.spot[0] > 0.5 for plan in plans)
    roomy = places((lower, Surface("cover", 0.60 + 0.36, half)), robot=(0.5, -2.0))
    assert any(plan.top == "table_top" and plan.spot[0] < 0.5 for plan in roomy)


@pytest.mark.parametrize(
    ("y", "z", "expected"),
    [
        (-7.29, 0.96, "shelf_level_3"),
        # Remembered 4 cm too low, and just past the open front.
        (-7.29, 0.88, "shelf_level_3"),
        (-7.06, 0.96, "shelf_level_3"),
        (-6.90, 0.96, None),
        (-7.29, 0.02, None),
    ],
    ids=["on a board", "a little low", "past the edge", "too far past it", "on the floor"],
)
def test_the_top_under_a_thing_is_the_highest_one_below_it(y, z, expected):
    under = top_under(BOARDS, thing(2.4, y, z), 0.15)

    assert (under.key if under else None) == expected


def test_a_thing_over_one_top_does_not_stand_on_a_higher_one_beside_it():
    beside = Surface("raised", 0.78, ((1.0, 0.0), (1.5, 0.0), (1.5, 0.6), (1.0, 0.6)))

    assert top_under((*table(), beside), thing(0.95, 0.3, 0.80), 0.15).key == "table_top"


def test_furniture_with_no_top_at_the_hands_height_has_no_place():
    assert places((BOARDS[0], BOARDS[-1])) == []
    assert places(()) == []


def test_a_higher_grip_raises_the_hand_and_not_the_object():
    low, high = places(table(), grip_m=0.06)[0], places(table(), grip_m=0.16)[0]

    assert high.release.z - low.release.z == pytest.approx(0.10)
    assert (low.release.x, low.release.y) == (high.release.x, high.release.y)
