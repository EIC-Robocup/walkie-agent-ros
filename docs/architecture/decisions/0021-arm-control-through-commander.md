# ADR-0021: Move the arms only through bimanual_commander

<!-- --8<-- [start:body] -->
**Status:** Proposed · **Date:** 2026-10-12

**Context**

walkie-ros runs MoveIt and `bimanual_commander`
(`manipulate/openarm_bimanual_commander_cpp`). The commander offers, among
others:

- the actions `/set_joint_position`, `/go_to_home`, `/control_gripper` and
  `/go_to_pose*` (Cartesian targets),
- the service `/get_joint_states`, and
- stopping through MoveIt: `"stop"` on `/trajectory_execution_event` stops
  every running MoveIt execution.

walkie-sdk used the same names. Other ways to move the arms:

| Option | Why not |
| ------ | ------- |
| MoveIt's `MoveGroup` action directly | Duplicates the commander, needs `moveit_msgs` in the agent, and two clients would drive one `move_group`. |
| `FollowJointTrajectory` on the controllers | No planning and no collision checking: motion chosen by an LLM would go straight to the motors. |
| RAI's `MoveToPointTool` | Calls `/manipulator_move_to`, which walkie-ros does not provide. Single Cartesian target, chosen by the LLM, with no cancel. |
| The commander's `/go_to_pose*` | Cartesian targets chosen by the LLM. Reserved for robot-side skills with targets from perception. |

**Decision**

The agent's arm tools use only `/set_joint_position`, `/control_gripper` and
`/get_joint_states`, plus `"stop"` on `/trajectory_execution_event` for
emergency stops. The LLM never chooses joint values or coordinates.

The demo's client (`ros/commander.py`) also reads two of the commander's
parameters, `grasp_detect_min` and `grasp_detect_max`, from
`/bimanual_commander/get_parameters`, to judge a close by the commander's own
grasp band, and at startup `allow_gripper_vs_octomap`. It reads nothing else
there. For `pick_object` (decision PK-4), it sets one parameter through
`/bimanual_commander/set_parameters`: `allow_gripper_vs_octomap`, which lets the
fingers touch the sensed octomap during the straight approach, the lift and the
move clear of the surface. It stays on through the move of the picking arm home,
which asks for it, and the next joint move or reach without it, or the next open
of a gripper, clears it. The pick sets it back to false, the commander's default,
however its grasp ends, a stop included, and the agent does so at startup when
an earlier run left it on. A startup read or reset that fails is logged, not
raised: the commander's value stays as it is, possibly on, and the agent holds it
as unknown, so the first motion of an arm or a gripper sets it before its goal
(false, for a gripper) and sends no goal unless the commander confirms that. The
agent sends every change of it through one client, one at a time under a lock of
its own, and the reset reads the value back after it settles: a true read then,
as from a change by another client that the commander handled after the reset,
fails the reset and leaves the value unknown. The agent's own earlier changes
reach the commander before the reset, since it handles one client's requests in
the order sent. The read checks the parameter, not the planning scene the
commander builds from it.

`place_object` (decision PK-82) uses the same names as `pick_object`: `/go_to_pose`
for hand targets that the agent computes from the object memory, and the same
parameter, for its straight moves over a top and back out. It sets the parameter
back to false however the place ends.

For the whole-body reach of both tools (decision PK-100), the client also sets the
commander's one table box, `table_frame`, `table_pose`, `table_size` and
`table_enable`, to the furniture top that the object stands on or goes onto, and sets
`table_enable` back to false when the reach ends, a stop included. A box that the
commander does not confirm ends the reach before its goal. A box that cannot be taken
away is logged, and the next motion of an arm or a gripper first tries again. MoveIt
plans around that table until it is gone.

For the moves of `place_object` until the hand is over the furniture (decisions PK-102
and PK-103), the client has the commander attach the held object to the hand in MoveIt's
scene. It sets `grasp_object_size`, `grasp_object_offset`, `grasp_object_rpy`,
`grasp_object_height_above`, `grasp_object_height_below`, `attach_object_margin` and then
`grasp_scene_action` to `grasp`, and sends the last close to the gripper again, since the
commander attaches only at the end of a gripper goal. Right after that goal it sets the
action back to `none`. When the move ends, a stop included, it calls
`/clear_collision_objects`, which takes every collision object out of the scene but
leaves the octomap. The other values stay as they were last set, and the commander uses
them only while the action is `grasp`. An object that the commander refuses to attach is
logged, and the move goes on without it. A commander that does not answer ends the reach,
since the gripper goal may still run. An object that cannot be taken away is logged, and
the next motion first tries again.

That second close needs one more parameter, `gripper_speed`. The commander ramps every
gripper goal from where the fingers are. Fingers that hold an object stand short of their
goal, and that distance is what squeezes it. A ramp from there would let go of nearly all
of the squeeze for about a third of a second, with the object in the air. At a speed of
zero or less the commander does not ramp, so the same goal again changes nothing. The
client reads the speed, sends its negative together with the parameters above, and puts it
back right after the close. The negative number keeps the original value, so that a later
run can restore it when this one is killed in between. When a stop or a timeout leaves it
open whether that close still runs, the speed stays negative until the goal has ended and
the next motion starts, since the close may not have read it yet.

At startup the client sets `table_enable` to false and `grasp_scene_action` to `none`,
makes a negative `gripper_speed` positive, and calls `/clear_collision_objects`, in case an
earlier run was killed during such a move. A commander that should never ramp must
therefore be launched with a `gripper_speed` of 0. One launched with a negative value gets
its ramp.
The client sets no other parameter. It also reads `/get_ee_pose`, a
transform lookup that moves nothing, to check where the hand is before it lets go of
the object: the commander reports success for a straight move that covered more than
90 % of its way.

**Consequences**

- MoveIt plans every motion with collision checking. Named states and joint
  limits stay robot-side.
- The first phase needs no walkie-ros changes.
- The agent inherits the commander's behavior, which the tools must handle:
    - no feedback while a goal runs;
    - a cancel during execution is reported as ABORTED `"Execution Failed"`;
    - `plan_only` is read once at startup, and the launch file cannot set it;
    - velocity and acceleration scaling are hard-coded to 1.0 (full speed);
    - each goal runs in its own thread with no lock on the arm, so two goals
      at once would fight;
    - held objects are not added to the planning scene unless the
      `grasp_scene_action` parameter is changed, which the client does only for
      the moves of `place_object` until the hand is over the furniture.
- Every other commander, `move_group` and controller name goes on the
  forbidden list
  ([list](/architecture/manipulation.md#forbidden-names)).
<!-- --8<-- [end:body] -->
