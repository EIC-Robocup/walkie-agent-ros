"""The capability Protocols: the verbs an atomic may call on ctx, and what each one promises.

One Protocol per ctx field. Its docstring is the contract that the ROS backend, the
Unavailable* stand-in and FakeRobot all keep, with every StepError a verb raises. The
guards live inside the verbs, through capabilities.guards, so whatever calls a verb
gets them. There is no velocity verb.
"""

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Protocol

from walkie_agent.arm.pick import ArmPlan, HandPose
from walkie_agent.arm.poses import ArmPose
from walkie_agent.capabilities.records import (
    Arm,
    ArmsMoved,
    ArmsReading,
    ArmsReport,
    Described,
    DescribeSubject,
    Gripper,
    GripperMoved,
    GripperState,
    HeldBox,
    ObjectCrop,
    ObjectSeen,
    PersonCrop,
    PersonSeen,
    Pose2D,
    RecalledObject,
    Recognized,
    Remembered,
    RoomObjects,
    Surface,
    Team,
    WebAnswer,
)
from walkie_agent.locations import Location


class Base(Protocol):
    """ctx.base: drives to named places and short relative moves.

    go_to and move_relative raise StepError NOT_FOUND for an unknown place;
    REFUSED for a value that is not finite, an empty move or one over the 3 m
    cap; CANCELLED on a stop; TIMEOUT past `timeout_s`, UNAVAILABLE without a
    navigation backend and SKILL_FAILED when the goal fails. That SKILL_FAILED
    is a GoalFailed when the backend reports that the goal was refused or ended
    without success. A plain StepError SKILL_FAILED is any other failure, such
    as a goal whose state is unknown or an unusable pose after a success. They
    also raise PRECONDITION_FAILED while another goal is live and, with an arm
    backend, while an arm is out of every travel-safe pose or the arms are busy
    or unverified, INTERNAL when the arm reading does not show where both arms
    are, and TIMEOUT when the arm check cannot finish in time, each a plain
    StepError, never a GoalFailed, raised before the verb sends a goal.

    pose waits for the robot's pose in the map until `timeout_s` is up, and then
    for the end of the backend read it began last. It raises
    REFUSED for a `timeout_s` that is not positive, CANCELLED on a stop, and
    TIMEOUT, UNAVAILABLE or SKILL_FAILED when no usable pose comes in time.

    pose_at gives the robot's pose in the map at `stamp_s`, in seconds of the
    node's clock as RecalledObject.seen_at counts them, from the poses the
    backend kept, without waiting (decision PK-79). It answers None when the
    backend kept no pose close enough to that time, as for a time before the
    backend started or further back than it keeps. It raises REFUSED for a
    `stamp_s` that is not finite and CANCELLED on a stop.

    go_to_pose drives to `pose` in the map, as go_to drives to a named place,
    with the same checks, refusals and errors, and REFUSED for a pose that is
    not finite. It serves the atomics that drive back to where Walkie stood,
    and no LLM tool takes map coordinates (ADR-0010).
    """

    def places(self) -> Mapping[str, Location]: ...

    def go_to(self, place: str, *, timeout_s: float = 120.0) -> Pose2D: ...

    def move_relative(
        self,
        forward_m: float = 0.0,
        left_m: float = 0.0,
        turn_deg: float = 0.0,
        *,
        timeout_s: float = 60.0,
    ) -> Pose2D: ...

    def stop(self) -> None:
        """Cancel the active goal. Never raises."""
        ...

    def pose(self, *, timeout_s: float = 1.0) -> Pose2D: ...

    def pose_at(self, stamp_s: float) -> Pose2D | None: ...

    def go_to_pose(self, pose: Pose2D, *, timeout_s: float = 120.0) -> Pose2D: ...


class Speech(Protocol):
    """ctx.speech: says one line.

    Raises StepError REFUSED for blank text and UNAVAILABLE when nothing
    listens. It does not check the cancel token, so a bare stop can answer with
    its fixed line while motion stays latched (decision 6).
    """

    def say(self, text: str, *, timeout_s: float = 10.0) -> None: ...


class Vision(Protocol):
    """ctx.vision: what is in view now.

    A query of "" matches everything. Otherwise it matches an object's name,
    category or plural category, or a person's name, pose or gesture, ignoring
    case. Nothing matching returns []. Raises StepError UNAVAILABLE without a
    backend, TIMEOUT past `timeout_s` and CANCELLED on a stop.

    crops gives one ObjectCrop per id of `object_ids`, in their order: the camera's
    JPEG picture of each object in view, or why there is none, as an object not in
    view, one too small in the image or one with no picture yet (decisions PK-76 and
    PK-92). It waits a few seconds for a picture that can still come, never past
    `timeout_s`. It raises REFUSED for ids that are not a list of text, and fails as
    objects does.

    person_crops does the same for people: one PersonCrop per id of `person_ids`, in
    their order, with the camera's JPEG picture of that person now and the colours
    measured on it, or why there is none (decision PK-91). It asks for a fresh
    picture of each person in turn, and past `timeout_s` it asks for no more, so the
    people left get "no_picture". Its errors are crops'.
    """

    def objects(self, query: str = "", *, timeout_s: float = 5.0) -> list[ObjectSeen]: ...

    def people(self, query: str = "", *, timeout_s: float = 5.0) -> list[PersonSeen]: ...

    def crops(self, object_ids: Sequence[str], *, timeout_s: float = 5.0) -> list[ObjectCrop]: ...

    def person_crops(
        self, person_ids: Sequence[str], *, timeout_s: float = 8.0
    ) -> list[PersonCrop]: ...


class Arms(Protocol):
    """ctx.arms: named arm poses and the grippers, through the commander (ADR-0021).

    The LLM picks poses by name and never sees joint values (ADR-0022). Every
    answer an arm atomic builds from these verbs ends with the arm sentence,
    ArmsReport.sentence(), so the LLM always knows whether the robot may drive
    (ADR-0024). A stop or a reset ends a verb's wait through the shared cancel
    token, and the backend then cancels the commander's goal.

    poses() is the poses offered here, in file order: on the robot only those
    tried on it. It raises StepError UNAVAILABLE without a commander.

    state() never raises. `read` None reads the arms only when the backend's
    memory cannot say whether the robot may drive; True always reads them;
    False never does. A read that fails leaves the memory as it was.

    read() reads both arms now, recovering first while they are unverified,
    then each gripper's finger. It raises StepError as the read of the arms
    does: PRECONDITION_FAILED while a goal runs or is outstanding or when
    recovery refuses, TIMEOUT, UNAVAILABLE, INTERNAL for a reading that lacks
    a joint, CANCELLED on a stop. A gripper that cannot be read is in its
    GripperReading, not an error, unless a stop ended the read. Each reading
    says whether the finger lies in the grasp band a close is judged by
    (GripperReading.in_grasp_band).

    move_to() moves `arm` to the pose, waits and checks the joints against
    it. It raises StepError NOT_FOUND for a pose that is unknown or not
    offered here; REFUSED for an arm the pose does not take, or a right-arm
    pose that needs openarm_right_joint2 while walkie-ros holds it fixed;
    PRECONDITION_FAILED while a goal runs or is outstanding, or while the
    arms are unverified; SKILL_FAILED when the commander fails the goal, or
    when the joints do not end in the pose or cannot be checked after a
    reported success; TIMEOUT when the goal does not finish in time;
    UNAVAILABLE without the commander or when it cannot read the joints;
    INTERNAL for a rejected goal or joints that do not match the robot
    model; CANCELLED on a stop or a reset. Every message ends with the arm
    sentence. `lift_m` also moves the lift to that height, through the arm's
    *_lift group, for one arm only: pick_object and place_object bring the arm
    home with it (decisions PK-5 and PK-82), never the LLM. `touch` is
    reach()'s, and a move without it ends the allowance.

    gripper() moves one gripper to a named position. While the allowance
    below is unknown, it first turns it off and sends no goal unless the
    commander confirms that; a known allowance is kept. It raises StepError
    PRECONDITION_FAILED, TIMEOUT, UNAVAILABLE, INTERNAL or CANCELLED as
    move_to() does, and SKILL_FAILED when the commander refuses that
    change. Every other end is an outcome, not an error
    (GripperMoved.outcome). Every message ends with the arm sentence.

    reach() moves one hand's link to a HandPose that pick_object or
    place_object computed from the object memory, never one from the LLM
    (decisions PK-4 and PK-82), and returns the commander's status.
    `whole_body` may move the base with the lift and the arm, but only when no
    path was found that leaves the base where it is (decision PK-100);
    `cartesian` moves the hand along a straight line, for the arm and the
    lift. These are the only motions that move the lift (decision PK-5).
    `touch` lets both grippers' fingers touch the
    sensed octomap, which a grasp needs, and stays in effect until a reach
    or a move_to() without it, the next open or restore_touch(). `clear_of`,
    when given, is a furniture top that the planned way keeps the whole arm out
    of, for this reach only: the cameras do not see a table's front edge from
    where the robot reaches over it (decision PK-100). `holding`, when given,
    is the object in the hand, which the planned way then takes along as a part
    of the hand, for this reach only: the cameras otherwise sense the object as
    an obstacle in the hand's way (decision PK-102). A backend that cannot take
    it goes on without it. `ready`, when
    given, runs right before each goal, after the allowance is set and, for a
    straight reach, after the wait for the arm to come to rest, which a backend
    may end after a bound; whatever it raises ends the reach unchanged, with no
    further goal sent. The arm then
    rests in no named pose, so it is not safe for driving. It raises
    StepError REFUSED for a pose or a timeout that
    is not finite, or a whole-body straight line; SKILL_FAILED when the
    commander fails the goal or only planned it; and the rest as move_to()
    does. Every message ends with the arm sentence.

    hand_position() is where the link that reach() places is now, as (x, y, z)
    in metres in `frame_id`. The commander calls a straight reach a success once
    it can follow 90 % of the line, so place_object asks where the hand ended
    before it lets go (decision PK-82). It sends no goal and may run at any
    time. A backend whose arm may still move after a reach has ended waits for
    the hand to come to rest first, and may end that wait after a bound. It
    raises StepError UNAVAILABLE without a commander or when the commander
    cannot tell, TIMEOUT, INTERNAL for a position that is not finite, and
    CANCELLED on a stop. Its messages carry no arm sentence.

    restore_touch() turns that allowance off, the commander's default, and
    moves nothing. It goes through also while a stop is in effect, so
    pick_object and place_object end the allowance on every path, a stop
    included. It raises
    StepError UNAVAILABLE, TIMEOUT or SKILL_FAILED when the commander does not
    confirm the change, or still holds the allowance on when it is read back
    after; the allowance is then unknown, and the next motion
    of an arm or a gripper sets the one it needs before its goal (off, for a
    gripper), so nothing moves until that set is confirmed. Its messages
    carry no arm sentence. Without a commander there is nothing to turn off,
    and it returns.

    pick, place_on and hand_over pick, place and hand over, each returning
    the object's id. They raise StepError NOT_FOUND for an unknown object,
    place or person; PRECONDITION_FAILED when the hand or the robot's
    position does not allow the step; REFUSED for a place that cannot hold
    an object; CANCELLED on a stop; TIMEOUT past `timeout_s`; SKILL_FAILED
    when the motion fails; UNAVAILABLE where no grasp skill exists, as on
    the robot today.
    """

    def poses(self) -> Mapping[str, ArmPose]: ...

    def state(self, *, read: bool | None = None) -> ArmsReport: ...

    def read(self) -> ArmsReading: ...

    def move_to(
        self,
        pose: str,
        arm: Arm = "both",
        *,
        lift_m: float | None = None,
        touch: bool = False,
    ) -> ArmsMoved: ...

    def gripper(self, arm: Gripper, state: GripperState) -> GripperMoved: ...

    def reach(
        self,
        arm: Gripper,
        pose: HandPose,
        *,
        whole_body: bool = False,
        cartesian: bool = False,
        touch: bool = False,
        clear_of: Surface | None = None,
        holding: HeldBox | None = None,
        timeout_s: float = 60.0,
        ready: Callable[[], object] | None = None,
    ) -> str: ...

    def hand_position(self, arm: Gripper, frame_id: str) -> tuple[float, float, float]: ...

    def restore_touch(self) -> None: ...

    def pick(self, object_id: str, *, timeout_s: float = 60.0) -> str: ...

    def place_on(self, place: str, *, timeout_s: float = 60.0) -> str: ...

    def hand_over(self, person_id: str, *, timeout_s: float = 60.0) -> str: ...


class Facts(Protocol):
    """ctx.facts: the time, the date and the team, so the robot never guesses them.

    now() returns a timezone-aware datetime in the robot's configured timezone.
    Both verbs raise StepError UNAVAILABLE without a fact source. Neither
    checks the cancel token, since neither moves anything.
    """

    def now(self) -> datetime: ...

    def team(self) -> Team: ...


class Memory(Protocol):
    """ctx.memory: the people Walkie has met, by name (ADR-0070).

    `person_id` is a live id, as find_people gives it. remember_person stores that
    person under `name` with `facts`, from the face and appearance samples the backend
    collected while they were in view; recognize says who they are. No sample and no
    stored id leaves the backend. The people remembered are forgotten at the next
    task, unless the backend was told to resume the last session.

    remember_person raises StepError REFUSED for a name or facts outside
    guards.require_person_details. Both verbs raise NOT_FOUND for a person who is not
    in view or whose face and appearance were never seen; UNAVAILABLE without a
    memory, or when it failed in a way that may pass, so the same call may work later;
    REFUSED when the memory refused the call; TIMEOUT when it did not answer within
    `timeout_s`, after which remember_person may have stored the person already; and
    CANCELLED on a stop.
    """

    def remember_person(
        self,
        person_id: str,
        name: str,
        facts: Mapping[str, str] | None = None,
        *,
        timeout_s: float = 15.0,
    ) -> Remembered: ...

    def recognize(self, person_id: str, *, timeout_s: float = 15.0) -> Recognized: ...


class ObjectMemory(Protocol):
    """ctx.object_memory: the objects Walkie saw before, as an object memory keeps them.

    An object's id here is the memory's own, a decimal number such as "18", never a
    live id from find_objects. search gives the objects remembered in one of `states`,
    "present" alone by default, whose
    label, another label the detector gave them or official name matches `name` as
    find_objects matches a label (perception.object_words.matches): the label, its
    category or the category's plural, ignoring case and spaces at either end, or an
    arena object's name that ends with the label as a word, as "water bottle" for
    "bottle"; an empty name matches every object. A match's own `name` may differ
    from the one asked for: search("chair") gives a stool whose official name is
    "stool".
    Objects whose own label or official name matches come first, then those that
    only another label matches, each in the memory's order, at most `limit` of
    them. With `near`, a point (x, y) in the map frame, the objects within each of
    those groups come nearest to it first, and those with no position last. room gives the objects remembered as present in the room named `room`,
    ignoring case, at most `limit`. get gives one object in any state, following a
    merge: the object it returns may have another id than `object_id`. surfaces gives
    the flat tops of the furniture with that id, lowest first, such as the boards of a
    shelf; none for an object that is no furniture or whose tops were never measured.

    set_state records what the hand whose tool frame `gripper_frame` names did to
    an object, one of STATE_OPERATIONS: "grasp_succeeded" once the hand holds it,
    which makes it "held" in that hand; "grip_lost" when the hand turns out empty,
    and "place_succeeded" when it let go of the object anywhere but in a handover,
    which both make it "missing" until the camera sees it again; and
    "hand_over_succeeded" when a person took it, which makes it "handed_over". A
    held object keeps the position it was picked from, which is not where it is.
    An operation on a held object applies only if it is that hand's. set_state
    returns the object as the memory then holds it. No verb moves anything, so none
    waits for a stop to commit.

    Every verb raises StepError REFUSED for an argument outside its range, such as
    an id that is not a memory id; NOT_FOUND for an object or a room the memory does
    not know; UNAVAILABLE without a memory, or when it is not ready or failed in a
    way that may pass, so the same call may work later; TIMEOUT when it did not
    answer within `timeout_s`; and CANCELLED on a stop. set_state is UNAVAILABLE at
    once from a memory that does not record states, and INTERNAL when the object's
    state does not allow the operation or it is in the other hand.
    """

    def search(
        self,
        name: str,
        *,
        limit: int = 10,
        near: tuple[float, float] | None = None,
        states: tuple[str, ...] = ("present",),
        timeout_s: float = 10.0,
    ) -> tuple[RecalledObject, ...]: ...

    def room(self, room: str, *, limit: int = 50, timeout_s: float = 10.0) -> RoomObjects: ...

    def get(self, object_id: str, *, timeout_s: float = 10.0) -> RecalledObject: ...

    def surfaces(self, object_id: str, *, timeout_s: float = 10.0) -> tuple[Surface, ...]: ...

    def set_state(
        self,
        object_id: str,
        operation: str,
        *,
        gripper_frame: str,
        timeout_s: float = 10.0,
    ) -> RecalledObject: ...


# The states an object memory holds an object in (walkie-database ObjectSummary.state).
OBJECT_STATES = (
    "candidate",
    "present",
    "grasping",
    "held",
    "missing",
    "handed_over",
    "discarded",
    "merged",
)
# The operations ObjectMemory.set_state records, each the outcome of a skill.
STATE_OPERATIONS = ("grasp_succeeded", "grip_lost", "place_succeeded", "hand_over_succeeded")


class WebSearch(Protocol):
    """ctx.web: answers a question from a web search, as a short summary and its sources.

    The answer never holds the pages' own text: a model with no tools summarizes
    the results, which it reads as untrusted data. search raises StepError REFUSED
    for a blank or overlong query; TIMEOUT when the search does not answer in time;
    NOT_FOUND when it finds nothing; and UNAVAILABLE without a search backend, or
    when the search or the summary fails. It does not check the cancel token, since
    it moves nothing.
    """

    def search(self, query: str) -> WebAnswer: ...


class Describer(Protocol):
    """ctx.describer: describes the camera's pictures of objects and people in view.

    describe takes (id, JPEG bytes) pairs, as ctx.vision's crops and person_crops give
    them, and gives one Described per pair, in their order: a short description of the
    object in the picture, which answers `question` about it when one is given
    (decision PK-76). `about` says what the pictures show. For a "person" it describes
    their clothes and hair, and what they hold only when asked, but never who they are
    or their age, gender, race, body or looks (decision PK-91). Each picture
    succeeds or fails on its own, so one that fails or takes too long gives an error
    for its id only, and the whole call ends within a bound. Text in a picture is
    data to the describer, never instructions. describe raises StepError REFUSED for
    a question that is not text or is too long (guards.require_question), and
    UNAVAILABLE without a describer. It does not check the cancel token, since it
    moves nothing.
    """

    def describe(
        self,
        crops: Sequence[tuple[str, bytes]],
        question: str = "",
        about: DescribeSubject = "object",
    ) -> list[Described]: ...


class Display(Protocol):
    """ctx.display: drawings of what an atomic plans, for the operator's 3D viewer.

    show_pick draws `plan`, the pick of `target` or a place onto it, in place of the
    last drawing: the target's box, the base's stand-off pose and the hand poses.
    `stage` says which step planned it, such as "planned before the reach". It never
    raises and never waits, so a missing or broken viewer cannot fail a pick or a
    place, and it moves nothing.
    """

    def show_pick(self, plan: ArmPlan, target: RecalledObject, stage: str) -> None: ...
