"""The robot's capabilities on ctx: base, speech, vision, arms, facts, memory, object memory, web,
describer and display.

An atomic calls a capability's verbs as ctx.base.go_to("shelf") and never sees a topic
or an action. A failure is a StepError. Callers import every name from this package,
which re-exports it from the module that holds it:

  - ctx.py: Ctx, with one field per capability. Start here.
  - protocols.py: one Protocol per capability, the contract of its verbs.
  - unavailable.py: the stand-ins for a capability that is not connected.
  - records.py: the frozen records the verbs return.
  - guards.py: the checks inside every verb, and the CancelToken.

This package imports no rclpy, rai or ROS message, so a teammate can read and
test against it without ROS. FakeRobot, in capabilities.fake, implements every
verb but the object memory's and the web search's, whose ctx fields it leaves
unavailable. The ROS-backed verbs live in walkie_agent.ros, the web search in
capabilities.web_search and the picture describer in capabilities.describe. The
arm records build on walkie_agent.arm, which imports no ROS either.
"""

from walkie_agent.arm.pick import HandPose
from walkie_agent.arm.poses import ArmPose
from walkie_agent.capabilities.ctx import Ctx
from walkie_agent.capabilities.guards import CancelToken
from walkie_agent.capabilities.protocols import (
    OBJECT_STATES,
    STATE_OPERATIONS,
    Arms,
    Base,
    Describer,
    Display,
    Facts,
    Memory,
    ObjectMemory,
    Speech,
    Vision,
    WebSearch,
)
from walkie_agent.capabilities.records import (
    Arm,
    ArmsMoved,
    ArmsReading,
    ArmsReport,
    Described,
    DescribeSubject,
    Grip,
    Gripper,
    GripperMoved,
    GripperOutcome,
    GripperReading,
    GripperState,
    HeldBox,
    ObjectCrop,
    ObjectSeen,
    PersonCrop,
    PersonCropProblem,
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
from walkie_agent.capabilities.unavailable import (
    NO_ARMS,
    NO_DESCRIBER,
    NO_OBJECT_MEMORY,
    NO_PERSON_DESCRIBER,
    NO_WEB_SEARCH,
    NoDisplay,
    UnavailableArms,
    UnavailableDescriber,
    UnavailableFacts,
    UnavailableMemory,
    UnavailableObjectMemory,
    UnavailableVision,
    UnavailableWebSearch,
)

__all__ = [
    "NO_ARMS",
    "NO_DESCRIBER",
    "NO_OBJECT_MEMORY",
    "NO_PERSON_DESCRIBER",
    "NO_WEB_SEARCH",
    "OBJECT_STATES",
    "STATE_OPERATIONS",
    "Arm",
    "ArmPose",
    "Arms",
    "ArmsMoved",
    "ArmsReading",
    "ArmsReport",
    "Base",
    "CancelToken",
    "Ctx",
    "DescribeSubject",
    "Described",
    "Describer",
    "Display",
    "Facts",
    "Grip",
    "Gripper",
    "GripperMoved",
    "GripperOutcome",
    "GripperReading",
    "GripperState",
    "HandPose",
    "HeldBox",
    "Memory",
    "NoDisplay",
    "ObjectCrop",
    "ObjectMemory",
    "ObjectSeen",
    "PersonCrop",
    "PersonCropProblem",
    "PersonSeen",
    "Pose2D",
    "RecalledObject",
    "Recognized",
    "Remembered",
    "RoomObjects",
    "Speech",
    "Surface",
    "Team",
    "UnavailableArms",
    "UnavailableDescriber",
    "UnavailableFacts",
    "UnavailableMemory",
    "UnavailableObjectMemory",
    "UnavailableVision",
    "UnavailableWebSearch",
    "Vision",
    "WebAnswer",
    "WebSearch",
]
