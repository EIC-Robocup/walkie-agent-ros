"""Ctx: the one object every atomic gets, with a field per capability.

The type of each field is a Protocol in capabilities.protocols. A field with a default
has a stand-in from capabilities.unavailable, for a run that does not connect it.
main.assemble fills the fields on the robot, and FakeRobot fills them in tests.
"""

from dataclasses import dataclass, field

from walkie_agent.capabilities.guards import CancelToken
from walkie_agent.capabilities.protocols import (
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
from walkie_agent.capabilities.records import Grip
from walkie_agent.capabilities.unavailable import (
    NoDisplay,
    UnavailableArms,
    UnavailableDescriber,
    UnavailableFacts,
    UnavailableMemory,
    UnavailableObjectMemory,
    UnavailableWebSearch,
)


@dataclass(frozen=True)
class Ctx:
    """What an atomic runs against. Verbs hold the same `cancel` they are built with.

    `grips` is the one field that is not a capability: by arm, how its hand holds the
    object in it. pick_object notes it and place_object reads it (tools.atomic.held).
    """

    cancel: CancelToken
    base: Base
    speech: Speech
    vision: Vision
    arms: Arms = UnavailableArms()
    facts: Facts = UnavailableFacts()
    memory: Memory = UnavailableMemory()
    object_memory: ObjectMemory = UnavailableObjectMemory()
    web: WebSearch = UnavailableWebSearch()
    describer: Describer = UnavailableDescriber()
    display: Display = NoDisplay()
    grips: dict[str, Grip] = field(default_factory=dict)
