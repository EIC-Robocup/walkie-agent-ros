"""The stand-ins on ctx when a capability is not connected.

Ctx uses these where a run has no backend, such as a run without --arms. Their verbs
raise StepError UNAVAILABLE, so the LLM learns that Walkie cannot do the thing here. A
few verbs return instead, where their Protocol says so.
"""

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import NoReturn

from walkie_agent.arm.pick import ArmPlan, HandPose
from walkie_agent.arm.poses import ArmPose
from walkie_agent.arm.state import ArmsState
from walkie_agent.capabilities.guards import CancelToken, begin_crops, begin_lookup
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
    RecalledObject,
    Recognized,
    Remembered,
    RoomObjects,
    Surface,
    Team,
    WebAnswer,
)
from walkie_agent.errors import ErrorCode, StepError


class UnavailableVision:
    """Checks a verb's arguments and the latch like a real backend, then raises UNAVAILABLE.

    The ctx.vision of a robot run without --vision. An empty list would say that
    nothing is in view, and a remembered database row is not a current view, so
    neither stands in for a backend.
    """

    def __init__(self, cancel: CancelToken) -> None:
        self._cancel = cancel

    def objects(self, query: str = "", *, timeout_s: float = 5.0) -> list[ObjectSeen]:
        begin_lookup(self._cancel, query, timeout_s, "looking for objects")
        raise StepError(ErrorCode.UNAVAILABLE, "Live object perception is not connected.")

    def people(self, query: str = "", *, timeout_s: float = 5.0) -> list[PersonSeen]:
        begin_lookup(self._cancel, query, timeout_s, "looking for people")
        raise StepError(ErrorCode.UNAVAILABLE, "Live people perception is not connected.")

    def crops(self, object_ids: Sequence[str], *, timeout_s: float = 5.0) -> list[ObjectCrop]:
        begin_crops(self._cancel, object_ids, timeout_s, "looking at objects")
        raise StepError(ErrorCode.UNAVAILABLE, "Live object perception is not connected.")

    def person_crops(
        self, person_ids: Sequence[str], *, timeout_s: float = 8.0
    ) -> list[PersonCrop]:
        begin_crops(self._cancel, person_ids, timeout_s, "looking at people", name="person_ids")
        raise StepError(ErrorCode.UNAVAILABLE, "Live people perception is not connected.")


# Every verb of UnavailableArms raises UNAVAILABLE with this message.
NO_ARMS = "Walkie cannot use its arms here: no arm commander is connected."


class UnavailableArms:
    """The ctx.arms of a robot run without --arms: every verb but two refuses.

    state() says the arms are unknown, since the Arms protocol says it never raises,
    and restore_touch() returns, since no commander holds an allowance to turn off.
    """

    def _refuse(self) -> NoReturn:
        raise StepError(ErrorCode.UNAVAILABLE, NO_ARMS)

    def poses(self) -> Mapping[str, ArmPose]:
        self._refuse()

    def state(self, *, read: bool | None = None) -> ArmsReport:
        return ArmsReport(ArmsState())

    def read(self) -> ArmsReading:
        self._refuse()

    def move_to(
        self,
        pose: str,
        arm: Arm = "both",
        *,
        lift_m: float | None = None,
        touch: bool = False,
    ) -> ArmsMoved:
        self._refuse()

    def gripper(self, arm: Gripper, state: GripperState) -> GripperMoved:
        self._refuse()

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
    ) -> str:
        self._refuse()

    def hand_position(self, arm: Gripper, frame_id: str) -> tuple[float, float, float]:
        self._refuse()

    def restore_touch(self) -> None:
        return None

    def pick(self, object_id: str, *, timeout_s: float = 60.0) -> str:
        self._refuse()

    def place_on(self, place: str, *, timeout_s: float = 60.0) -> str:
        self._refuse()

    def hand_over(self, person_id: str, *, timeout_s: float = 60.0) -> str:
        self._refuse()


class UnavailableFacts:
    """The ctx.facts of a robot with no fact source: every verb refuses."""

    def _refuse(self) -> NoReturn:
        raise StepError(
            ErrorCode.UNAVAILABLE,
            "Walkie cannot read the time or its team here: no fact source is configured.",
        )

    def now(self) -> datetime:
        self._refuse()

    def team(self) -> Team:
        self._refuse()


class UnavailableMemory:
    """The ctx.memory of a robot with no people memory: every verb refuses."""

    def _refuse(self) -> NoReturn:
        raise StepError(
            ErrorCode.UNAVAILABLE,
            "Walkie cannot remember people here: no people memory is configured.",
        )

    def remember_person(
        self,
        person_id: str,
        name: str,
        facts: Mapping[str, str] | None = None,
        *,
        timeout_s: float = 15.0,
    ) -> Remembered:
        self._refuse()

    def recognize(self, person_id: str, *, timeout_s: float = 15.0) -> Recognized:
        self._refuse()


# What UnavailableObjectMemory says, kept here so the atomics' tests can match it.
NO_OBJECT_MEMORY = "Walkie cannot recall objects here: no object memory is configured."


class UnavailableObjectMemory:
    """The ctx.object_memory of a robot with no object memory: every verb refuses."""

    def _refuse(self) -> NoReturn:
        raise StepError(ErrorCode.UNAVAILABLE, NO_OBJECT_MEMORY)

    def search(
        self,
        name: str,
        *,
        limit: int = 10,
        near: tuple[float, float] | None = None,
        states: tuple[str, ...] = ("present",),
        timeout_s: float = 10.0,
    ) -> tuple[RecalledObject, ...]:
        self._refuse()

    def room(self, room: str, *, limit: int = 50, timeout_s: float = 10.0) -> RoomObjects:
        self._refuse()

    def get(self, object_id: str, *, timeout_s: float = 10.0) -> RecalledObject:
        self._refuse()

    def surfaces(self, object_id: str, *, timeout_s: float = 10.0) -> tuple[Surface, ...]:
        self._refuse()

    def set_state(
        self,
        object_id: str,
        operation: str,
        *,
        gripper_frame: str,
        timeout_s: float = 10.0,
    ) -> RecalledObject:
        self._refuse()


# What UnavailableWebSearch says, kept here so the atomic's tests can match it.
NO_WEB_SEARCH = "Walkie cannot search the web here: web search is not enabled."


class UnavailableWebSearch:
    """The ctx.web of a run without --web-search: search refuses."""

    def search(self, query: str) -> WebAnswer:
        raise StepError(ErrorCode.UNAVAILABLE, NO_WEB_SEARCH)


# What UnavailableDescriber says, kept here so the atomic's tests can match it.
NO_DESCRIBER = "Walkie cannot describe objects here: no picture describer is connected."
NO_PERSON_DESCRIBER = "Walkie cannot describe people here: no picture describer is connected."


class UnavailableDescriber:
    """The ctx.describer of a run without --vision: describe refuses."""

    def describe(
        self,
        crops: Sequence[tuple[str, bytes]],
        question: str = "",
        about: DescribeSubject = "object",
    ) -> list[Described]:
        raise StepError(
            ErrorCode.UNAVAILABLE, NO_PERSON_DESCRIBER if about == "person" else NO_DESCRIBER
        )


class NoDisplay:
    """The ctx.display of a run without a viewer: draws nothing."""

    def show_pick(self, plan: ArmPlan, target: RecalledObject, stage: str) -> None:
        return None
