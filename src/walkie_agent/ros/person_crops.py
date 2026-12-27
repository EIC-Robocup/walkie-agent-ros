"""PersonCropClient: pictures of people from walkie-vision's GetPersonCrop service.

RosVision.person_crops calls it (decision PK-91). The service answers for one tracked
person from the next image it processes: a JPEG cut around them, with the people beside
them greyed, and the share of each colour on their upper and lower body. Nothing is
kept, here or in the node, so every call takes a new picture.

- One request at a time, person by person, since the node answers one at a time. Past
  the call's `timeout_s` nobody more is asked, and those left get "no_picture".
- A person with no track id, person_untracked_<n>, is "not_tracked" without a request:
  the service takes track ids only.
- UNAVAILABLE: no node offers the service within SERVER_TIMEOUT_S, as in the simulation,
  whose oracle has no camera pictures, or close() has run. TIMEOUT: the service answered
  no request of the call, or `timeout_s` ended before the first one. A request without
  an answer after another had one gives that person "no_picture", so the pictures that
  did come are kept.
- A stop ends every wait with CANCELLED.

A failure logs the service's message, never a picture.
"""

import logging
import re
import time
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING

from walkie_vision_msgs.srv import GetPersonCrop

from walkie_agent.capabilities import PersonCrop, PersonCropProblem
from walkie_agent.capabilities.guards import CancelToken
from walkie_agent.errors import ErrorCode, StepError
from walkie_agent.perception import PERSON_CROP_SERVICE
from walkie_agent.ros.policy import FORBIDDEN_NAMES, check_endpoint, ros_failure

if TYPE_CHECKING:
    from rai.communication.ros2 import ROS2Connector

logger = logging.getLogger(__name__)

SERVER_TIMEOUT_S = 2.0
# How long the node may wait for an image, and how long the client waits for its answer:
# the node's wait, and time to find the people and to cut and send the picture.
IMAGE_TIMEOUT_S = 1.0
ANSWER_TIMEOUT_S = 2.5
# The share of the upper or lower body that one colour covers before it counts as its
# colour. Below a half another colour, or a pattern, covers as much.
MAIN_COLOR_SHARE = 0.5
# As people_memory's hint: rmw_zenoh_cpp finds a server built from other messages, but
# its requests never arrive, and a developer reads the log, not the LLM.
STALE_PIN_HINT = (
    "If the vision node is not busy, it was probably built from another "
    "walkie_vision_msgs than the walkie-vision commit pinned in ros2_ws.repos."
)

# The id of a tracked person, as RosVision.people gives it: no leading zero, never track 0.
TRACKED_ID = re.compile(r"person_([1-9][0-9]*)")
_UNTRACKED_ID = re.compile(r"person_untracked_[1-9][0-9]*")
# GetPersonCrop's track_id is a uint32.
_MAX_TRACK_ID = 2**32 - 1
_POLL_S = 0.02
_PROBLEMS: dict[int, PersonCropProblem] = {
    GetPersonCrop.Response.NOT_IN_VIEW: "not_in_view",
    GetPersonCrop.Response.OCCLUDED: "hidden",
    GetPersonCrop.Response.TOO_SMALL: "too_far",
    GetPersonCrop.Response.TIMEOUT: "no_picture",
    GetPersonCrop.Response.NO_IMAGE: "no_picture",
    GetPersonCrop.Response.FAILED: "no_picture",
}


class PersonCropClient:
    """Asks walkie-vision for one picture per person; see the module docstring.

    `cancel` is the agent's token, and `forbidden` lists the names no endpoint may use:
    a `service` among them raises StepError REFUSED here.
    """

    def __init__(
        self,
        connector: "ROS2Connector",
        cancel: CancelToken,
        *,
        service: str = PERSON_CROP_SERVICE,
        forbidden: Iterable[str] = FORBIDDEN_NAMES,
        server_timeout_s: float = SERVER_TIMEOUT_S,
        answer_timeout_s: float = ANSWER_TIMEOUT_S,
    ) -> None:
        self._node = connector.node
        self._cancel = cancel
        self._server_timeout_s = server_timeout_s
        self._answer_timeout_s = answer_timeout_s
        self._closed = False
        self._client = self._node.create_client(
            GetPersonCrop, check_endpoint(self._node, service, forbidden)
        )

    def crops(self, person_ids: Sequence[str], timeout_s: float, what: str) -> list[PersonCrop]:
        """One PersonCrop per id, in their order. `what` names the step in the errors."""
        deadline = time.monotonic() + timeout_s
        found = answered = False
        crops = []
        for person_id in person_ids:
            track_id = _track_id(person_id)
            if track_id is None:
                untracked = _UNTRACKED_ID.fullmatch(person_id)
                crops.append(PersonCrop(person_id, "not_tracked" if untracked else "not_in_view"))
                continue
            if not found:
                self._find_service(min(self._server_timeout_s, timeout_s), what)
                found = True
            wait_s = min(self._answer_timeout_s, deadline - time.monotonic())
            crop = PersonCrop(person_id, "no_picture")
            if wait_s > 0:
                try:
                    crop = self._crop(person_id, track_id, wait_s, what)
                    answered = True
                except StepError as error:
                    if error.code is not ErrorCode.TIMEOUT or not answered:
                        raise
            elif not answered:
                raise StepError(
                    ErrorCode.TIMEOUT,
                    f"Timed out: {what} did not finish within {timeout_s:g} s.",
                )
            crops.append(crop)
        return crops

    def close(self) -> None:
        """Destroy the client. Later and waiting calls get UNAVAILABLE."""
        self._closed = True
        self._node.destroy_client(self._client)

    def _check_open(self, what: str) -> None:
        """Raise UNAVAILABLE once closed, or CANCELLED when a stop is in effect too."""
        if self._closed:
            self._cancel.check(what)
            raise StepError(ErrorCode.UNAVAILABLE, "Live people perception has shut down.")

    def _wait_for(self, done: Callable[[], bool], wait_s: float, what: str) -> None:
        """CancelToken.wait_for, which close() ends too."""

        def open_and_done() -> bool:
            self._check_open(what)
            return done()

        self._cancel.wait_for(open_and_done, wait_s, what, poll_s=_POLL_S)

    def _find_service(self, wait_s: float, what: str) -> None:
        try:
            self._wait_for(self._client.service_is_ready, wait_s, what)
        except StepError as error:
            if error.code is not ErrorCode.TIMEOUT:
                raise
            raise StepError(
                ErrorCode.UNAVAILABLE,
                f"Pictures of people are unavailable: no node offers {self._client.srv_name}.",
            ) from error
        except Exception as error:
            self._check_open(what)
            raise ros_failure(error, "Finding the camera's pictures of people") from error

    def _crop(self, person_id: str, track_id: int, wait_s: float, what: str) -> PersonCrop:
        request = GetPersonCrop.Request(track_id=track_id, timeout_s=min(IMAGE_TIMEOUT_S, wait_s))
        # In the fence, so a stop either comes first and nothing goes out, or waits
        # until the request has gone.
        with self._cancel.unless_cancelled(what):
            self._check_open(what)
            try:
                future = self._client.call_async(request)
            except Exception as error:
                self._check_open(what)
                raise ros_failure(error, "Asking for a picture of a person") from error
        try:
            self._wait_for(future.done, wait_s, what)
        except StepError as error:
            # The answer would otherwise be kept for a caller that left.
            self._client.remove_pending_request(future)
            if error.code is not ErrorCode.TIMEOUT:
                raise
            logger.warning(
                f"{self._client.srv_name} did not answer for {person_id} within "
                f"{wait_s:.3g} s. {STALE_PIN_HINT}"
            )
            raise StepError(
                ErrorCode.TIMEOUT,
                f"The camera gave no picture of {person_id} within {wait_s:.3g} s. It may be "
                "busy; try again once.",
            ) from error
        response = future.result()
        if response.status == GetPersonCrop.Response.OK:
            return PersonCrop(
                person_id,
                jpeg=bytes(response.crop.data),
                top_color=_main_color(response.color_names, response.top_shares),
                bottom_color=_main_color(response.color_names, response.bottom_shares),
            )
        if response.status == GetPersonCrop.Response.FAILED:
            logger.warning(f"No picture of {person_id}: {response.message}")
        return PersonCrop(person_id, _PROBLEMS.get(response.status, "no_picture"))


def _track_id(person_id: str) -> int | None:
    """The track id in a tracked person's id; None for an id that names no track."""
    tracked = TRACKED_ID.fullmatch(person_id)
    if tracked is None or int(tracked[1]) > _MAX_TRACK_ID:
        return None
    return int(tracked[1])


def _main_color(names: Sequence[str], shares: Sequence[float]) -> str | None:
    """The colour that covers at least MAIN_COLOR_SHARE of a region, or None.

    `shares` is empty when the region is hidden.
    """
    share, name = max(zip(shares, names, strict=False), default=(0.0, None))
    return name if share >= MAIN_COLOR_SHARE else None
