"""PersonCropClient against a fake GetPersonCrop service over Fast DDS (decision PK-91).

Each test's fake serves under a node name of its own, so a fake torn down in one test
never still looks discovered in the next. The fake answers one request at a time, as
walkie-vision does.
"""

import itertools
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator

import pytest
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.task import Future
from ros_fakes import WATCHDOG_S, Background, FakeConnector, bounded
from walkie_vision_msgs.srv import GetPersonCrop

from walkie_agent.capabilities import PersonCrop
from walkie_agent.capabilities.guards import CancelToken
from walkie_agent.errors import ErrorCode, StepError
from walkie_agent.ros.person_crops import IMAGE_TIMEOUT_S, PersonCropClient

LOGGER = "walkie_agent.ros.person_crops"
WHAT = "looking at people"
COLORS = ["black", "white", "red", "blue"]
Response = GetPersonCrop.Response

_NAMES = itertools.count(1)


def answer(status: int = Response.OK, message: str = "", **shares: list[float]) -> Callable:
    """An answer with `status` whose picture names the track, so a test can tell them apart."""

    def fill(request, response) -> None:
        response.status = status
        response.message = message
        if status == Response.OK:
            response.crop.data = f"track {request.track_id}".encode()
            response.color_names = COLORS
            response.top_shares = shares.get("top", [])
            response.bottom_shares = shares.get("bottom", [])

    return fill


class FakeVisionNode(Node):
    """Serves ~/get_person_crop with `answers` by track id, a plain picture for the rest."""

    def __init__(self) -> None:
        super().__init__(f"fake_walkie_vision_{os.getpid()}_{next(_NAMES)}")
        self.requests: list[GetPersonCrop.Request] = []
        self.answers: dict[int, Callable] = {}
        # A track in `held` gets its answer only once the gate opens, as from a busy node.
        self.held: set[int] = set()
        self.gate = threading.Event()
        self.create_service(GetPersonCrop, "~/get_person_crop", self._serve)

    @property
    def service(self) -> str:
        return f"/{self.get_name()}/get_person_crop"

    def _serve(self, request, response):
        self.requests.append(request)
        if request.track_id in self.held:
            self.gate.wait(WATCHDOG_S)
        self.answers.get(request.track_id, answer())(request, response)
        return response


@pytest.fixture
def vision_node(ros) -> Iterator[FakeVisionNode]:
    node = FakeVisionNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    yield node
    # A held answer goes out at once, so its callback ends before the executor.
    node.gate.set()
    executor.shutdown()
    thread.join(timeout=2)
    node.destroy_node()


@pytest.fixture
def cancel() -> CancelToken:
    return CancelToken()


@pytest.fixture
def make_client(connector, cancel) -> Iterator[Callable[..., PersonCropClient]]:
    made = []

    def make(service: str, **options) -> PersonCropClient:
        made.append(PersonCropClient(connector, cancel, service=service, **options))
        return made[-1]

    yield make
    for each in made:
        each.close()


@pytest.fixture
def client(make_client, vision_node) -> PersonCropClient:
    return make_client(vision_node.service)


def crops(client: PersonCropClient, *ids: str, timeout_s: float = 8.0) -> list[PersonCrop]:
    return bounded(client.crops, ids, timeout_s, WHAT)


def failure(client: PersonCropClient, *ids: str, timeout_s: float = 8.0) -> StepError:
    return Background(client.crops, ids, timeout_s, WHAT).step_error()


def wait_for_a_request(vision_node: FakeVisionNode) -> None:
    give_up = time.monotonic() + WATCHDOG_S
    while not vision_node.requests and time.monotonic() < give_up:
        time.sleep(0.01)


def test_each_person_gets_their_own_picture_in_the_order_given(client, vision_node):
    assert crops(client, "person_7", "person_3") == [
        PersonCrop("person_7", jpeg=b"track 7"),
        PersonCrop("person_3", jpeg=b"track 3"),
    ]
    assert [request.track_id for request in vision_node.requests] == [7, 3]
    assert [request.timeout_s for request in vision_node.requests] == [IMAGE_TIMEOUT_S] * 2
    # The people beside them are greyed, so the describer describes the right one.
    assert all(request.mask_others for request in vision_node.requests)


@pytest.mark.parametrize(
    ("top", "bottom", "colors"),
    [
        ([0.1, 0.1, 0.7, 0.1], [0.0, 0.0, 0.0, 1.0], ("red", "blue")),
        # A half is enough, and less is a pattern or a mix.
        ([0.5, 0.3, 0.2, 0.0], [0.4, 0.3, 0.2, 0.1], ("black", None)),
        # Hidden legs come with no shares.
        ([0.0, 1.0, 0.0, 0.0], [], ("white", None)),
    ],
)
def test_the_main_colour_covers_at_least_half_of_its_region(
    client, vision_node, top, bottom, colors
):
    vision_node.answers[3] = answer(top=top, bottom=bottom)
    [crop] = crops(client, "person_3")
    assert (crop.top_color, crop.bottom_color) == colors


@pytest.mark.parametrize(
    ("status", "problem"),
    [
        (Response.NOT_IN_VIEW, "not_in_view"),
        (Response.OCCLUDED, "hidden"),
        (Response.TOO_SMALL, "too_far"),
        (Response.TIMEOUT, "no_picture"),
        (Response.NO_IMAGE, "no_picture"),
        (Response.FAILED, "no_picture"),
        # A status that a newer walkie-vision could add.
        (200, "no_picture"),
    ],
)
def test_a_status_without_a_picture_is_that_persons_problem_alone(
    client, vision_node, caplog, status, problem
):
    vision_node.answers[3] = answer(status, "what the node says")
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert crops(client, "person_3", "person_7") == [
            PersonCrop("person_3", problem),
            PersonCrop("person_7", jpeg=b"track 7"),
        ]
    # Only a failure in the node is worth a line for a developer.
    logged = "No picture of person_3: what the node says" in caplog.text
    assert logged == (status == Response.FAILED)


def test_an_id_that_names_no_track_gets_its_problem_without_a_request(client, vision_node):
    ids = ["person_untracked_1", "person_0", "person_03", "cup_2", f"person_{2**32}"]
    assert [crop.problem for crop in crops(client, *ids)] == ["not_tracked", *["not_in_view"] * 4]
    assert vision_node.requests == []


def test_no_ids_need_no_service(make_client):
    client = make_client("/nobody/serves", server_timeout_s=0.2)
    assert crops(client) == []
    assert crops(client, "person_untracked_1") == [PersonCrop("person_untracked_1", "not_tracked")]


def test_without_the_service_it_is_unavailable(make_client):
    error = failure(make_client("/nobody/serves", server_timeout_s=0.2), "person_3")
    assert (error.code, error.message) == (
        ErrorCode.UNAVAILABLE,
        "Pictures of people are unavailable: no node offers /nobody/serves.",
    )


def test_a_service_found_only_at_the_bound_is_a_timeout(cancel):
    connector = FakeConnector()
    client = PersonCropClient(connector, cancel)

    def ready_at_the_bound() -> bool:
        time.sleep(0.05)
        return True

    connector.node.clients[0].service_is_ready = ready_at_the_bound
    error = failure(client, "person_3", timeout_s=0.05)
    assert (error.code, error.message) == (
        ErrorCode.TIMEOUT,
        "Timed out: looking at people did not finish within 0.05 s.",
    )


def test_a_service_that_never_answers_is_a_timeout(make_client, vision_node, caplog):
    client = make_client(vision_node.service, answer_timeout_s=0.3)
    vision_node.held = {3}
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        error = failure(client, "person_3", "person_7")
    assert (error.code, error.message) == (
        ErrorCode.TIMEOUT,
        "The camera gave no picture of person_3 within 0.3 s. It may be busy; try again once.",
    )
    assert "did not answer for person_3 within 0.3 s" in caplog.text
    # The node's own wait is no longer than the client's.
    assert vision_node.requests[0].timeout_s == pytest.approx(0.3, abs=0.01)


def test_one_answer_that_never_comes_keeps_the_pictures_that_did(make_client, vision_node):
    client = make_client(vision_node.service, answer_timeout_s=0.5)
    vision_node.held = {3}
    assert crops(client, "person_7", "person_3") == [
        PersonCrop("person_7", jpeg=b"track 7"),
        PersonCrop("person_3", "no_picture"),
    ]


def test_past_the_bound_nobody_more_is_asked(client, vision_node):
    vision_node.held = {3}
    # person_7 answers, person_3 uses up what is left, and person_9 is never asked.
    assert crops(client, "person_7", "person_3", "person_9", timeout_s=1.0) == [
        PersonCrop("person_7", jpeg=b"track 7"),
        PersonCrop("person_3", "no_picture"),
        PersonCrop("person_9", "no_picture"),
    ]
    assert [request.track_id for request in vision_node.requests] == [7, 3]


def test_a_stop_ends_the_wait_and_asks_nobody_more(client, vision_node, cancel):
    vision_node.held = {3}
    call = Background(client.crops, ["person_3", "person_7"], 8.0, WHAT)
    wait_for_a_request(vision_node)
    cancel.cancel()
    assert call.step_error().code is ErrorCode.CANCELLED
    vision_node.gate.set()
    assert [request.track_id for request in vision_node.requests] == [3]


def test_close_ends_the_wait_for_an_answer(client, vision_node):
    vision_node.held = {3}
    call = Background(client.crops, ["person_3"], 8.0, WHAT)
    wait_for_a_request(vision_node)
    client.close()
    error = call.step_error()
    assert (error.code, error.message) == (
        ErrorCode.UNAVAILABLE,
        "Live people perception has shut down.",
    )


def test_a_stop_and_a_close_during_one_wait_answer_with_the_stop(cancel):
    connector = FakeConnector()
    client = PersonCropClient(connector, cancel)

    def stopped_and_closed_meanwhile() -> bool:
        cancel.cancel()
        client.close()
        raise RuntimeError("the handle is gone")

    connector.node.clients[0].service_is_ready = stopped_and_closed_meanwhile
    assert failure(client, "person_3").code is ErrorCode.CANCELLED


def test_a_close_between_two_people_asks_for_nobody_more(cancel):
    connector = FakeConnector()
    client = PersonCropClient(connector, cancel)
    asked = []

    class ClosesWhenRead(Future):
        def result(self) -> GetPersonCrop.Response:
            client.close()
            return super().result()

    def call_async(request) -> Future:
        asked.append(request.track_id)
        future = ClosesWhenRead()
        future.set_result(Response(status=Response.NOT_IN_VIEW))
        return future

    fake = connector.node.clients[0]
    fake.service_is_ready = lambda: True
    fake.call_async = call_async
    fake.remove_pending_request = lambda future: None
    assert failure(client, "person_3", "person_7").code is ErrorCode.UNAVAILABLE
    assert asked == [3]


def test_close_lets_go_of_the_client(connector, vision_node, cancel):
    before = len(list(connector.node.clients))
    client = PersonCropClient(connector, cancel, service=vision_node.service)
    assert len(list(connector.node.clients)) == before + 1
    client.close()
    assert len(list(connector.node.clients)) == before
