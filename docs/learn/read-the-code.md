# Read the Code Next

You've seen how each part behaves. This page maps the package, says which files to read,
in what order, and gives you exercises that make you change something and watch it break.

## The package map

The package is laid out by concept, so a folder's name says what it holds
([ADR-0071](../architecture/decisions/0071-package-layout.md)). One line per module or
folder, under `src/walkie_agent/`:

```text
main.py               the agent process: flags, assemble(), signals, exit codes
config.py             reads config.toml: load_config, agent_settings
chat_models.py        the LLM vendors: build_model, build_fallback, build_callbacks
prompts.py            the system prompts: a rule per tool, build_system_prompt, SYSTEM_PROMPT
errors.py             ErrorCode and StepError
locations.py          the places file, its name rules, nearest_place
voice.py              python -m walkie_agent.voice asr|tts, on RAI
half_duplex.py        stops listening while Walkie speaks, for voice.py
capabilities/         what the robot can do; import its names from the package itself
  ctx.py              Ctx, what every tool gets: one field per capability
  protocols.py        one Protocol per field: its verbs and what each promises
  unavailable.py      Unavailable*, the stand-ins for what isn't connected
  guards.py           the checks every verb calls, begin_lookup among them
  records.py          the frozen records the verbs return
  facts.py            SystemFacts behind ctx.facts
  describe.py         VisionDescriber behind ctx.describer: a chat model looks at a picture
  web_search.py       TavilySearch behind ctx.web
  fake.py             FakeRobot, for tests, the gym and fake runs
tools/                the LLM tools
  atomic/             one module per tool family; its __init__ is the catalogue
  sets.py             DEFAULT, GPSR, HRI, ARMS, TOOL_SETS, bound_tools
  adapter.py          a ctx-first function to a LangChain StructuredTool
  bundled_preset/     the gym's stand-in bundles
  bundled/, temporary/  the shelf's saved functions, ignored by git
runtime/              our layer on langchain.agents.create_agent
  agent.py            build_agent, and the middleware order
  middleware.py       one small middleware per failure, and SPEAKING_TOOLS
  runner.py           the Runner: queue, stop, reset, shutdown
  compaction.py       the short summary that replaces old chat between tasks
  todos.py            the todo middleware, update_todos and wait_for_person
  task_templates.py   task templates and /walkie/task messages
scripting/            run_script: the sandbox, the driver, the evidence and the shelf
perception/           rules that read walkie-vision's detections, and its topic names
  geometry.py         bearings and distances from pixels
  gestures.py         gesture and posture names from keypoints
  people_words.py     the pose and gesture phrases find_people gives
  object_words.py     the category of each label, for find_objects
people_memory/        who is who
  track_memory.py     TrackMemory, behind ctx.memory
  store.py            the PeopleMemory store, and InMemoryPeopleMemory
  identity.py         IdentityConfig, and comparing and cleaning vectors
  recognition.py      naming the people in view
  track_vectors.py    each track's face and appearance samples
  model_limits.py     the match limit of each vector model
arm/                  what the arms know and how they answer, with no ROS
  poses.py            the named poses of config/arm_poses.toml
  state.py            the pose each arm is in, and whether Walkie may drive
  pick.py             the settings of config/pick.toml, and pick_object's geometry
  place.py            place_object's geometry: free spots, stand-off and hand poses, and
                      what stands on each top
  answers.py          the wording RosArms, FakeRobot and the atomics share
  results.py          the records the commander client returns
ros/                  one ROS 2 backend per capability
  base.py             RosBase, behind ctx.base
  speech.py           RosSpeech, behind ctx.speech
  vision.py           RosVision, behind ctx.vision with --vision
  person_crops.py     PersonCropClient: RosVision's pictures of people, for describe_people
  arms.py             RosArms, behind ctx.arms
  commander.py        CommanderClient, for bimanual_commander
  people_memory.py    RosPeopleMemory, on walkie-database's people services
  object_memory.py    RosObjectMemory, on walkie-database's object services
  display.py          RosDisplay, the pick's markers for Foxglove
  policy.py           the forbidden endpoints, and rclpy failures as StepError
  operator_topics.py  RosBridge: the operator's topics to and from the Runner
sim/                  stand-in ROS nodes, the oracle and the simulation's check
evals/                offline evaluations, never imported by the agent
  mahoraga/           the gym: python -m walkie_agent.evals.mahoraga
    experiment_arms.py  the gym's prompt and its arms
```

## Where do I...

**Switch the LLM?** In `config.toml`, `[vendor]`'s `complex_model` names the vendor, and
that vendor's table, such as `[openai]`, names the model and its `base_url`. No code
changes. A new vendor goes in `_chat_model` in `chat_models.py`. The gym ignores
`config.toml` and takes `--model`.

**Add a tool?** Write a ctx-first function in `tools/atomic/<family>.py`, and export it
from the catalogue, `tools/atomic/__init__.py`. Add it to a list in `tools/sets.py`, and
its usage rule to `_TOOL_RULES` in `prompts.py`. If a successful call reaches the
person, add its name to `SPEAKING_TOOLS` in `runtime/middleware.py`.

**Find the system prompt?** `prompts.py`. The gym's prompt is `PROMPT` in
`evals/mahoraga/experiment_arms.py`.

**Find the ROS code?** `ros/` has one backend per capability, `sim/` the stand-in nodes,
`main.py` the node and the signals, and `voice.py` the voice processes. The core never
loads any of it: contract C2 in `pyproject.toml` and `tests/test_ros_free.py` check that.

**Switch the face or re-identification model?** That spans three repositories.
walkie-vision's provider makes the vectors, walkie-database needs a migration that adds
the model's vector table, and here `people_memory/model_limits.py` needs a row keyed by
the vector model's name. A model without a row never names anyone.

**Ignore the gym?** Yes, unless you're running it. `evals/mahoraga/` is the offline gym
that measures script writing on `FakeRobot`. Contract C1 stops the agent from importing
it.

**Find the agent loop, the queue and stop?** In `runtime/`: `agent.py` builds the agent,
`middleware.py` guards it, and `runner.py` queues tasks and stops them.

**Find what Walkie remembers?** It isn't in one folder. See
[the memory table](#where-does-walkie-remember-things).

## Where does each ctx field come from?

`ctx` is the only way a tool reaches the robot. Each field is a Protocol in
`capabilities/protocols.py`, and `assemble` in `main.py` picks the class behind it. Without
its flag, a field gets a stand-in from `capabilities/unavailable.py` that answers
`UNAVAILABLE`. In tests, `FakeRobot` fills most of them.

| Field | The real one | Needs | Used by the tools in `tools/atomic/` |
| ----- | ------------ | ----- | ------------------------------------ |
| `ctx.base` | `RosBase`, `ros/base.py` | | `navigation.py`, `grasp.py`, `place.py`, `arm_moves.py` |
| `ctx.speech` | `RosSpeech`, `ros/speech.py` | | `speech.py` |
| `ctx.vision` | `RosVision`, `ros/vision.py` | `--vision` | `perception.py`, `navigation.py` for `face_person` |
| `ctx.arms` | `RosArms`, `ros/arms.py` | `--arms` | `arms.py`, `grasp.py`, `place.py`, `arm_moves.py`, `held.py`. Also `manipulation.py`, which works only on `FakeRobot` |
| `ctx.facts` | `SystemFacts`, `capabilities/facts.py` | `[team]` in `config.toml` | `facts.py` |
| `ctx.memory` | `TrackMemory`, `people_memory/track_memory.py` | `--vision`, and `--people-memory mock` or `ros` | `memory.py`, for people |
| `ctx.object_memory` | `RosObjectMemory`, `ros/object_memory.py` | `--vision` and `--object-memory` | `memory.py`, for objects, `navigation.py`, `grasp.py`, `place.py`, `held.py` |
| `ctx.web` | `TavilySearch`, `capabilities/web_search.py` | `--web-search` | `web.py` |
| `ctx.describer` | `VisionDescriber`, `capabilities/describe.py` | `--vision` | `perception.py` |
| `ctx.display` | `RosDisplay`, `ros/display.py` | `--arms` | `grasp.py`, `place.py`, `arm_moves.py`. The stand-in, `NoDisplay`, draws nothing |

## Where does Walkie remember things?

Five things remember, each in its own place and for its own time.

| What | Where | How long it lasts |
| ---- | ----- | ----------------- |
| People, their names and facts | `people_memory/`, behind `ctx.memory`. With `--people-memory mock` they stay in this process. With `ros`, `ros/people_memory.py` keeps them in walkie-database | Until `/walkie/reset`. With `ros` and `--resume-people-session`, also across a restart of the agent |
| Objects and where they were seen | walkie-database, behind `ctx.object_memory` with `--object-memory`. This repository holds only the client, `ros/object_memory.py` | The agent's reset doesn't clear them |
| The chat, and the todo list in it | LangGraph's `InMemorySaver`, made in `runtime/agent.py` | Until `/walkie/reset`, or until the process ends |
| Older chat, as a summary | `runtime/compaction.py` replaces old messages between tasks with one message that starts with `[summary]` | As long as the chat |
| Functions saved by `run_script` | `scripting/shelf.py` writes files in `tools/temporary/` and `tools/bundled/`, or in the folder `WALKIE_TOOLS_HOME` names | On disk, until someone deletes them |

What Walkie sees right now is not a memory. `ros/vision.py` keeps only the newest array
from walkie-vision, and replaces it when the next one comes. `perception/` keeps nothing:
it holds the rules for reading those arrays.

## The files

The first group imports no ROS, and most of the tests for it need no ROS either.

| File | What's in it | Tests |
| ---- | ------------- | ----- |
| `src/walkie_agent/errors.py` | `StepError` and its codes | `tests/test_errors.py` |
| `src/walkie_agent/capabilities/` | The verb protocols on `ctx`, their `Unavailable*` stand-ins such as `UnavailableVision`, the guards, the cancel token, `SystemFacts`, `VisionDescriber`, `TavilySearch`, `FakeRobot` | `tests/test_capabilities.py`, `tests/test_facts.py`, `tests/test_describe.py`, `tests/test_web_search.py`, `tests/test_fake_robot.py`, `tests/test_ros_vision.py`, `tests/test_ros_base.py` |
| `src/walkie_agent/tools/atomic/` | The tools, as plain functions | `tests/test_atomics.py`, `tests/test_arm_atomics.py`, `tests/test_object_memory_atomics.py`, `tests/test_pick_object.py`, `tests/test_place_object.py`, `tests/test_facts.py`, `tests/test_tool_sets.py` |
| `src/walkie_agent/tools/sets.py` | The four tool sets, and which atomics each run binds | `tests/test_tool_sets.py`, `tests/test_main.py` |
| `src/walkie_agent/arm/` | The named arm poses and the robot model they are checked against, what the arms are known to be in, and the wording and the drive check every arm backend shares, and the geometry of the pick and the place | `tests/test_arm_poses.py`, `tests/test_arm_answers.py`, `tests/test_fake_arms.py`, `tests/test_pick_geometry.py`, `tests/test_place_geometry.py` |
| `src/walkie_agent/tools/adapter.py` | Turns an atomic into a LangChain tool or a plain callable | `tests/test_adapter.py` |
| `src/walkie_agent/runtime/todos.py` | The list, the rules, the ledger and `WalkieTodos` | `tests/test_runtime_todos.py` |
| `src/walkie_agent/runtime/middleware.py` | The smaller middlewares | `tests/test_runtime.py` |
| `src/walkie_agent/runtime/agent.py` | `build_agent`, and the middleware order | `tests/test_runtime.py` |
| `src/walkie_agent/runtime/runner.py` | The queue, stop, reset and shutdown | `tests/test_runtime_runner.py` |
| `src/walkie_agent/runtime/compaction.py` | The summary of a long chat, made between tasks | `tests/test_compaction.py` |
| `src/walkie_agent/runtime/task_templates.py` | Templates and `/walkie/task` messages | `tests/test_task_templates.py` |
| `src/walkie_agent/config.py` | Reads `config.toml`, and the agent's run limit and deadline from it | `tests/test_config.py` |
| `src/walkie_agent/chat_models.py` | Builds the model and the optional fallback from `config.toml` | `tests/test_chat_models.py` |
| `src/walkie_agent/prompts.py` | The system prompts: a rule for each bound tool, the places and `robot.md`, and `build_agent`'s default | `tests/test_prompts.py`, `tests/test_main.py`, `tests/test_runtime.py` |
| `src/walkie_agent/locations.py` | The places file, with its name rules | `tests/test_locations.py` |
| `src/walkie_agent/perception/gestures.py` | Gesture and posture names from COCO keypoints | `tests/test_perception_gestures.py` |
| `src/walkie_agent/perception/object_words.py` | The category of each object label, and how a `find_objects` query matches one | `tests/test_object_words.py` |
| `src/walkie_agent/people_memory/` | Who is who: `TrackMemory` behind `ctx.memory`, the people store, identity matching, recognition, each track's vectors and each vector model's match limit | `tests/test_track_memory.py`, `tests/test_people_memory_store.py`, `tests/test_identity.py`, `tests/test_recognition.py`, `tests/test_track_vectors.py` |
| `src/walkie_agent/sim/scene.py`, `scene_file.py`, `projection.py` | The simulation's people and objects, their TOML file, and how the head camera sees them | `tests/test_projection.py`, `tests/test_scene_file.py` |

The second group is where ROS comes in. Most of these tests use fake ROS objects.
`tests/test_ros_integration.py` runs the assembled agent on real rclpy and RAI's real
connector, against a fake robot on a private domain. None of them is the robot's own graph.

| File | What's in it | Tests |
| ---- | ------------- | ----- |
| `src/walkie_agent/ros/base.py` | `RosBase`: goals, TF, cancels and their limits | `tests/test_ros_base.py` |
| `src/walkie_agent/ros/commander.py`, `arms.py` | `CommanderClient`, for `bimanual_commander`'s actions and services, and `RosArms`, the `ctx.arms` built on it | `tests/test_commander.py`, `tests/test_ros_arms.py` |
| `src/walkie_agent/ros/speech.py` | `RosSpeech`, which publishes on `/to_human` | `tests/test_ros_speech.py` |
| `src/walkie_agent/ros/vision.py`, `person_crops.py` | `RosVision`, which reads walkie-vision's people, objects and object pictures with `--vision`, and `PersonCropClient`, which asks it for pictures of people | `tests/test_ros_vision.py`, `tests/test_ros_person_crops.py` |
| `src/walkie_agent/ros/people_memory.py`, `object_memory.py` | The clients of walkie-database's people and object services | `tests/test_ros_people_memory.py`, `tests/test_ros_object_memory.py` |
| `src/walkie_agent/ros/display.py` | `RosDisplay`, which draws a pick's plan for Foxglove | `tests/test_ros_display.py` |
| `src/walkie_agent/perception/people_words.py` | The pose and gesture phrases `find_people` gives, from the gesture rules' names | `tests/test_ros_vision.py` |
| `src/walkie_agent/perception/geometry.py` | The map-frame yaw of a pixel's ray, the torso and ankle pixels a person's bearing comes from, the person's distance where the ankles' rays meet the floor, an object's middle from its depth points, and a point's distance and bearing from the base | `tests/test_perception_geometry.py`, `tests/test_ros_vision.py` |
| `src/walkie_agent/ros/operator_topics.py` | `RosBridge`, for the operator's topics | `tests/test_ros_bridge.py` |
| `src/walkie_agent/ros/policy.py` | `FORBIDDEN_NAMES`, and the check on every endpoint | `tests/test_ros_base.py`, `tests/test_commander.py` |
| `src/walkie_agent/main.py` | Assembly, flags, signals, exit codes | `tests/test_main.py` |
| `src/walkie_agent/voice.py`, `half_duplex.py` | The voice processes, on RAI | `tests/test_voice.py`, `tests/test_half_duplex.py` |
| `src/walkie_agent/sim/fake_walkie.py` | A fake robot as a ROS node | `tests/test_ros_integration.py` |
| `src/walkie_agent/sim/oracle_perception.py`, `oracle_scene.py` | The oracle that publishes walkie-vision's arrays from a scene, and its runner | `tests/test_oracle_perception.py`, `tests/test_scene_file.py` |
| `src/walkie_agent/sim/sim_check.py`, `scripts/chula-sim.sh` | The Chula simulation on a private graph, and the check of what its graph provides | `tests/test_sim_check.py`, `tests/test_chula_sim_script.py` |

## A reading order

1. **`capabilities/ctx.py`, then `protocols.py`.** `Ctx` fits on one screen. The verbs in
   `protocols.py` are the contract. Note what's missing: there's no velocity verb.
2. **`tools/atomic/navigation.py`.** See how thin a tool is. The docstring is what the LLM reads.
3. **`runtime/agent.py`.** Read the docstring of `build_middleware`. It explains the order.
4. **`runtime/middleware.py`.** Each class guards one failure, and the docstring names it.
5. **`runtime/todos.py`.** Start at `_Draft`, then `WalkieTodos`. Keep
   [The Rules](todo-rules.md) open.
6. **`runtime/runner.py`.** Read `stop` and `_next`, then the comment on the lock.
7. **`ros/base.py`.** Read it last. The complexity is in the waiting and the cancel paths.
   Its limits are in [The Agent](../architecture/agent.md#limits-of-the-navigation-verbs).

## Checking a rai-core upgrade

Walkie no longer copies RAI's private agent loop, so an upgrade has less to break. It still
touches RAI in a few places. The pin is exact, and this block fails when the installed
version moves:

```pycon
>>> from importlib.metadata import version
>>> version("rai-core")
'2.12.1'

```

This reads the installed package's metadata, so it doesn't import RAI. `rai_s2s` comes from
RAI's Git tag `2.12.2`, because a git install of 2.12.1 fails. `pixi.toml` explains why.

To upgrade, change the pin, run `pixi install`, then walk this table and run `pixi run test`.

| Walkie code | What it uses from RAI | What to check |
| ----------- | ---------------------- | -------------- |
| `main.py` | `ROS2Connector(node_name, use_sim_time)`, `.node` and `.shutdown()` | The connector still owns and spins the node |
| `ros/base.py` | `connector.get_transform` | The signature, and what it raises on a stale or missing transform |
| `ros/operator_topics.py`, `ros/speech.py` | `rai_interfaces/msg/HRIMessage` | The fields `text`, `images`, `audios`, `communication_id` and `seq_end` |
| `voice.py` | `AgentRunner`, `BaseAgent`, `ROS2Context` | These are the only uses of RAI's agent host |
| `half_duplex.py` | Private methods of `TextToSpeechAgent` and `SpeechRecognitionAgent` | `_setup_ros2_connector`, `_on_command_message`, `_speaker_callback`, `_on_new_sample` |

`half_duplex.py` is the riskiest row, since those are private. `tests/test_half_duplex.py`
tests it without audio hardware, so a pass doesn't prove the speaker behaves.

## Not built yet

These parts are proposed but not built.

- **Putting down an object held from above.** `place_object` puts down only what the hand
  holds from the side. It refuses an object picked from above, such as an apple.
- **Following a person.** `face_person` turns the robot once. Nothing follows.
- **Measures of a live object.** Nothing measures one, so `object_info` gives null
  measures.
- **Places of a new room.** `config/locations.toml` ships empty. The operator measures the
  places and writes them on the robot, in `config/locations.lab.toml`, which isn't in git.
- **A fallback model.** The code can load one. Nobody has selected one, and `run_limit` and
  `deadline_s` are provisional ([ADR-0062](../architecture/decisions/0062-bounded-model-calls.md)).
- **Tool filtering, levels and taint.** The agent binds one fixed set at startup
  ([ADR-0067](../architecture/decisions/0067-static-tool-sets.md)). `MAX_BOUND_TOOLS = 20`
  only logs a warning. See [Self-Evolving Agent](../architecture/self-evolving-agent.md#the-host-graph-and-interrupts).
- **A typed task action.** `/walkie/task` takes JSON in a string. A typed `RunTask` action
  waits until something needs it.
- **The HRI template.** It isn't in `config/task_templates.toml`, because it needs proposed
  atomics such as `find_seats` ([HRI Task](../architecture/hri.md#the-template)).

What is built has run on the robot only a little.
[What has been tested](../architecture/agent.md#what-has-been-tested) has the evidence.

## Exercises

Run each test with `pixi run pytest -k <name>` from the repository root. Undo each change
with `git restore`.

1. **The ledger:** `-k completion_waits_until_the_failed_tool_succeeds`. Predict what the
   list answers if the retry succeeds with a different tool. Check your answer with `attempt`
   from [The Rules](todo-rules.md).
2. **The gate:** `-k gate_sends_the_llm_back_at_most_twice_per_task`. Set `MAX_GATES = 1` in
   `runtime/todos.py` and rerun it. The first failing assert shows one gate message instead
   of two.
3. **The order:** `-k the_whole_middleware_list_is_pinned`. Then read
   `test_control_with_the_limit_first_gate_calls_overrun_it`, which runs the wrong order on
   purpose. What goes wrong, and why does the right order prevent it?
4. **A question:** `-k wait_for_person_ends_the_run_and_the_answer_resumes_the_item`. Predict
   t1's marker in the next reminder, `[?]` or `[>]`, before you read the asserts. Which line
   of `WalkieTodos` decides it?
5. **A stop:** `-k stop_during_an_llm_call_runs_none_of_the_tools_it_returns`. Why does the
   model's reply still enter the history? Then run `-k other_utterances_are_not_stops`, and
   find out why "Walkie, stop" doesn't stop a task.
6. **A template:** `-k a_task_message_with_a_template`. Read `parse_task_message` and predict
   what a message with both `todos` and `template` does. Check with
   `-k a_malformed_task_message_raises`.
7. **The serial order:** `-k calls_of_one_message_run_one_at_a_time_in_order`. Then read the
   control that follows it, `test_control_without_max_concurrency_calls_overlap`. It's why
   you rerun this file on any dependency update.

Previous: [Watching Progress](watching-progress.md)
