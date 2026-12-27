"""Rules that read walkie-vision's detections. No ROS.

The modules here take plain arrays, such as a person's keypoints, so the
capabilities, the atomics and the simulation's oracle share one reading of
them, and the tests run without a ROS installation: geometry.py holds the
geometry, gestures.py the pose and gesture rules, people_words.py the pose and
gesture phrases find_people gives, and object_words.py the label categories
find_objects matches. This package also names walkie-vision's output topics and its
picture service.

Who is who, the people memory behind ctx.memory, is in walkie_agent.people_memory.
"""

# walkie-vision's output topics (walkie-vision docs/architecture/vision.md). The
# simulation's oracle publishes on them too, so a consumer cannot tell the two apart.
PEOPLE_TOPIC = "/walkie_vision/people"
OBJECTS_TOPIC = "/walkie_vision/objects"
# walkie-vision's service for the picture of one tracked person. The oracle has none.
PERSON_CROP_SERVICE = "/walkie_vision/get_person_crop"
