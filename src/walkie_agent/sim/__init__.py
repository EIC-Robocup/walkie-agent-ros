"""Stand-in ROS nodes, so the real agent can run without the robot or in a simulation.

These are processes on a ROS graph: a fake robot, a fake arm commander, and an oracle
that publishes what walkie-vision would see in a scene file. For a fake inside the
agent's own process, as the tests and the gym use, see FakeRobot in
walkie_agent.capabilities.fake. For offline scored runs, see walkie_agent.evals.
"""
