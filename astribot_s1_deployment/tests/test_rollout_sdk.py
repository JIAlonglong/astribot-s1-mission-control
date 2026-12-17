import numpy as np
import pytest

from jialong_pi05.dataset import SyntheticDataset, make_demo_manifest
from jialong_pi05.rollout import run_rollout
from jialong_pi05.sdk import AstribotSDK, PARTS, SimulatedRobot, SimulatedSDK
from jialong_pi05.training import TaskDeltaModel, train_stage


class FakeAstribot:
    def __init__(self):
        self.state = np.zeros(25, dtype=np.float64)
        self.control_owned = True
        self.commands = []
        self.restarts = 0
        self.stops = 0

    def get_control_rights_status(self):
        return self.control_owned

    def get_current_joints_position(self, names):
        assert names == [name for name, _ in PARTS]
        groups = []
        cursor = 0
        for _, width in PARTS:
            groups.append(self.state[cursor : cursor + width].tolist())
            cursor += width
        return groups

    def set_joints_position(self, names, groups, **kwargs):
        assert names == [name for name, _ in PARTS]
        self.commands.append((names, groups, kwargs))
        self.state = np.concatenate([np.asarray(group) for group in groups])

    def restart_robot(self):
        self.control_owned = True
        self.restarts += 1

    def stop_robot(self):
        self.stops += 1


class FakeAstribotInterface:
    def __init__(self):
        self.shutdowns = 0

    def shutdown(self):
        self.shutdowns += 1


def test_rollout_uses_sdk_calls_and_stops_after_success():
    sdk = SimulatedSDK(SimulatedRobot(response=1.0))
    goal = np.zeros(25)
    goal[18] = 0.02
    policy = lambda task, state, chunk: np.tile(goal, (32, 1))
    result = run_rollout(
        attempt_id="sdk-smoke",
        task="T1",
        seed=7,
        sdk=sdk,
        policy=policy,
        goal=goal,
        success_tolerance=0.001,
    )

    assert result.success
    assert result.command_count == 1
    assert sdk.command_count == 1
    assert sdk.stopped


def test_task_delta_policy_progresses_across_executed_chunks():
    model = TaskDeltaModel.empty(("T1",))
    model.deltas[0, 18] = 0.04
    sdk = SimulatedSDK(SimulatedRobot(response=1.0))

    result = run_rollout(
        attempt_id="chunk-progress",
        task="T1",
        seed=9,
        sdk=sdk,
        policy=model.policy(),
        goal_offset=model.delta_for("T1"),
        max_chunks=8,
        execute_steps=8,
        success_tolerance=0.01,
    )

    assert result.success
    assert result.records[-1].chunk > 0
    assert result.command_count == len(result.records)
    assert sdk.stopped


def test_trained_task_policy_succeeds_in_chunked_rollout():
    manifest = make_demo_manifest(tasks=("T1",), demos_per_task=2)
    dataset = SyntheticDataset.create(manifest, seed=12)
    training = train_stage(dataset, steps=300, seed=12, learning_rate=0.08)
    goal_offset = training.model.delta_for("T1")
    sdk = SimulatedSDK(SimulatedRobot(response=1.0))

    result = run_rollout(
        attempt_id="trained-chunk-progress",
        task="T1",
        seed=12,
        sdk=sdk,
        policy=training.model.policy(),
        goal_offset=goal_offset,
        max_chunks=8,
        execute_steps=8,
        success_tolerance=0.012,
    )

    assert np.isclose(goal_offset[18], 0.04, atol=0.002)
    assert np.max(np.abs(np.delete(goal_offset, 18))) < 0.012
    assert result.success
    assert sdk.stopped


def test_astribot_adapter_maps_flat_joint25_to_vendor_sdk_groups(monkeypatch):
    monkeypatch.setenv("ROS_MASTER_URI", "http://127.0.0.1:11327")
    fake = FakeAstribot()
    sdk = AstribotSDK("/unused", robot_factory=lambda: fake)
    sdk.initialize()
    command = np.arange(25, dtype=np.float64)
    sdk.set_joints_position(
        command,
        control_way="direct",
        use_wbc=False,
        add_default_torso=False,
        dt=1 / 30,
    )

    assert np.array_equal(sdk.get_current_joints_position(), command)
    assert sdk.command_count == 1
    assert fake.commands[0][2] == {
        "control_way": "direct",
        "use_wbc": False,
        "add_default_torso": False,
    }


def test_astribot_adapter_refuses_non_loopback_master(monkeypatch):
    monkeypatch.setenv("ROS_MASTER_URI", "http://192.168.0.10:11311")
    sdk = AstribotSDK("/unused", robot_factory=FakeAstribot)

    with pytest.raises(RuntimeError, match="loopback-only"):
        sdk.initialize()


def test_astribot_adapter_closes_interface_before_ros_master(monkeypatch):
    monkeypatch.setenv("ROS_MASTER_URI", "http://127.0.0.1:11327")
    fake = FakeAstribot()
    fake.astribot_interface = FakeAstribotInterface()
    sdk = AstribotSDK("/unused", robot_factory=lambda: fake)
    sdk.initialize()

    sdk.close()

    assert fake.stops == 1
    assert fake.astribot_interface.shutdowns == 1
    assert sdk.robot is None
