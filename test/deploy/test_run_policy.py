from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import run_policy
from policy import Go2Policy
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowState_

from command_bus.bus import VelocityCommand

POLICY_DIR = Path(__file__).parents[2] / "deploy" / "example_policies"


class DummyKeyboard:
    """Dummy keyboard for testing."""

    def __init__(self):
        self.keys = []

    def pop(self):
        keys, self.keys = self.keys, []
        return keys


class DummySubscriber:
    """Dummy command subscriber for testing."""

    def __init__(self, **cmd):
        self.cmd = VelocityCommand(source="test", **cmd)

    def get(self):
        return self.cmd


class TestController:
    """Test run_policy.py controller."""

    @pytest.fixture
    def controller(self, monkeypatch):
        """Return a dry run controller."""
        monkeypatch.setattr(run_policy, "KeyboardInput", DummyKeyboard)
        lowstate = run_policy.LowStateBuffer()
        msg = unitree_go_msg_dds__LowState_()
        msg.imu_state.quaternion = [1.0, 0.0, 0.0, 0.0]
        lowstate.handler(msg)

        return run_policy.Controller(
            Go2Policy(POLICY_DIR / "go2_velocity.npz"),
            lowstate,
            dry_run=True,
            cmd_scale=0.3,
            stand_time=1e-6,
            sit_time=1e-6,
        )

    def press(self, controller, key):
        """Press a key and run one step."""
        controller.keyboard.keys = [key]
        controller.lowstate.t = time.time()
        controller.step()

    def start_policy(self, controller):
        """Start the policy."""
        self.press(controller, "s")
        self.press(controller, "p")
        assert controller.state == "POLICY", "State should be POLICY"

    def test_dry_run(self, controller):
        """Test that a dry run does not publish."""
        assert controller.publisher is None, "Publisher should be None"

    def test_transitions(self, controller):
        """Test state transitions."""
        assert controller.state == "PASSIVE", "Initial state should be PASSIVE"

        self.press(controller, "p")
        assert controller.state == "PASSIVE", "Policy should not start from PASSIVE"

        self.start_policy(controller)
        self.press(controller, "l")
        assert controller.state == "SIT", "State should be SIT"

    def test_unfinished_stand_up(self, controller):
        """Test that the policy waits for the stand-up."""
        controller.stand_time = 10.0
        self.press(controller, "s")
        self.press(controller, "p")

        assert controller.state == "STAND", "State should be STAND"

    def test_emergency_stop(self, controller):
        """Test damp key."""
        self.start_policy(controller)
        self.press(controller, "d")

        assert controller.state == "PASSIVE", "State should be PASSIVE"

    def test_lost_connection(self, controller):
        """Test lowstate timeout."""
        self.start_policy(controller)
        controller.lowstate.t -= 2 * run_policy.LOWSTATE_TIMEOUT
        controller.step()

        assert controller.state == "PASSIVE", "State should be PASSIVE"

    def test_tilt(self, controller):
        """Test tilt limit."""
        self.start_policy(controller)
        roll = run_policy.TILT_LIMIT + 0.1
        quat = [np.cos(roll / 2), np.sin(roll / 2), 0.0, 0.0]
        controller.lowstate.msg.imu_state.quaternion = quat
        controller.lowstate.t = time.time()
        controller.step()

        assert controller.state == "PASSIVE", "State should be PASSIVE"

    def test_bus_limits(self, controller):
        """Test limits for bus commands."""
        controller.subscriber = DummySubscriber(vx=5.0, vy=-5.0, yaw_rate=5.0)
        cmd = controller.command()

        assert controller.cmd_from == "test", "Command should come from the bus"
        assert np.all(np.abs(cmd) <= controller.bus_max), "Command should be clipped"

    def test_sticks_override_bus(self, controller):
        """Test that the sticks override the bus."""
        controller.subscriber = DummySubscriber(vx=0.3)
        controller.remote.ly = -1.0
        cmd = controller.command()

        assert controller.cmd_from == "sticks", "Sticks should override the bus"
        assert cmd[0] < 0, "vx should be negative"

    def test_joint_limits(self, controller):
        """Test joint limits."""
        for target, limit in [(10, run_policy.Q_MAX), (-10, run_policy.Q_MIN)]:
            controller.write(np.full(12, target), np.zeros(12), np.zeros(12))
            q = [motor.q for motor in controller.low_cmd.motor_cmd[:12]]
            assert np.allclose(q, limit), "Target should be clipped"
