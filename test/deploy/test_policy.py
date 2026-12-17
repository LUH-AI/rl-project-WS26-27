from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from policy import Go2Policy, quat_rotate_inverse

POLICY_DIR = Path(__file__).parents[2] / "deploy" / "example_policies"


@pytest.mark.parametrize("name", ["go2_velocity.npz", "go2_crawl.npz"])
class TestGo2Policy:
    """Test example policies."""

    def get_state(self, policy):
        """Return the state of a standing robot."""
        return {
            "ang_vel_b": np.zeros(3, dtype=np.float32),
            "projected_gravity_b": np.array([0, 0, -1], dtype=np.float32),
            "joint_pos": policy.default_joint_pos.copy(),
            "joint_vel": np.zeros(12, dtype=np.float32),
        }

    def test_step(self, name):
        """Test a policy step."""
        policy = Go2Policy(POLICY_DIR / name)
        obs, action, target = policy.step(self.get_state(policy), np.zeros(3))

        # Check shapes
        assert obs.shape == (45,), "Obs should have shape (45,)"
        assert action.shape == (12,), "Action should have shape (12,)"
        assert target.shape == (12,), "Target should have shape (12,)"

        # Check values
        assert np.isfinite(action).all(), "Actions should be finite"
        assert np.array_equal(policy.last_action, action), (
            "Last action should be updated"
        )
        assert np.all(target >= policy.action_clip[:, 0]), (
            "Target should be above the lower limit"
        )
        assert np.all(target <= policy.action_clip[:, 1]), (
            "Target should be below the upper limit"
        )

    def test_joint_order(self, name):
        """Test conversion to SDK joint order."""
        policy = Go2Policy(POLICY_DIR / name)
        joints = np.arange(12)

        assert sorted(policy.joint_ids_map) == list(joints), "Joints should be unique"
        assert np.array_equal(
            policy.to_sdk_order(joints)[policy.joint_ids_map], joints
        ), "Joint order should match"


def test_quat_rotate_inverse():
    """Test gravity direction for a 90 degree roll."""
    quat = np.array([np.sqrt(0.5), np.sqrt(0.5), 0, 0])
    gravity = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))

    assert np.allclose(gravity, [0, -1, 0], atol=1e-6), "Gravity should be [0, -1, 0]"
