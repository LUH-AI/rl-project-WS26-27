from __future__ import annotations

import numpy as np
import pytest

from vla.node import waypoint_to_velocity

MAX_V, MAX_W = 0.3, 0.5


class TestWaypointToVelocity:
    """Test waypoint conversion."""

    def test_straight(self):
        """Test waypoint straight ahead."""
        vx, wz = waypoint_to_velocity(np.array([0.05, 0, 1, 0]), MAX_V, MAX_W)
        assert np.isclose(vx, 0.15), "vx should be 0.15"
        assert wz == 0, "wz should be 0"

    @pytest.mark.parametrize("side", [1, -1])
    def test_turn_direction(self, side):
        """Test turn direction."""
        _, wz = waypoint_to_velocity(np.array([0.1, side * 0.05, 1, 0]), MAX_V, MAX_W)
        assert wz * side > 0, "Robot should turn towards the waypoint"

    def test_behind(self):
        """Test waypoint behind the robot."""
        vx, _ = waypoint_to_velocity(np.array([-0.5, 0.1, 1, 0]), MAX_V, MAX_W)
        assert vx == 0, "vx should be 0"

    def test_limits(self):
        """Test speed limits."""
        for x, y in [(5, 5), (5, -5), (0, 5), (5, 0.1)]:
            vx, wz = waypoint_to_velocity(np.array([x, y, 1, 0]), MAX_V, MAX_W)
            assert 0 <= vx <= MAX_V + 1e-6, f"vx is {vx} for ({x}, {y})"
            assert abs(wz) <= MAX_W + 1e-6, f"wz is {wz} for ({x}, {y})"
