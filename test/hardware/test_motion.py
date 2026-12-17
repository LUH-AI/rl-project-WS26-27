from __future__ import annotations

import sys
import time

import numpy as np
import pytest
from unitree_sdk2py.go2.sport.sport_client import SportClient

pytestmark = pytest.mark.motion

COMMAND_HZ = 20
MAX_DISTANCE = 0.8  # m


@pytest.fixture(scope="module")
def sport(robot, lowstate, sportstate, sport_mode):
    """Return the sport client after a confirmation."""
    assert sport_mode, "Sport mode should be on"
    assert lowstate.wait().bms_state.soc > 20, "Battery is low"
    height = sportstate.wait().body_height
    assert height > 0.25, f"Robot should stand, height is {height:.2f} m"

    # Ask before moving
    assert sys.stdin.isatty(), "Run make check-motion in a terminal"
    answer = input("\nThe robot will move. 1.5 m clear, remote in hand? [yes] ")
    if answer.strip().lower() != "yes":
        pytest.skip("not confirmed")

    client = SportClient()
    client.SetTimeout(5.0)
    client.Init()
    yield client
    client.StopMove()


class TestMotion:
    """Test direct velocity commands."""

    def get_pose(self, sportstate):
        """Return x, y and yaw."""
        state = sportstate.msg
        return np.array([*state.position[:2], state.imu_state.rpy[2]])

    def move(self, sport, sportstate, vx=0.0, wz=0.0, duration=1.5):
        """Send a command and return the movement (forward, left, yaw)."""
        start = self.get_pose(sportstate)
        try:
            for _ in range(int(duration * COMMAND_HZ)):
                sport.Move(vx, 0.0, wz)
                time.sleep(1 / COMMAND_HZ)
                distance = np.linalg.norm(self.get_pose(sportstate)[:2] - start[:2])
                assert distance < MAX_DISTANCE, f"Robot moved {distance:.2f} m"
        finally:
            sport.StopMove()
        time.sleep(1.0)

        # Movement in the start frame
        dx, dy, dyaw = self.get_pose(sportstate) - start
        cos, sin = np.cos(start[2]), np.sin(start[2])
        dyaw = (dyaw + np.pi) % (2 * np.pi) - np.pi
        return cos * dx + sin * dy, -sin * dx + cos * dy, dyaw

    def test_stand_still(self, sport, sportstate):
        """Test zero command."""
        forward, left, yaw = self.move(sport, sportstate)
        assert np.hypot(forward, left) < 0.1, "Robot should not walk"
        assert abs(yaw) < 0.15, "Robot should not turn"

    @pytest.mark.parametrize("wz", [0.6, -0.6])
    def test_turn(self, sport, sportstate, wz):
        """Test turning left and right."""
        _, _, yaw = self.move(sport, sportstate, wz=wz)
        assert yaw * np.sign(wz) > 0.3, f"Yaw changed by {yaw:.2f}"

    @pytest.mark.parametrize("vx", [0.35, -0.35])
    def test_walk(self, sport, sportstate, vx):
        """Test walking forward and back."""
        forward, _, _ = self.move(sport, sportstate, vx=vx)
        assert forward * np.sign(vx) > 0.15, f"Robot moved {forward:.2f} m"

    def test_stop(self, sport, sportstate):
        """Test that the robot stops."""
        speed = np.linalg.norm(sportstate.msg.velocity[:2])
        assert speed < 0.05, f"Speed is {speed:.2f} m/s"
