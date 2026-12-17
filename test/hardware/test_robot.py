from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image
from unitree_sdk2py.go2.video.video_client import VideoClient

pytestmark = pytest.mark.robot


class TestRobot:
    """Test robot state and front camera."""

    def test_lowstate_rate(self, lowstate):
        """Test lowstate rate."""
        rate = lowstate.measure_rate()
        assert rate > 400, f"Rate should be 500 Hz, got {rate:.0f}"

    def test_battery(self, lowstate):
        """Test battery level."""
        soc = lowstate.wait().bms_state.soc
        assert soc > 20, f"Battery is at {soc}%"

    def test_imu(self, lowstate):
        """Test IMU values."""
        imu = lowstate.wait().imu_state
        acc = np.linalg.norm(imu.accelerometer)

        assert 9 < acc < 10.6, f"Acceleration should be 9.8, got {acc:.2f}"
        assert np.isclose(np.linalg.norm(imu.quaternion), 1, atol=0.01), (
            "Quaternion should be normalized"
        )

    def test_joints(self, lowstate):
        """Test joint positions and temperatures."""
        for i, motor in enumerate(lowstate.wait().motor_state[:12]):
            assert np.isfinite(motor.q) and abs(motor.q) < 4, f"Joint {i} at {motor.q}"
            assert 0 < motor.temperature < 70, f"Joint {i} at {motor.temperature}C"

    def test_sport_mode(self, sport_mode, sportstate):
        """Test sport mode state rate."""
        if not sport_mode:
            pytest.skip("sport mode is off")
        rate = sportstate.measure_rate()
        assert rate > 100, f"Rate should be 300 Hz, got {rate:.0f}"

    def test_front_camera(self, robot):
        """Test front camera image."""
        video = VideoClient()
        video.SetTimeout(3.0)
        video.Init()
        code, data = video.GetImageSample()
        assert code == 0, f"GetImageSample failed with code {code}"

        image = Image.open(io.BytesIO(bytes(data)))
        assert image.size == (1920, 1080), (
            f"Size should be (1920, 1080), got {image.size}"
        )
        assert np.asarray(image).std() > 5, "Image should not be blank"
