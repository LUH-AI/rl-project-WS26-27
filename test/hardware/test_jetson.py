from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.jetson

RS_CHECK = Path(__file__).parents[2] / "deploy" / "jetson" / "rs_check.cpp"
RS_DIR = "/opt/ros/noetic"
REALSENSE_USB_ID = "8086:0b3a"  # D435i


@pytest.fixture(scope="session")
def run(request):
    """Run a command on the Jetson."""
    host = request.config.getoption("jetson_host")

    def _run(command, stdin=None, timeout=20):
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, command],
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        assert result.returncode == 0, f"{command} failed: {result.stderr}"
        return result.stdout.strip()

    return _run


class TestJetson:
    """Test Jetson setup."""

    def test_login(self, run):
        """Test SSH login."""
        assert run("uname -m") == "aarch64", "Architecture should be aarch64"

    def test_gpu_driver(self, run):
        """Test JetPack and CUDA."""
        assert "R35" in run("head -1 /etc/nv_tegra_release"), (
            "JetPack version should be 5"
        )
        run("test -d /usr/local/cuda")

    def test_disk_space(self, run):
        """Test free disk space."""
        free = int(run("df --output=avail -BG / | tail -1").strip("G "))
        assert free > 20, f"Only {free} GB free"

    def test_robot_connection(self, run):
        """Test connection to the robot."""
        run("ping -c 1 -W 1 192.168.123.161")

    def test_clock(self, run):
        """Test system clock."""
        offset = abs(int(run("date +%s")) - time.time())
        if offset > 60:
            pytest.xfail(f"clock is off by {offset / 86400:.0f} days")


class TestDepthCamera:
    """Test RealSense on the Jetson."""

    @pytest.fixture(scope="class")
    def report(self, run):
        """Build and run rs_check on the Jetson."""
        usb = run("lsusb")
        assert REALSENSE_USB_ID in usb, "RealSense not found"

        build = (
            "mkdir -p ~/.cache/rs_check && cd ~/.cache/rs_check && cat > rs_check.cpp"
            f" && g++ -std=c++11 -O2 rs_check.cpp -o rs_check -I{RS_DIR}/include"
            f" -L{RS_DIR}/lib/aarch64-linux-gnu -lrealsense2"
            f" -Wl,-rpath,{RS_DIR}/lib/aarch64-linux-gnu"
        )
        run(build, stdin=RS_CHECK.read_text(), timeout=120)
        return json.loads(run("~/.cache/rs_check/rs_check", timeout=60))

    def test_usb_speed(self, report):
        """Test USB speed."""
        assert report["usb"].startswith("3"), f"USB should be 3.x, got {report['usb']}"

    def test_stream(self, report):
        """Test frame rate."""
        assert report["fps"] > 27, f"FPS should be 30, got {report['fps']:.1f}"
        assert report["dropped"] <= 2, f"{report['dropped']} frames dropped"

    def test_images(self, report):
        """Test color and depth images."""
        assert report["depth_valid"] > 0.5, (
            f"Only {report['depth_valid']:.0%} valid depth pixels"
        )
        assert report["color_mean"] > 5, "Color image should not be black"

    def test_calibration(self, report):
        """Test depth calibration."""
        assert report["health"] is not None, "Health check failed"
        assert abs(report["health"]) < 0.25, (
            f"Health should be below 0.25, got {report['health']:.2f}"
        )
        assert report["table_unchanged"], "Calibration should not change"
