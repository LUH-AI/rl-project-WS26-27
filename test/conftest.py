from __future__ import annotations

import os

import pytest

HARDWARE_MARKERS = ["robot", "jetson", "vla", "chain", "motion"]


def pytest_addoption(parser):
    """Add a flag for each group of hardware tests."""
    parser.addoption("--robot", action="store_true", help="test the robot")
    parser.addoption("--jetson", action="store_true", help="test the Jetson")
    parser.addoption("--vla", action="store_true", help="test the VLA")
    parser.addoption("--chain", action="store_true", help="test robot and VLA together")
    parser.addoption("--motion", action="store_true", help="move the robot")
    parser.addoption(
        "--iface",
        default=os.environ.get("GO2_IFACE"),
        help="network interface connected to the robot (default: $GO2_IFACE)",
    )
    parser.addoption("--jetson-host", default="unitree@192.168.123.18")


def pytest_configure(config):
    """Check that the robot interface is set."""
    needs_robot = any(config.getoption(flag) for flag in ["robot", "chain", "motion"])
    if needs_robot and not config.getoption("iface"):
        raise pytest.UsageError("GO2_IFACE is not set, see step 0 in the README")


def pytest_collection_modifyitems(config, items):
    """Skip hardware tests without their flag."""
    for item in items:
        for marker in HARDWARE_MARKERS:
            if item.get_closest_marker(marker) and not config.getoption(marker):
                item.add_marker(pytest.mark.skip(reason=f"needs --{marker}"))
