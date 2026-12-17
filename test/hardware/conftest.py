from __future__ import annotations

import time

import pytest
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
    MotionSwitcherClient,
)
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_, SportModeState_


class Topic:
    """Latest message of a robot topic."""

    def __init__(self, name, msg_type):
        self.name = name
        self.msg = None
        self.count = 0
        self.subscriber = ChannelSubscriber(name, msg_type)
        self.subscriber.Init(self.update, 10)

    def update(self, msg):
        self.msg = msg
        self.count += 1

    def wait(self, timeout=3.0):
        """Wait for the first message."""
        end = time.time() + timeout
        while self.msg is None and time.time() < end:
            time.sleep(0.05)
        assert self.msg is not None, f"No message from {self.name}"
        return self.msg

    def measure_rate(self, duration=1.0):
        """Return messages per second."""
        self.wait()
        count, start = self.count, time.time()
        time.sleep(duration)
        return (self.count - count) / (time.time() - start)


@pytest.fixture(scope="session")
def robot(request):
    """Connect to the robot."""
    ChannelFactoryInitialize(0, request.config.getoption("iface"))


@pytest.fixture(scope="session")
def lowstate(robot):
    return Topic("rt/lowstate", LowState_)


@pytest.fixture(scope="session")
def sportstate(robot):
    return Topic("rt/sportmodestate", SportModeState_)


@pytest.fixture(scope="session")
def sport_mode(robot):
    """Return the active sport mode, empty if off."""
    client = MotionSwitcherClient()
    client.SetTimeout(5.0)
    client.Init()
    code, result = client.CheckMode()
    assert code == 0, f"CheckMode failed with code {code}"
    return result["name"]
