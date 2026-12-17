from __future__ import annotations

import time

import pytest

from command_bus.bus import CommandPublisher, CommandSubscriber


class TestCommandBus:
    """Test command bus."""

    @pytest.fixture
    def bus(self):
        """Return a connected publisher and subscriber."""
        subscriber = CommandSubscriber(addr=("127.0.0.1", 0), timeout=0.2)
        publisher = CommandPublisher("test", addr=subscriber.sock.getsockname())
        yield publisher, subscriber
        publisher.sock.close()
        subscriber.sock.close()

    def test_no_command(self, bus):
        """Test subscriber without a command."""
        _, subscriber = bus
        cmd = subscriber.get()

        assert cmd.source == "none", "Source should be none"
        assert (cmd.vx, cmd.vy, cmd.yaw_rate) == (0, 0, 0), "Command should be zero"

    def test_newest_command(self, bus):
        """Test that the newest command is used."""
        publisher, subscriber = bus
        publisher.send(0.1, 0.0, 0.0)
        publisher.send(0.3, -0.1, 0.5)
        cmd = subscriber.get()

        assert cmd.source == "test", "Source should be test"
        assert (cmd.vx, cmd.vy, cmd.yaw_rate) == (0.3, -0.1, 0.5), (
            "Should be the newest command"
        )

    def test_stale_command(self, bus):
        """Test command timeout."""
        publisher, subscriber = bus
        publisher.send(0.3, 0.0, 0.0)
        assert subscriber.get().vx == 0.3, "vx should be 0.3"

        time.sleep(0.3)
        cmd = subscriber.get()
        assert cmd.source == "none", "Source should be none after timeout"
        assert cmd.vx == 0, "vx should be 0 after timeout"

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), "fast", None])
    def test_invalid_value(self, bus, value):
        """Test invalid velocities."""
        publisher, subscriber = bus
        publisher.send(value, 0.0, 0.0)

        assert subscriber.get().source == "none", f"{value} should be dropped"

    def test_invalid_message(self, bus):
        """Test invalid messages."""
        publisher, subscriber = bus
        for message in [b"not json", b'{"speed": 1.0}', b"[]"]:
            publisher.sock.sendto(message, publisher.addr)

        assert subscriber.get().source == "none", "Invalid messages should be dropped"
