from __future__ import annotations

import time

import numpy as np
import pytest

from command_bus.frames import SEND_SIZE, FramePublisher, FrameSubscriber


class TestFrames:
    """Test camera frame stream."""

    @pytest.fixture
    def stream(self):
        """Return a connected publisher and subscriber."""
        subscriber = FrameSubscriber(addr=("127.0.0.1", 0))
        publisher = FramePublisher(addr=subscriber.sock.getsockname())
        yield publisher, subscriber
        publisher.sock.close()
        subscriber.sock.close()

    def test_no_frame(self, stream):
        """Test subscriber without a frame."""
        _, subscriber = stream
        assert subscriber.latest() is None, "Frame should be None"

    def test_newest_frame(self, stream):
        """Test that the newest frame is used."""
        publisher, subscriber = stream
        for brightness in [0, 200]:
            publisher.send(np.full((1080, 1920, 3), brightness, dtype=np.uint8))
        stamp, image = subscriber.latest()

        assert image.size == SEND_SIZE, f"Size should be {SEND_SIZE}"
        assert abs(np.asarray(image).mean() - 200) < 5, "Should be the newest frame"
        assert abs(time.time() - stamp) < 1, "Stamp should be the current time"
        assert subscriber.latest() is None, "Queue should be empty"
