from __future__ import annotations

import struct

from remote import BUTTONS, Remote


def make_message(*pressed, lx=0.0, rx=0.0, ry=0.0, ly=0.0):
    """Return a remote message."""
    buttons = sum(1 << BUTTONS.index(button) for button in pressed)
    return struct.pack("<2xH5f16x", buttons, lx, rx, ry, 0.0, ly)


class TestRemote:
    """Test remote parsing."""

    def test_sticks(self):
        """Test stick values."""
        remote = Remote()
        remote.update(make_message(lx=0.25, rx=-0.5, ry=0.75, ly=1.0))

        assert (remote.lx, remote.rx) == (0.25, -0.5), "Wrong lx or rx"
        assert (remote.ry, remote.ly) == (0.75, 1.0), "Wrong ry or ly"

    def test_emergency_combo(self):
        """Test the L2+B combo."""
        remote = Remote()
        remote.update(make_message("B"))
        assert not remote.combo("L2", "B"), "B should not trigger without L2"

        remote.update(make_message("L2"))
        remote.update(make_message("L2", "B"))
        assert remote.combo("L2", "B"), "L2+B should trigger"

        remote.update(make_message("L2", "B"))
        assert not remote.combo("L2", "B"), "L2+B should only trigger once"
