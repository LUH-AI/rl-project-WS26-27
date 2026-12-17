from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.chain

ROOT = Path(__file__).parents[2]
VLA_PYTHON = ROOT / "vla" / ".venv" / "bin" / "python"
MAX_V, MAX_W = 0.3, 0.3


class TestChain:
    """Test camera, VLA and bridge in a dry run."""

    def wait_for(self, text, process, log, timeout):
        """Wait for a text in the log."""
        end = time.time() + timeout
        while text not in log.read_text():
            assert process.poll() is None, f"Process stopped:\n{log.read_text()}"
            assert time.time() < end, f"No '{text}' after {timeout} s"
            time.sleep(0.2)

    @pytest.fixture(scope="class")
    def commands(self, request, tmp_path_factory):
        """Run VLA and bridge and return the logged commands."""
        iface = request.config.getoption("iface")
        assert VLA_PYTHON.exists(), "Run make install-vla first"

        tmp_path = tmp_path_factory.mktemp("chain")
        vla_log, bridge_log = tmp_path / "vla.txt", tmp_path / "bridge.txt"
        vla_cmd = [VLA_PYTHON, "-u", "-m", "vla", "--prompt", "go to the door"]
        vla_cmd += ["--max-v", str(MAX_V), "--max-w", str(MAX_W)]
        bridge_cmd = [sys.executable, "-u", "-m", "deploy.vla_bridge"]
        bridge_cmd += ["--iface", iface, "--duration", "12", "--log", tmp_path]

        processes = []
        try:
            for cmd, log in [(vla_cmd, vla_log), (bridge_cmd, bridge_log)]:
                with open(log, "w") as f:
                    process = subprocess.Popen(
                        cmd,
                        cwd=ROOT,
                        stdin=subprocess.DEVNULL,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                    )
                processes.append(process)
                # Wait for the model
                if cmd is vla_cmd:
                    self.wait_for("Type a new prompt", process, log, timeout=90)
            vla, bridge = processes

            # Kill the VLA during the run
            self.wait_for("vx=", vla, vla_log, timeout=10)
            time.sleep(5)
            vla.kill()
            assert bridge.wait(timeout=30) == 0, bridge_log.read_text()
        finally:
            for process in processes:
                process.kill()
                process.wait()

        log = next(tmp_path.glob("*/commands.jsonl"))
        return [json.loads(line) for line in log.read_text().splitlines()]

    def test_dry_run(self, commands):
        """Test that nothing is sent to the robot."""
        assert not any(cmd["sent"] for cmd in commands), (
            "Dry run should not send commands"
        )

    def test_vla_commands(self, commands):
        """Test VLA commands."""
        active = [i for i, cmd in enumerate(commands) if cmd["source"] == "vla"]
        assert len(active) > 60, f"Only {len(active)} VLA commands"
        assert active[-1] - active[0] == len(active) - 1, (
            "VLA commands should have no gaps"
        )

    def test_limits(self, commands):
        """Test speed limits."""
        for cmd in commands:
            assert 0 <= cmd["vx"] <= MAX_V, f"vx is {cmd['vx']}"
            assert abs(cmd["wz"]) <= MAX_W, f"wz is {cmd['wz']}"

    def test_killed_vla(self, commands):
        """Test commands after the VLA is killed."""
        last = commands[-1]
        assert last["source"] == "none", "Source should be none"
        assert (last["vx"], last["wz"]) == (0, 0), "Command should be zero"
