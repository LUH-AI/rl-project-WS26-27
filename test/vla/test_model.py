from __future__ import annotations

import time

import numpy as np
import pytest
from PIL import Image

pytestmark = pytest.mark.vla

VLA_HZ = 3


class TestOmniVLAEdge:
    """Test OmniVLA-edge model."""

    @pytest.fixture(scope="class")
    def model(self):
        """Load the model."""
        # Only installed in vla/.venv
        import torch

        assert torch.cuda.is_available(), "OmniVLA needs a CUDA GPU"
        from vla.omnivla_edge import OmniVLAEdge

        return OmniVLAEdge("go to the door", torch.device("cuda:0"))

    @pytest.fixture
    def frame(self):
        """Return a dummy camera frame."""
        image = np.full((224, 224, 3), 200, dtype=np.uint8)
        image[120:] = 90
        return Image.fromarray(image)

    def test_predict(self, model, frame):
        """Test predicted waypoints."""
        model.reset()
        waypoints = model.predict(frame)

        assert waypoints.shape == (8, 4), "Waypoints should have shape (8, 4)"
        assert np.isfinite(waypoints).all(), "Waypoints should be finite"
        assert np.abs(waypoints[:, :2]).max() < 5, "Waypoints should be within 5 m"
        assert np.allclose(np.linalg.norm(waypoints[:, 2:], axis=1), 1, atol=0.01), (
            "Cos and sin should be normalized"
        )

    def test_prompt(self, model, frame):
        """Test changing the prompt."""
        waypoints = []
        for prompt in ["go to the door", "go to the red box"]:
            model.set_prompt(prompt)
            model.reset()
            waypoints.append(model.predict(frame))

        assert not np.allclose(*waypoints, atol=1e-4), "Waypoints should change"

    def test_speed(self, model, frame):
        """Test inference time."""
        model.predict(frame)  # warm up
        start = time.time()
        for _ in range(10):
            model.predict(frame)
        step = (time.time() - start) / 10

        assert step < 1 / VLA_HZ, f"One step takes {step * 1e3:.0f} ms"
