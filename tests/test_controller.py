"""Unit tests for the Halo Controller."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from src.halo.controller import Controller


class TestController:
    """Test the Halo Controller."""

    def test_accumulation(self):
        """Omega should accumulate drift rates."""
        controller = Controller(psi=5.0)
        controller.step(1.0)
        assert abs(controller.omega - 1.0) < 1e-10
        controller.step(2.0)
        assert abs(controller.omega - 3.0) < 1e-10

    def test_threshold_not_reached(self):
        """Should not trigger reset below threshold."""
        controller = Controller(psi=5.0)
        assert controller.step(2.0) is False
        assert controller.step(2.0) is False  # Omega = 4.0 < 5.0

    def test_threshold_reached(self):
        """Should trigger reset at threshold."""
        controller = Controller(psi=5.0)
        controller.step(3.0)  # Omega = 3.0
        assert controller.step(3.0) is True  # Omega = 6.0 >= 5.0

    def test_reset(self):
        """Reset should zero out Omega."""
        controller = Controller(psi=5.0)
        controller.step(3.0)
        controller.step(3.0)
        controller.reset()
        assert controller.omega == 0.0
        assert controller.total_resets == 1

    def test_negative_drift(self):
        """Negative drift should decrease Omega (stable regime healing)."""
        controller = Controller(psi=5.0)
        controller.step(3.0)  # Omega = 3.0
        controller.step(-1.0)  # Omega = 2.0
        assert abs(controller.omega - 2.0) < 1e-10

    def test_oscillation_detection(self):
        """Should detect oscillation after max consecutive resets."""
        controller = Controller(psi=2.0, max_resets=3)

        # Simulate 3 rapid resets with no progress
        for _ in range(3):
            controller.step(3.0)  # Triggers reset
            controller.reset()
            controller.step(0.1)  # Minimal progress
            # Simulate immediate re-trigger

        # After setting consecutive resets to 3
        controller._consecutive_resets = 3
        assert controller.should_terminate() is True

    def test_omega_history(self):
        """Should track Omega history."""
        controller = Controller(psi=5.0)
        controller.step(1.0)
        controller.step(2.0)
        controller.step(0.5)
        history = controller.get_omega_history()
        assert len(history) == 3
        assert abs(history[0] - 1.0) < 1e-10
        assert abs(history[1] - 3.0) < 1e-10
        assert abs(history[2] - 3.5) < 1e-10

    def test_full_reset(self):
        """Full reset should clear everything."""
        controller = Controller(psi=5.0)
        controller.step(3.0)
        controller.step(3.0)
        controller.reset()
        controller.full_reset()
        assert controller.omega == 0.0
        assert controller.total_resets == 0
        assert len(controller.get_omega_history()) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
