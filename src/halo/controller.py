"""Halo Controller: Threshold-Based Regulation (Section 3.2).

The Controller treats reasoning stability as a regulated state variable.
It integrates the estimated drift rate to track the Accumulated Uncertainty
Score Omega_t, and triggers a trajectory reset when the threshold is breached.

Core equation (Eq. 9):
    Omega_t = sum_{k=1}^{t} lambda_hat_k

Control law:
    - Stable Regime (Omega_t < Psi): Continue standard autoregressive generation.
    - Critical Regime (Omega_t >= Psi): Trigger Trajectory Rectification.
"""

import logging
from typing import List

logger = logging.getLogger(__name__)


class Controller:
    """Halo Controller for budget-constrained reasoning optimization.

    Maintains the accumulated uncertainty score Omega_t and applies
    a simple switching logic to determine when to trigger a reset.

    Also implements oscillation detection: if the controller triggers
    too many consecutive resets without progress, it terminates to
    prevent infinite loops.

    Attributes:
        psi: Tolerance Threshold - the maximum capacity for uncertainty.
            Derived from the theoretical N* bound (Eq. 7).
            Paper default: 5.0 for LLaMA-3-70B.
        max_resets: Maximum consecutive resets before oscillation termination.
            Paper default: 3.
    """

    def __init__(self, psi: float = 5.0, max_resets: int = 3):
        self.psi = psi
        self.max_resets = max_resets
        self._omega: float = 0.0
        self._total_resets: int = 0
        self._consecutive_resets: int = 0
        self._steps_since_reset: int = 0
        self._omega_history: List[float] = []

    @property
    def omega(self) -> float:
        """Current accumulated uncertainty score Omega_t."""
        return self._omega

    @property
    def total_resets(self) -> int:
        """Total number of resets triggered so far."""
        return self._total_resets

    def step(self, lambda_hat: float) -> bool:
        """Process one step of the control loop.

        Updates Omega_t and checks if a reset should be triggered.

        Args:
            lambda_hat: Instantaneous drift rate from the Observer.

        Returns:
            True if a trajectory reset should be triggered (Critical Regime).
        """
        # Update accumulated uncertainty (Eq. 9)
        self._omega += lambda_hat
        self._steps_since_reset += 1
        self._omega_history.append(self._omega)

        # Check threshold
        if self._omega >= self.psi:
            return True
        return False

    def reset(self) -> None:
        """Reset the uncertainty accumulator after a trajectory rectification.

        Called by the Engine after the Actuator executes a state reset.
        Resets Omega_t to 0 (line 8 in Algorithm 1).
        """
        self._omega = 0.0
        self._total_resets += 1

        if self._steps_since_reset <= 1:
            # Reset triggered immediately after previous reset = no progress
            self._consecutive_resets += 1
        else:
            self._consecutive_resets = 1

        self._steps_since_reset = 0

        logger.info(
            f"Controller reset #{self._total_resets} "
            f"(consecutive: {self._consecutive_resets})"
        )

    def should_terminate(self) -> bool:
        """Check if oscillation termination should be triggered.

        Returns True if the controller has triggered max_resets consecutive
        resets without making progress (measured by steps between resets).
        """
        return self._consecutive_resets >= self.max_resets

    def get_omega_history(self) -> List[float]:
        """Return the history of Omega_t values for analysis."""
        return self._omega_history.copy()

    def full_reset(self) -> None:
        """Fully reset the controller state (for a new problem)."""
        self._omega = 0.0
        self._total_resets = 0
        self._consecutive_resets = 0
        self._steps_since_reset = 0
        self._omega_history.clear()
