"""Halo Observer: Real-time Uncertainty Estimation (Section 3.1).

The Observer estimates the instantaneous drift rate lambda_hat_t via
mean attention entropy H_bar. High entropy implies attentional dispersion,
which increases the Noise Mixing Rate and facilitates error propagation.

Core equation (Eq. 8):
    lambda_hat_t = beta + alpha * H_bar_t

where H_bar_t = (1 / (L * H)) * sum_l sum_h H(A_t^{l,h})
"""

import logging
from typing import List, Optional, Tuple

import torch

from src.utils.entropy import (
    compute_mean_attention_entropy,
    compute_layerwise_entropy,
)

logger = logging.getLogger(__name__)


class Observer:
    """Halo Observer for real-time instability estimation.

    Computes mean attention entropy across all layers and heads,
    then maps it to an instantaneous drift rate via a calibrated
    linear proxy (Proposition 3.1).

    The entropy metric is computed solely from attention logits
    available during the forward pass, inducing negligible overhead (< 1%).

    Attributes:
        alpha: Chaos Gain - sensitivity of Jacobian spectrum to attention
            dispersion. Higher alpha makes the model more reactive to
            uncertainty spikes. (Paper default: 0.85)
        beta: Intrinsic Restorative Force - baseline contraction rate when
            attention is perfectly focused (H -> 0). Negative beta implies
            the model naturally suppresses noise in the absence of ambiguity.
            (Paper default: -2.5)
    """

    def __init__(self, alpha: float = 0.85, beta: float = -2.5):
        self.alpha = alpha
        self.beta = beta
        # History of entropy and drift values for analysis
        self._entropy_history: List[float] = []
        self._drift_history: List[float] = []

    def observe(
        self,
        attention_weights: Optional[Tuple[torch.Tensor, ...]],
        token_index: int = -1,
    ) -> float:
        """Compute mean attention entropy H_bar_t (Eq. 8 denominator).

        Args:
            attention_weights: Tuple of attention tensors, one per layer.
                Each tensor has shape [batch, n_heads, seq_len, seq_len].
                If None, returns 0.0 (safe default for stable regime).
            token_index: Which token position to compute entropy for.
                Default -1 (last generated token).

        Returns:
            H_bar_t: Mean entropy across all layers and heads.
        """
        if attention_weights is None:
            logger.warning("No attention weights provided, returning H_bar=0.0")
            return 0.0

        h_bar = compute_mean_attention_entropy(
            attention_weights, token_index=token_index
        )
        self._entropy_history.append(h_bar)
        return h_bar

    def estimate_drift(self, h_bar: float) -> float:
        """Estimate instantaneous drift rate (Eq. 8).

        lambda_hat_t = beta + alpha * H_bar_t

        Physical interpretation:
        - lambda_hat < 0: Stable regime (error contraction)
        - lambda_hat > 0: Unstable regime (error expansion)
        - lambda_hat = 0: Edge of chaos (H_bar = -beta/alpha ≈ 2.94)

        Args:
            h_bar: Mean attention entropy from observe().

        Returns:
            lambda_hat_t: Instantaneous drift rate.
        """
        lambda_hat = self.beta + self.alpha * h_bar
        self._drift_history.append(lambda_hat)
        return lambda_hat

    def observe_and_estimate(
        self,
        attention_weights: Optional[Tuple[torch.Tensor, ...]],
        token_index: int = -1,
    ) -> Tuple[float, float]:
        """Combined observe + estimate (convenience method).

        Returns:
            Tuple of (H_bar_t, lambda_hat_t).
        """
        h_bar = self.observe(attention_weights, token_index=token_index)
        lambda_hat = self.estimate_drift(h_bar)
        return h_bar, lambda_hat

    def get_entropy_history(self) -> List[float]:
        """Return the history of H_bar values for analysis."""
        return self._entropy_history.copy()

    def get_drift_history(self) -> List[float]:
        """Return the history of lambda_hat values for analysis."""
        return self._drift_history.copy()

    def get_stability_threshold(self) -> float:
        """Return the entropy value at which the system transitions to instability.

        This is where lambda_hat = 0, i.e., H_bar = -beta / alpha.
        """
        return -self.beta / self.alpha

    def reset_history(self) -> None:
        """Clear observation history."""
        self._entropy_history.clear()
        self._drift_history.clear()
