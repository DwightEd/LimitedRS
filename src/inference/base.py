"""Abstract inference backend interface.

Defines the contract that all inference backends must implement.
The Halo engine interacts with models exclusively through this interface.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple, List

import torch


class InferenceBackend(ABC):
    """Abstract base class for inference backends.

    Two implementations:
    - HFBackend: HuggingFace transformers with attention extraction (for Halo)
    - VLLMBackend: vLLM for fast baseline inference (no attention)
    """

    @abstractmethod
    def generate_step(
        self,
        prompt: str,
        max_new_tokens: int = 64,
    ) -> Tuple[str, Optional[Tuple[torch.Tensor, ...]], int]:
        """Generate a single reasoning step and return attention weights.

        This is the core method used by the Halo MPC loop. It generates a chunk
        of tokens and returns the attention weights for entropy computation.

        Args:
            prompt: The current context (question + reasoning so far).
            max_new_tokens: Maximum tokens to generate in this step.

        Returns:
            Tuple of:
            - generated_text: The newly generated text.
            - attentions: Tuple of attention tensors (one per layer), or None.
                Each tensor has shape [batch, n_heads, seq_len, seq_len].
            - num_tokens: Number of tokens generated.
        """
        pass

    @abstractmethod
    def generate_full(
        self,
        prompt: str,
        max_new_tokens: int = 4096,
    ) -> Tuple[str, int]:
        """Generate a complete response without attention extraction.

        Used by baselines (CoT, CoT-SC, etc.) that don't need attention weights.

        Args:
            prompt: The input prompt.
            max_new_tokens: Maximum tokens to generate.

        Returns:
            Tuple of (generated_text, num_tokens).
        """
        pass

    @abstractmethod
    def generate_with_messages(
        self,
        messages: List[dict],
        max_new_tokens: int = 4096,
    ) -> Tuple[str, int]:
        """Generate from a chat message list (for compression/reinit prompts).

        Args:
            messages: List of {"role": ..., "content": ...} dicts.
            max_new_tokens: Maximum tokens to generate.

        Returns:
            Tuple of (generated_text, num_tokens).
        """
        pass

    @abstractmethod
    def get_model_info(self) -> dict:
        """Return model metadata (name, num_layers, num_heads, etc.)."""
        pass
