"""Halo Actuator: State Reset via Trajectory Rectification (Section 3.3).

When the Controller's threshold is breached, the Actuator executes a
Trajectory Rectification — the core mechanism that physically extends
the effective reasoning length. It consists of two atomic operations:

1. Semantic Compression (The Projection Operator):
   Maps the noisy history S_{0:t} to a low-entropy anchor state s_bar_t.
   s_bar_t <- LLM(Prompt_compress ⊕ Decode(S_{0:t}))  (Eq. 10)

2. Contextual History Reset (The Dynamics Interrupt):
   Discards intermediate reasoning steps from the context window and
   re-initializes generation with the compressed summary + original question.
"""

import logging
from typing import Tuple

from src.inference.base import InferenceBackend
from src.prompts.templates import (
    format_compression_messages,
    format_reinit_as_text,
)

logger = logging.getLogger(__name__)


class Actuator:
    """Halo Actuator for trajectory rectification.

    Executes the two-step state reset:
    1. Semantic Compression: Extract verified progress from noisy trajectory
    2. History Reset: Construct new prompt with compressed context

    This is not merely text summarization — it is a dynamical intervention
    that forces the diffused reasoning state onto a compact, low-dimensional
    semantic subspace, effectively setting the error term delta_t to near zero.
    """

    def __init__(self, max_compression_tokens: int = 512):
        """Initialize the Actuator.

        Args:
            max_compression_tokens: Maximum tokens for the compression response.
        """
        self.max_compression_tokens = max_compression_tokens

    def compress_and_reset(
        self,
        question: str,
        trajectory_text: str,
        backend: InferenceBackend,
    ) -> Tuple[str, str]:
        """Execute trajectory rectification.

        Step 1 (Semantic Compression / Manifold Projection):
            Use the LLM to compress the noisy reasoning history into a
            verified, low-entropy anchor state.

        Step 2 (History Reset / Dynamics Interrupt):
            Construct a new prompt with the original question and compressed
            summary, discarding the noisy intermediate steps.

        Args:
            question: The original problem statement.
            trajectory_text: The full reasoning trajectory so far (noisy).
            backend: The inference backend for running the compression LLM call.

        Returns:
            Tuple of:
            - new_prompt: The re-initialized prompt for continued generation.
            - compressed_summary: The extracted verified progress.
        """
        # Step 1: Semantic Compression (Eq. 10)
        compressed_summary = self._semantic_compression(
            question, trajectory_text, backend
        )

        # Step 2: History Reset — construct new prompt
        new_prompt = format_reinit_as_text(
            original_question=question,
            compressed_summary=compressed_summary,
        )

        logger.info(
            f"Trajectory rectification complete. "
            f"Compressed {len(trajectory_text)} chars -> "
            f"{len(compressed_summary)} chars"
        )

        return new_prompt, compressed_summary

    def _semantic_compression(
        self,
        question: str,
        trajectory_text: str,
        backend: InferenceBackend,
    ) -> str:
        """Execute Semantic Compression (Appendix D.3.1).

        Sends the reasoning trajectory through the compression prompt
        to extract verified progress and discard noise/hallucinations.

        Args:
            question: Original problem.
            trajectory_text: Current noisy reasoning chain.
            backend: Inference backend.

        Returns:
            Compressed summary string.
        """
        messages = format_compression_messages(
            original_question=question,
            current_context=trajectory_text,
        )

        try:
            compressed, _ = backend.generate_with_messages(
                messages, max_new_tokens=self.max_compression_tokens
            )
        except Exception as e:
            logger.error(f"Compression failed: {e}. Using truncated trajectory.")
            # Fallback: take last portion of trajectory as summary
            compressed = trajectory_text[-500:]

        # Clean up the response — extract the "Verified State: ..." part if present
        if "Verified State:" in compressed:
            compressed = compressed.split("Verified State:")[-1].strip()

        return compressed
