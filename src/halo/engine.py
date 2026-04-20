"""Halo Engine: Horizon-Aware Logical Optimization (Algorithm 1).

The central MPC (Model Predictive Control) loop that orchestrates the
Observer, Controller, and Actuator to maintain stability in long-horizon
reasoning. Transforms reasoning from open-loop to closed-loop control.

Standard CoT (Open-Loop):
    Question -> LLM (autoregressive) -> Accumulating errors -> Collapse

Halo (Closed-Loop MPC):
    Question -> LLM -> Observer (entropy) -> Controller (threshold) ->
    Actuator (compress + reset) -> LLM continues from clean state
"""

import logging
from typing import Optional

from src.core.config import HaloConfig, InferenceConfig
from src.core.types import ReasoningStep, ReasoningTrajectory
from src.halo.observer import Observer
from src.halo.controller import Controller
from src.halo.actuator import Actuator
from src.inference.base import InferenceBackend
from src.prompts.templates import format_cot_prompt

logger = logging.getLogger(__name__)


class HaloEngine:
    """Halo: Horizon-Aware Logical Optimization engine.

    Implements Algorithm 1 from the paper. The engine runs a closed-loop
    MPC control scheme:

    1. Initialize context C_0 = [Q], Omega_0 = 0
    2. While not finished:
       a. Generate a reasoning step (chunk of tokens)
       b. Observer: compute mean attention entropy H_bar_t
       c. Observer: estimate drift rate lambda_hat_t = beta + alpha * H_bar_t
       d. Controller: update Omega_t += lambda_hat_t
       e. If Omega_t >= Psi (Critical Regime):
          - Actuator: semantic compression -> anchor state
          - Actuator: history reset -> new prompt
          - Controller: Omega_t <- 0
       f. Else (Safe Regime): append generated text to context
    3. Termination: completion marker, hard horizon, or oscillation
    """

    def __init__(
        self,
        backend: InferenceBackend,
        halo_config: HaloConfig,
        inference_config: InferenceConfig,
    ):
        self.backend = backend
        self.config = halo_config
        self.inference_config = inference_config

        # Initialize MPC components
        self.observer = Observer(
            alpha=halo_config.alpha,
            beta=halo_config.beta,
        )
        self.controller = Controller(
            psi=halo_config.psi,
            max_resets=halo_config.max_resets,
        )
        self.actuator = Actuator()

    def solve(self, question: str) -> ReasoningTrajectory:
        """Solve a problem using the Halo MPC framework.

        This is the main entry point. It runs Algorithm 1 on the given
        question and returns the full reasoning trajectory.

        Args:
            question: The problem to solve.

        Returns:
            ReasoningTrajectory with all steps, metrics, and final answer.
        """
        # Reset state for new problem
        self.observer.reset_history()
        self.controller.full_reset()

        # Initialize (Algorithm 1, line 1)
        context = format_cot_prompt(question)
        trajectory = ReasoningTrajectory(question=question)
        step_index = 0

        logger.info(f"Starting Halo reasoning for: {question[:100]}...")

        # Main MPC loop (Algorithm 1, line 2)
        while trajectory.total_tokens < self.config.hard_horizon:
            # Phase 1: Generate a reasoning step
            generated_text, attentions, num_tokens = self.backend.generate_step(
                prompt=context,
                max_new_tokens=self.inference_config.step_chunk_size,
            )

            if num_tokens == 0:
                logger.warning("No tokens generated, terminating")
                trajectory.termination_reason = "empty_generation"
                break

            # Phase 1 (cont): Observer - estimate instability (Eq. 8)
            h_bar, lambda_hat = self.observer.observe_and_estimate(attentions)

            # Phase 2: Controller - accumulate uncertainty (Eq. 9)
            should_reset = self.controller.step(lambda_hat)

            # Record step
            step = ReasoningStep(
                step_index=step_index,
                text=generated_text,
                token_count=num_tokens,
                attention_entropy=h_bar,
                drift_rate=lambda_hat,
                cumulative_uncertainty=self.controller.omega,
                triggered_reset=should_reset,
            )
            trajectory.steps.append(step)
            trajectory.total_tokens += num_tokens
            step_index += 1

            # Check for logical completion
            answer = self._check_completion(generated_text, context + generated_text)
            if answer is not None:
                trajectory.final_answer = answer
                trajectory.termination_reason = "completion"
                logger.info(f"Reasoning complete at step {step_index}: {answer}")
                break

            if should_reset:
                # Phase 3: Actuator - trajectory rectification
                logger.info(
                    f"Step {step_index}: Critical regime detected "
                    f"(Omega={self.controller.omega:.2f} >= Psi={self.config.psi}). "
                    f"Triggering reset."
                )

                # Execute compression + reset
                new_prompt, compressed = self.actuator.compress_and_reset(
                    question=question,
                    trajectory_text=context + generated_text,
                    backend=self.backend,
                )

                # Track compressed anchors for oscillation detection
                trajectory.compressed_anchors.append(compressed)
                trajectory.num_resets += 1

                # Reset controller state (Omega_t <- 0)
                self.controller.reset()

                # Check oscillation termination
                if self.controller.should_terminate():
                    trajectory.termination_reason = "oscillation"
                    logger.warning(
                        f"Oscillation detected after {self.controller.total_resets} "
                        f"consecutive resets. Terminating."
                    )
                    # Try to extract answer from last compressed anchor
                    trajectory.final_answer = self._try_extract_answer(compressed)
                    break

                # Update context to re-initialized prompt
                context = new_prompt
            else:
                # Safe regime: append generated text to context
                context = context + generated_text

        else:
            # Hard horizon reached
            trajectory.termination_reason = "hard_horizon"
            logger.info(
                f"Hard horizon reached ({self.config.hard_horizon} tokens). "
                f"Attempting answer extraction."
            )
            trajectory.final_answer = self._try_extract_answer(context)

        return trajectory

    def _check_completion(
        self, new_text: str, full_context: str
    ) -> Optional[str]:
        """Check if the model has produced a final answer.

        Looks for completion markers like \\boxed{}, "The answer is", "####".

        Args:
            new_text: The newly generated text chunk.
            full_context: The full context including new text.

        Returns:
            Extracted answer string, or None if not complete.
        """
        for marker in self.config.completion_markers:
            if marker in new_text:
                return self._extract_answer_near_marker(full_context, marker)
        return None

    def _extract_answer_near_marker(self, text: str, marker: str) -> str:
        """Extract the answer near a completion marker."""
        if marker == "\\boxed{":
            return self._extract_boxed(text)
        elif marker == "####":
            # GSM8K format: #### <answer>
            parts = text.split("####")
            if len(parts) > 1:
                return parts[-1].strip()
        elif marker == "The answer is":
            parts = text.split("The answer is")
            if len(parts) > 1:
                answer = parts[-1].strip().rstrip(".")
                return answer

        # Fallback: return text after the last marker
        idx = text.rfind(marker)
        if idx >= 0:
            return text[idx + len(marker):].strip()[:200]
        return text[-200:].strip()

    def _extract_boxed(self, text: str) -> str:
        """Extract content from \\boxed{...}."""
        idx = text.rfind("\\boxed{")
        if idx < 0:
            return ""

        # Find matching closing brace
        depth = 0
        start = idx + len("\\boxed{")
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    return text[start:i].strip()
                depth -= 1

        # No matching brace found, return what we have
        return text[start:].strip()

    def _try_extract_answer(self, text: str) -> Optional[str]:
        """Try to extract an answer from arbitrary text."""
        for marker in self.config.completion_markers:
            if marker in text:
                return self._extract_answer_near_marker(text, marker)
        # Last resort: return the last line
        lines = text.strip().split("\n")
        if lines:
            return lines[-1].strip()
        return None
