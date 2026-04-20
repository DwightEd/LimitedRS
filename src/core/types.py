"""Data types for the Halo framework.

Defines the core data structures for tracking reasoning trajectories,
evaluation results, and intermediate states.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

import torch


@dataclass
class ReasoningStep:
    """A single reasoning step in the trajectory.

    Corresponds to one iteration of the MPC loop (Algorithm 1).
    Each step generates a chunk of tokens and computes entropy metrics.
    """
    step_index: int
    text: str
    token_count: int
    # Observer metrics (Section 3.1)
    attention_entropy: float  # H_bar_t: mean entropy across all layers/heads
    drift_rate: float         # lambda_hat_t = beta + alpha * H_bar_t (Eq. 8)
    # Controller state (Section 3.2)
    cumulative_uncertainty: float  # Omega_t (Eq. 9)
    triggered_reset: bool          # Whether this step triggered a trajectory reset
    # Optional hidden state for t-SNE visualization (Figure 4a)
    hidden_state: Optional[torch.Tensor] = None


@dataclass
class ReasoningTrajectory:
    """Complete reasoning trajectory for a single problem.

    Records all steps, resets, and the final answer.
    """
    question: str
    steps: List[ReasoningStep] = field(default_factory=list)
    final_answer: Optional[str] = None
    total_tokens: int = 0
    num_resets: int = 0
    success: bool = False
    # Compressed anchors from each reset (for oscillation detection)
    compressed_anchors: List[str] = field(default_factory=list)
    # Termination reason
    termination_reason: str = ""  # "completion", "hard_horizon", "oscillation"

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    @property
    def reset_steps(self) -> List[int]:
        """Indices of steps where resets were triggered."""
        return [s.step_index for s in self.steps if s.triggered_reset]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for JSON export."""
        return {
            "question": self.question,
            "final_answer": self.final_answer,
            "total_tokens": self.total_tokens,
            "num_steps": self.num_steps,
            "num_resets": self.num_resets,
            "success": self.success,
            "termination_reason": self.termination_reason,
            "reset_steps": self.reset_steps,
            "steps": [
                {
                    "step_index": s.step_index,
                    "text": s.text,
                    "token_count": s.token_count,
                    "attention_entropy": s.attention_entropy,
                    "drift_rate": s.drift_rate,
                    "cumulative_uncertainty": s.cumulative_uncertainty,
                    "triggered_reset": s.triggered_reset,
                }
                for s in self.steps
            ],
        }


@dataclass
class EvalResult:
    """Evaluation result for a single sample."""
    sample_id: int
    question: str
    ground_truth: str
    predicted_answer: Optional[str]
    correct: bool
    total_tokens: int
    num_resets: int = 0
    trajectory: Optional[ReasoningTrajectory] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AggregateMetrics:
    """Aggregate metrics across a benchmark evaluation.

    Corresponds to Table 2 in the paper.
    """
    benchmark: str
    model: str
    method: str
    num_samples: int
    # Success Rate (SR): fraction correctly solved
    success_rate: float
    # Rectification Success Rate (RSR): among problems with resets, fraction correct
    rectification_success_rate: Optional[float] = None
    # Relative Token Overhead (RTO): total_tokens / baseline_cot_tokens
    relative_token_overhead: float = 1.0
    # Per-sample results for detailed analysis
    per_sample: List[EvalResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "model": self.model,
            "method": self.method,
            "num_samples": self.num_samples,
            "success_rate": self.success_rate,
            "rectification_success_rate": self.rectification_success_rate,
            "relative_token_overhead": self.relative_token_overhead,
        }
