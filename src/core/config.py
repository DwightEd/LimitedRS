"""Configuration dataclasses for the Halo framework.

Defines all configuration models used across the project:
model loading, inference parameters, Halo hyperparameters, and benchmarks.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Literal


@dataclass
class ModelConfig:
    """Configuration for model loading."""
    name: str = "meta-llama/Llama-3.1-8B-Instruct"
    short_name: Optional[str] = None
    dtype: str = "bfloat16"
    device_map: str = "auto"
    trust_remote_code: bool = True
    # Must be "eager" for attention weight extraction (flash attention doesn't return weights)
    attn_implementation: str = "eager"
    # Quantization: None, "4bit", "8bit"
    quantization: Optional[str] = None
    # Max context window length
    max_context_length: int = 4096


@dataclass
class InferenceConfig:
    """Configuration for text generation."""
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.05
    max_new_tokens: int = 4096
    # Number of tokens to generate per reasoning step before checking entropy
    step_chunk_size: int = 64
    # Whether to use step-by-step generation (required for Halo)
    step_by_step: bool = True


@dataclass
class HaloConfig:
    """Configuration for the Halo MPC framework (Algorithm 1).

    Default values from the paper (Appendix D.2, calibrated for LLaMA-3-70B):
    - alpha = 0.85: Chaos Gain (sensitivity of Jacobian spectrum to attention dispersion)
    - beta = -2.5: Intrinsic Restorative Force (baseline contraction rate)
    - psi = 5.0: Tolerance Threshold (maximum allowable accumulated uncertainty)
    """
    # Observer parameters (Eq. 8: lambda_hat = beta + alpha * H_bar)
    alpha: float = 0.85
    beta: float = -2.5
    # Controller threshold (Eq. 9: trigger reset when Omega_t >= psi)
    psi: float = 5.0
    # Actuator: max consecutive resets before oscillation termination
    max_resets: int = 3
    # Hard token budget for total generation
    hard_horizon: int = 4096
    # Completion markers indicating the model has finished reasoning
    completion_markers: List[str] = field(
        default_factory=lambda: ["\\boxed{", "The answer is", "####"]
    )
    # Whether to collect hidden states for visualization (memory intensive)
    collect_hidden_states: bool = False


@dataclass
class BenchmarkConfig:
    """Configuration for evaluation benchmarks."""
    name: str = "gsm8k"
    split: str = "test"
    max_samples: Optional[int] = None
    tier: Literal["within_capacity", "beyond_capacity"] = "within_capacity"


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    halo: HaloConfig = field(default_factory=HaloConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    seed: int = 42
    output_dir: str = "outputs"
    # Method to run: "halo", "cot", "cot_sc", "tot", "adacot", "cot_valve"
    method: str = "halo"
    # Resume from existing results (skip already-computed samples)
    resume: bool = True
