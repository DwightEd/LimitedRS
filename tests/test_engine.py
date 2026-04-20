"""Unit tests for the Halo Engine (Algorithm 1)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
from unittest.mock import MagicMock, patch

from src.halo.engine import HaloEngine
from src.core.config import HaloConfig, InferenceConfig


class TestHaloEngine:
    """Test the MPC loop."""

    def _make_engine(self, psi=5.0, max_resets=3):
        """Create an engine with a mock backend."""
        mock_backend = MagicMock()
        halo_config = HaloConfig(psi=psi, max_resets=max_resets)
        inference_config = InferenceConfig(step_chunk_size=64)
        engine = HaloEngine(mock_backend, halo_config, inference_config)
        return engine, mock_backend

    def test_immediate_completion(self):
        """Model produces answer on first step."""
        engine, backend = self._make_engine()

        # Mock: generate returns text with boxed answer + low entropy attention
        seq_len = 10
        n_heads = 4
        n_layers = 2
        low_entropy_attn = tuple(
            torch.zeros(1, n_heads, seq_len, seq_len).scatter_(
                -1, torch.zeros(1, n_heads, seq_len, 1, dtype=torch.long), 1.0
            )
            for _ in range(n_layers)
        )

        backend.generate_step.return_value = (
            "The answer is \\boxed{42}.",
            low_entropy_attn,
            20,
        )

        trajectory = engine.solve("What is 6 * 7?")

        assert trajectory.final_answer == "42"
        assert trajectory.termination_reason == "completion"
        assert trajectory.num_resets == 0
        assert trajectory.num_steps == 1

    def test_answer_extraction_boxed(self):
        """Test \\boxed{} extraction."""
        engine, _ = self._make_engine()
        assert engine._extract_boxed("So \\boxed{42} is the answer") == "42"
        assert engine._extract_boxed("\\boxed{x^2 + 1}") == "x^2 + 1"
        assert engine._extract_boxed("\\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"

    def test_answer_extraction_gsm8k(self):
        """Test #### extraction."""
        engine, _ = self._make_engine()
        text = "Step 1: ... Step 2: ... #### 42"
        answer = engine._extract_answer_near_marker(text, "####")
        assert answer == "42"

    def test_hard_horizon(self):
        """Should terminate at hard horizon."""
        engine, backend = self._make_engine(psi=100.0)  # High psi = no resets
        engine.config.hard_horizon = 100

        # Each step generates 50 tokens with low entropy
        seq_len = 10
        n_heads = 2
        low_attn = tuple(
            torch.zeros(1, n_heads, seq_len, seq_len).scatter_(
                -1, torch.zeros(1, n_heads, seq_len, 1, dtype=torch.long), 1.0
            )
            for _ in range(2)
        )

        backend.generate_step.return_value = (
            "Thinking about this problem...",
            low_attn,
            50,
        )

        trajectory = engine.solve("What is 2+2?")

        assert trajectory.termination_reason == "hard_horizon"
        assert trajectory.total_tokens >= 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
