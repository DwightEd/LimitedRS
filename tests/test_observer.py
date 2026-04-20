"""Unit tests for the Halo Observer."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
from src.halo.observer import Observer
from src.utils.entropy import (
    shannon_entropy,
    compute_attention_entropy_single_layer,
    compute_mean_attention_entropy,
)


class TestShannonEntropy:
    """Test Shannon entropy computation."""

    def test_uniform_distribution(self):
        """Uniform distribution should have maximum entropy."""
        n = 100
        probs = torch.ones(n) / n
        h = shannon_entropy(probs, dim=-1)
        expected = torch.log(torch.tensor(float(n)))
        assert torch.allclose(h, expected, atol=1e-5)

    def test_deterministic_distribution(self):
        """One-hot distribution should have zero entropy."""
        probs = torch.zeros(10)
        probs[3] = 1.0
        h = shannon_entropy(probs, dim=-1)
        assert h.item() < 1e-5

    def test_binary_distribution(self):
        """Test binary entropy H(0.5, 0.5) = ln(2)."""
        probs = torch.tensor([0.5, 0.5])
        h = shannon_entropy(probs, dim=-1)
        assert abs(h.item() - torch.log(torch.tensor(2.0)).item()) < 1e-5

    def test_batch_entropy(self):
        """Test entropy computation on batched input."""
        probs = torch.tensor([
            [0.5, 0.5],
            [1.0, 0.0],
            [0.25, 0.75],
        ])
        h = shannon_entropy(probs, dim=-1)
        assert h.shape == (3,)
        assert h[0] > h[2] > h[1]  # uniform > skewed > deterministic


class TestAttentionEntropy:
    """Test attention-level entropy computation."""

    def test_single_layer_uniform(self):
        """Uniform attention should have maximum entropy."""
        seq_len = 10
        n_heads = 4
        attn = torch.ones(n_heads, seq_len, seq_len) / seq_len
        h = compute_attention_entropy_single_layer(attn, token_index=-1)
        assert h.shape == (n_heads,)
        expected = torch.log(torch.tensor(float(seq_len)))
        for i in range(n_heads):
            assert abs(h[i].item() - expected.item()) < 1e-4

    def test_single_layer_focused(self):
        """Focused attention (one-hot) should have near-zero entropy."""
        seq_len = 10
        n_heads = 4
        attn = torch.zeros(n_heads, seq_len, seq_len)
        attn[:, :, 0] = 1.0  # All heads attend to position 0
        h = compute_attention_entropy_single_layer(attn, token_index=-1)
        for i in range(n_heads):
            assert h[i].item() < 1e-4

    def test_4d_input(self):
        """Test with batch dimension [batch, heads, seq, seq]."""
        batch = 2
        n_heads = 4
        seq_len = 8
        attn = torch.ones(batch, n_heads, seq_len, seq_len) / seq_len
        h = compute_attention_entropy_single_layer(attn, token_index=-1)
        assert h.shape == (batch, n_heads)


class TestMeanAttentionEntropy:
    """Test mean entropy across layers and heads."""

    def test_uniform_all_layers(self):
        """Uniform attention across all layers."""
        n_layers = 3
        n_heads = 4
        seq_len = 10
        attentions = tuple(
            torch.ones(1, n_heads, seq_len, seq_len) / seq_len
            for _ in range(n_layers)
        )
        h_bar = compute_mean_attention_entropy(attentions)
        expected = torch.log(torch.tensor(float(seq_len))).item()
        assert abs(h_bar - expected) < 1e-4

    def test_mixed_layers(self):
        """Mixed attention: first layer focused, second uniform."""
        seq_len = 10
        n_heads = 2

        # Focused layer
        focused = torch.zeros(1, n_heads, seq_len, seq_len)
        focused[:, :, :, 0] = 1.0

        # Uniform layer
        uniform = torch.ones(1, n_heads, seq_len, seq_len) / seq_len

        attentions = (focused, uniform)
        h_bar = compute_mean_attention_entropy(attentions)

        # Mean should be between 0 and max entropy
        max_h = torch.log(torch.tensor(float(seq_len))).item()
        assert 0 < h_bar < max_h

    def test_empty_attentions(self):
        """Empty attention list should return 0."""
        h_bar = compute_mean_attention_entropy([])
        assert h_bar == 0.0


class TestObserver:
    """Test the Halo Observer."""

    def test_drift_rate_stable(self):
        """Low entropy should produce negative drift (stable regime)."""
        observer = Observer(alpha=0.85, beta=-2.5)
        # H_bar = 1.0 -> lambda = -2.5 + 0.85 * 1.0 = -1.65
        drift = observer.estimate_drift(1.0)
        assert drift < 0

    def test_drift_rate_unstable(self):
        """High entropy should produce positive drift (unstable regime)."""
        observer = Observer(alpha=0.85, beta=-2.5)
        # H_bar = 4.0 -> lambda = -2.5 + 0.85 * 4.0 = 0.9
        drift = observer.estimate_drift(4.0)
        assert drift > 0

    def test_stability_threshold(self):
        """Check the edge-of-chaos entropy threshold."""
        observer = Observer(alpha=0.85, beta=-2.5)
        threshold = observer.get_stability_threshold()
        # -beta / alpha = 2.5 / 0.85 ≈ 2.94
        assert abs(threshold - 2.94) < 0.01

    def test_history_tracking(self):
        """Observer should track entropy and drift history."""
        observer = Observer(alpha=0.85, beta=-2.5)
        observer.estimate_drift(1.0)
        observer.estimate_drift(2.0)
        observer.estimate_drift(3.0)
        assert len(observer.get_drift_history()) == 3

    def test_observe_none_attentions(self):
        """None attention weights should return 0 entropy."""
        observer = Observer()
        h_bar = observer.observe(None)
        assert h_bar == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
