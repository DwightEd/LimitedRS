"""Shannon entropy computation for attention weight analysis.

Implements the core entropy calculations used by the Halo Observer (Section 3.1).
The mean attention entropy serves as a proxy for reasoning instability (Proposition 3.1).
"""

import torch
import torch.nn.functional as F
from typing import List, Optional, Tuple, Union
import logging

logger = logging.getLogger(__name__)


def shannon_entropy(probs: torch.Tensor, dim: int = -1, eps: float = 1e-10) -> torch.Tensor:
    """Compute Shannon entropy along a given dimension.

    H(p) = -sum(p * log(p))

    Args:
        probs: Probability distribution tensor (must sum to 1 along dim).
        dim: Dimension along which to compute entropy.
        eps: Small constant to avoid log(0).

    Returns:
        Entropy values with the specified dimension reduced.
    """
    # Clamp to avoid log(0)
    probs = probs.clamp(min=eps)
    return -(probs * probs.log()).sum(dim=dim)


def compute_attention_entropy_single_layer(
    attn_weights: torch.Tensor,
    token_index: int = -1,
) -> torch.Tensor:
    """Compute attention entropy for a single layer at a specific token position.

    Args:
        attn_weights: Attention weights of shape [batch, n_heads, seq_len, seq_len]
                      or [n_heads, seq_len, seq_len].
        token_index: Which token's attention row to use. Default -1 (last token).

    Returns:
        Per-head entropy of shape [n_heads] (or [batch, n_heads]).
    """
    if attn_weights.dim() == 3:
        # [n_heads, seq_len, seq_len] -> take the row for the specified token
        attn_row = attn_weights[:, token_index, :]  # [n_heads, seq_len]
    elif attn_weights.dim() == 4:
        # [batch, n_heads, seq_len, seq_len]
        attn_row = attn_weights[:, :, token_index, :]  # [batch, n_heads, seq_len]
    else:
        raise ValueError(
            f"Expected 3D or 4D attention tensor, got shape {attn_weights.shape}"
        )

    # Compute Shannon entropy of each head's attention distribution
    return shannon_entropy(attn_row, dim=-1)


def compute_mean_attention_entropy(
    all_layer_attentions: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]],
    token_index: int = -1,
) -> float:
    """Compute mean attention entropy across all layers and heads (Eq. 8 denominator).

    This is the core metric used by the Halo Observer:
        H_bar_t = (1 / (L * H)) * sum_{l=1}^{L} sum_{h=1}^{H} H(A_t^{l,h})

    where A_t^{l,h} is the attention probability distribution of head h in layer l,
    and H(.) is the Shannon entropy.

    Args:
        all_layer_attentions: Tuple of attention tensors, one per layer.
            Each tensor has shape [batch, n_heads, seq_len, seq_len]
            or [n_heads, seq_len, seq_len].
        token_index: Which token position to compute entropy for. Default -1 (last).

    Returns:
        Scalar mean entropy H_bar across all layers and heads.
    """
    total_entropy = 0.0
    total_heads = 0

    for layer_attn in all_layer_attentions:
        # Move to CPU for computation to save GPU memory
        if layer_attn.is_cuda:
            layer_attn = layer_attn.detach().cpu()

        # Compute per-head entropy for this layer
        head_entropies = compute_attention_entropy_single_layer(
            layer_attn, token_index=token_index
        )

        # Sum across heads (and batch if present)
        total_entropy += head_entropies.sum().item()
        if head_entropies.dim() == 1:
            total_heads += head_entropies.shape[0]
        else:
            total_heads += head_entropies.numel()

    if total_heads == 0:
        logger.warning("No attention heads found, returning 0.0 entropy")
        return 0.0

    return total_entropy / total_heads


def compute_layerwise_entropy(
    all_layer_attentions: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]],
    token_index: int = -1,
) -> List[float]:
    """Compute mean entropy per layer (for ablation on entropy granularity, Table 6).

    Args:
        all_layer_attentions: Tuple of attention tensors, one per layer.
        token_index: Which token position to compute entropy for.

    Returns:
        List of per-layer mean entropy values.
    """
    layer_entropies = []
    for layer_attn in all_layer_attentions:
        if layer_attn.is_cuda:
            layer_attn = layer_attn.detach().cpu()
        head_entropies = compute_attention_entropy_single_layer(
            layer_attn, token_index=token_index
        )
        layer_entropies.append(head_entropies.mean().item())
    return layer_entropies
