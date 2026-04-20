"""Attention weight extraction via PyTorch forward hooks.

Registers hooks on self-attention layers to capture post-softmax attention weights
during the forward pass. Supports LLaMA, Qwen, Gemma, and Mistral architectures.

The captured attention weights are used by the Halo Observer (Section 3.1) to compute
mean attention entropy as a proxy for reasoning instability.
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Mapping from model architecture to attention module path pattern
ATTN_MODULE_PATTERNS = {
    "llama": "model.layers.{}.self_attn",
    "mistral": "model.layers.{}.self_attn",
    "qwen2": "model.layers.{}.self_attn",
    "gemma": "model.layers.{}.self_attn",
    "gemma2": "model.layers.{}.self_attn",
}


def _get_model_type(model: nn.Module) -> str:
    """Detect the model architecture type from the model config."""
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("Model does not have a config attribute")

    model_type = getattr(config, "model_type", "").lower()

    for known_type in ATTN_MODULE_PATTERNS:
        if known_type in model_type:
            return known_type

    # Fallback: try to find attention layers by common patterns
    logger.warning(
        f"Unknown model type '{model_type}', will attempt generic attention hook registration"
    )
    return "llama"  # Default pattern works for most transformer architectures


def _get_attention_layers(model: nn.Module) -> List[nn.Module]:
    """Get all self-attention layer modules from the model."""
    model_type = _get_model_type(model)
    pattern = ATTN_MODULE_PATTERNS.get(model_type, ATTN_MODULE_PATTERNS["llama"])

    layers = []
    # Try to access model.model.layers (standard HuggingFace structure)
    base_model = model
    if hasattr(model, "model"):
        base_model = model.model

    if hasattr(base_model, "layers"):
        for i, layer in enumerate(base_model.layers):
            if hasattr(layer, "self_attn"):
                layers.append(layer.self_attn)
    else:
        raise ValueError(
            f"Cannot find attention layers in model. "
            f"Expected model.model.layers[i].self_attn structure."
        )

    return layers


class AttentionHookManager:
    """Manages forward hooks for capturing attention weights.

    Usage:
        hook_manager = AttentionHookManager(model)
        hook_manager.register()

        # Run forward pass
        outputs = model(**inputs)

        # Get captured attention weights
        attentions = hook_manager.get_attentions()

        # Clear for next step
        hook_manager.clear()

        # Remove hooks when done
        hook_manager.remove()
    """

    def __init__(self, model: nn.Module, capture_last_token_only: bool = False):
        """Initialize the hook manager.

        Args:
            model: The transformer model to hook into.
            capture_last_token_only: If True, only store the last token's
                attention row to save memory. Otherwise store full attention matrix.
        """
        self.model = model
        self.capture_last_token_only = capture_last_token_only
        self._hooks: List[torch.utils.hooks.RemovableHook] = []
        self._captured_attentions: Dict[int, torch.Tensor] = {}
        self._attn_layers = _get_attention_layers(model)
        self._registered = False

    @property
    def num_layers(self) -> int:
        return len(self._attn_layers)

    def register(self) -> None:
        """Register forward hooks on all attention layers."""
        if self._registered:
            return

        for layer_idx, attn_layer in enumerate(self._attn_layers):
            hook = attn_layer.register_forward_hook(
                self._make_hook(layer_idx)
            )
            self._hooks.append(hook)

        self._registered = True
        logger.info(f"Registered attention hooks on {self.num_layers} layers")

    def _make_hook(self, layer_idx: int):
        """Create a hook function for a specific layer."""
        def hook_fn(module, input, output):
            # HuggingFace attention modules return (attn_output, attn_weights, past_kv)
            # when output_attentions=True
            if isinstance(output, tuple) and len(output) >= 2:
                attn_weights = output[1]  # [batch, n_heads, seq_len, seq_len]
                if attn_weights is not None:
                    if self.capture_last_token_only:
                        # Only store last token's attention row: [batch, n_heads, seq_len]
                        self._captured_attentions[layer_idx] = (
                            attn_weights[:, :, -1, :].detach().cpu()
                        )
                    else:
                        self._captured_attentions[layer_idx] = (
                            attn_weights.detach().cpu()
                        )
        return hook_fn

    def get_attentions(self) -> Optional[Tuple[torch.Tensor, ...]]:
        """Get captured attention weights from the last forward pass.

        Returns:
            Tuple of attention tensors (one per layer), ordered by layer index.
            Returns None if no attentions were captured.
        """
        if not self._captured_attentions:
            return None

        # Sort by layer index and return as tuple
        sorted_layers = sorted(self._captured_attentions.keys())
        return tuple(self._captured_attentions[i] for i in sorted_layers)

    def clear(self) -> None:
        """Clear captured attention weights to free memory."""
        self._captured_attentions.clear()

    def remove(self) -> None:
        """Remove all hooks from the model."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._captured_attentions.clear()
        self._registered = False
        logger.info("Removed all attention hooks")

    def __del__(self):
        self.remove()
