"""HuggingFace inference backend with attention weight extraction.

This backend performs step-by-step generation using model.generate() or
manual forward passes, capturing attention weights at each step for the
Halo Observer's entropy computation.

Key requirement: attn_implementation="eager" must be used because
Flash Attention / SDPA do not return attention weights.
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from src.inference.base import InferenceBackend
from src.inference.attention_hooks import AttentionHookManager
from src.core.config import ModelConfig, InferenceConfig
from src.utils.memory import clear_gpu_memory

logger = logging.getLogger(__name__)


class HFBackend(InferenceBackend):
    """HuggingFace transformers backend with attention extraction.

    Supports step-by-step generation where each step:
    1. Generates a chunk of tokens
    2. Captures attention weights via forward hooks
    3. Returns text + attentions for Halo Observer
    """

    def __init__(self, model_config: ModelConfig, inference_config: InferenceConfig):
        self.model_config = model_config
        self.inference_config = inference_config

        # Load tokenizer
        logger.info(f"Loading tokenizer: {model_config.name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_config.name,
            trust_remote_code=model_config.trust_remote_code,
            padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        logger.info(f"Loading model: {model_config.name}")
        load_kwargs = self._build_load_kwargs()
        self.model = AutoModelForCausalLM.from_pretrained(
            model_config.name,
            **load_kwargs,
        )
        self.model.eval()

        # Initialize attention hook manager
        self.hook_manager = AttentionHookManager(
            self.model, capture_last_token_only=False
        )
        self.hook_manager.register()

        logger.info(
            f"Model loaded: {self.hook_manager.num_layers} layers, "
            f"dtype={model_config.dtype}, "
            f"attn_implementation={model_config.attn_implementation}"
        )

    def _build_load_kwargs(self) -> Dict:
        """Build kwargs for model loading."""
        kwargs = {
            "trust_remote_code": self.model_config.trust_remote_code,
            "device_map": self.model_config.device_map,
            "attn_implementation": self.model_config.attn_implementation,
            "output_attentions": True,
        }

        # Set dtype
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        kwargs["torch_dtype"] = dtype_map.get(
            self.model_config.dtype, torch.bfloat16
        )

        # Set quantization
        if self.model_config.quantization == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        elif self.model_config.quantization == "8bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
            )

        return kwargs

    def generate_step(
        self,
        prompt: str,
        max_new_tokens: int = 64,
    ) -> Tuple[str, Optional[Tuple[torch.Tensor, ...]], int]:
        """Generate a reasoning step with attention extraction.

        Uses model.generate() with output_attentions=True to capture
        attention weights during generation.
        """
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.model_config.max_context_length,
        ).to(self.model.device)

        input_length = inputs["input_ids"].shape[1]

        # Clear previous attention captures
        self.hook_manager.clear()

        # Generate with attention output
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=self.inference_config.temperature,
                top_p=self.inference_config.top_p,
                repetition_penalty=self.inference_config.repetition_penalty,
                do_sample=True,
                output_attentions=True,
                return_dict_in_generate=True,
            )

        # Extract generated tokens
        generated_ids = outputs.sequences[0][input_length:]
        generated_text = self.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        )
        num_tokens = len(generated_ids)

        # Get attention weights from hooks (or from generate output)
        attentions = self.hook_manager.get_attentions()

        # If hooks didn't capture (some models), try from generate output
        if attentions is None and hasattr(outputs, "attentions") and outputs.attentions:
            # outputs.attentions is a tuple of (n_generated_tokens,) tuples,
            # each containing (n_layers,) tensors. Take the last generated token.
            try:
                last_step_attns = outputs.attentions[-1]  # Last generation step
                attentions = tuple(
                    a.detach().cpu() for a in last_step_attns
                )
            except (IndexError, TypeError):
                logger.warning("Could not extract attentions from generate output")

        # Clear hook captures to free memory
        self.hook_manager.clear()
        clear_gpu_memory()

        return generated_text, attentions, num_tokens

    def generate_full(
        self,
        prompt: str,
        max_new_tokens: int = 4096,
    ) -> Tuple[str, int]:
        """Generate a complete response without attention extraction."""
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.model_config.max_context_length,
        ).to(self.model.device)

        input_length = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=self.inference_config.temperature,
                top_p=self.inference_config.top_p,
                repetition_penalty=self.inference_config.repetition_penalty,
                do_sample=True,
            )

        generated_ids = output_ids[0][input_length:]
        generated_text = self.tokenizer.decode(
            generated_ids, skip_special_tokens=True
        )

        clear_gpu_memory()
        return generated_text, len(generated_ids)

    def generate_with_messages(
        self,
        messages: List[dict],
        max_new_tokens: int = 4096,
    ) -> Tuple[str, int]:
        """Generate from a chat message list (for compression/reinit prompts)."""
        # Apply chat template
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return self.generate_full(prompt, max_new_tokens=max_new_tokens)

    def get_model_info(self) -> dict:
        config = self.model.config
        return {
            "name": self.model_config.name,
            "num_layers": getattr(config, "num_hidden_layers", None),
            "num_heads": getattr(config, "num_attention_heads", None),
            "hidden_size": getattr(config, "hidden_size", None),
            "max_position_embeddings": getattr(
                config, "max_position_embeddings", None
            ),
        }

    def __del__(self):
        if hasattr(self, "hook_manager"):
            self.hook_manager.remove()
