"""Standard Chain-of-Thought baseline.

Open-loop generation with "Let's think step by step" prompt.
Uses temperature=0.7 as specified in the paper (Section F.2).
"""

from typing import Tuple, Dict, Any

from src.baselines.base import Baseline
from src.inference.base import InferenceBackend
from src.prompts.templates import format_cot_prompt
from src.benchmarks.answer_extraction import extract_boxed_answer, extract_gsm8k_answer


class CoTBaseline(Baseline):
    """Standard Chain-of-Thought (open-loop) baseline."""

    def __init__(self, max_new_tokens: int = 4096):
        self.max_new_tokens = max_new_tokens

    def solve(
        self, question: str, backend: InferenceBackend
    ) -> Tuple[str, Dict[str, Any]]:
        """Solve using standard CoT."""
        prompt = format_cot_prompt(question)
        response, num_tokens = backend.generate_full(
            prompt, max_new_tokens=self.max_new_tokens
        )

        # Extract answer
        answer = extract_boxed_answer(response)
        if answer is None:
            answer = extract_gsm8k_answer(response)
        if answer is None:
            # Fallback: last line
            lines = response.strip().split("\n")
            answer = lines[-1].strip() if lines else ""

        return answer, {
            "total_tokens": num_tokens,
            "raw_response": response,
        }
