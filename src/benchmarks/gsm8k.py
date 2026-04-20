"""GSM8K benchmark loader.

Tier 1 (Within-Capacity): 1,319 test samples of grade school math word problems.
Average reasoning depth is relatively shallow (~4-6 steps).

Reference: Cobbe et al., "Training Verifiers to Solve Math Word Problems", 2021.
"""

import logging
from typing import List, Optional

from datasets import load_dataset

from src.benchmarks.base import BenchmarkLoader, BenchmarkSample
from src.benchmarks.answer_extraction import (
    extract_gsm8k_answer,
    answers_match,
)

logger = logging.getLogger(__name__)


class GSM8KLoader(BenchmarkLoader):
    """GSM8K benchmark loader."""

    def load(self, max_samples: Optional[int] = None) -> List[BenchmarkSample]:
        """Load GSM8K test set.

        Args:
            max_samples: If set, limit the number of samples.

        Returns:
            List of BenchmarkSample with question and answer.
        """
        logger.info("Loading GSM8K dataset...")
        dataset = load_dataset("gsm8k", "main", split="test")

        samples = []
        for i, item in enumerate(dataset):
            if max_samples and i >= max_samples:
                break

            # Extract numeric answer from "#### <number>" format
            answer = extract_gsm8k_answer(item["answer"])
            if answer is None:
                answer = item["answer"].strip()

            samples.append(
                BenchmarkSample(
                    id=i,
                    question=item["question"],
                    answer=answer,
                    metadata={"full_solution": item["answer"]},
                )
            )

        logger.info(f"Loaded {len(samples)} GSM8K samples")
        return samples

    def check_answer(self, predicted: str, ground_truth: str) -> bool:
        """Check GSM8K answer (numeric comparison)."""
        return answers_match(predicted, ground_truth)
