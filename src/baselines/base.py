"""Abstract baseline interface."""

from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any

from src.inference.base import InferenceBackend


class Baseline(ABC):
    """Abstract base class for reasoning baselines."""

    @abstractmethod
    def solve(
        self, question: str, backend: InferenceBackend
    ) -> Tuple[str, Dict[str, Any]]:
        """Solve a problem and return the answer with metadata.

        Args:
            question: The problem to solve.
            backend: The inference backend for generation.

        Returns:
            Tuple of (answer_string, metadata_dict).
            metadata should include at least "total_tokens" and "raw_response".
        """
        pass
