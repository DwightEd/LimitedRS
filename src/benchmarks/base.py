"""Abstract benchmark loader interface."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class BenchmarkSample:
    """A single benchmark sample."""
    id: int
    question: str
    answer: str
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BenchmarkLoader(ABC):
    """Abstract base class for benchmark dataset loaders."""

    @abstractmethod
    def load(self, max_samples: Optional[int] = None) -> List[BenchmarkSample]:
        """Load benchmark samples.

        Args:
            max_samples: If set, limit the number of samples loaded.

        Returns:
            List of BenchmarkSample objects.
        """
        pass

    @abstractmethod
    def check_answer(self, predicted: str, ground_truth: str) -> bool:
        """Check if a predicted answer matches the ground truth.

        Args:
            predicted: The model's predicted answer.
            ground_truth: The correct answer.

        Returns:
            True if the answer is correct.
        """
        pass
