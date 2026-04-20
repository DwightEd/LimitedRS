"""Evaluation pipeline orchestrator.

Runs a method (Halo or baseline) across a benchmark and computes metrics.
"""

import json
import logging
import os
from pathlib import Path
from typing import List, Optional

from tqdm import tqdm

from src.core.config import ExperimentConfig
from src.core.types import EvalResult, AggregateMetrics, ReasoningTrajectory
from src.benchmarks.base import BenchmarkLoader, BenchmarkSample
from src.inference.base import InferenceBackend
from src.halo.engine import HaloEngine
from src.baselines.base import Baseline
from src.evaluation.metrics import compute_aggregate_metrics

logger = logging.getLogger(__name__)


class Evaluator:
    """Orchestrates evaluation of a method on a benchmark."""

    def __init__(
        self,
        backend: InferenceBackend,
        benchmark: BenchmarkLoader,
        config: ExperimentConfig,
    ):
        self.backend = backend
        self.benchmark = benchmark
        self.config = config

    def evaluate_halo(
        self,
        samples: Optional[List[BenchmarkSample]] = None,
    ) -> AggregateMetrics:
        """Evaluate the Halo framework on a benchmark.

        Args:
            samples: Optional pre-loaded samples. If None, loads from benchmark.

        Returns:
            Aggregate metrics.
        """
        if samples is None:
            samples = self.benchmark.load(
                max_samples=self.config.benchmark.max_samples
            )

        engine = HaloEngine(
            backend=self.backend,
            halo_config=self.config.halo,
            inference_config=self.config.inference,
        )

        results = []
        output_path = self._get_output_path("halo")

        for sample in tqdm(samples, desc="Halo evaluation"):
            # Check resume
            if self.config.resume and self._sample_exists(output_path, sample.id):
                continue

            # Run Halo
            trajectory = engine.solve(sample.question)

            # Check answer
            correct = False
            if trajectory.final_answer is not None:
                correct = self.benchmark.check_answer(
                    trajectory.final_answer, sample.answer
                )

            result = EvalResult(
                sample_id=sample.id,
                question=sample.question,
                ground_truth=sample.answer,
                predicted_answer=trajectory.final_answer,
                correct=correct,
                total_tokens=trajectory.total_tokens,
                num_resets=trajectory.num_resets,
                trajectory=trajectory,
                metadata={
                    "termination_reason": trajectory.termination_reason,
                    "num_steps": trajectory.num_steps,
                },
            )
            results.append(result)

            # Save incrementally
            self._save_result(output_path, result)

        return compute_aggregate_metrics(
            results=results,
            benchmark=self.config.benchmark.name,
            model=self.config.model.short_name or self.config.model.name,
            method="halo",
        )

    def evaluate_baseline(
        self,
        baseline: Baseline,
        method_name: str,
        samples: Optional[List[BenchmarkSample]] = None,
    ) -> AggregateMetrics:
        """Evaluate a baseline method on a benchmark.

        Args:
            baseline: The baseline method to evaluate.
            method_name: Name of the method (e.g., "cot", "cot_sc").
            samples: Optional pre-loaded samples.

        Returns:
            Aggregate metrics.
        """
        if samples is None:
            samples = self.benchmark.load(
                max_samples=self.config.benchmark.max_samples
            )

        results = []
        output_path = self._get_output_path(method_name)

        for sample in tqdm(samples, desc=f"{method_name} evaluation"):
            if self.config.resume and self._sample_exists(output_path, sample.id):
                continue

            answer, metadata = baseline.solve(sample.question, self.backend)

            correct = self.benchmark.check_answer(answer, sample.answer)

            result = EvalResult(
                sample_id=sample.id,
                question=sample.question,
                ground_truth=sample.answer,
                predicted_answer=answer,
                correct=correct,
                total_tokens=metadata.get("total_tokens", 0),
                metadata=metadata,
            )
            results.append(result)
            self._save_result(output_path, result)

        return compute_aggregate_metrics(
            results=results,
            benchmark=self.config.benchmark.name,
            model=self.config.model.short_name or self.config.model.name,
            method=method_name,
        )

    def _get_output_path(self, method: str) -> Path:
        """Get output directory for results."""
        model_name = (
            self.config.model.short_name or self.config.model.name
        ).replace("/", "_")
        path = Path(self.config.output_dir) / model_name / self.config.benchmark.name / method
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _save_result(self, output_path: Path, result: EvalResult) -> None:
        """Save a single result to JSONL file."""
        results_file = output_path / "results.jsonl"
        record = {
            "sample_id": result.sample_id,
            "question": result.question[:200],
            "ground_truth": result.ground_truth,
            "predicted_answer": result.predicted_answer,
            "correct": result.correct,
            "total_tokens": result.total_tokens,
            "num_resets": result.num_resets,
            "metadata": {
                k: v for k, v in result.metadata.items() if k != "raw_response"
            },
        }
        with open(results_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _sample_exists(self, output_path: Path, sample_id: int) -> bool:
        """Check if a sample has already been evaluated (for resume)."""
        results_file = output_path / "results.jsonl"
        if not results_file.exists():
            return False
        with open(results_file, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                if record.get("sample_id") == sample_id:
                    return True
        return False
