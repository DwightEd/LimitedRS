"""Evaluation metrics for reasoning performance.

Implements the metrics from Table 2:
- Success Rate (SR): Fraction of problems correctly solved
- Rectification Success Rate (RSR): Among problems with resets, fraction correct
- Relative Token Overhead (RTO): Halo tokens / baseline CoT tokens
"""

from typing import List, Optional

from src.core.types import EvalResult, AggregateMetrics


def compute_success_rate(results: List[EvalResult]) -> float:
    """Compute Success Rate (SR).

    SR = (# correct) / (# total)
    """
    if not results:
        return 0.0
    return sum(1 for r in results if r.correct) / len(results)


def compute_rectification_success_rate(results: List[EvalResult]) -> Optional[float]:
    """Compute Rectification Success Rate (RSR).

    RSR = (# correct among problems with resets) / (# problems with resets)

    Returns None if no resets were triggered.
    """
    reset_results = [r for r in results if r.num_resets > 0]
    if not reset_results:
        return None
    return sum(1 for r in reset_results if r.correct) / len(reset_results)


def compute_relative_token_overhead(
    results: List[EvalResult],
    baseline_tokens: Optional[List[int]] = None,
) -> float:
    """Compute Relative Token Overhead (RTO).

    RTO = mean(method_tokens) / mean(baseline_tokens)

    If baseline_tokens is not provided, returns the raw mean token count.
    """
    if not results:
        return 1.0

    method_mean = sum(r.total_tokens for r in results) / len(results)

    if baseline_tokens:
        baseline_mean = sum(baseline_tokens) / len(baseline_tokens)
        if baseline_mean > 0:
            return method_mean / baseline_mean

    return method_mean


def compute_aggregate_metrics(
    results: List[EvalResult],
    benchmark: str,
    model: str,
    method: str,
    baseline_tokens: Optional[List[int]] = None,
) -> AggregateMetrics:
    """Compute all aggregate metrics."""
    return AggregateMetrics(
        benchmark=benchmark,
        model=model,
        method=method,
        num_samples=len(results),
        success_rate=compute_success_rate(results),
        rectification_success_rate=compute_rectification_success_rate(results),
        relative_token_overhead=compute_relative_token_overhead(
            results, baseline_tokens
        ),
        per_sample=results,
    )
