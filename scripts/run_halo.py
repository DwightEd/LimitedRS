"""Main experiment script for running Halo and baselines.

Usage:
    # Run Halo on GSM8K with LLaMA-3.1-8B
    python scripts/run_halo.py --model meta-llama/Llama-3.1-8B-Instruct --benchmark gsm8k

    # Run Halo with custom parameters
    python scripts/run_halo.py --model meta-llama/Llama-3.1-8B-Instruct \
        --benchmark gsm8k --alpha 0.85 --beta -2.5 --psi 5.0 --max-samples 50

    # Run standard CoT baseline
    python scripts/run_halo.py --model meta-llama/Llama-3.1-8B-Instruct \
        --benchmark gsm8k --method cot

    # Run with 4-bit quantization (for large models on limited GPU)
    python scripts/run_halo.py --model meta-llama/Llama-3.1-70B-Instruct \
        --benchmark gsm8k --quantization 4bit
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config import (
    ModelConfig,
    InferenceConfig,
    HaloConfig,
    BenchmarkConfig,
    ExperimentConfig,
)
from src.inference.hf_backend import HFBackend
from src.benchmarks.gsm8k import GSM8KLoader
from src.baselines.cot import CoTBaseline
from src.evaluation.evaluator import Evaluator
from src.utils.seed import set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


BENCHMARK_LOADERS = {
    "gsm8k": GSM8KLoader,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run Halo or baseline experiments")

    # Model
    parser.add_argument(
        "--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct",
        help="HuggingFace model name or path"
    )
    parser.add_argument("--quantization", type=str, default=None, choices=["4bit", "8bit"])
    parser.add_argument("--dtype", type=str, default="bfloat16")

    # Benchmark
    parser.add_argument(
        "--benchmark", type=str, default="gsm8k",
        choices=list(BENCHMARK_LOADERS.keys()),
    )
    parser.add_argument("--max-samples", type=int, default=None)

    # Method
    parser.add_argument(
        "--method", type=str, default="halo",
        choices=["halo", "cot"],
    )

    # Halo parameters
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--beta", type=float, default=-2.5)
    parser.add_argument("--psi", type=float, default=5.0)
    parser.add_argument("--max-resets", type=int, default=3)
    parser.add_argument("--step-chunk-size", type=int, default=64)

    # Generation parameters
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=4096)

    # Experiment
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--no-resume", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    # Build configs
    model_config = ModelConfig(
        name=args.model,
        dtype=args.dtype,
        quantization=args.quantization,
    )
    inference_config = InferenceConfig(
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        step_chunk_size=args.step_chunk_size,
    )
    halo_config = HaloConfig(
        alpha=args.alpha,
        beta=args.beta,
        psi=args.psi,
        max_resets=args.max_resets,
    )
    benchmark_config = BenchmarkConfig(
        name=args.benchmark,
        max_samples=args.max_samples,
    )
    experiment_config = ExperimentConfig(
        model=model_config,
        inference=inference_config,
        halo=halo_config,
        benchmark=benchmark_config,
        seed=args.seed,
        output_dir=args.output_dir,
        method=args.method,
        resume=not args.no_resume,
    )

    logger.info(f"Experiment config: method={args.method}, model={args.model}, "
                f"benchmark={args.benchmark}")

    # Load model
    logger.info("Loading inference backend...")
    backend = HFBackend(model_config, inference_config)
    model_info = backend.get_model_info()
    logger.info(f"Model info: {model_info}")

    # Load benchmark
    benchmark_cls = BENCHMARK_LOADERS[args.benchmark]
    benchmark = benchmark_cls()
    samples = benchmark.load(max_samples=args.max_samples)
    logger.info(f"Loaded {len(samples)} samples from {args.benchmark}")

    # Run evaluation
    evaluator = Evaluator(backend, benchmark, experiment_config)

    if args.method == "halo":
        metrics = evaluator.evaluate_halo(samples)
    elif args.method == "cot":
        baseline = CoTBaseline(max_new_tokens=args.max_new_tokens)
        metrics = evaluator.evaluate_baseline(baseline, "cot", samples)
    else:
        raise ValueError(f"Unknown method: {args.method}")

    # Print results
    logger.info("=" * 60)
    logger.info(f"Results: {args.method} on {args.benchmark}")
    logger.info(f"  Success Rate (SR): {metrics.success_rate:.4f}")
    if metrics.rectification_success_rate is not None:
        logger.info(f"  Rectification SR (RSR): {metrics.rectification_success_rate:.4f}")
    logger.info(f"  Token Overhead (RTO): {metrics.relative_token_overhead:.2f}")
    logger.info(f"  Num Samples: {metrics.num_samples}")
    logger.info("=" * 60)

    # Save aggregate metrics
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    metrics_file = output_path / f"metrics_{args.method}_{args.benchmark}.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)
    logger.info(f"Metrics saved to {metrics_file}")


if __name__ == "__main__":
    main()
