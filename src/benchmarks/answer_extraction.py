"""Answer extraction and comparison utilities.

Handles parsing of various answer formats:
- \\boxed{...} (MATH, Omni-MATH)
- #### <number> (GSM8K)
- Numeric comparison with tolerance
- LaTeX normalization
"""

import re
from typing import Optional


def extract_boxed_answer(text: str) -> Optional[str]:
    """Extract the last \\boxed{...} content from text."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None

    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return None


def extract_gsm8k_answer(text: str) -> Optional[str]:
    """Extract the answer after #### in GSM8K format."""
    parts = text.split("####")
    if len(parts) > 1:
        answer = parts[-1].strip()
        # Remove commas from numbers
        answer = answer.replace(",", "")
        return answer
    return None


def normalize_number(s: str) -> Optional[float]:
    """Try to parse a string as a number."""
    s = s.strip().replace(",", "").replace("$", "").replace("%", "")
    # Remove trailing period
    s = s.rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def normalize_latex(s: str) -> str:
    """Basic LaTeX normalization for answer comparison."""
    s = s.strip()
    # Remove \\text{}, \\mathrm{}, etc.
    s = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^}]*)\}", r"\1", s)
    # Remove \\left, \\right
    s = s.replace("\\left", "").replace("\\right", "")
    # Remove whitespace
    s = re.sub(r"\s+", "", s)
    # Normalize fractions: \\frac{a}{b} -> a/b
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1)/(\2)", s)
    return s


def answers_match(predicted: str, ground_truth: str, tolerance: float = 1e-5) -> bool:
    """Check if two answers match.

    Tries numeric comparison first, then string matching.

    Args:
        predicted: The predicted answer string.
        ground_truth: The ground truth answer string.
        tolerance: Tolerance for numeric comparison.

    Returns:
        True if answers match.
    """
    if predicted is None or ground_truth is None:
        return False

    # Try numeric comparison
    pred_num = normalize_number(predicted)
    gt_num = normalize_number(ground_truth)
    if pred_num is not None and gt_num is not None:
        if gt_num == 0:
            return abs(pred_num) < tolerance
        return abs(pred_num - gt_num) / max(abs(gt_num), 1e-10) < tolerance

    # Try normalized string comparison
    pred_norm = normalize_latex(predicted).lower()
    gt_norm = normalize_latex(ground_truth).lower()
    return pred_norm == gt_norm
