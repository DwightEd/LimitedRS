"""Prompt templates for the Halo framework.

Contains exact templates from the paper (Appendix D.3):
- Chain-of-Thought prompt
- Semantic Compression prompt (D.3.1, State Reset)
- Trajectory Re-initialization prompt (D.3.2, Dynamics Reset)
"""


# Standard Chain-of-Thought prompt
COT_PROMPT = "Solve the following problem step by step.\n\nQuestion: {question}\n\nLet's think step by step:"


# Semantic Compression prompt (Appendix D.3.1)
# Trigger: Activated when Omega_t >= Psi
# Objective: Distill the noisy, high-entropy history into a verified,
# low-entropy logical anchor.
COMPRESSION_SYSTEM_PROMPT = (
    "You are a rigorous logic verifier. Your task is to filter out noise "
    "and redundant steps from a reasoning process."
)

COMPRESSION_USER_PROMPT = (
    "I am solving the following problem: {original_question}\n"
    "Here is my current reasoning process (which may contain errors or "
    "uncertainties): [Start of History]\n"
    "{current_context_window} [End of History]\n"
    "Instruction: 1. Identify the specific sub-goal the model was attempting "
    "to solve in the recent steps. 2. Extract the last mathematically verified "
    "conclusion that is strictly supported by the premises. 3. Discard any "
    "divergent exploration, \"maybe\" statements, or circular reasoning. "
    "4. Output a concise summary of the valid progress.\n"
    "Output Format: \"Verified State: [Concise Summary]\""
)


# Trajectory Re-initialization prompt (Appendix D.3.2)
# Trigger: Immediately follows Semantic Compression
# Objective: Restart autoregressive generation with a clean KV-cache,
# using the compressed state as the new initial condition.
REINIT_SYSTEM_PROMPT = (
    "You are an expert mathematician. Continue solving the problem based "
    "ONLY on the verified progress provided below. Do not repeat past mistakes."
)

REINIT_USER_PROMPT = (
    "Problem: {original_question}\n"
    "Verified Progress: {compressed_summary}\n"
    "Instruction: Based on the verified progress above, deduce the immediate "
    "next logical step. Think step-by-step."
)


def format_cot_prompt(question: str) -> str:
    """Format a Chain-of-Thought prompt."""
    return COT_PROMPT.format(question=question)


def format_compression_messages(
    original_question: str,
    current_context: str,
) -> list:
    """Format the Semantic Compression prompt as chat messages.

    Returns messages for the model's chat template.
    """
    return [
        {"role": "system", "content": COMPRESSION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": COMPRESSION_USER_PROMPT.format(
                original_question=original_question,
                current_context_window=current_context,
            ),
        },
    ]


def format_reinit_prompt(
    original_question: str,
    compressed_summary: str,
) -> list:
    """Format the Trajectory Re-initialization prompt as chat messages.

    Returns messages for the model's chat template.
    """
    return [
        {"role": "system", "content": REINIT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": REINIT_USER_PROMPT.format(
                original_question=original_question,
                compressed_summary=compressed_summary,
            ),
        },
    ]


def format_reinit_as_text(
    original_question: str,
    compressed_summary: str,
) -> str:
    """Format re-initialization as plain text prompt (fallback for non-chat models)."""
    return (
        f"Problem: {original_question}\n\n"
        f"Verified Progress: {compressed_summary}\n\n"
        f"Continue solving from the verified progress. Think step-by-step:"
    )
