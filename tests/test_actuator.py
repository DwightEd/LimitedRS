"""Unit tests for the Halo Actuator."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import MagicMock

from src.halo.actuator import Actuator
from src.prompts.templates import (
    format_compression_messages,
    format_reinit_as_text,
    format_cot_prompt,
)


class TestPromptTemplates:
    """Test prompt template formatting."""

    def test_cot_prompt(self):
        prompt = format_cot_prompt("What is 2+2?")
        assert "What is 2+2?" in prompt
        assert "step by step" in prompt

    def test_compression_messages(self):
        messages = format_compression_messages(
            original_question="What is 2+2?",
            current_context="Step 1: 2+2=4. Step 2: Wait, maybe 5?",
        )
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert "What is 2+2?" in messages[1]["content"]
        assert "Step 1: 2+2=4" in messages[1]["content"]

    def test_reinit_prompt(self):
        prompt = format_reinit_as_text(
            original_question="What is 2+2?",
            compressed_summary="We established that 2+2=4.",
        )
        assert "What is 2+2?" in prompt
        assert "We established that 2+2=4." in prompt


class TestActuator:
    """Test the Halo Actuator."""

    def test_compress_and_reset(self):
        """Test that compress_and_reset returns a valid new prompt."""
        actuator = Actuator()

        # Mock the backend
        mock_backend = MagicMock()
        mock_backend.generate_with_messages.return_value = (
            "Verified State: The sum of 2 and 2 is 4.",
            20,
        )

        new_prompt, compressed = actuator.compress_and_reset(
            question="What is 2+2?",
            trajectory_text="Step 1: We need to add 2 and 2...",
            backend=mock_backend,
        )

        # Check that compression was called
        mock_backend.generate_with_messages.assert_called_once()

        # Check output
        assert "What is 2+2?" in new_prompt
        assert "The sum of 2 and 2 is 4." in compressed
        assert "The sum of 2 and 2 is 4." in new_prompt

    def test_compression_failure_fallback(self):
        """Test fallback when compression fails."""
        actuator = Actuator()

        mock_backend = MagicMock()
        mock_backend.generate_with_messages.side_effect = Exception("API error")

        new_prompt, compressed = actuator.compress_and_reset(
            question="What is 2+2?",
            trajectory_text="A" * 1000,
            backend=mock_backend,
        )

        # Should fallback to truncated trajectory
        assert len(compressed) <= 500
        assert "What is 2+2?" in new_prompt


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
