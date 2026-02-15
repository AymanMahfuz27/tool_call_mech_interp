"""
Tests for unlabeled-vs-labeled prompt formatting helpers.

These guards prevent analysis-time label leakage where decision tokens are
included in model inputs.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.experiment_config import CONFIG
from data.synthetic_generator import (
    format_decision_prompt,
    generate_dataset,
    strip_decision_token,
)


class TestPromptFormatting:
    def test_decision_prompt_has_no_label_token(self):
        prompt = format_decision_prompt("What is 3 * 7?")
        assert prompt.endswith("Assistant:")
        assert CONFIG.model.tool_call_token not in prompt
        assert CONFIG.model.no_tool_token not in prompt

    def test_strip_decision_token_round_trip(self):
        dataset = generate_dataset(n=20, seed=7)
        example = dataset[0]
        stripped = strip_decision_token(example.formatted)
        assert stripped == format_decision_prompt(example.prompt)

    def test_strip_is_idempotent_for_unlabeled_prompts(self):
        unlabeled = format_decision_prompt("Explain what photosynthesis is.")
        assert strip_decision_token(unlabeled) == unlabeled
