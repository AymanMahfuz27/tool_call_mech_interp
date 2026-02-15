"""
Tests for dataset generation, validation, and loading.

Covers: balance invariants, deduplication, tokenization correctness, and DataLoader
output shapes. Includes negative tests for invalid inputs.
"""

import pytest
import sys
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.synthetic_generator import generate_dataset, validate_dataset, ToolExample
from data.token_utils import setup_tokenizer, get_decision_token_ids


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dataset():
    """Generate a small dataset once for all tests in this module."""
    return generate_dataset(n=200, seed=42)


@pytest.fixture(scope="module")
def tokenizer():
    return setup_tokenizer()


# ---------------------------------------------------------------------------
# Balance & structure
# ---------------------------------------------------------------------------

class TestDatasetBalance:
    def test_exact_label_balance(self, dataset):
        """50/50 split between tool_call and no_tool."""
        tool = sum(1 for e in dataset if e.label == "tool_call")
        no_tool = sum(1 for e in dataset if e.label == "no_tool")
        assert tool == no_tool == 100

    def test_tool_types_represented(self, dataset):
        """All core tool types present; minimal-pair tags are allowed."""
        tool_types = {e.tool_type for e in dataset if e.label == "tool_call"}
        core_types = {"calculator", "lookup", "datetime", "unit_conversion"}
        assert core_types.issubset(tool_types)
        assert tool_types <= core_types | {"minimal_pair"}

    def test_no_tool_type_is_none_for_no_tool(self, dataset):
        """No-tool examples should have tool_type=None."""
        for e in dataset:
            if e.label == "no_tool":
                assert e.tool_type is None, f"no_tool example has tool_type={e.tool_type}"


class TestDatasetDeduplication:
    def test_no_duplicate_prompts(self, dataset):
        prompts = [e.prompt for e in dataset]
        assert len(prompts) == len(set(prompts)), "Found duplicate prompts"


class TestDatasetFormat:
    def test_formatted_contains_required_structure(self, dataset):
        """Each formatted example must contain 'User:', 'Available tools:', 'Assistant:'."""
        for e in dataset:
            assert "User:" in e.formatted
            assert "Available tools:" in e.formatted
            assert "Assistant:" in e.formatted

    def test_formatted_ends_with_decision_token(self, dataset):
        """Formatted string ends with either <|tool_call|> or <|no_tool|>."""
        for e in dataset:
            assert e.formatted.endswith("<|tool_call|>") or e.formatted.endswith("<|no_tool|>")

    def test_label_matches_token(self, dataset):
        """If label is tool_call, formatted ends with <|tool_call|> and vice versa."""
        for e in dataset:
            if e.label == "tool_call":
                assert e.formatted.endswith("<|tool_call|>")
            else:
                assert e.formatted.endswith("<|no_tool|>")


# ---------------------------------------------------------------------------
# Validation function
# ---------------------------------------------------------------------------

class TestValidateDataset:
    def test_valid_dataset_passes(self, dataset):
        validate_dataset(dataset)  # should not raise

    def test_empty_dataset_raises(self):
        with pytest.raises(ValueError, match="empty"):
            validate_dataset([])

    def test_imbalanced_dataset_raises(self):
        examples = [
            ToolExample(prompt=f"q{i}", label="tool_call", tool_type="calculator",
                       formatted=f"formatted{i}")
            for i in range(5)
        ]
        with pytest.raises(ValueError, match="imbalance"):
            validate_dataset(examples)

    def test_duplicate_prompts_raises(self):
        examples = [
            ToolExample(prompt="same", label="tool_call", tool_type="calculator",
                       formatted="f1"),
            ToolExample(prompt="same", label="no_tool", tool_type=None,
                       formatted="f2"),
        ]
        with pytest.raises(ValueError, match="duplicate"):
            validate_dataset(examples)


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------

class TestTokenization:
    def test_special_tokens_in_vocabulary(self, tokenizer):
        ids = get_decision_token_ids(tokenizer)
        assert "<|tool_call|>" in ids
        assert "<|no_tool|>" in ids

    def test_special_tokens_are_distinct(self, tokenizer):
        ids = get_decision_token_ids(tokenizer)
        assert ids["<|tool_call|>"] != ids["<|no_tool|>"]

    def test_examples_tokenize_within_max_len(self, dataset, tokenizer):
        """All examples should tokenize to <= 256 tokens."""
        max_len = 256
        for e in dataset:
            tokens = tokenizer(e.formatted, truncation=False)
            assert len(tokens["input_ids"]) <= max_len, (
                f"Example too long ({len(tokens['input_ids'])} tokens): {e.prompt[:80]}..."
            )


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------

class TestDataLoader:
    def test_create_dataloaders_splits(self, dataset, tokenizer):
        from data.dataset_loader import create_dataloaders
        train, val, test = create_dataloaders(dataset, tokenizer)

        # Check approximate split ratios (80/10/10 of 200 = 160/20/20)
        assert len(train.dataset) == 160
        assert len(val.dataset) == 20
        assert len(test.dataset) == 20

    def test_batch_shapes(self, dataset, tokenizer):
        from data.dataset_loader import create_dataloaders
        train, _, _ = create_dataloaders(dataset, tokenizer)

        batch = next(iter(train))
        assert "input_ids" in batch
        assert "attention_mask" in batch
        assert "labels" in batch
        assert batch["input_ids"].dim() == 2
        assert batch["input_ids"].shape[0] <= 4  # batch_size from config

    def test_labels_mostly_negative_100(self, dataset, tokenizer):
        """Labels should be -100 everywhere except the last token per example."""
        from data.dataset_loader import create_dataloaders
        _, _, test = create_dataloaders(dataset, tokenizer)

        batch = next(iter(test))
        labels = batch["labels"]
        # Most positions should be -100
        n_active = (labels != -100).sum().item()
        n_total = labels.numel()
        assert n_active <= labels.shape[0], (
            f"Expected at most {labels.shape[0]} active labels, got {n_active}"
        )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_odd_n_raises(self):
        with pytest.raises(ValueError, match="even"):
            generate_dataset(n=101, seed=42)

    def test_too_small_n_raises(self):
        with pytest.raises(ValueError, match="n >= 8"):
            generate_dataset(n=4, seed=42)

    def test_deterministic_generation(self):
        """Same seed produces identical datasets."""
        d1 = generate_dataset(n=100, seed=99)
        d2 = generate_dataset(n=100, seed=99)
        assert [e.prompt for e in d1] == [e.prompt for e in d2]

    def test_different_seeds_differ(self):
        """Different seeds produce different datasets."""
        d1 = generate_dataset(n=100, seed=1)
        d2 = generate_dataset(n=100, seed=2)
        assert [e.prompt for e in d1] != [e.prompt for e in d2]
