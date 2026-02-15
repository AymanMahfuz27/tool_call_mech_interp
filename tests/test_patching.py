"""
Tests for activation patching correctness.

These tests verify the patching machinery works correctly without requiring GPU
or large models. We test the helper functions and logic independently.
"""

import pytest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.experiment_config import CONFIG
from analysis.activation_patching import PatchingPair, generate_patching_pairs
from data.synthetic_generator import format_decision_prompt


# ---------------------------------------------------------------------------
# PatchingPair generation
# ---------------------------------------------------------------------------

class TestPatchingPairGeneration:
    def test_generates_requested_count(self):
        pairs = generate_patching_pairs(n=20, seed=42)
        assert len(pairs) == 20

    def test_pairs_are_distinct(self):
        """Tool and no-tool prompts within a pair should differ."""
        pairs = generate_patching_pairs(n=20, seed=42)
        for pair in pairs:
            assert pair.tool_prompt != pair.no_tool_prompt

    def test_deterministic(self):
        p1 = generate_patching_pairs(n=10, seed=42)
        p2 = generate_patching_pairs(n=10, seed=42)
        assert [p.tool_prompt for p in p1] == [p.tool_prompt for p in p2]

    def test_tool_prompts_have_structure(self):
        """All tool prompts should contain the standard format markers."""
        pairs = generate_patching_pairs(n=10, seed=42)
        for pair in pairs:
            assert "User:" in pair.tool_prompt
            assert "Assistant:" in pair.tool_prompt

    def test_invalid_n_raises(self):
        with pytest.raises(ValueError):
            generate_patching_pairs(n=0, seed=42)


# ---------------------------------------------------------------------------
# Importance matrix properties
# ---------------------------------------------------------------------------

class TestImportanceMatrix:
    """Tests for the expected properties of the importance matrix.

    These don't require running the actual patching (which needs a model),
    but verify that our circuit identification logic handles edge cases.
    """

    def test_identify_circuit_rejects_mismatched_shapes(self):
        from analysis.circuit_discovery import identify_circuit_heads
        patching = np.random.randn(12, 12)
        dla = np.random.randn(10, 12)  # wrong shape
        with pytest.raises(ValueError, match="shape"):
            identify_circuit_heads(patching, dla)

    def test_identify_circuit_respects_max_heads(self):
        from analysis.circuit_discovery import identify_circuit_heads
        # All heads equally important — circuit should still be capped
        patching = np.ones((12, 12))
        dla = np.ones((12, 12))
        circuit = identify_circuit_heads(patching, dla, max_circuit_heads=5)
        assert len(circuit) <= 5

    def test_identify_circuit_returns_tuples(self):
        from analysis.circuit_discovery import identify_circuit_heads
        patching = np.random.randn(12, 12)
        dla = np.random.randn(12, 12)
        circuit = identify_circuit_heads(patching, dla)
        for item in circuit:
            assert isinstance(item, tuple)
            assert len(item) == 2
            layer, head = item
            assert 0 <= layer < 12
            assert 0 <= head < 12

    def test_high_scoring_heads_included(self):
        """A head with very high scores on both metrics should be in the circuit."""
        from analysis.circuit_discovery import identify_circuit_heads
        patching = np.zeros((12, 12))
        dla = np.zeros((12, 12))
        # Make L5H7 extremely important on both metrics
        patching[5, 7] = 100.0
        dla[5, 7] = 100.0
        circuit = identify_circuit_heads(patching, dla)
        assert (5, 7) in circuit


# ---------------------------------------------------------------------------
# Results serialization
# ---------------------------------------------------------------------------

class TestResultsSerialization:
    def test_save_and_load_results(self, tmp_path):
        from analysis.circuit_discovery import save_results
        import json

        results = {
            "circuit_heads": [{"layer": 5, "head": 7}],
            "scores": np.array([1.0, 2.0, 3.0]),
            "nested": {"value": np.float32(0.5)},
        }

        path = tmp_path / "test_results.json"
        save_results(results, path)

        with open(path) as f:
            loaded = json.load(f)

        assert loaded["circuit_heads"] == [{"layer": 5, "head": 7}]
        assert loaded["scores"] == [1.0, 2.0, 3.0]
        assert loaded["nested"]["value"] == pytest.approx(0.5, abs=1e-6)


class TestAblationCaseValidation:
    def test_rejects_labeled_prompt_input(self):
        from analysis.circuit_discovery import _validate_ablation_cases

        labeled = (
            "User: What is 3 * 9?\n"
            "Available tools: [calculator, lookup, datetime, unit_conversion]\n"
            f"Assistant: {CONFIG.model.tool_call_token}"
        )
        with pytest.raises(ValueError, match="unlabeled"):
            _validate_ablation_cases([{"prompt": labeled, "is_tool": True}], CONFIG)

    def test_accepts_unlabeled_prompt_input(self):
        from analysis.circuit_discovery import _validate_ablation_cases

        prompt = format_decision_prompt("What is 3 * 9?")
        parsed = _validate_ablation_cases([{"prompt": prompt, "is_tool": True}], CONFIG)
        assert parsed == [(prompt, True)]
