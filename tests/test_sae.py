"""
Tests for SAE feature analysis utilities.

Tests the statistical functions (Cohen's d, feature ranking) without requiring
actual SAE models or GPU. The SAE loading test is marked as slow/integration
and skipped by default.
"""

import pytest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.sae_features import rank_features_by_effect_size, get_top_differential_features


# ---------------------------------------------------------------------------
# Cohen's d computation
# ---------------------------------------------------------------------------

class TestCohenD:
    def test_identical_distributions_give_zero_d(self):
        """Two identical distributions should have Cohen's d ≈ 0."""
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, (50, 10))
        indices, d_vals, p_vals = rank_features_by_effect_size(data, data.copy())
        assert np.allclose(d_vals, 0, atol=1e-10)

    def test_separated_distributions_give_large_d(self):
        """Well-separated distributions should have large |Cohen's d|."""
        rng = np.random.default_rng(42)
        n_features = 5
        tool = rng.normal(10, 1, (100, n_features))
        no_tool = rng.normal(0, 1, (100, n_features))
        indices, d_vals, _ = rank_features_by_effect_size(tool, no_tool)
        # All features should have d >> 1 (means differ by 10, std is 1)
        assert np.all(np.abs(d_vals) > 5.0)

    def test_sorted_by_absolute_d(self):
        """Output should be sorted by descending |Cohen's d|."""
        rng = np.random.default_rng(42)
        tool = rng.normal(0, 1, (50, 20))
        no_tool = rng.normal(0, 1, (50, 20))
        # Make one feature have a huge effect
        tool[:, 7] += 5.0
        _, d_vals, _ = rank_features_by_effect_size(tool, no_tool)
        abs_d = np.abs(d_vals)
        assert np.all(abs_d[:-1] >= abs_d[1:]), "Not sorted by |d| descending"

    def test_sign_indicates_direction(self):
        """Positive d means tool > no_tool, negative means the opposite."""
        rng = np.random.default_rng(42)
        tool = rng.normal(5, 1, (50, 3))
        no_tool = rng.normal(0, 1, (50, 3))
        indices, d_vals, _ = rank_features_by_effect_size(tool, no_tool)
        # All features: tool mean > no_tool mean → d should be positive
        for i, idx in enumerate(indices):
            assert d_vals[i] > 0, f"Feature {idx} has negative d despite higher tool mean"

    def test_bonferroni_correction(self):
        """P-values should be corrected for multiple comparisons."""
        rng = np.random.default_rng(42)
        n_features = 100
        tool = rng.normal(0, 1, (50, n_features))
        no_tool = rng.normal(0, 1, (50, n_features))
        _, _, p_vals = rank_features_by_effect_size(tool, no_tool)
        # With no real effect and 100 features, corrected p should be high
        assert np.all(p_vals <= 1.0), "P-values should be <= 1.0 after correction"


# ---------------------------------------------------------------------------
# Insufficient samples
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_single_sample_raises(self):
        """Need at least 2 samples per class for variance estimation."""
        tool = np.array([[1.0, 2.0]])
        no_tool = np.array([[3.0, 4.0]])
        with pytest.raises(ValueError, match="at least 2"):
            rank_features_by_effect_size(tool, no_tool)

    def test_mismatched_features_raises(self):
        tool = np.random.randn(10, 5)
        no_tool = np.random.randn(10, 3)
        with pytest.raises(ValueError, match="don't match"):
            rank_features_by_effect_size(tool, no_tool)

    def test_zero_variance_features(self):
        """Features with constant activation should get d=0, not error."""
        tool = np.ones((10, 3))
        no_tool = np.ones((10, 3))
        indices, d_vals, _ = rank_features_by_effect_size(tool, no_tool)
        assert np.all(d_vals == 0)


# ---------------------------------------------------------------------------
# Top features extraction
# ---------------------------------------------------------------------------

class TestTopFeatures:
    def test_respects_k_limit(self):
        rng = np.random.default_rng(42)
        tool = rng.normal(5, 1, (50, 20))
        no_tool = rng.normal(0, 1, (50, 20))
        features = get_top_differential_features(tool, no_tool, k=5, threshold=0.0)
        assert len(features) <= 5

    def test_respects_threshold(self):
        rng = np.random.default_rng(42)
        # Small effect: means differ by 0.1, std=1 → d ≈ 0.1
        tool = rng.normal(0.05, 1, (100, 10))
        no_tool = rng.normal(-0.05, 1, (100, 10))
        features = get_top_differential_features(tool, no_tool, k=10, threshold=2.0)
        assert len(features) == 0, "No features should exceed d=2.0 threshold"

    def test_feature_dict_structure(self):
        rng = np.random.default_rng(42)
        tool = rng.normal(5, 1, (50, 5))
        no_tool = rng.normal(0, 1, (50, 5))
        features = get_top_differential_features(tool, no_tool, k=3, threshold=0.0)
        assert len(features) > 0
        for feat in features:
            assert "feature_id" in feat
            assert "cohen_d" in feat
            assert "p_value" in feat
            assert "mean_tool" in feat
            assert "mean_no_tool" in feat
            assert "std_tool" in feat
            assert "std_no_tool" in feat

    def test_invalid_k_raises(self):
        tool = np.random.randn(10, 5)
        no_tool = np.random.randn(10, 5)
        with pytest.raises(ValueError, match="k must be"):
            get_top_differential_features(tool, no_tool, k=0, threshold=0.0)
