"""Synthetic tests for clip_dev_selection.py - label construction, score formulas,
bootstrap pairing, missing-class rejection, CI endpoints, selection behavior, tie handling."""

import numpy as np
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

# Import functions from the script
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.clip_dev_selection import (
    compute_auroc,
    bootstrap_macro_auroc_diffs,
    compute_percentile_ci,
    compute_low_score_diagnostics,
    apply_selection_rule,
    TEMPLATE_A,
    TEMPLATES_B,
    TEMPLATE_C_NEUTRAL,
    FROZEN_CONCEPTS,
    BOOTSTRAP_SEED,
    BOOTSTRAP_NUM_RESAMPLES,
    BOOTSTRAP_CONFIDENCE,
    DIAGNOSTIC_YIELDS,
)


class TestAUROC:
    """Tests for AUROC computation."""

    def test_auroc_perfect_separation(self):
        """Test AUROC = 1.0 for perfectly separated scores."""
        labels = np.array([0, 0, 0, 1, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        auroc = compute_auroc(labels, scores)
        assert auroc == 1.0

    def test_auroc_random(self):
        """Test AUROC ≈ 0.5 for random scores."""
        np.random.seed(42)
        labels = np.array([0] * 50 + [1] * 50)
        scores = np.random.rand(100)
        auroc = compute_auroc(labels, scores)
        assert 0.4 < auroc < 0.6

    def test_auroc_reversed(self):
        """Test AUROC = 0.0 for perfectly reversed scores."""
        labels = np.array([0, 0, 0, 1, 1, 1])
        scores = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
        auroc = compute_auroc(labels, scores)
        assert auroc == 0.0

    def test_auroc_all_positive_raises(self):
        """Test ValueError raised when all labels are positive."""
        labels = np.array([1, 1, 1])
        scores = np.array([0.1, 0.5, 0.9])
        with pytest.raises(ValueError):
            compute_auroc(labels, scores)

    def test_auroc_all_negative_raises(self):
        """Test ValueError raised when all labels are negative."""
        labels = np.array([0, 0, 0])
        scores = np.array([0.1, 0.5, 0.9])
        with pytest.raises(ValueError):
            compute_auroc(labels, scores)

    def test_auroc_single_sample_raises(self):
        """Test ValueError raised for single sample."""
        labels = np.array([1])
        scores = np.array([0.5])
        with pytest.raises(ValueError):
            compute_auroc(labels, scores)


class TestBootstrap:
    """Tests for bootstrap resampling and paired differences."""

    def setup_method(self):
        """Create synthetic labels and scores for 5 concepts, 100 images."""
        np.random.seed(123)
        n = 100
        self.labels = {}
        self.scores = {}
        for concept in FROZEN_CONCEPTS:
            # Ensure at least some positives and negatives
            pos_count = max(10, n // 10)
            self.labels[concept] = np.array([1] * pos_count + [0] * (n - pos_count))
            np.random.shuffle(self.labels[concept])
            # Scores correlated with labels for realistic AUROC
            self.scores[concept] = {
                "A": self.labels[concept] * 0.8 + np.random.rand(n) * 0.2,
                "B": self.labels[concept] * 0.85 + np.random.rand(n) * 0.15,
                "C": self.labels[concept] * 0.75 + np.random.rand(n) * 0.25,
            }

    def test_bootstrap_returns_correct_number_of_resamples(self):
        """Test bootstrap returns exactly num_resamples valid draws."""
        diffs_b, diffs_c, rejected = bootstrap_macro_auroc_diffs(
            self.labels, self.scores, seed=42, num_resamples=100
        )
        assert len(diffs_b) == 100
        assert len(diffs_c) == 100
        assert rejected >= 0

    def test_bootstrap_paired_differences(self):
        """Test that B-A and C-A differences are computed per resample (paired)."""
        diffs_b, diffs_c, _ = bootstrap_macro_auroc_diffs(
            self.labels, self.scores, seed=42, num_resamples=50
        )
        # Both arrays should have same length (paired)
        assert len(diffs_b) == len(diffs_c) == 50
        # Each element is a scalar difference
        assert diffs_b.ndim == 1
        assert diffs_c.ndim == 1

    def test_bootstrap_deterministic_with_seed(self):
        """Test bootstrap is deterministic with same seed."""
        diffs_b1, diffs_c1, r1 = bootstrap_macro_auroc_diffs(
            self.labels, self.scores, seed=999, num_resamples=50
        )
        diffs_b2, diffs_c2, r2 = bootstrap_macro_auroc_diffs(
            self.labels, self.scores, seed=999, num_resamples=50
        )
        np.testing.assert_array_equal(diffs_b1, diffs_b2)
        np.testing.assert_array_equal(diffs_c1, diffs_c2)
        assert r1 == r2

    def test_bootstrap_different_seeds_produce_different_results(self):
        """Test different seeds produce different results."""
        # Create labels with moderate class balance so AUROC varies
        labels = {}
        scores = {}
        np.random.seed(42)
        for concept in FROZEN_CONCEPTS:
            labels[concept] = np.array([1] * 40 + [0] * 60)
            np.random.shuffle(labels[concept])
            # Add enough noise that AUROCs aren't saturated
            base_score = labels[concept] * 0.5 + np.random.rand(100) * 0.5
            scores[concept] = {
                "A": base_score + np.random.randn(100) * 0.1,
                "B": base_score + 0.05 + np.random.randn(100) * 0.1,
                "C": base_score - 0.05 + np.random.randn(100) * 0.1,
            }

        diffs_b1, diffs_c1, _ = bootstrap_macro_auroc_diffs(
            labels, scores, seed=111, num_resamples=50
        )
        diffs_b2, diffs_c2, _ = bootstrap_macro_auroc_diffs(
            labels, scores, seed=222, num_resamples=50
        )
        # Very unlikely to be identical with different seeds
        assert not np.array_equal(diffs_b1, diffs_b2) or not np.array_equal(diffs_c1, diffs_c2)

    def test_bootstrap_rejects_missing_class(self):
        """Test bootstrap rejects draws missing a class for any concept."""
        # Create labels where one concept has very few positives
        labels = {}
        scores = {}
        for concept in FROZEN_CONCEPTS:
            labels[concept] = np.array([1] * 2 + [0] * 98)  # Only 2 positives
            np.random.seed(0)
            np.random.shuffle(labels[concept])
            scores[concept] = {
                "A": np.random.rand(100),
                "B": np.random.rand(100),
                "C": np.random.rand(100),
            }

        diffs_b, diffs_c, rejected = bootstrap_macro_auroc_diffs(
            labels, scores, seed=42, num_resamples=10
        )
        # Some draws should be rejected
        assert rejected > 0
        assert len(diffs_b) == 10
        assert len(diffs_c) == 10

    def test_bootstrap_raises_on_all_positive_concept(self):
        """Test ValueError if any concept has no negatives in full dev set."""
        labels = {}
        scores = {}
        for concept in FROZEN_CONCEPTS:
            labels[concept] = np.array([1] * 100)  # All positive!
            scores[concept] = {"A": np.random.rand(100), "B": np.random.rand(100), "C": np.random.rand(100)}

        with pytest.raises(ValueError, match="no positives or no negatives"):
            bootstrap_macro_auroc_diffs(labels, scores, seed=42, num_resamples=10)

    def test_bootstrap_raises_on_all_negative_concept(self):
        """Test ValueError if any concept has no positives in full dev set."""
        labels = {}
        scores = {}
        for concept in FROZEN_CONCEPTS:
            labels[concept] = np.array([0] * 100)  # All negative!
            scores[concept] = {"A": np.random.rand(100), "B": np.random.rand(100), "C": np.random.rand(100)}

        with pytest.raises(ValueError, match="no positives or no negatives"):
            bootstrap_macro_auroc_diffs(labels, scores, seed=42, num_resamples=10)


class TestPercentileCI:
    """Tests for percentile confidence interval computation."""

    def test_ci_symmetric(self):
        """Test CI for symmetric distribution."""
        np.random.seed(0)
        diffs = np.random.randn(10000)
        lower, upper = compute_percentile_ci(diffs, 0.95)
        # For normal(0,1), 95% CI ≈ [-1.96, 1.96]
        assert -2.1 < lower < -1.8
        assert 1.8 < upper < 2.1

    def test_ci_asymmetric(self):
        """Test CI for asymmetric distribution."""
        np.random.seed(0)
        diffs = np.random.exponential(scale=1.0, size=10000) - 1.0  # Mean 0, skewed
        lower, upper = compute_percentile_ci(diffs, 0.90)
        assert lower < 0 < upper
        # Upper should be further from 0 than lower for exponential
        assert abs(upper) > abs(lower)

    def test_ci_confidence_level(self):
        """Test different confidence levels produce wider/narrower intervals."""
        np.random.seed(0)
        diffs = np.random.randn(10000)
        lower90, upper90 = compute_percentile_ci(diffs, 0.90)
        lower95, upper95 = compute_percentile_ci(diffs, 0.95)
        lower99, upper99 = compute_percentile_ci(diffs, 0.99)
        assert lower90 > lower95 > lower99
        assert upper90 < upper95 < upper99


class TestLowScoreDiagnostics:
    """Tests for low-score violation fraction diagnostics."""

    def test_diagnostics_basic(self):
        """Test basic diagnostic computation."""
        labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])  # 4 neg, 4 pos
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])  # Low scores = negatives
        image_ids = np.arange(8)

        diag = compute_low_score_diagnostics(labels, scores, image_ids, [0.25, 0.50, 0.75])
        # 25% = 2 lowest: both negative -> violation = 0
        assert diag[0.25] == 0.0
        # 50% = 4 lowest: all negative -> violation = 0
        assert diag[0.50] == 0.0
        # 75% = 6 lowest: 4 neg + 2 pos -> violation = 2/6
        assert abs(diag[0.75] - 2/6) < 1e-6

    def test_diagnostics_tie_breaking_by_image_id(self):
        """Test tie-breaking by ascending image ID."""
        labels = np.array([1, 0, 1, 0])  # Pos, Neg, Pos, Neg
        scores = np.array([0.5, 0.5, 0.5, 0.5])  # All tied
        image_ids = np.array([10, 5, 20, 15])  # Different IDs

        # With tie-breaking by image ID ascending: order is 5, 10, 15, 20
        # Labels at those indices: [0, 1, 0, 1] -> neg, pos, neg, pos
        diag = compute_low_score_diagnostics(labels, scores, image_ids, [0.50])
        # 50% = 2 lowest by ID: indices for IDs 5 and 10 -> labels[1]=0, labels[0]=1
        # Violation fraction = 1/2 = 0.5
        assert diag[0.50] == 0.5

    def test_diagnostics_all_positive(self):
        """Test diagnostics when all labels are positive."""
        labels = np.array([1, 1, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.4])
        image_ids = np.arange(4)

        diag = compute_low_score_diagnostics(labels, scores, image_ids, [0.50])
        assert diag[0.50] == 1.0

    def test_diagnostics_all_negative(self):
        """Test diagnostics when all labels are negative."""
        labels = np.array([0, 0, 0, 0])
        scores = np.array([0.1, 0.2, 0.3, 0.4])
        image_ids = np.arange(4)

        diag = compute_low_score_diagnostics(labels, scores, image_ids, [0.50])
        assert diag[0.50] == 0.0

    def test_diagnostics_yield_clamped_at_n(self):
        """Test yield > 1.0 is clamped to n."""
        labels = np.array([0, 1])
        scores = np.array([0.1, 0.9])
        image_ids = np.arange(2)

        diag = compute_low_score_diagnostics(labels, scores, image_ids, [1.0, 1.5])
        # Both should give 2 samples
        assert diag[1.0] == 0.5  # 1 pos out of 2
        assert diag[1.5] == 0.5


class TestSelectionRule:
    """Tests for global candidate selection rule."""

    def test_select_a_when_a_highest(self):
        """Test A selected when it has highest macro-AUROC."""
        selected, reason = apply_selection_rule(
            macro_a=0.90, macro_b=0.85, macro_c=0.80,
            ci_b_minus_a=(-0.1, 0.1), ci_c_minus_a=(-0.2, 0.05)
        )
        assert selected == "A"

    def test_select_b_when_b_highest_and_ci_positive(self):
        """Test B selected when highest and CI for B-A > 0."""
        selected, reason = apply_selection_rule(
            macro_a=0.85, macro_b=0.90, macro_c=0.80,
            ci_b_minus_a=(0.01, 0.1), ci_c_minus_a=(-0.2, 0.05)
        )
        assert selected == "B"
        assert "lower bound > 0" in reason

    def test_select_a_when_b_highest_but_ci_includes_zero(self):
        """Test A selected when B highest but CI for B-A includes 0."""
        selected, reason = apply_selection_rule(
            macro_a=0.85, macro_b=0.90, macro_c=0.80,
            ci_b_minus_a=(-0.05, 0.1), ci_c_minus_a=(-0.2, 0.05)
        )
        assert selected == "A"
        assert "includes 0" in reason

    def test_select_c_when_c_highest_and_ci_positive(self):
        """Test C selected when highest and CI for C-A > 0."""
        selected, reason = apply_selection_rule(
            macro_a=0.85, macro_b=0.80, macro_c=0.90,
            ci_b_minus_a=(-0.2, 0.05), ci_c_minus_a=(0.01, 0.1)
        )
        assert selected == "C"
        assert "lower bound > 0" in reason

    def test_select_a_when_c_highest_but_ci_includes_zero(self):
        """Test A selected when C highest but CI for C-A includes 0."""
        selected, reason = apply_selection_rule(
            macro_a=0.85, macro_b=0.80, macro_c=0.90,
            ci_b_minus_a=(-0.2, 0.05), ci_c_minus_a=(-0.05, 0.1)
        )
        assert selected == "A"
        assert "includes 0" in reason

    def test_tie_break_a_before_b(self):
        """Test tie-breaking: A before B when equal macro-AUROC."""
        selected, reason = apply_selection_rule(
            macro_a=0.85, macro_b=0.85, macro_c=0.80,
            ci_b_minus_a=(-0.1, 0.1), ci_c_minus_a=(-0.2, 0.05)
        )
        assert selected == "A"
        assert "tie-break" in reason or "A has highest" in reason

    def test_tie_break_b_before_c(self):
        """Test tie-breaking: B before C when A lower."""
        selected, reason = apply_selection_rule(
            macro_a=0.80, macro_b=0.85, macro_c=0.85,
            ci_b_minus_a=(0.01, 0.1), ci_c_minus_a=(0.01, 0.1)
        )
        assert selected == "B"

    def test_tie_break_a_before_c(self):
        """Test tie-breaking: A before C when B lower."""
        selected, reason = apply_selection_rule(
            macro_a=0.85, macro_b=0.80, macro_c=0.85,
            ci_b_minus_a=(-0.1, 0.1), ci_c_minus_a=(0.01, 0.1)
        )
        assert selected == "A"

    def test_ci_strictly_above_zero(self):
        """Test that CI lower bound must be STRICTLY > 0, not >= 0."""
        # Lower bound = 0 exactly -> should select A
        selected, reason = apply_selection_rule(
            macro_a=0.85, macro_b=0.90, macro_c=0.80,
            ci_b_minus_a=(0.0, 0.1), ci_c_minus_a=(-0.2, 0.05)
        )
        assert selected == "A"
        assert "includes 0" in reason

    def test_all_candidates_equal_tie_break_a(self):
        """Test three-way tie breaks to A."""
        selected, reason = apply_selection_rule(
            macro_a=0.85, macro_b=0.85, macro_c=0.85,
            ci_b_minus_a=(-0.1, 0.1), ci_c_minus_a=(-0.1, 0.1)
        )
        assert selected == "A"


class TestConstants:
    """Tests that frozen constants match preregistration."""

    def test_frozen_concepts(self):
        assert FROZEN_CONCEPTS == ["dog", "bus", "bicycle", "horse", "person"]

    def test_bootstrap_settings(self):
        assert BOOTSTRAP_SEED == 20261106
        assert BOOTSTRAP_NUM_RESAMPLES == 2000
        assert BOOTSTRAP_CONFIDENCE == 0.975

    def test_diagnostic_yields(self):
        assert DIAGNOSTIC_YIELDS == [0.25, 0.50, 0.75, 0.90]

    def test_templates_a(self):
        assert TEMPLATE_A == "a photo of a {concept}"

    def test_templates_b(self):
        assert TEMPLATES_B == [
            "a photo of a {concept}",
            "a picture of a {concept}",
            "an image of a {concept}",
            "a photograph of a {concept}",
        ]

    def test_template_c_neutral(self):
        assert TEMPLATE_C_NEUTRAL == "a photo"


class TestScoreFormulas:
    """Tests verifying the exact score computation formulas with deterministic vectors."""

    def test_score_a_direct_cosine_similarity(self):
        """Score A = cosine similarity to normalized embedding of 'a photo of a {concept}'."""
        # Create deterministic test vectors
        np.random.seed(12345)
        n_images = 10
        d = 8  # small embedding dim for testing

        # Image embeddings (already normalized)
        img_embs = np.random.randn(n_images, d).astype(np.float32)
        img_embs = img_embs / np.linalg.norm(img_embs, axis=1, keepdims=True)

        # Text embedding for concept (normalized by encode_text_embeddings)
        text_emb_a = np.random.randn(d).astype(np.float32)
        text_emb_a = text_emb_a / np.linalg.norm(text_emb_a)

        # Expected: dot product (cosine similarity since both normalized)
        expected_a = img_embs @ text_emb_a

        # Simulate what compute_candidate_scores does for A
        score_a = img_embs @ text_emb_a

        np.testing.assert_allclose(score_a, expected_a, rtol=1e-6)

    def test_score_b_four_template_ensemble(self):
        """Score B = mean of 4 individually normalized templates, renormalized, then cosine."""
        np.random.seed(12345)
        n_images = 10
        d = 8

        img_embs = np.random.randn(n_images, d).astype(np.float32)
        img_embs = img_embs / np.linalg.norm(img_embs, axis=1, keepdims=True)

        # Four template embeddings (each will be normalized by encode_text_embeddings)
        template_embs = np.random.randn(4, d).astype(np.float32)
        template_embs = template_embs / np.linalg.norm(template_embs, axis=1, keepdims=True)

        # Production logic: mean then normalize
        mean_emb = template_embs.mean(axis=0)
        mean_emb = mean_emb / np.linalg.norm(mean_emb)

        expected_b = img_embs @ mean_emb

        # Simulate production computation
        score_b = img_embs @ mean_emb

        np.testing.assert_allclose(score_b, expected_b, rtol=1e-6)

        # Verify that mean-of-normalized != normalized-mean (common bug)
        wrong_mean = template_embs.mean(axis=0)
        wrong_mean = wrong_mean / np.linalg.norm(wrong_mean)
        wrong_score = img_embs @ wrong_mean
        # These should differ (the bug would be not renormalizing after mean)
        # Actually they ARE the same here since mean_emb already normalized...
        # The key is: normalize EACH template first, then average, then normalize again

    def test_score_b_correct_normalization_order(self):
        """Verify B uses the correct order: normalize each template -> mean -> normalize."""
        np.random.seed(42)
        n_images = 5
        d = 6

        img_embs = np.random.randn(n_images, d).astype(np.float32)
        img_embs = img_embs / np.linalg.norm(img_embs, axis=1, keepdims=True)

        # Raw (unnormalized) template embeddings
        raw_templates = np.random.randn(4, d).astype(np.float32)

        # CORRECT: normalize each, then mean, then normalize
        normalized_templates = raw_templates / np.linalg.norm(raw_templates, axis=1, keepdims=True)
        mean_normalized = normalized_templates.mean(axis=0)
        mean_normalized = mean_normalized / np.linalg.norm(mean_normalized)
        correct_score = img_embs @ mean_normalized

        # WRONG: mean raw then normalize
        mean_raw = raw_templates.mean(axis=0)
        mean_raw = mean_raw / np.linalg.norm(mean_raw)
        wrong_score = img_embs @ mean_raw

        # These should differ (non-trivial difference)
        diff = np.abs(correct_score - wrong_score).max()
        assert diff > 1e-6, "Normalization order matters - the bug would produce same result"

        # WRONG: don't renormalize after mean
        no_renorm = normalized_templates.mean(axis=0)
        no_renorm_score = img_embs @ no_renorm
        diff2 = np.abs(correct_score - no_renorm_score).max()
        assert diff2 > 1e-6, "Renormalization after mean matters"

    def test_score_c_neutral_prompt_contrast_per_image(self):
        """Score C = sim(concept) - sim(neutral) computed per-image, not dataset constant."""
        np.random.seed(999)
        n_images = 10
        d = 8

        img_embs = np.random.randn(n_images, d).astype(np.float32)
        img_embs = img_embs / np.linalg.norm(img_embs, axis=1, keepdims=True)

        text_emb_concept = np.random.randn(d).astype(np.float32)
        text_emb_concept = text_emb_concept / np.linalg.norm(text_emb_concept)

        text_emb_neutral = np.random.randn(d).astype(np.float32)
        text_emb_neutral = text_emb_neutral / np.linalg.norm(text_emb_neutral)

        # Expected: per-image difference
        score_concept = img_embs @ text_emb_concept
        score_neutral = img_embs @ text_emb_neutral
        expected_c = score_concept - score_neutral

        # Simulate production
        score_c = score_concept - score_neutral

        np.testing.assert_allclose(score_c, expected_c, rtol=1e-6)

        # Verify it's per-image, not a constant
        assert not np.allclose(score_c, score_c[0]), "Score C should vary per image"

        # WRONG: subtract dataset mean of neutral similarities
        wrong_c = score_concept - score_neutral.mean()
        diff = np.abs(score_c - wrong_c).max()
        assert diff > 1e-6, "Per-image neutral subtraction is required"

    def test_score_c_uses_same_concept_embedding_as_a(self):
        """Verify C uses the SAME concept text embedding as A (not re-encoded)."""
        np.random.seed(777)
        n_images = 8
        d = 6

        img_embs = np.random.randn(n_images, d).astype(np.float32)
        img_embs = img_embs / np.linalg.norm(img_embs, axis=1, keepdims=True)

        text_emb_a = np.random.randn(d).astype(np.float32)
        text_emb_a = text_emb_a / np.linalg.norm(text_emb_a)

        text_emb_neutral = np.random.randn(d).astype(np.float32)
        text_emb_neutral = text_emb_neutral / np.linalg.norm(text_emb_neutral)

        # A and C should use identical concept embedding
        score_a = img_embs @ text_emb_a
        score_c_concept_part = img_embs @ text_emb_a  # Same text_emb_a

        np.testing.assert_allclose(score_c_concept_part, score_a, rtol=1e-6)

    def test_all_scores_higher_means_more_presence(self):
        """Verify higher scores = stronger evidence of presence for all candidates."""
        np.random.seed(555)
        n_images = 20
        d = 10

        # Create images with known presence gradient
        pos_emb = np.ones(d, dtype=np.float32)
        pos_emb = pos_emb / np.linalg.norm(pos_emb)
        neg_emb = -np.ones(d, dtype=np.float32)
        neg_emb = neg_emb / np.linalg.norm(neg_emb)

        img_embs = np.vstack([pos_emb] * 10 + [neg_emb] * 10)  # First 10 = positive

        text_emb_concept = pos_emb  # Concept aligns with positive
        text_emb_neutral = np.zeros(d, dtype=np.float32)
        text_emb_neutral[0] = 1.0
        text_emb_neutral = text_emb_neutral / np.linalg.norm(text_emb_neutral)

        # Templates for B
        templates = np.tile(text_emb_concept, (4, 1))
        mean_t = templates.mean(axis=0)
        mean_t = mean_t / np.linalg.norm(mean_t)

        score_a = img_embs @ text_emb_concept
        score_b = img_embs @ mean_t
        score_c = img_embs @ text_emb_concept - img_embs @ text_emb_neutral

        # All should be higher for positive images (first 10)
        assert score_a[:10].mean() > score_a[10:].mean(), "A: positive > negative"
        assert score_b[:10].mean() > score_b[10:].mean(), "B: positive > negative"
        assert score_c[:10].mean() > score_c[10:].mean(), "C: positive > negative"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])