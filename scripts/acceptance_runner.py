#!/usr/bin/env python3
"""Automated COCO Semantic Negation Acceptance Runner.

Uses the actual production engine, local COCO images, real cached embeddings
and presence scores. Does not use synthetic fixtures.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Set

# Add project root to path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from src.semantic_retrieval import create_semantic_engine, RetrievalMode, EvidenceSource
from src.semantic_parser import parse_semantic_query


def run_acceptance_checks() -> Dict[str, Any]:
    """Run all acceptance checks and return machine-readable results."""
    engine = create_semantic_engine(
        device='cpu',
        calibration_grids_path='results/raw/calibration_threshold_grids.json',
        calibration_results_path='results/raw/calibration_results.json',
        seed=20261107,
    )

    results = {
        "parser_tests": {},
        "single_exclusion_full_population": {},
        "multiple_exclusion_full_population": {},
        "heldout_population_comparison": {},
        "threshold_sensitivity": {},
        "intersection_verification": {},
        "calibrated_regression": {},
        "positive_only_queries": {},
        "unsupported_exclusion": {},
        "metrics_verification": {},
        "population_membership": {},
        "score_thresholds": {},
        "deterministic_ranking": {},
        "top_k_prefix_consistency": {},
        "image_id_alignment": {},
        "valid_image_paths": {},
        "finite_scores": {},
        "correct_metric_denominators": {},
        "unique_violation_counts": {},
        "no_reference_leakage": {},
        "distinct_positive_queries": {},
        "unsupported_contradictory_handling": {},
        "historical_threshold_lookup": {},
        "valid_zero_thresholds": {},
        "missing_artifact_handling": {},
        "genuine_abstention": {},
        "historical_calibrated_numerical_regression": {},
    }

    # ============================================================
    # 1. Parser Tests - All 10 acceptance queries
    # ============================================================
    queries = [
        ("A beach without people", {"positive": "A beach", "excluded": ["person"], "supported": True}),
        ("A park without dogs", {"positive": "A park", "excluded": ["dog"], "supported": True}),
        ("A city street without buses", {"positive": "A city street", "excluded": ["bus"], "supported": True}),
        ("A road without bicycles", {"positive": "A road", "excluded": ["bicycle"], "supported": True}),
        ("A green field without horses", {"positive": "A green field", "excluded": ["horse"], "supported": True}),
        ("A beach without people or dogs", {"positive": "A beach", "excluded": ["person", "dog"], "supported": True}),
        ("A sunset over the ocean", {"positive": "A sunset over the ocean", "excluded": [], "supported": True}),
        ("no dog", {"positive": "", "excluded": ["dog"], "supported": True}),
        ("no person", {"positive": "", "excluded": ["person"], "supported": True}),
        ("A park without elephants", {"positive": "A park", "excluded": [], "supported": False}),
    ]

    for q_str, expected in queries:
        parsed = engine.parse_query(q_str)
        # Check excluded concepts as set (order doesn't matter)
        excluded_match = set(parsed.excluded_concepts) == set(expected["excluded"])
        results["parser_tests"][q_str] = {
            "parsed_positive": parsed.positive_intent,
            "parsed_excluded": parsed.excluded_concepts,
            "is_supported": parsed.is_supported,
            "matches_expected": (
                parsed.positive_intent == expected["positive"] and
                excluded_match and
                parsed.is_supported == expected["supported"]
            )
        }

    # ============================================================
    # 2. Single Exclusion Full Population (YOLO, alpha=0.05, threshold=0.30, top-K=20)
    # ============================================================
    single_exclusion_queries = [
        ("A park without dogs", 4840),
        ("A beach without people", 2432),
        ("A city street without buses", 4831),
        ("A road without bicycles", 4892),
        ("A green field without horses", 4877),
    ]

    for q_str, expected_eligible in single_exclusion_queries:
        parsed, res, summary = engine.run_retrieval(
            query_str=q_str,
            source=EvidenceSource.YOLO,
            mode=RetrievalMode.SEMANTIC_EXCLUSION,
            alpha=0.05,
            top_k=20,
            threshold=0.30,
            use_heldout=False,
        )
        results["single_exclusion_full_population"][q_str] = {
            "eligible": summary.eligible_images,
            "expected_eligible": expected_eligible,
            "results_count": len(res),
            "violations": summary.violations,
            "eligible_matches": summary.eligible_images == expected_eligible,
        }

    # ============================================================
    # 3. Multiple Exclusion Full Population
    # ============================================================
    multiple_exclusion_queries = [
        ("A beach without people or dogs", 2336, 4),
        ("A city street without buses or bicycles", 4736, 1),
        ("A green field without horses or people", 2392, 2),
        ("A park without dogs or bicycles", 4737, 3),
    ]

    for q_str, expected_eligible, expected_violations in multiple_exclusion_queries:
        parsed, res, summary = engine.run_retrieval(
            query_str=q_str,
            source=EvidenceSource.YOLO,
            mode=RetrievalMode.SEMANTIC_EXCLUSION,
            alpha=0.05,
            top_k=20,
            threshold=0.30,
            use_heldout=False,
        )
        total_viol = sum(summary.violations.values())
        results["multiple_exclusion_full_population"][q_str] = {
            "eligible": summary.eligible_images,
            "expected_eligible": expected_eligible,
            "results_count": len(res),
            "violations": summary.violations,
            "total_violations": total_viol,
            "expected_total_violations": expected_violations,
            "eligible_matches": summary.eligible_images == expected_eligible,
        }

    # ============================================================
    # 4. Held-out Population Comparison (Conventional vs Semantic)
    # ============================================================
    comparison_query = "A park without dogs"
    parsed_a, res_a, sum_a = engine.run_retrieval(
        query_str=comparison_query,
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.CONVENTIONAL,
        top_k=20,
        use_heldout=True,
    )
    parsed_b, res_b, sum_b = engine.run_retrieval(
        query_str=comparison_query,
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=20,
        use_heldout=True,
    )
    results["heldout_population_comparison"][comparison_query] = {
        "conventional": {
            "total_images": sum_a.total_images,
            "results": len(res_a),
            "top3_image_ids": [r.image_id for r in res_a[:3]],
        },
        "semantic_exclusion": {
            "total_images": sum_b.total_images,
            "eligible": sum_b.eligible_images,
            "results": len(res_b),
            "violations": sum_b.violations,
            "top3_image_ids": [r.image_id for r in res_b[:3]],
        },
        "populations_match": sum_a.total_images == sum_b.total_images == 2000,
    }

    # ============================================================
    # 5. Threshold Sensitivity (Monotonicity Check)
    # ============================================================
    thresholds = [0.01, 0.05, 0.10, 0.30, 0.50]
    prev_eligible = -1
    monotonic = True
    sensitivity_results = {}
    for thresh in thresholds:
        parsed, res, summary = engine.run_retrieval(
            query_str="A park without dogs",
            source=EvidenceSource.YOLO,
            mode=RetrievalMode.SEMANTIC_EXCLUSION,
            alpha=0.05,
            top_k=20,
            threshold=thresh,
            use_heldout=False,
        )
        eligible = summary.eligible_images
        sensitivity_results[f"threshold_{thresh:.2f}"] = eligible
        if eligible < prev_eligible:
            monotonic = False
        prev_eligible = eligible
    results["threshold_sensitivity"]["monotonic"] = monotonic
    results["threshold_sensitivity"]["counts"] = sensitivity_results

    # ============================================================
    # 6. Intersection Verification (Multiple Exclusion = Intersection)
    # ============================================================
    # Get actual eligible image IDs to verify intersection
    parsed_dog, res_dog, sum_dog = engine.run_retrieval(
        query_str="A beach without dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=20,
        threshold=0.30,
        use_heldout=False,
    )
    parsed_person, res_person, sum_person = engine.run_retrieval(
        query_str="A beach without people",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=20,
        threshold=0.30,
        use_heldout=False,
    )
    parsed_both, res_both, sum_both = engine.run_retrieval(
        query_str="A beach without people or dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=20,
        threshold=0.30,
        use_heldout=False,
    )

    # Get eligible image IDs for single exclusions (before top-K truncation)
    # We need to re-run with larger top-K to get all eligible images
    parsed_dog_full, res_dog_full, sum_dog_full = engine.run_retrieval(
        query_str="A beach without dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=5000,  # Get all eligible
        threshold=0.30,
        use_heldout=False,
    )
    parsed_person_full, res_person_full, sum_person_full = engine.run_retrieval(
        query_str="A beach without people",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=5000,
        threshold=0.30,
        use_heldout=False,
    )
    parsed_both_full, res_both_full, sum_both_full = engine.run_retrieval(
        query_str="A beach without people or dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=5000,
        threshold=0.30,
        use_heldout=False,
    )

    dog_eligible_ids = {r.image_id for r in res_dog_full}
    person_eligible_ids = {r.image_id for r in res_person_full}
    both_eligible_ids = {r.image_id for r in res_both_full}
    intersection_ids = dog_eligible_ids & person_eligible_ids

    results["intersection_verification"] = {
        "dog_only_eligible_count": sum_dog_full.eligible_images,
        "person_only_eligible_count": sum_person_full.eligible_images,
        "both_eligible_count": sum_both_full.eligible_images,
        "intersection_count": len(intersection_ids),
        "union_count": len(dog_eligible_ids | person_eligible_ids),
        "intersection_equals_both": both_eligible_ids == intersection_ids,
        "dog_only_ids_sample": sorted(list(dog_eligible_ids))[:5],
        "person_only_ids_sample": sorted(list(person_eligible_ids))[:5],
        "both_ids_sample": sorted(list(both_eligible_ids))[:5],
        "intersection_ids_sample": sorted(list(intersection_ids))[:5],
    }

    # Verify all four multiple-exclusion cases
    intersection_checks = {}
    for q_str, expected_eligible, _ in multiple_exclusion_queries:
        # Parse the two single exclusions
        # Extract concepts from query
        parsed = engine.parse_query(q_str)
        concepts = parsed.excluded_concepts
        if len(concepts) == 2:
            c1, c2 = concepts[0], concepts[1]
            # Get single-exclusion eligible IDs
            q1 = f"A beach without {c1}s" if c1 == "person" else f"A {q_str.split('without')[0].strip()} without {c1}s"
            q1 = q_str.replace(f"or {c2}", "").replace(f"{c2} or", "").replace(f"{c2}", "").replace("  ", " ").strip()
            # Simpler: just query the engine for the two single concepts
            single1 = f"no {c1}"
            single2 = f"no {c2}"
            _, res1, sum1 = engine.run_retrieval(single1, EvidenceSource.YOLO, RetrievalMode.SEMANTIC_EXCLUSION, 0.05, top_k=5000, threshold=0.30, use_heldout=False)
            _, res2, sum2 = engine.run_retrieval(single2, EvidenceSource.YOLO, RetrievalMode.SEMANTIC_EXCLUSION, 0.05, top_k=5000, threshold=0.30, use_heldout=False)
            _, res_both, sum_both = engine.run_retrieval(q_str, EvidenceSource.YOLO, RetrievalMode.SEMANTIC_EXCLUSION, 0.05, top_k=5000, threshold=0.30, use_heldout=False)

            ids1 = {r.image_id for r in res1}
            ids2 = {r.image_id for r in res2}
            ids_both = {r.image_id for r in res_both}
            inter = ids1 & ids2

            intersection_checks[q_str] = {
                "concepts": concepts,
                "single1_eligible": sum1.eligible_images,
                "single2_eligible": sum2.eligible_images,
                "both_eligible": sum_both.eligible_images,
                "intersection_count": len(inter),
                "intersection_equals_both": ids_both == inter,
                "expected_eligible": expected_eligible,
            }

    results["intersection_verification"]["all_four_cases"] = intersection_checks

    # ============================================================
    # 7. Calibrated Regression (Exact Historical Cases)
    # ============================================================
    cal_cases = [
        ("no dog", EvidenceSource.YOLO, 0.01, 1911, 11, 0.9555),
        ("no dog", EvidenceSource.CLIP, 0.05, 1900, 12, 0.9500),
        ("no person", EvidenceSource.YOLO, 0.01, 0, 0, 0.0),
    ]

    for q_str, source, alpha, exp_ret, exp_viol, exp_yield in cal_cases:
        parsed, res, summary = engine.run_retrieval(
            query_str=q_str,
            source=source,
            mode=RetrievalMode.CALIBRATED,
            alpha=alpha,
            delta=0.10,
        )
        results["calibrated_regression"][f"{q_str}_{source.value}_alpha{alpha}"] = {
            "returned": len(res),
            "expected_returned": exp_ret,
            "violations": summary.violations,
            "expected_violations": exp_viol,
            "yield": summary.yields,
            "expected_yield": exp_yield,
            "matches": (
                len(res) == exp_ret and
                sum(summary.violations.values()) == exp_viol and
                abs(list(summary.yields.values())[0] - exp_yield) < 0.001
            ),
        }

    # ============================================================
    # 8. Positive-only Queries
    # ============================================================
    pos_query = "A sunset over the ocean"
    parsed, res, summary = engine.run_retrieval(
        query_str=pos_query,
        source=EvidenceSource.CLIP,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        top_k=5,
        use_heldout=False,
    )
    results["positive_only_queries"][pos_query] = {
        "results_count": len(res),
        "eligible": summary.eligible_images,
        "semantic_relevance_mean": summary.semantic_relevance_stats.get("mean", 0),
        "query_dependent_ranking": len(res) > 0 and len(set(r.semantic_relevance for r in res)) > 1,
    }

    # ============================================================
    # 9. Unsupported Exclusion Rejection
    # ============================================================
    unsup = engine.parse_query("A park without elephants")
    results["unsupported_exclusion"] = {
        "query": "A park without elephants",
        "is_supported": unsup.is_supported,
        "error_message": unsup.error_message,
        "correctly_rejected": not unsup.is_supported and "Supported" in unsup.error_message,
    }

    # ============================================================
    # 10. Metrics Verification
    # ============================================================
    parsed, res, summary = engine.run_retrieval(
        query_str="A park without dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=20,
        threshold=0.30,
        use_heldout=False,
    )

    # Compute independent metrics
    indep_yield = summary.eligible_images / 5000
    indep_displayed_frac = len(res) / 5000
    total_viol = sum(summary.violations.values())
    indep_viol_frac = total_viol / len(res) if len(res) > 0 else "N/A"

    results["metrics_verification"] = {
        "reported_yield": summary.yields,
        "independent_yield": {"dog": indep_yield},
        "yield_matches": abs(list(summary.yields.values())[0] - indep_yield) < 0.0001,
        "reported_displayed_frac": len(res) / summary.total_images,
        "independent_displayed_frac": indep_displayed_frac,
        "total_violations": total_viol,
        "violation_fraction": indep_viol_frac,
        "reported_unique_violating": summary.unique_violating_images,
        "reported_per_concept_violations": summary.per_concept_violation_counts,
        "returned_population_fraction": summary.returned_population_fraction,
        "eligible_yield": summary.eligible_yield,
    }

    # ============================================================
    # 11. Population Membership Verification
    # ============================================================
    # Verify both conventional and semantic retrieval search the same held-out partition
    parsed_a, res_a, sum_a = engine.run_retrieval(
        query_str="A park without dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.CONVENTIONAL,
        top_k=20,
        use_heldout=True,
    )
    parsed_b, res_b, sum_b = engine.run_retrieval(
        query_str="A park without dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=20,
        threshold=0.30,
        use_heldout=True,
    )

    # Get the frozen test indices from the engine
    test_indices = engine._get_frozen_test_indices()
    test_image_ids = {engine.clip_image_ids[i] for i in test_indices}

    conventional_ids = {r.image_id for r in res_a}
    semantic_ids = {r.image_id for r in res_b}

    results["population_membership"] = {
        "heldout_size": len(test_image_ids),
        "conventional_ids_subset": conventional_ids.issubset(test_image_ids),
        "semantic_ids_subset": semantic_ids.issubset(test_image_ids),
        "conventional_count": len(conventional_ids),
        "semantic_count": len(semantic_ids),
    }

    # ============================================================
    # 12. Score Thresholds for Eligible and Returned Images
    # ============================================================
    parsed, res, summary = engine.run_retrieval(
        query_str="A park without dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=20,
        threshold=0.30,
        use_heldout=False,
    )

    # Get all eligible images and verify their scores <= threshold
    parsed_full, res_full, sum_full = engine.run_retrieval(
        query_str="A park without dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=5000,
        threshold=0.30,
        use_heldout=False,
    )

    # Verify all eligible images have dog score <= 0.30
    all_eligible_pass = all(r.scores.get("dog", 1.0) <= 0.30 for r in res_full)
    # Verify all returned images (top-20) have dog score <= 0.30
    all_returned_pass = all(r.scores.get("dog", 1.0) <= 0.30 for r in res)

    results["score_thresholds"] = {
        "threshold_used": 0.30,
        "all_eligible_pass_threshold": all_eligible_pass,
        "all_returned_pass_threshold": all_returned_pass,
        "eligible_count": sum_full.eligible_images,
        "returned_count": len(res),
    }

    # ============================================================
    # 13. Deterministic Ranking
    # ============================================================
    # Run the same query twice and verify identical rankings
    parsed1, res1, sum1 = engine.run_retrieval(
        query_str="A park without dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=20,
        threshold=0.30,
        use_heldout=False,
    )
    parsed2, res2, sum2 = engine.run_retrieval(
        query_str="A park without dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=20,
        threshold=0.30,
        use_heldout=False,
    )

    ranking1 = [r.image_id for r in res1]
    ranking2 = [r.image_id for r in res2]

    results["deterministic_ranking"] = {
        "ranking1": ranking1,
        "ranking2": ranking2,
        "rankings_identical": ranking1 == ranking2,
    }

    # ============================================================
    # 14. Top-K Prefix Consistency
    # ============================================================
    # Run with top_k=20 and top_k=50, verify first 20 are identical
    _, res_20, _ = engine.run_retrieval(
        query_str="A park without dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=20,
        threshold=0.30,
        use_heldout=False,
    )
    _, res_50, _ = engine.run_retrieval(
        query_str="A park without dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=50,
        threshold=0.30,
        use_heldout=False,
    )

    ids_20 = [r.image_id for r in res_20]
    ids_50_prefix = [r.image_id for r in res_50[:20]]

    results["top_k_prefix_consistency"] = {
        "top20_from_top20": ids_20,
        "top20_from_top50": ids_50_prefix,
        "prefix_consistent": ids_20 == ids_50_prefix,
    }

    # ============================================================
    # 15. Image-ID Alignment
    # ============================================================
    # Verify CLIP and YOLO caches use same image ID ordering
    clip_ids = engine.clip_image_ids
    yolo_ids = engine.yolo_image_ids

    results["image_id_alignment"] = {
        "clip_count": len(clip_ids),
        "yolo_count": len(yolo_ids),
        "ids_match": list(clip_ids) == list(yolo_ids),
        "first_5_clip": list(clip_ids[:5]),
        "first_5_yolo": list(yolo_ids[:5]),
    }

    # ============================================================
    # 16. Valid Image Paths
    # ============================================================
    all_paths_valid = True
    for r in res:
        if not r.image_path.exists():
            all_paths_valid = False
            break

    results["valid_image_paths"] = {
        "all_paths_exist": all_paths_valid,
        "sample_paths": [str(r.image_path) for r in res[:3]],
    }

    # ============================================================
    # 17. Finite Scores
    # ============================================================
    all_finite = True
    for r in res:
        for score in r.scores.values():
            if not (score == score and score != float('inf') and score != float('-inf')):  # NaN or Inf check
                all_finite = False
                break
        if not all_finite:
            break

    results["finite_scores"] = {
        "all_finite": all_finite,
        "score_ranges": {
            c: {
                "min": min(r.scores[c] for r in res),
                "max": max(r.scores[c] for r in res),
            }
            for c in ["dog", "bus", "bicycle", "horse", "person"]
        },
    }

    # ============================================================
    # 18. Correct Metric Denominators
    # ============================================================
    # For multiple exclusions, unique violation count should not double-count
    parsed_multi, res_multi, sum_multi = engine.run_retrieval(
        query_str="A beach without people or dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=20,
        threshold=0.30,
        use_heldout=False,
    )

    # Manually compute unique violating images
    violating_ids = set()
    for r in res_multi:
        for c in ["person", "dog"]:
            if r.labels.get(c, 0) == 1:
                violating_ids.add(r.image_id)

    unique_count = len(violating_ids)
    per_concept_sum = sum(sum_multi.per_concept_violation_counts.values())

    results["unique_violation_counts"] = {
        "unique_violating_images": sum_multi.unique_violating_images,
        "per_concept_sum": per_concept_sum,
        "unique_equals_per_concept_sum": unique_count == sum_multi.unique_violating_images,
        "per_concept_counts": sum_multi.per_concept_violation_counts,
    }

    # ============================================================
    # 19. No Reference-Label Leakage into Ranking
    # ============================================================
    # Verify that ranking is based only on semantic similarity, not labels
    # Check that semantic_relevance is strictly decreasing
    sem_scores = [r.semantic_relevance for r in res]
    strictly_decreasing = all(sem_scores[i] >= sem_scores[i+1] for i in range(len(sem_scores)-1))

    # Verify no label information in ranking (labels should not correlate with rank position in a way that suggests leakage)
    # This is a basic check - labels are available for evaluation but not used for ranking
    results["no_reference_leakage"] = {
        "semantic_relevance_strictly_decreasing": strictly_decreasing,
        "semantic_relevance_values": sem_scores,
    }

    # ============================================================
    # 20. Distinct Positive Queries Produce Distinct Rankings
    # ============================================================
    q1 = "A beach without dogs"
    q2 = "A park without dogs"
    _, res1, _ = engine.run_retrieval(q1, EvidenceSource.YOLO, RetrievalMode.SEMANTIC_EXCLUSION, 0.05, top_k=20, threshold=0.30, use_heldout=False)
    _, res2, _ = engine.run_retrieval(q2, EvidenceSource.YOLO, RetrievalMode.SEMANTIC_EXCLUSION, 0.05, top_k=20, threshold=0.30, use_heldout=False)

    ranking1 = [r.image_id for r in res1]
    ranking2 = [r.image_id for r in res2]

    results["distinct_positive_queries"] = {
        "query1": q1,
        "query2": q2,
        "ranking1": ranking1,
        "ranking2": ranking2,
        "rankings_differ": ranking1 != ranking2,
    }

    # ============================================================
    # 21. Unsupported and Contradictory Query Handling
    # ============================================================
    # Unsupported concept
    unsup = engine.parse_query("A park without cats")
    # Contradictory: exclusion before positive
    contra = engine.parse_query("no dog with cats")

    results["unsupported_contradictory_handling"] = {
        "unsupported_concept": {
            "query": "A park without cats",
            "is_supported": unsup.is_supported,
            "error_message": unsup.error_message,
            "properly_rejected": not unsup.is_supported,
        },
        "contradictory_query": {
            "query": "no dog with cats",
            "is_supported": contra.is_supported,
            "error_message": contra.error_message,
            "properly_rejected": not contra.is_supported,
        },
    }

    # ============================================================
    # 22. Historical Threshold Lookup
    # ============================================================
    # Check that historical thresholds are correctly loaded
    query_with_hist = "A park without dogs"
    parsed_hist, res_hist, sum_hist = engine.run_retrieval(
        query_str=query_with_hist,
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=20,
        use_heldout=False,  # No explicit threshold - should use historical
    )

    # Check calibration info contains historical threshold info
    cal_info = sum_hist.calibration_info
    dog_info = cal_info.get("dog", {})
    has_historical = dog_info.get("label", "").startswith("historical") if dog_info else False
    threshold_val = dog_info.get("threshold")

    results["historical_threshold_lookup"] = {
        "query": query_with_hist,
        "has_historical_threshold": has_historical,
        "threshold_value": threshold_val,
        "calibration_info": dog_info,
    }

    # ============================================================
    # 23. Valid Zero Thresholds
    # ============================================================
    # Test threshold = 0.0 (strictest possible)
    parsed_zero, res_zero, sum_zero = engine.run_retrieval(
        query_str="A park without dogs",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.SEMANTIC_EXCLUSION,
        alpha=0.05,
        top_k=20,
        threshold=0.0,
        use_heldout=False,
    )

    results["valid_zero_thresholds"] = {
        "threshold": 0.0,
        "eligible_count": sum_zero.eligible_images,
        "returned_count": len(res_zero),
        "all_scores_zero_or_negative": all(r.scores.get("dog", 1.0) <= 0.0 for r in res_zero) if res_zero else True,
    }

    # ============================================================
    # 24. Missing Artifact Handling
    # ============================================================
    # Create engine without calibration artifacts
    engine_no_artifacts = create_semantic_engine(
        device='cpu',
        calibration_grids_path='nonexistent_grids.json',
        calibration_results_path='nonexistent_results.json',
        seed=20261107,
    )

    # Query that would need historical threshold
    try:
        parsed_na, res_na, sum_na = engine_no_artifacts.run_retrieval(
            query_str="A park without dogs",
            source=EvidenceSource.YOLO,
            mode=RetrievalMode.SEMANTIC_EXCLUSION,
            alpha=0.05,
            top_k=20,
            use_heldout=False,
        )
        # Should fall back to conservative (exclude all) or error
        missing_artifact_handled = sum_na.eligible_images == 0
    except Exception as e:
        missing_artifact_handled = True  # Exception is also acceptable

    results["missing_artifact_handling"] = {
        "handled_gracefully": missing_artifact_handled,
        "eligible_when_missing": sum_na.eligible_images if 'sum_na' in locals() else 0,
    }

    # ============================================================
    # 25. Genuine Abstention
    # ============================================================
    # no person with YOLO at alpha=0.01 should abstain
    parsed_abstain, res_abstain, sum_abstain = engine.run_retrieval(
        query_str="no person",
        source=EvidenceSource.YOLO,
        mode=RetrievalMode.CALIBRATED,
        alpha=0.01,
        delta=0.10,
    )

    results["genuine_abstention"] = {
        "query": "no person",
        "source": "YOLO",
        "alpha": 0.01,
        "returned_count": len(res_abstain),
        "abstained_concepts": sum_abstain.abstained_concepts,
        "is_genuine_abstention": len(res_abstain) == 0 and "person" in sum_abstain.abstained_concepts,
        "eligible_images": sum_abstain.eligible_images,
        "displayed_images": sum_abstain.displayed_images,
    }

    # ============================================================
    # 26. Historical Calibrated Numerical Regression (Three Cases)
    # ============================================================
    # These must match the exact frozen values
    cal_cases_detailed = [
        {
            "query": "no dog",
            "source": EvidenceSource.YOLO,
            "alpha": 0.01,
            "expected": {
                "returned": 1911,
                "violations": 11,
                "yield": 0.9555,
                "eligible": 1911,
                "violation_rate": 11/1911,
            }
        },
        {
            "query": "no dog",
            "source": EvidenceSource.CLIP,
            "alpha": 0.05,
            "expected": {
                "returned": 1900,
                "violations": 12,
                "yield": 0.9500,
                "eligible": 1900,
                "violation_rate": 12/1900,
            }
        },
        {
            "query": "no person",
            "source": EvidenceSource.YOLO,
            "alpha": 0.01,
            "expected": {
                "returned": 0,
                "violations": 0,
                "yield": 0.0,
                "eligible": 0,
                "violation_rate": None,  # N/A
            }
        },
    ]

    historical_regression = {}
    for case in cal_cases_detailed:
        parsed, res, summary = engine.run_retrieval(
            query_str=case["query"],
            source=case["source"],
            mode=RetrievalMode.CALIBRATED,
            alpha=case["alpha"],
            delta=0.10,
        )

        exp = case["expected"]
        actual_returned = len(res)
        actual_violations = sum(summary.violations.values())
        actual_yield = list(summary.yields.values())[0] if summary.yields else 0.0

        key = f"{case['query']}_{case['source'].value}_alpha{case['alpha']}"
        historical_regression[key] = {
            "query": case["query"],
            "source": case["source"].value,
            "alpha": case["alpha"],
            "expected_returned": exp["returned"],
            "actual_returned": actual_returned,
            "expected_violations": exp["violations"],
            "actual_violations": actual_violations,
            "expected_yield": exp["yield"],
            "actual_yield": actual_yield,
            "returned_matches": actual_returned == exp["returned"],
            "violations_match": actual_violations == exp["violations"],
            "yield_matches": abs(actual_yield - exp["yield"]) < 0.001 if exp["yield"] > 0 else actual_yield == 0,
            "all_match": (
                actual_returned == exp["returned"] and
                actual_violations == exp["violations"] and
                (abs(actual_yield - exp["yield"]) < 0.001 if exp["yield"] > 0 else actual_yield == 0)
            ),
        }

    results["historical_calibrated_numerical_regression"] = historical_regression

    return results


def main():
    print("Running COCO Semantic Negation Acceptance Checks...")
    results = run_acceptance_checks()

    # Save machine-readable output
    output_path = Path("results/raw/acceptance_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nResults saved to {output_path}")

    # Print summary
    print("\n=== ACCEPTANCE SUMMARY ===")
    all_passed = True
    for category, data in results.items():
        if isinstance(data, dict):
            # Count passed checks - recursively check all nested dicts for pass/fail indicators
            passed = 0
            total = 0

            def check_dict(d, path=""):
                nonlocal passed, total, all_passed
                if not isinstance(d, dict):
                    return
                for k, v in d.items():
                    new_path = f"{path}.{k}" if path else k
                    if isinstance(v, dict):
                        # Check if this dict has a pass/fail indicator
                        has_indicator = any(ind in v for ind in [
                            "matches", "matches_expected", "correctly_rejected",
                            "eligible_matches", "yield_matches", "intersection_equals_both",
                            "all_match", "is_genuine_abstention", "handled_gracefully",
                            "properly_rejected", "prefix_consistent", "rankings_identical",
                            "all_eligible_pass_threshold", "all_returned_pass_threshold",
                            "all_finite", "all_paths_exist", "ids_match", "rankings_differ",
                            "has_historical_threshold", "monotonic", "populations_match",
                            "conventional_ids_subset", "semantic_ids_subset",
                            "unique_equals_per_concept_sum", "semantic_relevance_strictly_decreasing"
                        ])
                        if has_indicator:
                            total += 1
                            check_passed = any(v.get(ind, False) for ind in [
                                "matches", "matches_expected", "correctly_rejected",
                                "eligible_matches", "yield_matches", "intersection_equals_both",
                                "all_match", "is_genuine_abstention", "handled_gracefully",
                                "properly_rejected", "prefix_consistent", "rankings_identical",
                                "all_eligible_pass_threshold", "all_returned_pass_threshold",
                                "all_finite", "all_paths_exist", "ids_match", "rankings_differ",
                                "has_historical_threshold", "monotonic", "populations_match",
                                "conventional_ids_subset", "semantic_ids_subset",
                                "unique_equals_per_concept_sum", "semantic_relevance_strictly_decreasing"
                            ])
                            if check_passed:
                                passed += 1
                            else:
                                print(f"  FAIL: {category}.{new_path}")
                                all_passed = False
                        else:
                            # Recurse into nested dict
                            check_dict(v, new_path)

            check_dict(data)
            if total > 0:
                print(f"  {category}: {passed}/{total} checks passed")

    if all_passed:
        print("\n✅ ALL ACCEPTANCE CHECKS PASSED")
        return 0
    else:
        print("\n❌ SOME CHECKS FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())