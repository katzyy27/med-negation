#!/usr/bin/env python3
"""
Missing baseline experiments for Med-Negation COCO Stage A.

Experiments:
1. Standard CLIP negated-query baseline ("a photo with no {concept}")
2. Return-all baseline
3. Uncalibrated presence-score filtering (fixed thresholds)
4. Risk-yield comparisons across retrieval methods
5. Component ablations (CLIP vs YOLO vs Combined)
"""

import json
import numpy as np
import os
from pathlib import Path
from collections import defaultdict
from scipy import stats
import hashlib

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mimic_transfer_eval import (
    clopper_pearson_upper_bound,
    clopper_pearson_lower_bound,
    clopper_pearson_two_sided,
    LabelPolicy,
    Decision,
    generate_synthetic_mimic_cohort,
    fnv1a_32,
    select_option2_image,
    verify_artifact_manifest,
    verify_threshold_values,
)
from src.calibrate import (
    certify_threshold,
    generate_fixed_threshold_grid,
    run_calibration_single,
    ThresholdGrid,
    CalibrationResult,
)
from src.presence_scores import load_clip_cache, load_yolo_cache
from scripts.clip_dev_selection import load_dev_data, FROZEN_CONCEPTS
from src.constants import (
    coco_cache_dir,
    clip_cache_name,
    yolo_cache_name,
    clip_model,
    clip_pretrained,
)


try:
    import open_clip
    import torch
    OPEN_CLIP_AVAILABLE = True
except ImportError:
    OPEN_CLIP_AVAILABLE = False


def load_all_coco_data():
    """Load all COCO data needed for experiments."""
    clip_embeddings, clip_image_ids = load_clip_cache(coco_cache_dir, clip_cache_name)
    yolo_scores, yolo_image_ids, yolo_class_names = load_yolo_cache(coco_cache_dir, yolo_cache_name)
    assert np.array_equal(clip_image_ids, yolo_image_ids), "CLIP and YOLO image IDs don't match"

    concept_to_class_idx = {name: i for i, name in enumerate(yolo_class_names)}

    dev_image_ids, dev_labels = load_dev_data()
    dev_set = set(dev_image_ids)

    from pycocotools.coco import COCO
    from src.constants import coco_annotations
    coco = COCO(str(coco_annotations))
    cat_ids = coco.getCatIds(catNms=FROZEN_CONCEPTS)
    cat_name_to_id = {coco.loadCats(cid)[0]["name"]: cid for cid in cat_ids}

    all_labels = {}
    for concept in FROZEN_CONCEPTS:
        cat_id = cat_name_to_id[concept]
        pos_img_ids = set(coco.getImgIds(catIds=[cat_id]))
        all_labels[concept] = np.array([1 if img_id in pos_img_ids else 0 for img_id in clip_image_ids], dtype=np.int32)

    return clip_embeddings, clip_image_ids, yolo_scores, concept_to_class_idx, all_labels, dev_set


def compute_clip_candidate_a_scores(image_embeddings, device="cuda"):
    """Candidate A: direct cosine similarity to 'a photo of a {concept}'"""
    if not OPEN_CLIP_AVAILABLE:
        return None
    import torch
    model, _, _ = open_clip.create_model_and_transforms(
        clip_model, pretrained=clip_pretrained, device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(clip_model)
    from scripts.clip_dev_selection import TEMPLATE_A, FROZEN_CONCEPTS
    concept_texts = [TEMPLATE_A.format(concept=c) for c in FROZEN_CONCEPTS]

    with torch.no_grad():
        tokens = tokenizer(concept_texts).to(device)
        text_emb = model.encode_text(tokens)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
    text_emb = text_emb.cpu().numpy().astype(np.float32)

    scores = {}
    for i, concept in enumerate(FROZEN_CONCEPTS):
        scores[concept] = image_embeddings @ text_emb[i]

    return scores


def compute_clip_negated_scores(image_embeddings, device="cuda"):
    """Standard CLIP negated-query baseline: 'a photo with no {concept}'"""
    if not OPEN_CLIP_AVAILABLE:
        return None
    import torch
    model, _, _ = open_clip.create_model_and_transforms(
        clip_model, pretrained=clip_pretrained, device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(clip_model)
    neg_texts = [f"a photo with no {c}" for c in FROZEN_CONCEPTS]
    with torch.no_grad():
        tokens = tokenizer(neg_texts).to(device)
        text_emb = model.encode_text(tokens)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
    text_emb = text_emb.cpu().numpy().astype(np.float32)
    scores = {}
    for i, concept in enumerate(FROZEN_CONCEPTS):
        scores[concept] = -(image_embeddings @ text_emb[i])
    return scores


def run_return_all_baseline(labels_dict):
    """Return-all baseline: return all images, measure violation rate."""
    results = {}
    for concept, labels in labels_dict.items():
        n_total = len(labels)
        n_pos = int(labels.sum())
        results[concept] = {
            "method": "return_all",
            "n_returned": n_total,
            "n_violations": n_pos,
            "yield": 1.0,
            "violation_rate": n_pos / n_total if n_total > 0 else 0,
            "n_total": n_total
        }
    return results


def evaluate_method(scores, labels, concept, threshold, alpha=0.1, delta=0.1):
    """Evaluate a method with Clopper-Pearson bounds."""
    returned_mask = scores <= threshold
    n_returned = int(np.sum(returned_mask))
    n_violations = int(np.sum(labels[returned_mask])) if n_returned > 0 else 0
    n_total = len(labels)

    if n_returned == 0:
        violation_rate = None
        ub = 1.0
        lb = 0.0
    else:
        violation_rate = n_violations / n_returned
        ub = clopper_pearson_upper_bound(n_violations, n_returned, 1.0 - delta)
        lb, ub2 = clopper_pearson_two_sided(n_violations, n_returned, 0.95)

    # Clopper-Pearson one-sided 90% UB
    cp_ub = clopper_pearson_upper_bound(n_violations, n_returned, 0.90) if n_returned > 0 else 1.0

    # Decision
    if n_returned == 0:
        decision = "ABSTAIN"
    elif ub <= alpha:
        decision = "SUPPORTED"
    elif violation_rate is not None and violation_rate > alpha:
        decision = "NOT_SUPPORTED"
    else:
        decision = "INCONCLUSIVE"

    return {
        "n_total": len(labels),
        "n_returned": n_returned,
        "n_violations": n_violations,
        "yield": n_returned / len(labels) if len(labels) > 0 else 0,
        "violation_rate": violation_rate,
        "cp_ub_90": cp_ub,
        "decision": decision,
        "n_violations": n_violations,
        "n_returned": n_returned
    }


def main():
    print("=" * 80)
    print("MISSING BASELINE EXPERIMENTS FOR COCO STAGE A")
    print("=" * 80)

    # Load all data
    print("Loading COCO data...")
    clip_embeddings, clip_image_ids, yolo_scores, concept_to_class_idx, all_labels, dev_set = load_all_coco_data()

    dev_image_ids, dev_labels = load_dev_data()
    dev_set = set(dev_image_ids)

    # Compute CLIP candidate A scores (direct cosine similarity)
    print("Computing CLIP Candidate A scores...")
    clip_scores = compute_clip_candidate_a_scores(clip_embeddings)

    # Compute CLIP negated-query baseline
    print("Computing CLIP negated-query baseline...")
    clip_negated_scores = compute_clip_negated_scores(clip_embeddings)

    # Extract YOLO scores per concept
    yolo_concept_scores = {}
    for concept in FROZEN_CONCEPTS:
        if concept in concept_to_class_idx:
            class_idx = concept_to_class_idx[concept]
            yolo_concept_scores[concept] = yolo_scores[:, class_idx]
        else:
            raise ValueError(f"Concept {concept} not found in YOLO classes")

    # Non-dev data
    non_dev_mask = np.array([img_id not in dev_set for img_id in clip_image_ids])
    non_dev_indices = np.where(non_dev_mask)[0]
    assert len(non_dev_indices) == 4000, f"Expected 4000 non-dev images, got {len(non_dev_indices)}"

    # Build non-dev scores and labels (length 4000)
    clip_non_dev_scores = {}
    clip_negated_non_dev_scores = {}
    yolo_non_dev_scores = {}
    non_dev_labels = {}
    for concept in FROZEN_CONCEPTS:
        clip_non_dev_scores[concept] = clip_scores[concept][non_dev_indices]
        clip_negated_non_dev_scores[concept] = clip_negated_scores[concept][non_dev_indices]
        yolo_non_dev_scores[concept] = yolo_concept_scores[concept][non_dev_indices]
        non_dev_labels[concept] = all_labels[concept][non_dev_indices]

    # Load threshold grids (from calibration_threshold_grids.json)
    with open("results/raw/calibration_threshold_grids.json") as f:
        threshold_grids_data = json.load(f)

    clip_grids = {}
    for concept, grid_data in threshold_grids_data["clip_grids"].items():
        clip_grids[concept] = ThresholdGrid(
            values=np.array(grid_data["values"]),
            source=grid_data["source"],
            concept=grid_data["concept"],
            description=grid_data["description"],
        )

    yolo_grids = {}
    for concept, grid_data in threshold_grids_data["yolo_grids"].items():
        yolo_grids[concept] = ThresholdGrid(
            values=np.array(grid_data["values"]),
            source=grid_data["source"],
            concept=grid_data["concept"],
            description=grid_data["description"],
        )

    # Experiment configuration
    n_splits = 50
    start_seed = 20261107
    targets = {
        "dog": [0.01, 0.02, 0.05],
        "bus": [0.01, 0.02, 0.05],
        "bicycle": [0.01, 0.02, 0.05],
        "horse": [0.01, 0.02, 0.05],
        "person": [0.01, 0.05, 0.10],
    }
    delta = 0.1

    results = []
    split_records = []

    # ----- Return-all baseline on the FULL 4000 non-dev pool (descriptive) -----
    print("\n--- Return-all baseline (full 4000 non-dev pool) ---")
    return_all_pool = run_return_all_baseline(non_dev_labels)
    for concept, res in return_all_pool.items():
        res["population"] = "pool_4000_nondev"
        results.append(res)
        print(f"  {concept}: yield=1.0, violation_rate={res['violation_rate']:.4f}")

    # ----- Fixed-threshold uncalibrated evaluation (descriptive) -----
    print("\n--- Fixed-threshold uncalibrated evaluation (full 4000 non-dev pool) ---")
    for concept in FROZEN_CONCEPTS:
        for source, scores, name in [
            ("CLIP_Candidate_A", clip_non_dev_scores, "CLIP_Candidate_A"),
            ("CLIP_Negated", clip_negated_non_dev_scores, "CLIP_Negated"),
            ("YOLO", yolo_non_dev_scores, "YOLO")
        ]:
            concept_scores = scores[concept]
            concept_labels = non_dev_labels[concept]
            if source.startswith("CLIP"):
                thresholds = np.linspace(-0.5, 1.0, 20)
            else:
                thresholds = np.linspace(0.0, 1.0, 21)
            for threshold in thresholds:
                res = evaluate_method(concept_scores, concept_labels, concept, threshold, alpha=0.1, delta=delta)
                res.update({
                    "concept": concept,
                    "source": source,
                    "threshold": float(threshold),
                    "method": name,
                    "population": "pool_4000_nondev",
                    "experiment_type": "fixed_threshold_descriptive"
                })
                results.append(res)

    # ----- Calibration experiments: 50 random splits -----
    print(f"\n--- Calibration experiments: {n_splits} random splits ---")
    for i in range(n_splits):
        seed = start_seed + i
        rng = np.random.default_rng(seed)

        # Permute relative indices 0..3999 for this split
        split_perm = rng.permutation(4000)
        cal_rel = split_perm[:2000]      # relative indices into 4000 arrays
        test_rel = split_perm[2000:]     # relative indices into 4000 arrays

        # Verify disjointness
        assert len(np.intersect1d(cal_rel, test_rel)) == 0
        split_records.append({
            "seed": seed,
            "cal_rel_indices": cal_rel.tolist(),
            "test_rel_indices": test_rel.tolist(),
        })

        for concept in FROZEN_CONCEPTS:
            concept_targets = targets[concept]
            concept_scores = {
                "CLIP": clip_non_dev_scores[concept],
                "YOLO": yolo_non_dev_scores[concept],
            }
            concept_labels = non_dev_labels[concept]

            for source in ["CLIP", "YOLO"]:
                scores = concept_scores[source]
                grid = clip_grids[concept] if source == "CLIP" else yolo_grids[concept]

                for alpha in concept_targets:
                    # Calibration on this split's calibration set (2000 images)
                    cal_scores = scores[cal_rel]
                    cal_labels = concept_labels[cal_rel]

                    cal_result = run_calibration_single(
                        cal_scores, cal_labels, grid, alpha, delta, source, concept
                    )

                    # Test set evaluation (held-out 2000)
                    test_scores = scores[test_rel]
                    test_labels = concept_labels[test_rel]

                    # Pool evaluation (full 4000) - descriptive only
                    pool_scores = scores
                    pool_labels = concept_labels

                    # Record the calibration attempt (including abstentions)
                    record = {
                        "seed": seed,
                        "concept": concept,
                        "source": source,
                        "alpha": alpha,
                        "delta": delta,
                        "calibration": {
                            "selected_threshold": cal_result.selected_threshold,
                            "selected_threshold_idx": cal_result.selected_threshold_idx,
                            "certified_thresholds": cal_result.certified_thresholds,
                            "failed_thresholds": cal_result.failed_thresholds,
                            "calibration_n": int(cal_result.calibration_n),
                            "calibration_positives": int(cal_result.calibration_positives),
                            "yield_at_selected": cal_result.yield_at_selected,
                            "n_returned_at_selected": cal_result.n_returned_at_selected,
                            "n_violations_at_selected": cal_result.n_violations_at_selected,
                            "abstained": cal_result.abstained,
                        },
                        "test_n_returned": None,
                        "test_n_violations": None,
                        "test_yield": None,
                        "test_violation_fraction": None,
                        "test_cp_ub_90": None,
                        "test_decision": None,
                        "pool_n_returned": None,
                        "pool_n_violations": None,
                        "pool_yield": None,
                        "pool_violation_fraction": None,
                        "pool_cp_ub_90": None,
                        "pool_decision": "DESCRIPTIVE_ONLY",
                    }

                    if cal_result.selected_threshold is not None:
                        t = cal_result.selected_threshold

                        # Test evaluation
                        test_ret_mask = test_scores <= t
                        test_n_ret = int(np.sum(test_ret_mask))
                        test_n_viol = int(np.sum(test_labels[test_ret_mask])) if test_n_ret > 0 else 0
                        test_yield = test_n_ret / len(test_scores)
                        test_viol_frac = test_n_viol / test_n_ret if test_n_ret > 0 else None
                        test_cp_ub = clopper_pearson_upper_bound(test_n_viol, test_n_ret, 1.0 - delta) if test_n_ret > 0 else 1.0
                        if test_n_ret == 0:
                            test_decision = "ABSTAIN"
                        elif test_cp_ub <= alpha:
                            test_decision = "SUPPORTED"
                        elif test_viol_frac is not None and test_viol_frac > alpha:
                            test_decision = "NOT_SUPPORTED"
                        else:
                            test_decision = "INCONCLUSIVE"

                        # Pool evaluation (descriptive)
                        pool_ret_mask = pool_scores <= t
                        pool_n_ret = int(np.sum(pool_ret_mask))
                        pool_n_viol = int(np.sum(pool_labels[pool_ret_mask])) if pool_n_ret > 0 else 0
                        pool_yield = pool_n_ret / len(pool_scores)
                        pool_viol_frac = pool_n_viol / pool_n_ret if pool_n_ret > 0 else None
                        pool_cp_ub = clopper_pearson_upper_bound(pool_n_viol, pool_n_ret, 1.0 - delta) if pool_n_ret > 0 else 1.0

                        record.update({
                            "test_n_returned": test_n_ret,
                            "test_n_violations": test_n_viol,
                            "test_yield": test_yield,
                            "test_violation_fraction": test_viol_frac,
                            "test_cp_ub_90": test_cp_ub,
                            "test_decision": test_decision,
                            "pool_n_returned": pool_n_ret,
                            "pool_n_violations": pool_n_viol,
                            "pool_yield": pool_yield,
                            "pool_violation_fraction": pool_viol_frac,
                            "pool_cp_ub_90": pool_cp_ub,
                        })

                    results.append(record)

    # Save results
    output_path = Path("results/raw/baseline_experiments.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({
            "results": results,
            "split_records": split_records,
            "config": {
                "n_splits": n_splits,
                "delta": delta,
                "start_seed": start_seed,
                "targets": targets,
            }
        }, f, indent=2)

    print(f"\nResults saved to {output_path}")
    print(f"Total results: {len(results)}")

    # Summary
    cal_results = [r for r in results if "alpha" in r]
    print(f"Calibration records: {len(cal_results)} (expected {n_splits * 5 * 2 * 3} = {n_splits * 30})")

    summary = defaultdict(list)
    for r in cal_results:
        key = (r["concept"], r["source"], r["alpha"])
        summary[key].append(r)

    print("\n=== CALIBRATION SUMMARY (50 splits) ===")
    for key, items in sorted(summary.items()):
        concept, source, alpha = key
        n = len(items)
        n_cert = sum(1 for r in items if not r["calibration"]["abstained"])
        n_abstained = n - n_cert

        # Test set exceedance among certified
        test_exceed = sum(1 for r in items if not r["calibration"]["abstained"]
                          and r["test_violation_fraction"] is not None
                          and r["test_violation_fraction"] > alpha)
        test_exceed_rate = test_exceed / n_cert if n_cert > 0 else None

        # Mean yield and violation on test set among certified
        test_yields = [r["test_yield"] for r in items if not r["calibration"]["abstained"] and r["test_yield"] is not None]
        test_viols = [r["test_violation_fraction"] for r in items if not r["calibration"]["abstained"] and r["test_violation_fraction"] is not None]
        mean_yield = float(np.mean(test_yields)) if test_yields else 0
        mean_viol = float(np.mean(test_viols)) if test_viols else 0

        exceed_str = f"{test_exceed}/{n_cert}={test_exceed_rate*100:.1f}%" if n_cert > 0 else "N/A"
        print(f"{concept:10s} {source:5s} alpha={alpha:.3f}: n={n}, cert={n_cert}, abstained={n_abstained}, "
              f"test_exceed={exceed_str}, yield={mean_yield:.3f}, viol={mean_viol:.4f}")


if __name__ == "__main__":
    main()