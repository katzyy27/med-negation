#!/usr/bin/env python3
"""
Sensitivity analyses for COCO Stage A baseline experiments.

1. Delta sensitivity: vary delta (confidence parameter)
2. Calibration sample-size sensitivity: vary calibration set size
3. Alpha sensitivity: already covered by main calibration experiment
"""

import json
import numpy as np
from pathlib import Path
from collections import defaultdict

# Add project root to path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibrate import (
    run_calibration_single,
    ThresholdGrid,
)
from src.presence_scores import load_clip_cache, load_yolo_cache
from scripts.clip_dev_selection import load_dev_data, FROZEN_CONCEPTS
from src.constants import (
    coco_cache_dir,
    clip_cache_name,
    yolo_cache_name,
)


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
    try:
        import open_clip
        import torch
    except ImportError:
        return None

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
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


def load_threshold_grids():
    """Load frozen threshold grids."""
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

    return clip_grids, yolo_grids


def run_delta_sensitivity(clip_non_dev_scores, yolo_non_dev_scores, non_dev_labels,
                          clip_grids, yolo_grids, concept, non_dev_indices, rng):
    """Run calibration with varying delta values."""
    targets = {
        "dog": [0.01, 0.02, 0.05],
        "bus": [0.01, 0.02, 0.05],
        "bicycle": [0.01, 0.02, 0.05],
        "horse": [0.01, 0.02, 0.05],
        "person": [0.01, 0.05, 0.10],
    }[concept]

    deltas = [0.05, 0.10, 0.15, 0.20]
    results = []

    for source, scores, grids in [("CLIP", clip_non_dev_scores, clip_grids),
                                   ("YOLO", yolo_non_dev_scores, yolo_grids)]:
        concept_scores = scores[concept]
        concept_labels = non_dev_labels[concept]
        grid = grids[concept]

        for alpha in targets:
            for delta in deltas:
                # Use first 2000 for calibration (fixed for sensitivity)
                cal_scores = concept_scores[:2000]
                cal_labels = concept_labels[:2000]
                test_scores = concept_scores[2000:4000]
                test_labels = concept_labels[2000:4000]

                cal_result = run_calibration_single(
                    cal_scores, cal_labels, grid, alpha, delta, source, concept
                )

                record = {
                    "concept": concept,
                    "source": source,
                    "alpha": alpha,
                    "delta": delta,
                    "calibration_n": 2000,
                    "selected_threshold": cal_result.selected_threshold,
                    "selected_threshold_idx": cal_result.selected_threshold_idx,
                    "certified_thresholds": cal_result.certified_thresholds,
                    "failed_thresholds": cal_result.failed_thresholds,
                    "yield_at_selected": cal_result.yield_at_selected,
                    "n_returned_at_selected": cal_result.n_returned_at_selected,
                    "n_violations_at_selected": cal_result.n_violations_at_selected,
                    "abstained": cal_result.abstained,
                    "calibration_positives": int(cal_labels.sum()),
                }

                # Test evaluation
                if cal_result.selected_threshold is not None:
                    t = cal_result.selected_threshold
                    test_ret_mask = test_scores <= t
                    test_n_ret = int(np.sum(test_ret_mask))
                    test_n_viol = int(np.sum(test_labels[test_ret_mask])) if test_n_ret > 0 else 0
                    test_yield = test_n_ret / len(test_scores)
                    test_viol_frac = test_n_viol / test_n_ret if test_n_ret > 0 else None

                    record.update({
                        "test_n_returned": test_n_ret,
                        "test_n_violations": test_n_viol,
                        "test_yield": test_yield,
                        "test_violation_fraction": test_viol_frac,
                        "test_exceeds_alpha": test_viol_frac > alpha if test_viol_frac is not None else None,
                    })
                else:
                    record.update({
                        "test_n_returned": None,
                        "test_n_violations": None,
                        "test_yield": None,
                        "test_violation_fraction": None,
                        "test_exceeds_alpha": None,
                    })

                results.append(record)

    return results


def run_calibration_size_sensitivity(clip_non_dev_scores, yolo_non_dev_scores, non_dev_labels,
                                      clip_grids, yolo_grids, concept, non_dev_indices, rng):
    """Run calibration with varying calibration set sizes."""
    targets = {
        "dog": [0.01, 0.02, 0.05],
        "bus": [0.01, 0.02, 0.05],
        "bicycle": [0.01, 0.02, 0.05],
        "horse": [0.01, 0.02, 0.05],
        "person": [0.01, 0.05, 0.10],
    }[concept]

    cal_sizes = [500, 1000, 1500, 2000]
    delta = 0.10
    results = []

    for source, scores, grids in [("CLIP", clip_non_dev_scores, clip_grids),
                                   ("YOLO", yolo_non_dev_scores, yolo_grids)]:
        concept_scores = scores[concept]
        concept_labels = non_dev_labels[concept]
        grid = grids[concept]

        for alpha in targets:
            for cal_n in cal_sizes:
                if cal_n > 2000:
                    continue  # Can't have more than 2000 for calibration if we want 2000 test

                # Use fixed split for fair comparison
                cal_scores = concept_scores[:cal_n]
                cal_labels = concept_labels[:cal_n]
                test_scores = concept_scores[cal_n:cal_n+2000]  # Next 2000 for test
                test_labels = concept_labels[cal_n:cal_n+2000]

                if len(test_scores) < 2000:
                    continue  # Not enough test data

                cal_result = run_calibration_single(
                    cal_scores, cal_labels, grid, alpha, delta, source, concept
                )

                record = {
                    "concept": concept,
                    "source": source,
                    "alpha": alpha,
                    "delta": delta,
                    "calibration_n": cal_n,
                    "selected_threshold": cal_result.selected_threshold,
                    "selected_threshold_idx": cal_result.selected_threshold_idx,
                    "certified_thresholds": cal_result.certified_thresholds,
                    "failed_thresholds": cal_result.failed_thresholds,
                    "yield_at_selected": cal_result.yield_at_selected,
                    "n_returned_at_selected": cal_result.n_returned_at_selected,
                    "n_violations_at_selected": cal_result.n_violations_at_selected,
                    "abstained": cal_result.abstained,
                    "calibration_positives": int(cal_labels.sum()),
                }

                # Test evaluation
                if cal_result.selected_threshold is not None:
                    t = cal_result.selected_threshold
                    test_ret_mask = test_scores <= t
                    test_n_ret = int(np.sum(test_ret_mask))
                    test_n_viol = int(np.sum(test_labels[test_ret_mask])) if test_n_ret > 0 else 0
                    test_yield = test_n_ret / len(test_scores)
                    test_viol_frac = test_n_viol / test_n_ret if test_n_ret > 0 else None

                    record.update({
                        "test_n_returned": test_n_ret,
                        "test_n_violations": test_n_viol,
                        "test_yield": test_yield,
                        "test_violation_fraction": test_viol_frac,
                        "test_exceeds_alpha": test_viol_frac > alpha if test_viol_frac is not None else None,
                    })
                else:
                    record.update({
                        "test_n_returned": None,
                        "test_n_violations": None,
                        "test_yield": None,
                        "test_violation_fraction": None,
                        "test_exceeds_alpha": None,
                    })

                results.append(record)

    return results


def main():
    print("=" * 80)
    print("SENSITIVITY ANALYSES FOR COCO STAGE A")
    print("=" * 80)

    # Load all data
    print("Loading COCO data...")
    clip_embeddings, clip_image_ids, yolo_scores, concept_to_class_idx, all_labels, dev_set = load_all_coco_data()

    dev_image_ids, dev_labels = load_dev_data()
    dev_set = set(dev_image_ids)

    # Compute CLIP candidate A scores
    print("Computing CLIP Candidate A scores...")
    clip_scores = compute_clip_candidate_a_scores(clip_embeddings)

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
    assert len(non_dev_indices) == 4000

    # Build non-dev scores and labels
    clip_non_dev_scores = {}
    yolo_non_dev_scores = {}
    non_dev_labels = {}
    for concept in FROZEN_CONCEPTS:
        clip_non_dev_scores[concept] = clip_scores[concept][non_dev_indices]
        yolo_non_dev_scores[concept] = yolo_concept_scores[concept][non_dev_indices]
        non_dev_labels[concept] = all_labels[concept][non_dev_indices]

    # Load threshold grids
    clip_grids, yolo_grids = load_threshold_grids()

    rng = np.random.default_rng(20261107)

    all_results = {
        "delta_sensitivity": [],
        "calibration_size_sensitivity": [],
    }

    for concept in FROZEN_CONCEPTS:
        print(f"\n--- {concept} ---")

        # Delta sensitivity
        print("  Delta sensitivity...")
        delta_res = run_delta_sensitivity(clip_non_dev_scores, yolo_non_dev_scores, non_dev_labels,
                                           clip_grids, yolo_grids, concept, non_dev_indices, rng)
        all_results["delta_sensitivity"].extend(delta_res)

        # Calibration size sensitivity
        print("  Calibration size sensitivity...")
        size_res = run_calibration_size_sensitivity(clip_non_dev_scores, yolo_non_dev_scores, non_dev_labels,
                                                     clip_grids, yolo_grids, concept, non_dev_indices, rng)
        all_results["calibration_size_sensitivity"].extend(size_res)

    # Save results
    output_path = Path("results/raw/sensitivity_experiments.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\nResults saved to {output_path}")
    print(f"Delta sensitivity records: {len(all_results['delta_sensitivity'])}")
    print(f"Calibration size sensitivity records: {len(all_results['calibration_size_sensitivity'])}")

    # Summary
    print("\n=== DELTA SENSITIVITY SUMMARY ===")
    for source in ["CLIP", "YOLO"]:
        for alpha in [0.01, 0.02, 0.05, 0.10]:
            subset = [r for r in all_results["delta_sensitivity"]
                      if r["source"] == source and r["alpha"] == alpha]
            if not subset:
                continue
            for delta in [0.05, 0.10, 0.15, 0.20]:
                dsubset = [r for r in subset if r["delta"] == delta]
                if not dsubset:
                    continue
                cert = sum(1 for r in dsubset if not r["abstained"])
                if cert == 0:
                    print(f"  {source:5s} alpha={alpha:.3f} delta={delta:.2f}: cert=0/{len(dsubset)}")
                else:
                    exceed = sum(1 for r in dsubset if r.get("test_exceeds_alpha") is True)
                    print(f"  {source:5s} alpha={alpha:.3f} delta={delta:.2f}: cert={cert}/{len(dsubset)}, exceed={exceed}/{cert}")

    print("\n=== CALIBRATION SIZE SENSITIVITY SUMMARY ===")
    for source in ["CLIP", "YOLO"]:
        for alpha in [0.01, 0.02, 0.05, 0.10]:
            subset = [r for r in all_results["calibration_size_sensitivity"]
                      if r["source"] == source and r["alpha"] == alpha]
            if not subset:
                continue
            for cal_n in [500, 1000, 1500, 2000]:
                nsubset = [r for r in subset if r["calibration_n"] == cal_n]
                if not nsubset:
                    continue
                cert = sum(1 for r in nsubset if not r["abstained"])
                if cert == 0:
                    print(f"  {source:5s} alpha={alpha:.3f} cal_n={cal_n}: cert=0/{len(nsubset)}")
                else:
                    exceed = sum(1 for r in nsubset if r.get("test_exceeds_alpha") is True)
                    print(f"  {source:5s} alpha={alpha:.3f} cal_n={cal_n}: cert={cert}/{len(nsubset)}, exceed={exceed}/{cert}")


if __name__ == "__main__":
    main()

# Component Ablation Documentation
"""
COMPONENT ABLATION ASSESSMENT

The COCO Stage A experimental design compares two independent evidence sources:
- CLIP (Candidate A: direct cosine similarity to "a photo of a {concept}")
- YOLO11n (post-NMS class confidence scores)

These are fundamentally different vision systems (VLM vs object detector) with:
1. Different score distributions (CLIP: cosine similarity in [-1,1]; YOLO: probabilities in [0,1])
2. Different threshold grids (generated independently from development data)
3. Different calibration procedures (independent fixed-sequence threshold selection)

A combined/ensemble ablation (e.g., averaging scores, max-pooling, or learned fusion) would require:
- New prespecified threshold grids on the combined score distribution
- New calibration experiments to certify combined thresholds
- A new experimental protocol approved in preregistration

Since the preregistration (notes/preregistration.md) only specifies CLIP vs YOLO as separate
evidence sources with independent calibration, combined ablations are outside the frozen
experimental scope. The "missing baseline experiments" were:
1. Standard CLIP negated-query baseline ("a photo with no {concept}") - DONE
2. Return-all baseline - DONE
3. Uncalibrated presence-score filtering (fixed thresholds) - DONE
4. Risk-yield comparisons across retrieval methods - DONE
5. Component ablations (CLIP vs YOLO vs Combined) - NOT APPLICABLE for combined;
   the CLIP vs YOLO comparison IS the component ablation and is already the primary result.

Conclusion: The primary calibration experiment (run_coco_calibration.py with 500 splits)
already constitutes the scientifically meaningful component ablation comparing CLIP vs YOLO
as independent evidence sources. A combined ablation would require new governance approval.
"""
