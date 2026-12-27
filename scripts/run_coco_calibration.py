"""Run COCO calibration evaluation with 500+ random splits.

Implements the Gate 2 evaluation plan from formulation.md:
- Draw 2000 calibration / 2000 test from 4000 reserved images
- Use frozen threshold grids (generated from development data)
- Select threshold using fixed-sequence exact binomial procedure
- Evaluate on held-out test set
- Report: target vs achieved violation rate, yield, abstention frequency
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from tqdm import tqdm

from src.calibrate import (
    ThresholdGrid,
    run_calibration_single,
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
except ImportError:
    open_clip = None

# FROZEN targets from formulation.md
TARGETS = {
    "dog": {"primary": 0.01, "secondary": [0.02, 0.05]},
    "bus": {"primary": 0.01, "secondary": [0.02, 0.05]},
    "bicycle": {"primary": 0.01, "secondary": [0.02, 0.05]},
    "horse": {"primary": 0.01, "secondary": [0.02, 0.05]},
    "person": {"primary": 0.05, "secondary": [0.01, 0.10]},
}

DELTA = 0.10  # 90% confidence for calibration


@dataclass
class SplitResult:
    """Result for one calibration/test split."""
    seed: int
    concept: str
    source: str
    alpha: float
    calibration_result: CalibrationResult
    # Test set evaluation
    test_n_returned: int
    test_n_violations: int
    test_yield: float
    test_violation_fraction: Optional[float]  # None if no images returned
    # Pool evaluation (all 4000 non-dev images)
    pool_n_returned: int
    pool_n_violations: int
    pool_yield: float
    pool_violation_fraction: Optional[float]


def load_all_scores() -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]:
    """Load all CLIP (candidate A) and YOLO scores for all 5000 images."""
    # Load CLIP embeddings
    clip_embeddings, clip_image_ids = load_clip_cache(coco_cache_dir, clip_cache_name)

    # Load YOLO scores
    yolo_scores, yolo_image_ids, yolo_class_names = load_yolo_cache(coco_cache_dir, yolo_cache_name)

    # Verify image IDs match
    assert np.array_equal(clip_image_ids, yolo_image_ids), "CLIP and YOLO image IDs don't match"

    # Map concept to YOLO class index
    concept_to_class_idx = {name: i for i, name in enumerate(yolo_class_names)}

    # Get labels for all images
    dev_image_ids, dev_labels = load_dev_data()
    dev_set = set(dev_image_ids)

    # Load COCO annotations for all images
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

    return clip_embeddings, clip_image_ids, yolo_scores, concept_to_class_idx, all_labels


def load_threshold_grids_from_file(path: Path) -> Tuple[Dict[str, ThresholdGrid], Dict[str, ThresholdGrid]]:
    """Load frozen threshold grids."""
    with open(path) as f:
        data = json.load(f)

    clip_grids = {}
    for concept, grid_data in data["clip_grids"].items():
        clip_grids[concept] = ThresholdGrid(
            values=np.array(grid_data["values"]),
            source=grid_data["source"],
            concept=grid_data["concept"],
            description=grid_data["description"],
        )

    yolo_grids = {}
    for concept, grid_data in data["yolo_grids"].items():
        yolo_grids[concept] = ThresholdGrid(
            values=np.array(grid_data["values"]),
            source=grid_data["source"],
            concept=grid_data["concept"],
            description=grid_data["description"],
        )

    return clip_grids, yolo_grids


def compute_clip_candidate_a_scores(
    image_embeddings: np.ndarray,
    device: str = "cuda",
) -> Dict[str, np.ndarray]:
    """Compute CLIP candidate A (direct similarity) scores for all concepts."""
    if open_clip is None:
        raise ImportError("open_clip not installed")
    import torch

    model, _, _ = open_clip.create_model_and_transforms(
        clip_model, pretrained=clip_pretrained, device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(clip_model)

    # Template A: "a photo of a {concept}"
    from scripts.clip_dev_selection import TEMPLATE_A, FROZEN_CONCEPTS
    concept_texts_a = [TEMPLATE_A.format(concept=c) for c in FROZEN_CONCEPTS]

    with torch.no_grad():
        tokens = tokenizer(concept_texts_a).to(device)
        text_emb_a = model.encode_text(tokens)
        text_emb_a = text_emb_a / text_emb_a.norm(dim=-1, keepdim=True)
    text_emb_a = text_emb_a.cpu().numpy().astype(np.float32)  # (5, 512)

    scores = {}
    for i, concept in enumerate(FROZEN_CONCEPTS):
        scores[concept] = image_embeddings @ text_emb_a[i]

    return scores


def run_single_split(
    seed: int,
    clip_scores: Dict[str, np.ndarray],
    yolo_scores: Dict[str, np.ndarray],
    all_labels: Dict[str, np.ndarray],
    clip_grids: Dict[str, ThresholdGrid],
    yolo_grids: Dict[str, ThresholdGrid],
    all_image_ids: np.ndarray,
    dev_set: set,
) -> List[SplitResult]:
    """Run calibration and evaluation for one random split."""
    rng = np.random.default_rng(seed)

    # Non-development images (4000)
    non_dev_mask = np.array([img_id not in dev_set for img_id in all_image_ids])
    non_dev_indices = np.where(non_dev_mask)[0]

    # Randomly split into 2000 calibration + 2000 test
    rng.shuffle(non_dev_indices)
    cal_indices = non_dev_indices[:2000]
    test_indices = non_dev_indices[2000:]

    results = []

    for concept in FROZEN_CONCEPTS:
        # Get targets for this concept
        targets = [TARGETS[concept]["primary"]] + TARGETS[concept]["secondary"]

        for source, scores, grids in [("CLIP", clip_scores, clip_grids), ("YOLO", yolo_scores, yolo_grids)]:
            concept_scores = scores[concept]
            concept_labels = all_labels[concept]
            grid = grids[concept]

            for alpha in targets:
                # Calibration set
                cal_scores = concept_scores[cal_indices]
                cal_labels = concept_labels[cal_indices]

                # Run calibration
                cal_result = run_calibration_single(
                    cal_scores, cal_labels, grid, alpha, DELTA, source, concept
                )

                # Test set evaluation
                if cal_result.selected_threshold is not None:
                    test_scores = concept_scores[test_indices]
                    test_labels = concept_labels[test_indices]

                    returned_mask = test_scores <= cal_result.selected_threshold
                    test_n_ret = int(returned_mask.sum())
                    test_n_viol = int(test_labels[returned_mask].sum()) if test_n_ret > 0 else 0
                    test_yield = test_n_ret / len(test_indices)
                    test_viol_frac = test_n_viol / test_n_ret if test_n_ret > 0 else None

                    # Pool evaluation (all 4000 non-dev)
                    pool_scores = concept_scores[non_dev_indices]
                    pool_labels = concept_labels[non_dev_indices]

                    returned_mask_pool = pool_scores <= cal_result.selected_threshold
                    pool_n_ret = int(returned_mask_pool.sum())
                    pool_n_viol = int(pool_labels[returned_mask_pool].sum()) if pool_n_ret > 0 else 0
                    pool_yield = pool_n_ret / len(non_dev_indices)
                    pool_viol_frac = pool_n_viol / pool_n_ret if pool_n_ret > 0 else None
                else:
                    # Abstained
                    test_n_ret = test_n_viol = 0
                    test_yield = 0.0
                    test_viol_frac = None
                    pool_n_ret = pool_n_viol = 0
                    pool_yield = 0.0
                    pool_viol_frac = None

                results.append(SplitResult(
                    seed=seed,
                    concept=concept,
                    source=source,
                    alpha=alpha,
                    calibration_result=cal_result,
                    test_n_returned=test_n_ret,
                    test_n_violations=test_n_viol,
                    test_yield=test_yield,
                    test_violation_fraction=test_viol_frac,
                    pool_n_returned=pool_n_ret,
                    pool_n_violations=pool_n_viol,
                    pool_yield=pool_yield,
                    pool_violation_fraction=pool_viol_frac,
                ))

    return results


def aggregate_results(results: List[SplitResult]) -> Dict:
    """Aggregate results across splits."""
    # Group by concept, source, alpha
    agg = {}
    for r in results:
        key = (r.concept, r.source, r.alpha)
        if key not in agg:
            agg[key] = {
                "n_splits": 0,
                "n_abstained": 0,
                "n_certified": 0,
                "test_viol_fracs": [],
                "test_yields": [],
                "pool_viol_fracs": [],
                "pool_yields": [],
                "test_exceeds_alpha": 0,
                "pool_exceeds_alpha": 0,
            }

        agg[key]["n_splits"] += 1
        if r.calibration_result.abstained:
            agg[key]["n_abstained"] += 1
        else:
            agg[key]["n_certified"] += 1
            if r.test_violation_fraction is not None:
                agg[key]["test_viol_fracs"].append(r.test_violation_fraction)
                agg[key]["test_yields"].append(r.test_yield)
                if r.test_violation_fraction > r.alpha:
                    agg[key]["test_exceeds_alpha"] += 1
            if r.pool_violation_fraction is not None:
                agg[key]["pool_viol_fracs"].append(r.pool_violation_fraction)
                agg[key]["pool_yields"].append(r.pool_yield)
                if r.pool_violation_fraction > r.alpha:
                    agg[key]["pool_exceeds_alpha"] += 1

    # Compute summary statistics
    summary = {}
    for key, data in agg.items():
        concept, source, alpha = key
        n = data["n_splits"]
        n_cert = data["n_certified"]
        n_abst = data["n_abstained"]

        summary[key] = {
            "concept": concept,
            "source": source,
            "alpha": alpha,
            "delta": DELTA,
            "n_splits": n,
            "n_certified": n_cert,
            "n_abstained": n_abst,
            "abstention_rate": n_abst / n,
            "test_exceeds_alpha_rate": data["test_exceeds_alpha"] / n_cert if n_cert > 0 else None,
            "pool_exceeds_alpha_rate": data["pool_exceeds_alpha"] / n_cert if n_cert > 0 else None,
            "mean_test_yield": float(np.mean(data["test_yields"])) if data["test_yields"] else 0.0,
            "mean_pool_yield": float(np.mean(data["pool_yields"])) if data["pool_yields"] else 0.0,
            "mean_test_viol_frac": float(np.mean(data["test_viol_fracs"])) if data["test_viol_fracs"] else None,
            "mean_pool_viol_frac": float(np.mean(data["pool_viol_fracs"])) if data["pool_viol_fracs"] else None,
        }

    return summary


def calibration_result_to_dict(cal: CalibrationResult) -> Dict:
    """Convert CalibrationResult to dict for JSON serialization."""
    return {
        "source": cal.source,
        "concept": cal.concept,
        "alpha": cal.alpha,
        "delta": cal.delta,
        "selected_threshold": cal.selected_threshold,
        "selected_threshold_idx": cal.selected_threshold_idx,
        "certified_thresholds": cal.certified_thresholds,
        "failed_thresholds": cal.failed_thresholds,
        "calibration_n": cal.calibration_n,
        "calibration_positives": cal.calibration_positives,
        "yield_at_selected": cal.yield_at_selected,
        "n_returned_at_selected": cal.n_returned_at_selected,
        "n_violations_at_selected": cal.n_violations_at_selected,
        "abstained": cal.abstained,
    }


def main():
    """Run calibration evaluation."""
    import argparse
    import torch

    parser = argparse.ArgumentParser(description="Run COCO calibration evaluation")
    parser.add_argument("--n-splits", type=int, default=500, help="Number of random splits")
    parser.add_argument("--output", type=str, default="results/raw/calibration_results.json", help="Output path")
    parser.add_argument("--grids", type=str, default="results/raw/calibration_threshold_grids.json", help="Threshold grids path")
    parser.add_argument("--start-seed", type=int, default=20261107, help="Starting seed for splits")
    parser.add_argument("--device", type=str, default="cuda", help="Device for CLIP scoring")
    args = parser.parse_args()

    print(f"Running COCO calibration evaluation with {args.n_splits} splits...")
    print(f"Starting seed: {args.start_seed}")
    print(f"Device: {args.device}")

    # Load threshold grids
    clip_grids, yolo_grids = load_threshold_grids_from_file(Path(args.grids))

    # Load all scores and labels
    print("Loading all scores and labels...")
    clip_embeddings, clip_image_ids, yolo_scores, concept_to_class_idx, all_labels = load_all_scores()

    # Compute CLIP candidate A scores for all images
    print("Computing CLIP candidate A scores for all 5000 images...")
    clip_scores = compute_clip_candidate_a_scores(clip_embeddings, device=args.device)

    # Extract YOLO scores per concept
    yolo_concept_scores = {}
    for concept in FROZEN_CONCEPTS:
        if concept in concept_to_class_idx:
            class_idx = concept_to_class_idx[concept]
            yolo_concept_scores[concept] = yolo_scores[:, class_idx]
        else:
            raise ValueError(f"Concept {concept} not found in YOLO classes")

    dev_image_ids, _ = load_dev_data()
    dev_set = set(dev_image_ids)

    # Run all splits
    print("Running calibration splits...")
    all_results = []

    for i in tqdm(range(args.n_splits)):
        seed = args.start_seed + i
        split_results = run_single_split(
            seed,
            clip_scores,
            yolo_concept_scores,
            all_labels,
            clip_grids,
            yolo_grids,
            clip_image_ids,
            dev_set,
        )
        all_results.extend(split_results)

    # Aggregate
    summary = aggregate_results(all_results)

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert results to serializable
    serializable_results = []
    for r in all_results:
        serializable_results.append({
            "seed": r.seed,
            "concept": r.concept,
            "source": r.source,
            "alpha": r.alpha,
            "calibration": calibration_result_to_dict(r.calibration_result),
            "test_n_returned": r.test_n_returned,
            "test_n_violations": r.test_n_violations,
            "test_yield": r.test_yield,
            "test_violation_fraction": r.test_violation_fraction,
            "pool_n_returned": r.pool_n_returned,
            "pool_n_violations": r.pool_n_violations,
            "pool_yield": r.pool_yield,
            "pool_violation_fraction": r.pool_violation_fraction,
        })

    # Convert summary keys from tuples to strings for JSON serialization
    summary_serializable = {}
    for key, val in summary.items():
        concept, source, alpha = key
        summary_serializable[f"{concept}|{source}|{alpha}"] = val

    with open(output_path, "w") as f:
        json.dump({
            "results": serializable_results,
            "summary": summary_serializable,
            "config": {
                "n_splits": args.n_splits,
                "delta": DELTA,
                "start_seed": args.start_seed,
                "targets": TARGETS,
            }
        }, f, indent=2)

    print(f"Results saved to {output_path}")

    # Print summary
    print("\n=== SUMMARY ===")
    for key, s in sorted(summary.items()):
        if isinstance(key, str):
            concept, source, alpha_str = key.split("|")
            alpha = float(alpha_str)
        else:
            concept, source, alpha = key
        pool_exceed = s['pool_exceeds_alpha_rate']
        mean_pool_yield = s['mean_pool_yield']
        pool_exceed_str = f"{pool_exceed:.3f}" if pool_exceed is not None else "N/A"
        mean_yield_str = f"{mean_pool_yield:.3f}" if mean_pool_yield is not None else "N/A"
        print(f"{concept:10s} {source:4s} alpha={alpha:.3f}: "
              f"splits={s['n_splits']}, certified={s['n_certified']}, "
              f"abstain_rate={s['abstention_rate']:.3f}, "
              f"pool_exceed={pool_exceed_str}, "
              f"mean_pool_yield={mean_yield_str}")

    print("Done.")


if __name__ == "__main__":
    main()