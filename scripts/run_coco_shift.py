"""Run COCO shift experiment: calibrate on one scene type, test on another.

Implements the shift evaluation from formulation.md:
- Split COCO images by scene type (indoor vs outdoor, or other scene categories)
- Calibrate thresholds on one scene type
- Evaluate violation rate on held-out test images from same and different scene types
- Show guarantee degradation under distribution shift
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from tqdm import tqdm
from collections import defaultdict

from src.calibrate import (
    ThresholdGrid,
    run_calibration_single,
    CalibrationResult,
    generate_fixed_threshold_grid,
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

DELTA = 0.10


@dataclass
class ShiftResult:
    """Result for one shift evaluation."""
    concept: str
    source: str
    alpha: float
    calibration_scene: str
    test_scene: str
    seed: int
    calibration_result: CalibrationResult
    # Test set evaluation
    test_n_returned: int
    test_n_violations: int
    test_yield: float
    test_violation_fraction: Optional[float]


def load_all_scores_and_labels() -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray], Dict[str, List[str]]]:
    """Load all CLIP (candidate A) and YOLO scores, labels, and scene types for all 5000 images."""
    # Load CLIP embeddings
    clip_embeddings, clip_image_ids = load_clip_cache(coco_cache_dir, clip_cache_name)

    # Load YOLO scores
    yolo_scores, yolo_image_ids, yolo_class_names = load_yolo_cache(coco_cache_dir, yolo_cache_name)

    # Verify image IDs match
    assert np.array_equal(clip_image_ids, yolo_image_ids), "CLIP and YOLO image IDs don't match"

    # Map concept to YOLO class index
    concept_to_class_idx = {name: i for i, name in enumerate(yolo_class_names)}

    # Load COCO annotations with scene categories
    from pycocotools.coco import COCO
    from src.constants import coco_annotations
    coco = COCO(str(coco_annotations))

    # Get scene categories for each image (using COCO supercategories or image metadata)
    # COCO images don't have explicit scene labels, so we'll use supercategories of annotated objects
    # as a proxy for scene type. Or we can use the image filename prefix if available.
    # For COCO val2017, we'll use a simple heuristic: indoor vs outdoor based on dominant supercategory.

    # Get all annotations with supercategories
    cat_ids = coco.getCatIds()
    cats = coco.loadCats(cat_ids)
    cat_id_to_supercat = {c["id"]: c["supercategory"] for c in cats}

    # For each image, get the set of supercategories present
    img_id_to_supercats = defaultdict(set)
    for ann in coco.dataset["annotations"]:
        img_id = ann["image_id"]
        cat_id = ann["category_id"]
        supercat = cat_id_to_supercat.get(cat_id, "unknown")
        img_id_to_supercats[img_id].add(supercat)

    # Assign dominant scene type per image
    # Simple: if has 'indoor' supercat -> indoor, else outdoor
    # Actually COCO supercategories: person, vehicle, outdoor, animal, accessory, sports, kitchen, food, furniture, electronic, appliance, indoor
    # We'll use a binary split: indoor (kitchen, furniture, appliance, electronic, indoor) vs outdoor (outdoor, vehicle, sports, animal)
    indoor_supercats = {"kitchen", "furniture", "appliance", "electronic", "indoor"}
    outdoor_supercats = {"outdoor", "vehicle", "sports", "animal", "accessory", "food"}

    image_id_to_scene = {}
    for img_id in clip_image_ids:
        supercats = img_id_to_supercats.get(img_id, set())
        if supercats & indoor_supercats:
            image_id_to_scene[img_id] = "indoor"
        elif supercats & outdoor_supercats:
            image_id_to_scene[img_id] = "outdoor"
        else:
            image_id_to_scene[img_id] = "mixed"

    # Count scenes
    scene_counts = defaultdict(int)
    for scene in image_id_to_scene.values():
        scene_counts[scene] += 1
    print(f"Scene distribution: {dict(scene_counts)}")

    # Get labels for all images
    dev_image_ids, dev_labels = load_dev_data()
    dev_set = set(dev_image_ids)

    cat_ids_frozen = coco.getCatIds(catNms=FROZEN_CONCEPTS)
    cat_name_to_id = {coco.loadCats(cid)[0]["name"]: cid for cid in cat_ids_frozen}

    all_labels = {}
    for concept in FROZEN_CONCEPTS:
        cat_id = cat_name_to_id[concept]
        pos_img_ids = set(coco.getImgIds(catIds=[cat_id]))
        all_labels[concept] = np.array([1 if img_id in pos_img_ids else 0 for img_id in clip_image_ids], dtype=np.int32)

    # Scene types per image in same order as clip_image_ids
    scenes = [image_id_to_scene.get(img_id, "mixed") for img_id in clip_image_ids]

    return clip_embeddings, clip_image_ids, yolo_scores, concept_to_class_idx, all_labels, scenes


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

    from scripts.clip_dev_selection import TEMPLATE_A, FROZEN_CONCEPTS
    concept_texts_a = [TEMPLATE_A.format(concept=c) for c in FROZEN_CONCEPTS]

    with torch.no_grad():
        tokens = tokenizer(concept_texts_a).to(device)
        text_emb_a = model.encode_text(tokens)
        text_emb_a = text_emb_a / text_emb_a.norm(dim=-1, keepdim=True)
    text_emb_a = text_emb_a.cpu().numpy().astype(np.float32)

    scores = {}
    for i, concept in enumerate(FROZEN_CONCEPTS):
        scores[concept] = image_embeddings @ text_emb_a[i]

    return scores


def run_shift_experiment(
    cal_scenes: List[str],
    test_scene: str,
    clip_scores: Dict[str, np.ndarray],
    yolo_scores: Dict[str, np.ndarray],
    all_labels: Dict[str, np.ndarray],
    scenes: List[str],
    clip_grids: Dict[str, ThresholdGrid],
    yolo_grids: Dict[str, ThresholdGrid],
    clip_image_ids: np.ndarray,
    seed: int,
) -> List[ShiftResult]:
    """Run calibration on cal_scenes, test on test_scene."""
    rng = np.random.default_rng(seed)

    # Build masks
    scene_array = np.array(scenes)
    cal_mask = np.isin(scene_array, cal_scenes)
    test_mask = scene_array == test_scene

    cal_indices = np.where(cal_mask)[0]
    test_indices = np.where(test_mask)[0]

    if len(cal_indices) < 100 or len(test_indices) < 100:
        return []  # Not enough data

    results = []

    for concept in FROZEN_CONCEPTS:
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
                else:
                    test_n_ret = test_n_viol = 0
                    test_yield = 0.0
                    test_viol_frac = None

                results.append(ShiftResult(
                    concept=concept,
                    source=source,
                    alpha=alpha,
                    calibration_scene="+".join(cal_scenes),
                    test_scene=test_scene,
                    seed=seed,
                    calibration_result=cal_result,
                    test_n_returned=test_n_ret,
                    test_n_violations=test_n_viol,
                    test_yield=test_yield,
                    test_violation_fraction=test_viol_frac,
                ))

    return results


def main():
    """Run shift experiment."""
    import argparse
    import torch

    parser = argparse.ArgumentParser(description="Run COCO shift experiment")
    parser.add_argument("--output", type=str, default="results/raw/shift_results.json", help="Output path")
    parser.add_argument("--device", type=str, default="cuda", help="Device for CLIP scoring")
    parser.add_argument("--n-seeds", type=int, default=100, help="Number of random seeds for calibration sampling within scene")
    parser.add_argument("--start-seed", type=int, default=20261108, help="Starting seed")
    args = parser.parse_args()

    print("Running COCO shift experiment...")
    print(f"Seeds: {args.start_seed} to {args.start_seed + args.n_seeds - 1}")

    # Load threshold grids (use fixed grids for simplicity, or load from file)
    print("Generating fixed threshold grids...")
    clip_grids = {}
    yolo_grids = {}
    for concept in FROZEN_CONCEPTS:
        clip_grids[concept] = generate_fixed_threshold_grid("CLIP", concept)
        yolo_grids[concept] = generate_fixed_threshold_grid("YOLO", concept)

    # Load all scores and labels
    print("Loading all scores and labels...")
    clip_embeddings, clip_image_ids, yolo_scores, concept_to_class_idx, all_labels, scenes = load_all_scores_and_labels()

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

    # Define shift scenarios
    shift_scenarios = [
        (["indoor"], "outdoor"),
        (["outdoor"], "indoor"),
        (["indoor"], "mixed"),
        (["outdoor"], "mixed"),
    ]

    all_results = []

    for cal_scenes, test_scene in shift_scenarios:
        print(f"\nShift: calibrate on {cal_scenes} -> test on {test_scene}")

        for i in tqdm(range(args.n_seeds)):
            seed = args.start_seed + i
            results = run_shift_experiment(
                cal_scenes, test_scene,
                clip_scores, yolo_concept_scores, all_labels, scenes,
                clip_grids, yolo_grids, clip_image_ids, seed
            )
            all_results.extend(results)

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    serializable_results = []
    for r in all_results:
        serializable_results.append({
            "concept": r.concept,
            "source": r.source,
            "alpha": r.alpha,
            "calibration_scene": r.calibration_scene,
            "test_scene": r.test_scene,
            "seed": r.seed,
            "calibration": {
                "source": r.calibration_result.source,
                "concept": r.calibration_result.concept,
                "alpha": r.calibration_result.alpha,
                "delta": r.calibration_result.delta,
                "selected_threshold": r.calibration_result.selected_threshold,
                "selected_threshold_idx": r.calibration_result.selected_threshold_idx,
                "certified_thresholds": r.calibration_result.certified_thresholds,
                "failed_thresholds": r.calibration_result.failed_thresholds,
                "calibration_n": r.calibration_result.calibration_n,
                "calibration_positives": r.calibration_result.calibration_positives,
                "yield_at_selected": r.calibration_result.yield_at_selected,
                "n_returned_at_selected": r.calibration_result.n_returned_at_selected,
                "n_violations_at_selected": r.calibration_result.n_violations_at_selected,
                "abstained": r.calibration_result.abstained,
            },
            "test_n_returned": r.test_n_returned,
            "test_n_violations": r.test_n_violations,
            "test_yield": r.test_yield,
            "test_violation_fraction": r.test_violation_fraction,
        })

    with open(output_path, "w") as f:
        json.dump({
            "results": serializable_results,
            "config": {
                "n_seeds": args.n_seeds,
                "start_seed": args.start_seed,
                "delta": DELTA,
                "targets": TARGETS,
                "scenarios": [{"cal": c, "test": t} for c, t in shift_scenarios],
            }
        }, f, indent=2)

    print(f"\nResults saved to {output_path}")

    # Aggregate and print summary
    print("\n=== SHIFT SUMMARY ===")
    agg = defaultdict(lambda: {
        "n_runs": 0,
        "n_certified": 0,
        "test_viol_fracs": [],
        "test_yields": [],
    })

    for r in all_results:
        key = (r.concept, r.source, r.alpha, r.calibration_scene, r.test_scene)
        agg[key]["n_runs"] += 1
        if not r.calibration_result.abstained:
            agg[key]["n_certified"] += 1
            if r.test_violation_fraction is not None:
                agg[key]["test_viol_fracs"].append(r.test_violation_fraction)
                agg[key]["test_yields"].append(r.test_yield)

    for key, data in sorted(agg.items()):
        concept, source, alpha, cal_scene, test_scene = key
        n = data["n_runs"]
        n_cert = data["n_certified"]
        if n_cert > 0:
            mean_viol = np.mean(data["test_viol_fracs"])
            mean_yield = np.mean(data["test_yields"])
            exceeds = sum(1 for v in data["test_viol_fracs"] if v > alpha) / n_cert
            print(f"{concept:10s} {source:4s} alpha={alpha:.3f} {cal_scene:8s}->{test_scene:6s}: "
                  f"runs={n}, cert={n_cert}, mean_viol={mean_viol:.4f}, "
                  f"exceeds={exceeds:.3f}, yield={mean_yield:.3f}")

    print("Done.")


if __name__ == "__main__":
    main()