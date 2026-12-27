"""Generate prespecified threshold grids from development data for calibration.

This script loads the frozen development CLIP scores (candidate A) and YOLO scores,
then generates threshold grids for each source-concept combination.

The grids are SAVED to disk and FROZEN before any calibration labels are inspected.
"""

import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

from src.calibrate import ThresholdGrid, generate_threshold_grid_from_development, generate_fixed_threshold_grid
from src.presence_scores import load_clip_cache, load_yolo_cache
from scripts.clip_dev_selection import (
    load_dev_data,
    load_clip_embeddings,
    compute_candidate_scores,
    FROZEN_CONCEPTS,
    TEMPLATE_A,
    TEMPLATES_B,
    TEMPLATE_C_NEUTRAL,
)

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


@dataclass
class GridConfig:
    """Configuration for grid generation."""
    n_grid_points: int = 20
    include_zero_for_yolo: bool = True
    clip_source: str = "CLIP"  # "CLIP" uses candidate A (selected)


def load_development_clip_scores(device: str = "cuda") -> Dict[str, np.ndarray]:
    """Load CLIP candidate A scores for development set."""
    dev_image_ids, labels = load_dev_data()
    dev_embeddings = load_clip_embeddings(dev_image_ids)

    if open_clip is None:
        raise ImportError("open_clip not installed")
    model, _, _ = open_clip.create_model_and_transforms(
        clip_model, pretrained=clip_pretrained, device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(clip_model)

    scores = compute_candidate_scores(dev_embeddings, model, tokenizer, device)
    # Return only candidate A (selected)
    return {concept: scores[concept]["A"] for concept in FROZEN_CONCEPTS}


def load_development_yolo_scores() -> Dict[str, np.ndarray]:
    """Load YOLO max confidence scores for development set."""
    dev_image_ids, _ = load_dev_data()

    yolo_scores, yolo_image_ids, yolo_class_names = load_yolo_cache(
        coco_cache_dir, yolo_cache_name
    )

    # Map from image ID to index in cache
    id_to_idx = {img_id: idx for idx, img_id in enumerate(yolo_image_ids)}
    dev_indices = [id_to_idx[img_id] for img_id in dev_image_ids]
    dev_yolo_scores = yolo_scores[dev_indices]

    # Map concept name to YOLO class index
    concept_to_class_idx = {name: i for i, name in enumerate(yolo_class_names)}

    # Extract scores for our 5 concepts
    result = {}
    for concept in FROZEN_CONCEPTS:
        if concept in concept_to_class_idx:
            class_idx = concept_to_class_idx[concept]
            result[concept] = dev_yolo_scores[:, class_idx]
        else:
            raise ValueError(f"Concept {concept} not found in YOLO classes")

    return result


def save_threshold_grids(
    clip_grids: Dict[str, ThresholdGrid],
    yolo_grids: Dict[str, ThresholdGrid],
    output_path: Path,
):
    """Save threshold grids to JSON."""
    # Convert to serializable format
    def grid_to_dict(grid: ThresholdGrid) -> Dict:
        return {
            "values": grid.values.tolist(),
            "source": grid.source,
            "concept": grid.concept,
            "description": grid.description,
        }

    data = {
        "clip_grids": {c: grid_to_dict(g) for c, g in clip_grids.items()},
        "yolo_grids": {c: grid_to_dict(g) for c, g in yolo_grids.items()},
        "config": {
            "n_grid_points": 20,
            "include_zero_for_yolo": True,
            "clip_source": "A",
            "clip_candidate": "direct_similarity",
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Saved threshold grids to {output_path}")


def load_threshold_grids(input_path: Path) -> Tuple[Dict[str, ThresholdGrid], Dict[str, ThresholdGrid]]:
    """Load threshold grids from JSON."""
    with open(input_path) as f:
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


def main():
    """Generate and save threshold grids from development data."""
    import argparse

    parser = argparse.ArgumentParser(description="Generate calibration threshold grids from development data")
    parser.add_argument("--output", type=str, default="results/raw/calibration_threshold_grids.json",
                        help="Output path for grids")
    parser.add_argument("--device", type=str, default="cuda", help="Device for CLIP text encoding")
    parser.add_argument("--n-grid", type=int, default=20, help="Number of grid points per concept")
    parser.add_argument("--include-zero-for-yolo", type=bool, default=True, help="Include t=0 for YOLO grid")
    args = parser.parse_args()

    print("Loading development CLIP scores (candidate A)...")
    clip_scores = load_development_clip_scores(device=args.device)

    print("Loading development YOLO scores...")
    yolo_scores = load_development_yolo_scores()

    dev_image_ids, dev_labels = load_dev_data()

    clip_grids = {}
    yolo_grids = {}

    for concept in FROZEN_CONCEPTS:
        print(f"\nGenerating grids for {concept}...")

        # CLIP grid from development scores
        clip_grid = generate_threshold_grid_from_development(
            clip_scores[concept],
            dev_labels[concept],
            "CLIP",
            concept,
            n_grid=args.n_grid,
        )
        clip_grids[concept] = clip_grid
        print(f"  CLIP: {len(clip_grid.values)} thresholds, range [{clip_grid.values[0]:.4f}, {clip_grid.values[-1]:.4f}]")

        # YOLO grid from development scores (with t=0)
        yolo_grid = generate_threshold_grid_from_development(
            yolo_scores[concept],
            dev_labels[concept],
            "YOLO",
            concept,
            n_grid=args.n_grid,
            include_zero_for_yolo=args.include_zero_for_yolo,
        )
        yolo_grids[concept] = yolo_grid
        print(f"  YOLO: {len(yolo_grid.values)} thresholds, range [{yolo_grid.values[0]:.4f}, {yolo_grid.values[-1]:.4f}]")

    save_threshold_grids(clip_grids, yolo_grids, Path(args.output))

    # Also save the raw development scores for reference
    scores_output = Path(args.output).with_name("development_scores.npz")
    np.savez_compressed(
        scores_output,
        **{f"clip_{c}": clip_scores[c] for c in FROZEN_CONCEPTS},
        **{f"yolo_{c}": yolo_scores[c] for c in FROZEN_CONCEPTS},
        **{f"labels_{c}": dev_labels[c] for c in FROZEN_CONCEPTS},
        dev_image_ids=np.array(dev_image_ids),
    )
    print(f"\nSaved development scores to {scores_output}")


if __name__ == "__main__":
    main()