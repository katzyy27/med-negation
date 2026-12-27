"""CLIP development-score selection for COCO concepts.

Implements the preregistered Stage A CLIP development-score selection procedure.
Computes three candidate presence scores (A, B, C), evaluates on the frozen
development split with bootstrap confidence intervals, and applies the global
selection rule.

Does NOT execute real development evaluation without explicit invocation.
"""

import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from pycocotools.coco import COCO
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

try:
    import open_clip
except ImportError:
    open_clip = None

from src.constants import (
    coco_dir,
    coco_annotations,
    clip_model,
    clip_pretrained,
    clip_embed_dim,
    coco_cache_dir,
    clip_cache_name,
)
from src.presence_scores import load_clip_cache, CacheMetadata


# Frozen concepts (exact COCO category names)
FROZEN_CONCEPTS = ["dog", "bus", "bicycle", "horse", "person"]

# Bootstrap settings
BOOTSTRAP_SEED = 20261106
BOOTSTRAP_NUM_RESAMPLES = 2000
BOOTSTRAP_CONFIDENCE = 0.975  # Two-sided 97.5% intervals (Bonferroni for 2 comparisons)
BONFERRONI_COMPARISONS = 2

# Low-score diagnostic yields
DIAGNOSTIC_YIELDS = [0.25, 0.50, 0.75, 0.90]

# Text prompts
TEMPLATE_A = "a photo of a {concept}"
TEMPLATES_B = [
    "a photo of a {concept}",
    "a picture of a {concept}",
    "an image of a {concept}",
    "a photograph of a {concept}",
]
TEMPLATE_C_NEUTRAL = "a photo"


@dataclass
class DevSelectionConfig:
    """Configuration for development selection."""
    concepts: List[str]
    dev_image_ids: List[int]
    bootstrap_seed: int
    bootstrap_num_resamples: int
    bootstrap_confidence: float
    bonferroni_comparisons: int
    diagnostic_yields: List[float]
    clip_model: str
    clip_pretrained: str
    clip_embed_dim: int


@dataclass
class ConceptResults:
    """Results for a single concept."""
    concept: str
    n_positive: int
    n_negative: int
    auroc_a: float
    auroc_b: float
    auroc_c: float
    macro_auroc_a: float
    macro_auroc_b: float
    macro_auroc_c: float
    # Bootstrap CI for B - A
    ci_b_minus_a_lower: float
    ci_b_minus_a_upper: float
    # Bootstrap CI for C - A
    ci_c_minus_a_lower: float
    ci_c_minus_a_upper: float
    # Diagnostics
    diagnostics_a: Dict[float, float]  # yield -> violation fraction
    diagnostics_b: Dict[float, float]
    diagnostics_c: Dict[float, float]


@dataclass
class SelectionResult:
    """Global selection result."""
    selected_candidate: str  # "A", "B", or "C"
    selection_reason: str
    macro_auroc_a: float
    macro_auroc_b: float
    macro_auroc_c: float
    ci_b_minus_a: Tuple[float, float]
    ci_c_minus_a: Tuple[float, float]
    bootstrap_rejected: int
    concept_results: List[ConceptResults]


def load_dev_data() -> Tuple[List[int], Dict[str, np.ndarray]]:
    """Load development image IDs and construct binary labels per concept."""
    # Load dev image IDs
    with open(Path("notes/dev_image_ids.json")) as f:
        dev_data = json.load(f)
    dev_image_ids = dev_data["image_ids"]

    # Load COCO annotations
    coco = COCO(str(coco_annotations))

    # Map concept name to category ID
    cat_ids = coco.getCatIds(catNms=FROZEN_CONCEPTS)
    cat_name_to_id = {coco.loadCats(cid)[0]["name"]: cid for cid in cat_ids}

    # Build binary labels: for each concept, 1 if image has concept, 0 otherwise
    labels = {}
    for concept in FROZEN_CONCEPTS:
        cat_id = cat_name_to_id[concept]
        # Get all image IDs containing this concept in the full dataset
        pos_img_ids = set(coco.getImgIds(catIds=[cat_id]))
        # For dev images: 1 if in pos_img_ids, else 0
        labels[concept] = np.array([1 if img_id in pos_img_ids else 0 for img_id in dev_image_ids], dtype=np.int32)

    return dev_image_ids, labels


def load_clip_embeddings(dev_image_ids: List[int]) -> np.ndarray:
    """Load CLIP embeddings for development images from cache."""
    clip_embeddings, clip_image_ids = load_clip_cache(coco_cache_dir, clip_cache_name)

    # Map from image ID to index in cache
    id_to_idx = {img_id: idx for idx, img_id in enumerate(clip_image_ids)}

    # Extract embeddings for dev images in order
    dev_indices = [id_to_idx[img_id] for img_id in dev_image_ids]
    dev_embeddings = clip_embeddings[dev_indices]

    return dev_embeddings


def encode_text_embeddings(model, tokenizer, texts: List[str], device: str) -> np.ndarray:
    """Encode texts and return L2-normalized embeddings."""
    with torch.no_grad():
        tokens = tokenizer(texts).to(device)
        text_emb = model.encode_text(tokens)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
    return text_emb.cpu().numpy().astype(np.float32)


def compute_candidate_scores(
    image_embeddings: np.ndarray,
    model,
    tokenizer,
    device: str,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute candidate scores A, B, C for all concepts.

    Returns:
        Dict mapping concept -> dict with keys 'A', 'B', 'C' -> scores array (N_dev,)
    """
    # Pre-compute text embeddings for all templates
    concept_texts_a = [TEMPLATE_A.format(concept=c) for c in FROZEN_CONCEPTS]
    concept_texts_b = [[t.format(concept=c) for t in TEMPLATES_B] for c in FROZEN_CONCEPTS]
    neutral_text = TEMPLATE_C_NEUTRAL

    # Encode all text
    text_emb_a = encode_text_embeddings(model, tokenizer, concept_texts_a, device)  # (5, 512)
    text_emb_b_list = []
    for templates in concept_texts_b:
        embs = encode_text_embeddings(model, tokenizer, templates, device)  # (4, 512)
        # Mean then normalize
        mean_emb = embs.mean(axis=0)
        mean_emb = mean_emb / np.linalg.norm(mean_emb)
        text_emb_b_list.append(mean_emb)
    text_emb_b = np.stack(text_emb_b_list)  # (5, 512)
    text_emb_neutral = encode_text_embeddings(model, tokenizer, [neutral_text], device)[0]  # (512,)

    # Compute scores: cosine similarity = dot product (embeddings are normalized)
    scores = {}
    for i, concept in enumerate(FROZEN_CONCEPTS):
        # A: direct similarity
        score_a = image_embeddings @ text_emb_a[i]

        # B: four-template ensemble
        score_b = image_embeddings @ text_emb_b[i]

        # C: neutral-prompt contrast
        score_concept = image_embeddings @ text_emb_a[i]  # same as A's text embedding
        score_neutral = image_embeddings @ text_emb_neutral
        score_c = score_concept - score_neutral

        scores[concept] = {"A": score_a, "B": score_b, "C": score_c}

    return scores


def compute_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute AUROC, raising ValueError for undefined cases."""
    pos_count = labels.sum()
    neg_count = len(labels) - pos_count
    if pos_count == 0 or neg_count == 0:
        raise ValueError(f"AUROC undefined: {pos_count} positives, {neg_count} negatives")
    return float(roc_auc_score(labels, scores))


def bootstrap_macro_auroc_diffs(
    labels: Dict[str, np.ndarray],
    scores: Dict[str, Dict[str, np.ndarray]],
    seed: int,
    num_resamples: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Generate bootstrap resamples and compute paired macro-AUROC differences.

    Args:
        labels: Dict concept -> binary labels (N_dev,)
        scores: Dict concept -> dict candidate -> scores (N_dev,)
        seed: Random seed
        num_resamples: Number of valid resamples to generate

    Returns:
        (diffs_b_minus_a, diffs_c_minus_a, rejected_count)
    """
    rng = np.random.default_rng(seed)
    n_dev = len(next(iter(labels.values())))

    diffs_b_minus_a = []
    diffs_c_minus_a = []
    rejected = 0

    # Check each concept has at least one positive and one negative in full dev set
    for concept in FROZEN_CONCEPTS:
        pos = labels[concept].sum()
        neg = n_dev - pos
        if pos == 0 or neg == 0:
            raise ValueError(f"Concept {concept} has no positives or no negatives in full dev set")

    while len(diffs_b_minus_a) < num_resamples:
        # Sample with replacement
        indices = rng.integers(0, n_dev, size=n_dev)

        # Check each concept has both classes in resample
        valid = True
        for concept in FROZEN_CONCEPTS:
            resampled_labels = labels[concept][indices]
            if resampled_labels.sum() == 0 or resampled_labels.sum() == n_dev:
                valid = False
                break

        if not valid:
            rejected += 1
            continue

        # Compute macro-AUROC for each candidate
        aurocs_a = []
        aurocs_b = []
        aurocs_c = []

        for concept in FROZEN_CONCEPTS:
            resampled_labels = labels[concept][indices]
            resampled_scores_a = scores[concept]["A"][indices]
            resampled_scores_b = scores[concept]["B"][indices]
            resampled_scores_c = scores[concept]["C"][indices]

            aurocs_a.append(compute_auroc(resampled_labels, resampled_scores_a))
            aurocs_b.append(compute_auroc(resampled_labels, resampled_scores_b))
            aurocs_c.append(compute_auroc(resampled_labels, resampled_scores_c))

        macro_a = np.mean(aurocs_a)
        macro_b = np.mean(aurocs_b)
        macro_c = np.mean(aurocs_c)

        diffs_b_minus_a.append(macro_b - macro_a)
        diffs_c_minus_a.append(macro_c - macro_a)

    return np.array(diffs_b_minus_a), np.array(diffs_c_minus_a), rejected


def compute_percentile_ci(diffs: np.ndarray, confidence: float) -> Tuple[float, float]:
    """Compute two-sided percentile bootstrap confidence interval."""
    alpha = 1.0 - confidence
    lower = np.percentile(diffs, 100 * alpha / 2)
    upper = np.percentile(diffs, 100 * (1 - alpha / 2))
    return float(lower), float(upper)


def compute_low_score_diagnostics(
    labels: np.ndarray,
    scores: np.ndarray,
    image_ids: np.ndarray,
    yields: List[float],
) -> Dict[float, float]:
    """Compute violation fraction among lowest-scoring images at given yields.

    Violation = label == 1 (positive) among the lowest-scoring fraction.

    Tie-breaking: ascending image ID.
    """
    n = len(scores)
    # Sort by score ascending, then by image_id ascending
    order = np.lexsort((image_ids, scores))

    diagnostics = {}
    for yield_frac in yields:
        k = int(np.ceil(yield_frac * n))
        k = min(k, n)
        selected_idx = order[:k]
        violations = labels[selected_idx].sum()
        total = len(selected_idx)
        diagnostics[yield_frac] = float(violations) / total if total > 0 else 0.0

    return diagnostics


def apply_selection_rule(
    macro_a: float,
    macro_b: float,
    macro_c: float,
    ci_b_minus_a: Tuple[float, float],
    ci_c_minus_a: Tuple[float, float],
) -> Tuple[str, str]:
    """Apply the global selection rule.

    Returns:
        (selected_candidate, reason)
    """
    # Find highest observed macro-AUROC
    candidates = {"A": macro_a, "B": macro_b, "C": macro_c}
    # Tie-break: A before B before C
    sorted_candidates = sorted(candidates.items(), key=lambda x: (-x[1], x[0]))
    best_candidate = sorted_candidates[0][0]
    best_score = sorted_candidates[0][1]

    # If best is A, select A
    if best_candidate == "A":
        return "A", "A has highest macro-AUROC (or tied with tie-break)"

    # If best is B, check CI for B - A
    if best_candidate == "B":
        if ci_b_minus_a[0] > 0:  # Lower bound strictly above zero
            return "B", "B has highest macro-AUROC and 97.5% CI for B-A has lower bound > 0"
        else:
            return "A", "B has highest macro-AUROC but CI for B-A includes 0; selecting A per rule"

    # If best is C, check CI for C - A
    if best_candidate == "C":
        if ci_c_minus_a[0] > 0:
            return "C", "C has highest macro-AUROC and 97.5% CI for C-A has lower bound > 0"
        else:
            return "A", "C has highest macro-AUROC but CI for C-A includes 0; selecting A per rule"

    return "A", "Default to A"


def run_dev_selection(device: str = "cuda") -> SelectionResult:
    """Run the full development selection procedure."""
    print("Loading development data...")
    dev_image_ids, labels = load_dev_data()
    dev_image_ids_arr = np.array(dev_image_ids)

    print(f"Development set: {len(dev_image_ids)} images")
    for concept in FROZEN_CONCEPTS:
        pos = labels[concept].sum()
        print(f"  {concept}: {pos} positive, {len(dev_image_ids) - pos} negative")

    print("Loading CLIP embeddings...")
    dev_embeddings = load_clip_embeddings(dev_image_ids)
    print(f"Embeddings shape: {dev_embeddings.shape}")

    print("Loading CLIP model for text encoding...")
    if open_clip is None:
        raise ImportError("open_clip not installed")
    model, _, _ = open_clip.create_model_and_transforms(
        clip_model, pretrained=clip_pretrained, device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(clip_model)

    print("Computing candidate scores...")
    scores = compute_candidate_scores(dev_embeddings, model, tokenizer, device)

    print("Computing per-concept AUROCs...")
    concept_results = []
    macro_aurocs = {"A": [], "B": [], "C": []}

    for concept in FROZEN_CONCEPTS:
        auroc_a = compute_auroc(labels[concept], scores[concept]["A"])
        auroc_b = compute_auroc(labels[concept], scores[concept]["B"])
        auroc_c = compute_auroc(labels[concept], scores[concept]["C"])

        macro_aurocs["A"].append(auroc_a)
        macro_aurocs["B"].append(auroc_b)
        macro_aurocs["C"].append(auroc_c)

        print(f"  {concept}: A={auroc_a:.4f}, B={auroc_b:.4f}, C={auroc_c:.4f}")

    macro_a = float(np.mean(macro_aurocs["A"]))
    macro_b = float(np.mean(macro_aurocs["B"]))
    macro_c = float(np.mean(macro_aurocs["C"]))
    print(f"Macro-AUROC: A={macro_a:.4f}, B={macro_b:.4f}, C={macro_c:.4f}")

    print("Running bootstrap...")
    diffs_b_minus_a, diffs_c_minus_a, rejected = bootstrap_macro_auroc_diffs(
        labels, scores, BOOTSTRAP_SEED, BOOTSTRAP_NUM_RESAMPLES
    )
    print(f"Valid resamples: {len(diffs_b_minus_a)}, Rejected: {rejected}")

    # Bonferroni-adjusted confidence: 1 - alpha/2 for each of 2 comparisons
    # For two-sided 97.5% intervals with Bonferroni over 2 comparisons:
    # We want family-wise 95%, so each interval is at 1 - 0.05/2 = 0.975
    ci_b_minus_a = compute_percentile_ci(diffs_b_minus_a, BOOTSTRAP_CONFIDENCE)
    ci_c_minus_a = compute_percentile_ci(diffs_c_minus_a, BOOTSTRAP_CONFIDENCE)
    print(f"CI B-A: [{ci_b_minus_a[0]:.4f}, {ci_b_minus_a[1]:.4f}]")
    print(f"CI C-A: [{ci_c_minus_a[0]:.4f}, {ci_c_minus_a[1]:.4f}]")

    print("Computing low-score diagnostics...")
    diagnostics = {}
    for candidate in ["A", "B", "C"]:
        diagnostics[candidate] = {}
        for concept in FROZEN_CONCEPTS:
            diag = compute_low_score_diagnostics(
                labels[concept],
                scores[concept][candidate],
                dev_image_ids_arr,
                DIAGNOSTIC_YIELDS,
            )
            diagnostics[candidate][concept] = diag

    # Build concept results
    for concept in FROZEN_CONCEPTS:
        concept_results.append(ConceptResults(
            concept=concept,
            n_positive=int(labels[concept].sum()),
            n_negative=int(len(dev_image_ids) - labels[concept].sum()),
            auroc_a=macro_aurocs["A"][FROZEN_CONCEPTS.index(concept)],
            auroc_b=macro_aurocs["B"][FROZEN_CONCEPTS.index(concept)],
            auroc_c=macro_aurocs["C"][FROZEN_CONCEPTS.index(concept)],
            macro_auroc_a=macro_a,
            macro_auroc_b=macro_b,
            macro_auroc_c=macro_c,
            ci_b_minus_a_lower=ci_b_minus_a[0],
            ci_b_minus_a_upper=ci_b_minus_a[1],
            ci_c_minus_a_lower=ci_c_minus_a[0],
            ci_c_minus_a_upper=ci_c_minus_a[1],
            diagnostics_a=diagnostics["A"][concept],
            diagnostics_b=diagnostics["B"][concept],
            diagnostics_c=diagnostics["C"][concept],
        ))

    print("Applying selection rule...")
    selected, reason = apply_selection_rule(macro_a, macro_b, macro_c, ci_b_minus_a, ci_c_minus_a)
    print(f"Selected: {selected} - {reason}")

    return SelectionResult(
        selected_candidate=selected,
        selection_reason=reason,
        macro_auroc_a=macro_a,
        macro_auroc_b=macro_b,
        macro_auroc_c=macro_c,
        ci_b_minus_a=ci_b_minus_a,
        ci_c_minus_a=ci_c_minus_a,
        bootstrap_rejected=rejected,
        concept_results=concept_results,
    )


def save_results(result: SelectionResult, output_path: Path):
    """Save results to JSON."""
    # Convert to serializable dict
    def convert(obj):
        if isinstance(obj, (np.float32, np.float64, np.int32, np.int64)):
            return float(obj) if isinstance(obj, (np.float32, np.float64)) else int(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(convert(v) for v in obj)
        if hasattr(obj, '__dataclass_fields__'):
            return convert(asdict(obj))
        return obj

    serializable = convert(asdict(result))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"Results saved to {output_path}")


def main():
    """CLI entry point - DRY RUN ONLY unless --run is specified."""
    import argparse

    parser = argparse.ArgumentParser(description="CLIP development-score selection")
    parser.add_argument("--run", action="store_true", help="Actually run the selection (not dry run)")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda or cpu)")
    parser.add_argument("--output", type=str, default="results/raw/clip_dev_selection.json", help="Output path")
    args = parser.parse_args()

    if not args.run:
        print("DRY RUN: Script loaded successfully. Use --run to execute.")
        print("Configuration:")
        print(f"  Concepts: {FROZEN_CONCEPTS}")
        print(f"  Bootstrap seed: {BOOTSTRAP_SEED}")
        print(f"  Bootstrap resamples: {BOOTSTRAP_NUM_RESAMPLES}")
        print(f"  Bootstrap confidence: {BOOTSTRAP_CONFIDENCE}")
        print(f"  Diagnostic yields: {DIAGNOSTIC_YIELDS}")
        return

    print("Running CLIP development-score selection...")
    result = run_dev_selection(device=args.device)
    save_results(result, Path(args.output))
    print("Done.")


if __name__ == "__main__":
    main()