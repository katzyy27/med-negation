"""Project constants for Stage A infrastructure and Phase 3 frozen settings.

Only already-decided infrastructure/model choices belong here.
Downstream concepts, alpha values, label policy, splits, and other
HUMAN-owned experimental choices are intentionally not defined here.
"""

import os
import numpy as np
from pathlib import Path


# WSL-local data/cache roots. Large data and caches never live in the repo.
data_root = Path(os.environ.get("DATA_ROOT", Path.home() / "data"))
cache_root = Path(
    os.environ.get(
        "CACHE_ROOT",
        Path.home() / "cache" / "negation_cxr",
    )
)

# Repository paths.
project_dir = Path(__file__).resolve().parents[1]
results_dir = project_dir / "results"
raw_dir = results_dir / "raw"

# COCO val2017.
coco_dir = data_root / "coco"
coco_image_dir = coco_dir / "val2017"
coco_annotations = coco_dir / "annotations" / "instances_val2017.json"
coco_num_images = 5000

# Stage A evidence sources already verified by smoke test.
clip_model = "ViT-B-32"
clip_pretrained = "openai"
clip_embed_dim = 512

yolo_weights = "yolo11n.pt"
yolo_num_classes = 80

# Cache location / artifact names.
coco_cache_dir = cache_root / "coco"
clip_cache_name = "clip_image_embeddings.npz"
yolo_cache_name = "yolo_all_class_scores.npz"
cache_metadata_name = "metadata.json"

# IMPORTANT:
# Do not hard-code YOLO class ordering here.
# The cache implementation must obtain the class-id -> class-name mapping
# from the loaded YOLO model/result, validate that it has 80 classes,
# and save that exact ordered mapping with the cache metadata.

# =============================================================================
# PHASE 3 FROZEN SETTINGS (CheXpert-small rungs 1 and 2)
# Frozen on 2026-11-06 per preregistration.md entry dated 2026-11-06
# =============================================================================

# CheXpert-small data paths
chexpert_dir = data_root / "chexpert" / "CheXpert-v1.0-small"
chexpert_train_csv = chexpert_dir / "train.csv"
chexpert_valid_csv = chexpert_dir / "valid.csv"

# Provisional findings for Phase 3 (frozen 2026-11-06)
chexpert_findings = [
    "Pleural Effusion",
    "Cardiomegaly",
    "Atelectasis",
    "Edema",
]

# Risk parameters (frozen 2026-11-06)
chexpert_alpha_primary = 0.10
chexpert_alpha_secondary = 0.05
chexpert_delta = 0.10

# Label policies for report labels (frozen 2026-11-06)
# "strict": uncertain=-1 -> positive=1, blank=excluded from denominator
# "lenient": uncertain=-1 -> negative=0, blank=excluded from denominator
# "blank_as_negative": uncertain=-1 -> positive=1, blank=negative=0
chexpert_label_policies = ["strict", "lenient", "blank_as_negative"]
chexpert_primary_label_policy = "strict"

# Minimum useful yield for development feasibility (frozen 2026-11-06)
chexpert_min_yield = 0.05

# Split configuration (frozen 2026-11-06; amended 2026-11-06 for three-way split)
chexpert_split_seed = 20261106
chexpert_dev_frac = 0.70      # 70% of frontal train patients -> development
chexpert_cal_frac = 0.15      # 15% -> calibration
# Rung-1 test fraction = 1 - dev_frac - cal_frac = 0.15 (15%)
chexpert_valid_patients = 200  # Valid set size (radiologist consensus)

# BiomedCLIP configuration (frozen 2026-11-06; amended 2026-11-07 for quantile grid)
biomedclip_model = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
biomedclip_embed_dim = 512

# BiomedCLIP score-quantile grid (frozen 2026-11-07 per prereg_amendment)
biomedclip_quantile_levels = np.array([
    0.01, 0.02, 0.03, 0.04, 0.05,   # Strict region: first 5% of development scores
    0.075, 0.10, 0.125, 0.15, 0.175, 0.20,  # Early retrieval
    0.25, 0.30, 0.35, 0.40, 0.45, 0.50,     # Mid-range
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80,     # Looser
    0.85, 0.90, 0.925, 0.95, 0.975, 0.99    # Very loose
])  # 29 quantile levels
biomedclip_min_n_returned = 50  # Minimum retrieval at strictest threshold on development set

# CheXpert cache location
chexpert_cache_dir = cache_root / "chexpert"

# =============================================================================
# INDEPENDENT TEST EVALUATION FROZEN CONSTANTS
# =============================================================================

# BiomedCLIP frozen revision
BIOMEDCLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"

# Frozen artifact manifest SHA-256 (Priority 4B freeze)
FROZEN_ARTIFACT_MANIFEST_SHA256 = "97b980bad69053ff8307e6e1f46dd0522225b825e0036e4140b0884f00d17836"

# Frozen blank-as-negative calibration SHA-256
FROZEN_CALIBRATION_SHA256 = "c97418b56e9619a04dc6aad1de07d76984051184bbd70fc602509cd5d56285f6"

# Frozen split hash (2026-11-06 three-way split)
FROZEN_SPLIT_HASH = "1af4489b5428c44e"

# Eligible findings for independent test (from calibration)
ELIGIBLE_FINDINGS = ["Pleural Effusion", "Cardiomegaly", "Edema"]

# Selection seed (Option 2, finding-independent)
SELECTION_SEED = 20261106

# Label policies
LABEL_POLICIES = ["strict", "lenient", "blank_as_negative"]

# COCO frozen concepts (Stage A)
FROZEN_CONCEPTS = ["dog", "bus", "bicycle", "horse", "person"]

# COCO calibration delta (frozen 2026-11-06)
DELTA = 0.10
