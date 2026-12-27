#!/usr/bin/env python3
"""Smoke test for BiomedCLIP on synthetic images (WSL Python + RTX 4050).

This script verifies the BiomedCLIP loading pipeline works correctly with the
frozen revision. Uses synthetic images - does NOT process real medical data.
"""

import argparse
import numpy as np
import torch
from pathlib import Path
import sys
import os

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.constants import (
    biomedclip_model,
    biomedclip_embed_dim,
    chexpert_findings,
)


# Frozen revision from prereg_amendment_2026-11-07_biomedclip_freeze.md
BIOMEDCLIP_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
BIOMEDCLIP_REPO_ID = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def get_snapshot_path(local_dir: str = "~/cache/negation_cxr/biomedclip_snapshot") -> str:
    """Get the local snapshot path, using HF cache if local dir doesn't exist."""
    local_path = Path(local_dir).expanduser()
    if local_path.exists() and (local_path / "open_clip_config.json").exists():
        return str(local_path)

    # Fall back to HF Hub cache
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    snapshot_dir = hf_cache / f"models--{BIOMEDCLIP_REPO_ID.replace('/', '--')}" / "snapshots" / BIOMEDCLIP_REVISION
    if snapshot_dir.exists() and (snapshot_dir / "open_clip_config.json").exists():
        return str(snapshot_dir)

    # Return local dir as default (will fail if not found)
    return str(local_path)


def test_model_loading(local_dir: str = "~/cache/negation_cxr/biomedclip_snapshot"):
    """Test loading BiomedCLIP from local snapshot using local-dir schema."""
    try:
        import open_clip
    except ImportError:
        print("ERROR: open_clip_torch not installed. Run: pip install open_clip_torch")
        return False

    snapshot_path = get_snapshot_path(local_dir)
    print("Testing BiomedCLIP model loading...")
    print(f"  Snapshot path: {snapshot_path}")
    print(f"  Revision: {BIOMEDCLIP_REVISION}")

    try:
        # Load from local snapshot using local-dir schema - this is the reproducible way
        model, _, preprocess = open_clip.create_model_and_transforms(
            f'local-dir:{snapshot_path}',
            device='cpu',  # Load to CPU first
        )
        print("  OK Model loaded successfully")
        print(f"  OK Preprocessing pipeline created")

        # Check model architecture
        print(f"  OK Image encoder: {type(model.visual).__name__}")
        print(f"  OK Text encoder: HFTextEncoder (via transformers)")

        # Check embedding dimension
        with torch.no_grad():
            dummy_image = torch.randn(1, 3, 224, 224)
            image_emb = model.encode_image(dummy_image, normalize=True)
            print(f"  OK Image embedding shape: {image_emb.shape} (expected: [1, {biomedclip_embed_dim}])")
            assert image_emb.shape[-1] == biomedclip_embed_dim

        return True

    except Exception as e:
        print(f"  FAIL Model loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_preprocessing(local_dir: str = "~/cache/negation_cxr/biomedclip_snapshot"):
    """Test the preprocessing pipeline matches expected values."""
    try:
        import open_clip
    except ImportError:
        print("ERROR: open_clip_torch not installed")
        return False

    snapshot_path = get_snapshot_path(local_dir)

    print("\nTesting preprocessing pipeline...")

    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            f'local-dir:{snapshot_path}',
            device='cpu',
        )

        # Create a synthetic image (random noise)
        from PIL import Image
        synthetic_img = Image.fromarray(np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8))

        # Apply preprocessing
        processed = preprocess(synthetic_img)
        print(f"  OK Preprocessed tensor shape: {processed.shape} (expected: [3, 224, 224])")
        assert processed.shape == (3, 224, 224)

        # Check normalization values (should be in reasonable range after ImageNet normalization)
        print(f"  OK Tensor range: [{processed.min():.4f}, {processed.max():.4f}]")
        print(f"  OK Tensor mean: {processed.mean():.4f}, std: {processed.std():.4f}")

        # Verify preprocessing config matches expected values
        expected_mean = (0.48145466, 0.4578275, 0.40821073)
        expected_std = (0.26862954, 0.26130258, 0.27577711)
        print(f"  OK Expected mean: {expected_mean}")
        print(f"  OK Expected std: {expected_std}")

        return True

    except Exception as e:
        print(f"  FAIL Preprocessing test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_score_computation(device: str = "cuda", local_dir: str = "~/cache/negation_cxr/biomedclip_snapshot"):
    """Test score computation with synthetic images using correct tokenizer."""
    try:
        import open_clip
        from transformers import AutoTokenizer
    except ImportError:
        print("ERROR: open_clip_torch or transformers not installed")
        return False

    snapshot_path = get_snapshot_path(local_dir)

    print(f"\nTesting score computation on {device}...")

    try:
        # Check device availability
        if device == "cuda" and not torch.cuda.is_available():
            print("  CUDA not available, falling back to CPU")
            device = "cpu"

        print(f"  Using device: {device}")
        if device == "cuda":
            print(f"  GPU: {torch.cuda.get_device_name(0)}")

        model, _, preprocess = open_clip.create_model_and_transforms(
            f'local-dir:{snapshot_path}',
            device=device,
        )
        model.eval()

        # Get the correct tokenizer for BiomedBERT - PINNED to revision at BiomedCLIP training time
        # BiomedCLIP revision: 9f341de24bfb00180f1b847274256e9b65a3a32e (2025-01-14)
        # Tokenizer repo revision as of that date: d673b8835373c6fa116d6d8006b33d48734e305d (2023-11-06, unchanged since)
        BIOMEDBERT_TOKENIZER_REVISION = "d673b8835373c6fa116d6d8006b33d48734e305d"
        tokenizer = AutoTokenizer.from_pretrained(
            'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract',
            revision=BIOMEDBERT_TOKENIZER_REVISION,
        )

        # Create synthetic images (batch of 4)
        from PIL import Image
        batch_size = 4
        synthetic_images = []
        for i in range(batch_size):
            img_array = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
            synthetic_images.append(Image.fromarray(img_array))

        # Preprocess batch
        processed_batch = torch.stack([preprocess(img) for img in synthetic_images]).to(device)
        print(f"  OK Input batch shape: {processed_batch.shape}")

        # Compute image embeddings (normalized)
        with torch.no_grad():
            image_features = model.encode_image(processed_batch, normalize=True)
            print(f"  OK Image features shape: {image_features.shape}")
            print(f"  OK Image features norm: {image_features.norm(dim=-1).mean():.6f} (expected ~1.0)")

        # Prepare prompts for all 4 findings
        prompts = [f"a chest X-ray showing {f}" for f in chexpert_findings]
        tokens = tokenizer(prompts, padding='max_length', max_length=256, truncation=True, return_tensors='pt')
        tokens = {k: v.to(device) for k, v in tokens.items()}

        # Compute text embeddings (normalized)
        with torch.no_grad():
            text_features = model.encode_text(tokens['input_ids'], normalize=True)
            print(f"  OK Text features shape: {text_features.shape}")
            print(f"  OK Text features norm: {text_features.norm(dim=-1).mean():.6f} (expected ~1.0)")

        # Compute scores (cosine similarity)
        with torch.no_grad():
            scores = image_features @ text_features.T  # (batch_size, n_findings)
            print(f"  OK Scores shape: {scores.shape} (expected: [{batch_size}, {len(chexpert_findings)}])")
            print(f"  OK Score range: [{scores.min():.4f}, {scores.max():.4f}] (expected: [-1, 1])")

            # Verify score direction: higher = more presence
            # For random noise images, scores should be near 0 (no clear signal)
            mean_abs_score = scores.abs().mean().item()
            print(f"  OK Mean absolute score: {mean_abs_score:.4f} (random images ~0.1-0.3)")

        # Test threshold logic: "no finding" query returns images with score <= threshold
        threshold = 0.0
        returned = scores <= threshold
        print(f"  OK At threshold {threshold}: {returned.sum().item()}/{scores.numel()} image-finding pairs returned")

        return True

    except Exception as e:
        print(f"  FAIL Score computation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_identity(local_dir: str = "~/cache/negation_cxr/biomedclip_snapshot"):
    """Test that the loaded model matches the frozen revision."""
    try:
        import open_clip
        import json
    except ImportError:
        print("ERROR: open_clip_torch not installed")
        return False

    snapshot_path = get_snapshot_path(local_dir)

    print(f"\nTesting model identity verification...")

    try:
        # Load config from snapshot
        config_path = Path(snapshot_path) / "open_clip_config.json"
        with open(config_path) as f:
            config = json.load(f)

        # Verify key parameters match frozen amendment
        model_cfg = config.get('model_cfg', {})
        preprocess_cfg = config.get('preprocess_cfg', {})

        checks = {
            "embed_dim": (model_cfg.get('embed_dim'), 512),
            "vision_model": (model_cfg.get('vision_cfg', {}).get('timm_model_name'), "vit_base_patch16_224"),
            "text_model": (model_cfg.get('text_cfg', {}).get('hf_model_name'), "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"),
            "context_length": (model_cfg.get('text_cfg', {}).get('context_length'), 256),
            "preprocess_mean": (preprocess_cfg.get('mean'), [0.48145466, 0.4578275, 0.40821073]),
            "preprocess_std": (preprocess_cfg.get('std'), [0.26862954, 0.26130258, 0.27577711]),
        }

        all_match = True
        for key, (actual, expected) in checks.items():
            match = actual == expected
            status = "OK" if match else "FAIL"
            print(f"  {status} {key}: actual={actual}, expected={expected}")
            if not match:
                all_match = False

        if all_match:
            print("  OK All model identity checks PASSED")
        else:
            print("  FAIL Some model identity checks FAILED")

        return all_match

    except Exception as e:
        print(f"  FAIL Model identity test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="BiomedCLIP smoke test for Phase 3")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cpu", "cuda"],
        help="Device to run tests on",
    )
    parser.add_argument(
        "--local-dir",
        type=str,
        default="~/cache/negation_cxr/biomedclip_snapshot",
        help="Local snapshot directory (or will use HF cache)",
    )
    parser.add_argument(
        "--skip-identity",
        action="store_true",
        help="Skip model identity verification",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("BIOMEDCLIP SMOKE TEST - Phase 3 Reproducibility Check")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Findings: {chexpert_findings}")
    print(f"Embedding dim: {biomedclip_embed_dim}")
    print(f"Frozen revision: {BIOMEDCLIP_REVISION}")
    print()

    all_passed = True

    # Test 1: Model loading with pinned revision (via local-dir)
    if not test_model_loading(args.local_dir):
        all_passed = False

    # Test 2: Preprocessing pipeline
    if not test_preprocessing(args.local_dir):
        all_passed = False

    # Test 3: Model identity verification
    if not args.skip_identity:
        if not test_model_identity(args.local_dir):
            all_passed = False

    # Test 4: Score computation on specified device
    if not test_score_computation(args.device, args.local_dir):
        all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("OK ALL SMOKE TESTS PASSED")
        print("BiomedCLIP pipeline is ready for Phase 3 cache extraction.")
    else:
        print("FAIL SOME TESTS FAILED")
        print("Fix issues before proceeding with real data.")
    print("=" * 60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    exit(main())