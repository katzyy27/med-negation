#!/usr/bin/env python3
"""Verify scoring pipeline for Priority 4 scientific validation."""

import numpy as np
import torch
import sys
sys.path.insert(0, "/mnt/v/Projects/Medi-Negation")

from scripts.chexpert_split import load_chexpert_labels, get_all_frontal_images
from scripts.run_dev_feasibility import (
    apply_strict_policy_on_selected,
    select_option2_images,
    load_biomedclip_model,
    compute_biomedclip_scores,
)
from src.constants import chexpert_findings
import json


def main():
    with open("/home/ktz/cache/negation_cxr/chexpert/split_20261106.json") as f:
        manifest = json.load(f)

    dev_ids = manifest["dev_patient_ids"]

    train_df = load_chexpert_labels("/home/ktz/data/chexpert/CheXpert-v1.0-small/train.csv")
    train_frontal_all = get_all_frontal_images(train_df)
    dev_df = train_frontal_all[train_frontal_all["patient_id"].isin(dev_ids)].copy()

    selected_paths, selected_studies = select_option2_images(dev_df, dev_ids)

    data = np.load("/home/ktz/cache/negation_cxr/chexpert/biomedclip_dev.npz", allow_pickle=False)
    embeddings = data["embeddings"]

    model, _ = load_biomedclip_model("cuda", "~/cache/negation_cxr/biomedclip_snapshot")
    scores = compute_biomedclip_scores(embeddings, model, "cuda", chexpert_findings, "~/cache/negation_cxr/biomedclip_snapshot/tokenizer")

    binary_labels, denominator = apply_strict_policy_on_selected(dev_df, selected_studies, chexpert_findings)

    print("=== 2. SCORING PIPELINE VERIFICATION ===")
    print("Scores shape:", scores.shape)
    print("Score range: [" + str(scores.min()) + ", " + str(scores.max()) + "]")
    print("Score mean:", scores.mean(), "std:", scores.std())

    from transformers import AutoTokenizer
    from pathlib import Path
    tokenizer_path = Path("~/cache/negation_cxr/biomedclip_snapshot/tokenizer").expanduser()
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
    prompts = ["a chest X-ray showing " + f for f in chexpert_findings]
    print("Prompts:", prompts)
    tokens = tokenizer(prompts, padding="max_length", max_length=256, truncation=True, return_tensors="pt")
    print("Tokens shape:", tokens["input_ids"].shape)

    with torch.no_grad():
        text_features = model.encode_text(tokens["input_ids"].to("cuda"), normalize=True)
    print("Text features shape:", text_features.shape)
    print("Text features norm:", text_features.norm(dim=-1).cpu().numpy())

    image_features = torch.from_numpy(embeddings).to("cuda")
    img_norms = image_features.norm(dim=-1).cpu().numpy()
    print("Image features norm range: [" + str(img_norms.min()) + ", " + str(img_norms.max()) + "]")

    with torch.no_grad():
        recomputed = image_features @ text_features.T
    print("Recomputed matches:", np.allclose(recomputed.cpu().numpy(), scores, atol=1e-5))


if __name__ == "__main__":
    main()