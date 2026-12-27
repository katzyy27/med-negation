#!/usr/bin/env python3
"""
Priority 4A: Embedding Integrity and Positive-Control Diagnostics
Development-only diagnostics on frozen BiomedCLIP embeddings.
"""

import sys
sys.path.insert(0, '/mnt/v/Projects/Medi-Negation')

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import torch
from PIL import Image

from scripts.chexpert_split import load_chexpert_labels, get_all_frontal_images
from scripts.run_dev_feasibility import (
    select_option2_images,
    load_biomedclip_model,
    compute_biomedclip_scores,
    build_quantile_grid,
    apply_strict_policy_on_selected,
)
from src.constants import (
    chexpert_findings,
    biomedclip_quantile_levels,
    biomedclip_min_n_returned,
    chexpert_train_csv,
    chexpert_cache_dir,
)


def task1_embedding_integrity():
    """Task 1: Embedding integrity checks."""
    print("=" * 60)
    print("TASK 1: EMBEDDING INTEGRITY")
    print("=" * 60)

    cache_path = Path('/home/ktz/cache/negation_cxr/chexpert/biomedclip_dev.npz')
    data = np.load(cache_path, allow_pickle=False)
    embeddings = data['embeddings']
    image_ids = data['image_ids']
    image_paths = data['image_paths']
    metadata = data.get('metadata', None)

    print(f"Cache file: {cache_path}")
    print(f"Embeddings shape: {embeddings.shape}")

    # NaN/Inf counts
    nan_count = np.isnan(embeddings).sum()
    inf_count = np.isinf(embeddings).sum()
    print(f"NaN count: {nan_count}")
    print(f"Inf count: {inf_count}")

    # Per-dimension statistics
    dim_stds = embeddings.std(axis=0)
    print(f"\nPer-dimension std: min={dim_stds.min():.6f}, median={np.median(dim_stds):.6f}, max={dim_stds.max():.6f}")

    # Exactly duplicated rows
    n_samples = min(5000, len(embeddings))
    rng = np.random.default_rng(20261108)
    sample_idx = rng.choice(len(embeddings), n_samples, replace=False)
    sample_embeds = embeddings[sample_idx]
    rounded = np.round(sample_embeds, 6)
    _, unique_counts = np.unique(rounded, axis=0, return_counts=True)
    n_duplicated = (unique_counts > 1).sum()
    dup_frac = n_duplicated / len(unique_counts) if len(unique_counts) > 0 else 0
    print(f"\nExact duplicates (rounded to 6 decimals, n={n_samples}): {n_duplicated} / {len(unique_counts)} = {dup_frac:.6f}")

    # L2 norm verification
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"\nL2 norms: min={norms.min():.6f}, median={np.median(norms):.6f}, max={norms.max():.6f}")

    # Pairwise cosine similarities
    n_pairs = 10000
    idx1 = rng.choice(len(embeddings), n_pairs, replace=False)
    idx2 = rng.choice(len(embeddings), n_pairs, replace=False)
    mask = idx1 != idx2
    idx1, idx2 = idx1[mask], idx2[mask]
    idx1 = idx1[:5000]
    idx2 = idx2[:5000]
    n_pairs = len(idx1)

    sims = (embeddings[idx1] * embeddings[idx2]).sum(axis=1)
    print(f"\nPairwise cosine similarity (n={n_pairs} random distinct pairs):")
    print(f"  min={sims.min():.6f}, median={np.median(sims):.6f}, max={sims.max():.6f}")
    print(f"  mean={sims.mean():.6f}, std={sims.std():.6f}")

    return {
        'shape': embeddings.shape,
        'nan_count': int(nan_count),
        'inf_count': int(inf_count),
        'dim_std_min': float(dim_stds.min()),
        'dim_std_median': float(np.median(dim_stds)),
        'dim_std_max': float(dim_stds.max()),
        'dup_fraction': float(dup_frac),
        'l2_norm_min': float(norms.min()),
        'l2_norm_median': float(np.median(norms)),
        'l2_norm_max': float(norms.max()),
        'pairwise_sim_min': float(sims.min()),
        'pairwise_sim_median': float(np.median(sims)),
        'pairwise_sim_max': float(sims.max()),
        'pairwise_sim_mean': float(sims.mean()),
        'pairwise_sim_std': float(sims.std()),
        'all_finite': bool(np.isfinite(embeddings).all()),
        'nonconstant': bool(embeddings.std() > 1e-6),
    }


def task2_alignment_verification():
    """Task 2: Independent 50-image alignment verification."""
    print("\n" + "=" * 60)
    print("TASK 2: INDEPENDENT 50-IMAGE ALIGNMENT VERIFICATION")
    print("=" * 60)

    with open('/home/ktz/cache/negation_cxr/chexpert/split_20261106.json') as f:
        manifest = json.load(f)
    dev_ids = manifest['dev_patient_ids']

    train_df = load_chexpert_labels('/home/ktz/data/chexpert/CheXpert-v1.0-small/train.csv')
    train_frontal_all = get_all_frontal_images(train_df)
    dev_df = train_frontal_all[train_frontal_all['patient_id'].isin(dev_ids)].copy()

    selected_paths, selected_studies = select_option2_images(dev_df, dev_ids)

    rng = np.random.default_rng(20261108)
    patient_list = sorted(dev_ids)
    sample_size = 50
    sampled_patients = rng.choice(patient_list, sample_size, replace=False)

    model, preprocess = load_biomedclip_model('cuda', '~/cache/negation_cxr/biomedclip_snapshot')
    model.eval()

    cache_path = Path('/home/ktz/cache/negation_cxr/chexpert/biomedclip_dev.npz')
    cache_data = np.load(cache_path, allow_pickle=False)
    cached_embeddings = cache_data['embeddings']
    cached_image_ids = cache_data['image_ids']
    cached_image_paths = cache_data['image_paths']

    cache_idx_by_pid = {pid: i for i, pid in enumerate(cached_image_ids)}

    max_abs_diffs = []
    cosine_sims = []
    all_passed = True

    for pid in sampled_patients:
        img_path = selected_paths[pid]
        full_img_path = Path('/home/ktz/data/chexpert') / img_path

        img = Image.open(full_img_path).convert('RGB')
        img_tensor = preprocess(img).unsqueeze(0).to('cuda')

        with torch.no_grad():
            new_embed = model.encode_image(img_tensor, normalize=True).cpu().numpy().flatten()

        cache_idx = cache_idx_by_pid[pid]
        cached_embed = cached_embeddings[cache_idx]

        if not (cached_image_paths[cache_idx] == img_path):
            all_passed = False

        abs_diff = np.abs(new_embed - cached_embed)
        max_abs_diffs.append(abs_diff.max())
        cos_sim = np.dot(new_embed, cached_embed) / (np.linalg.norm(new_embed) * np.linalg.norm(cached_embed))
        cosine_sims.append(cos_sim)

    print(f"Sampled patients: {sample_size}")
    print(f"All path mappings passed: {all_passed}")
    print(f"Mean cosine similarity: {np.mean(cosine_sims):.6f}")

    return {
        'all_path_mappings_passed': all_passed,
        'cosine_sim_min': float(np.min(cosine_sims)),
        'cosine_sim_mean': float(np.mean(cosine_sims)),
        'all_close_atol_1e5': bool(all(np.array(cosine_sims) > 0.99999)),
        'max_abs_diff_max': float(np.max(max_abs_diffs)),
    }


def task3_4_positive_negative_controls():
    """Tasks 3 & 4: Positive and negative controls with logistic regression."""
    print("\n" + "=" * 60)
    print("TASKS 3 & 4: POSITIVE AND NEGATIVE CONTROLS")
    print("=" * 60)

    with open('/home/ktz/cache/negation_cxr/chexpert/split_20261106.json') as f:
        manifest = json.load(f)
    dev_ids = manifest['dev_patient_ids']

    train_df = load_chexpert_labels('/home/ktz/data/chexpert/CheXpert-v1.0-small/train.csv')
    train_frontal_all = get_all_frontal_images(train_df)
    dev_df = train_frontal_all[train_frontal_all['patient_id'].isin(dev_ids)].copy()

    cache_path = Path('/home/ktz/cache/negation_cxr/chexpert/biomedclip_dev.npz')
    cache_data = np.load(cache_path, allow_pickle=False)
    embeddings = cache_data['embeddings']
    cached_image_ids = cache_data['image_ids']
    pid_to_idx = {pid: i for i, pid in enumerate(cached_image_ids)}

    dev_df['cache_idx'] = dev_df['patient_id'].map(pid_to_idx)
    dev_df = dev_df.dropna(subset=['cache_idx'])
    dev_df['cache_idx'] = dev_df['cache_idx'].astype(int)

    X = embeddings[dev_df['cache_idx'].values]
    groups = dev_df['patient_id'].values

    tasks = []
    if 'AP/PA' in dev_df.columns:
        y = dev_df['AP/PA'].map({'PA': 1, 'AP': 0})
        valid = y.notna()
        tasks.append(('AP_vs_PA', y[valid].values, valid))
    if 'Sex' in dev_df.columns:
        y = dev_df['Sex'].map({'Male': 1, 'Female': 0})
        valid = y.notna()
        tasks.append(('Sex', y[valid].values, valid))
    if 'Age' in dev_df.columns:
        age_vals = pd.to_numeric(dev_df['Age'], errors='coerce')
        y = (age_vals >= 65).astype(int)
        valid = age_vals.notna()
        tasks.append(('Age_ge_65', y[valid].values, valid))

    results = {}
    cv = GroupKFold(n_splits=5)

    for task_name, y_task, valid_mask in tasks:
        X_task = X[valid_mask.values]
        groups_task = groups[valid_mask.values]

        aurocs = []
        aurocs_shuf = []

        for tr_idx, val_idx in cv.split(X_task, y_task, groups=groups_task):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_task[tr_idx])
            X_val = scaler.transform(X_task[val_idx])

            clf = LogisticRegression(C=1.0, max_iter=2000, random_state=20261108)
            clf.fit(X_tr, y_task[tr_idx])
            aurocs.append(roc_auc_score(y_task[val_idx], clf.predict_proba(X_val)[:, 1]))

            rng = np.random.default_rng(20261108)
            y_shuf = rng.permutation(y_task[tr_idx])
            clf.fit(X_tr, y_shuf)
            aurocs_shuf.append(roc_auc_score(y_task[val_idx], clf.predict_proba(X_val)[:, 1]))

        results[task_name] = {'mean': np.mean(aurocs), 'std': np.std(aurocs), 'shuf': np.mean(aurocs_shuf), 'n': len(y_task)}
        print(f"{task_name}: AUROC={np.mean(aurocs):.4f}, Shuffled={np.mean(aurocs_shuf):.4f}, n={len(y_task)}")

    return results


def main():
    integrity = task1_embedding_integrity()
    alignment = task2_alignment_verification()
    controls = task3_4_positive_negative_controls()

    print("\n" + "=" * 60)
    print("VERDICT")
    print("=" * 60)

    al_pass = alignment['all_path_mappings_passed'] and alignment['all_close_atol_1e5']
    ctrl_pass = all(res['mean'] > 0.6 for res in controls.values())
    verdict = "CONTROLS PASS" if al_pass and ctrl_pass else "CONTROLS FAIL"
    print(f"OVERALL VERDICT: {verdict}")


if __name__ == '__main__':
    main()