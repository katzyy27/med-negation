import sys
sys.path.insert(0, r'V:\Projects\Medi-Negation')
from scripts.chexpert_split import load_chexpert_labels, get_all_frontal_images
from scripts.run_dev_feasibility import apply_strict_policy_on_selected, select_option2_images, load_biomedclip_model, compute_biomedclip_scores, build_quantile_grid
from src.constants import chexpert_findings, biomedclip_quantile_levels, biomedclip_min_n_returned, chexpert_alpha_primary, chexpert_delta, chexpert_min_yield
from src.feasibility import oracle_yield_check
import json, numpy as np
from sklearn.metrics import roc_auc_score

# Use WSL paths
with open(r'\\wsl$\Ubuntu\home\ktz\cache\negation_cxr\chexpert\split_20261106.json') as f: manifest = json.load(f)
dev_ids = manifest['dev_patient_ids']
train_df = load_chexpert_labels(r'\\wsl$\Ubuntu\home\ktz\data\chexpert\CheXpert-v1.0-small\train.csv')
train_frontal_all = get_all_frontal_images(train_df)
dev_df = train_frontal_all[train_frontal_all['patient_id'].isin(dev_ids)].copy()
selected_paths, selected_studies = select_option2_images(dev_df, dev_ids)
data = np.load(r'\\wsl$\Ubuntu\home\ktz\cache\negation_cxr\chexpert\biomedclip_dev.npz', allow_pickle=False)
embeddings = data['embeddings']
model, _ = load_biomedclip_model('cuda', r'\\wsl$\Ubuntu\home\ktz\cache\negation_cxr\biomedclip_snapshot')
scores = compute_biomedclip_scores(embeddings, model, 'cuda', chexpert_findings, r'\\wsl$\Ubuntu\home\ktz\cache\negation_cxr\biomedclip_snapshot\tokenizer')
binary_labels, denominator = apply_strict_policy_on_selected(dev_df, selected_studies, chexpert_findings)

results = []
for j, f in enumerate(chexpert_findings):
    dm = denominator[:, j].astype(bool)
    es = scores[dm, j]
    el = binary_labels[dm, j]
    n = len(es); p = int(el.sum()); neg = n - p
    auroc = roc_auc_score(el, es) if p > 0 and neg > 0 else float('nan')
    orr = oracle_yield_check(f, el, chexpert_alpha_primary, chexpert_delta, chexpert_min_yield)
    tg = build_quantile_grid(scores[:, j], biomedclip_quantile_levels, biomedclip_min_n_returned)
    by10 = bv10 = by20 = bv20 = 0.0
    for t in tg:
        nr = (es <= t).sum()
        npr = (es[el == 1] <= t).sum()
        nnr = (es[el == 0] <= t).sum()
        v = npr / p if p > 0 else 0
        y = nnr / n if n > 0 else 0
        if v <= 0.10 and y > by10: by10, bv10 = y, v
        if v <= 0.20 and y > by20: by20, bv20 = y, v
    s10 = max(0, chexpert_min_yield - by10)
    s20 = max(0, chexpert_min_yield - by20)
    results.append((f, n, p, neg, auroc, orr.oracle_upper_bound_yield, by10, bv10, s10, by20, bv20, s20))

for r in results:
    print(f'{r[0]}: elig={r[1]}, pos={r[2]}, neg={r[3]}, AUROC={r[4]:.4f}, oracle={r[5]:.4f}, y0.10={r[6]:.4f}@v={r[7]:.4f}, sf={r[8]*100:.2f}pp, y0.20={r[9]:.4f}@v={r[10]:.4f}, sf={r[11]*100:.2f}pp')