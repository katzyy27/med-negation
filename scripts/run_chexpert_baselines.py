#!/usr/bin/env python3
"""
Baseline & Risk-Yield Sweep Runner for CheXpert Held-Out Internal Validation.
- --mode synthetic: runs dry-run sweep & plot on synthetic data.
- --mode real: runs single-use evaluation on rung1_test under --authorization-id
  and writes an atomic consumed-state lockfile before reading test labels.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binom, norm

ALPHA_GRID = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20]
QUANTILE_GRID = np.linspace(0.05, 0.95, 29)
MIN_N_RETURNED = 50

FINDING_TO_SLUG = {
    "Pleural Effusion": "pleural_effusion",
    "Cardiomegaly": "cardiomegaly",
    "Edema": "edema",
}


def cp_upper_bound(k: int, n: int, delta: float) -> float:
    if n <= 0 or k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def wilson_upper_bound(k: int, n: int, delta: float) -> float:
    if n <= 0:
        return 1.0
    p = k / n
    z = float(norm.ppf(1.0 - delta))
    denom = 1.0 + (z * z) / n
    center = p + (z * z) / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return min(1.0, (center + margin) / denom)


def hoeffding_upper_bound(k: int, n: int, delta: float) -> float:
    if n <= 0:
        return 1.0
    return min(1.0, (k / n) + math.sqrt(math.log(1.0 / delta) / (2.0 * n)))


def hb_certified(k: int, n: int, alpha: float, delta: float) -> bool:
    if n <= 0:
        return False
    r_hat = k / n
    a = min(r_hat, alpha)
    if a <= 0.0:
        kl = -math.log(1.0 - alpha)
    elif a >= 1.0:
        kl = 0.0
    else:
        kl = a * math.log(a / alpha) + (1.0 - a) * math.log((1.0 - a) / (1.0 - alpha))
    p_hoeff = math.exp(-n * kl)
    p_bentkus = math.e * float(binom.cdf(k, n, alpha))
    return min(p_hoeff, p_bentkus) <= delta


def select_youden_threshold(scores: np.ndarray, y: np.ndarray) -> float:
    grid = np.quantile(scores, np.linspace(0.01, 0.99, 99))
    pos = y == 1
    neg = y == 0
    best_j, best_t = -2.0, 0.5
    for t in grid:
        tpr = float(np.mean(scores[pos] > t)) if np.any(pos) else 0.0
        tnr = float(np.mean(scores[neg] <= t)) if np.any(neg) else 0.0
        j = tpr + tnr - 1.0
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t


def select_fixed_sequence(
    scores: np.ndarray, y: np.ndarray, alpha: float, delta: float, method: str
) -> float | None:
    thresholds = np.quantile(scores, QUANTILE_GRID)
    certified_t = None
    for t in thresholds:
        mask = scores <= t
        n = int(np.sum(mask))
        if n < MIN_N_RETURNED:
            continue
        k = int(np.sum(y[mask]))
        if method == "cp_ltt":
            ok = cp_upper_bound(k, n, delta) <= alpha
        elif method == "hb_rcps":
            ok = hb_certified(k, n, alpha, delta)
        elif method == "hoeffding":
            ok = hoeffding_upper_bound(k, n, delta) <= alpha
        elif method == "wilson":
            ok = wilson_upper_bound(k, n, delta) <= alpha
        elif method == "empirical":
            ok = (k / n) <= alpha
        else:
            raise ValueError(f"Unknown method: {method}")

        if ok:
            certified_t = float(t)
        else:
            break
    return certified_t


def apply_policy_mask_and_y(raw_vals: np.ndarray, policy: str) -> tuple[np.ndarray, np.ndarray]:
    is_pos = np.isclose(raw_vals, 1.0)
    is_unc = np.isclose(raw_vals, -1.0)
    is_neg = np.isclose(raw_vals, 0.0)

    if policy == "blank_as_negative":
        valid = np.ones_like(raw_vals, dtype=bool)
        y = (is_pos | is_unc).astype(int)
    elif policy == "strict":
        valid = is_pos | is_unc | is_neg
        y = (is_pos | is_unc).astype(int)
    elif policy == "lenient":
        valid = is_pos | is_unc | is_neg
        y = is_pos.astype(int)
    else:
        raise ValueError(f"Unknown policy: {policy}")
    return valid, y


def eval_threshold(scores: np.ndarray, y: np.ndarray, valid: np.ndarray, t: float | None, delta: float) -> dict:
    n_pool = len(y)
    if t is None:
        return {
            "abstained": True,
            "threshold": None,
            "n": 0,
            "k": 0,
            "risk": None,
            "yield_pool": 0.0,
            "yield_valid": None,
            "u90": None,
        }
    sel = (scores <= t) & valid
    n = int(np.sum(sel))
    k = int(np.sum(y[sel]))
    n_valid_total = int(np.sum(valid))
    return {
        "abstained": False,
        "threshold": t,
        "n": n,
        "k": k,
        "risk": (k / n) if n > 0 else None,
        "yield_pool": n / n_pool if n_pool > 0 else 0.0,
        "yield_valid": (n / n_valid_total) if n_valid_total > 0 else None,
        "u90": cp_upper_bound(k, n, delta) if n > 0 else None,
    }


def load_chexpert_labels_by_path(csv_path: Path, findings: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            p = row.get("Path", "").strip()
            if not p:
                continue
            rec = {}
            for col in findings:
                val = (row.get(col) or "").strip()
                rec[col] = float("nan") if val == "" else float(val)
            out[p] = rec
    return out


def predict_head_scores(
    embeddings: np.ndarray, cache_dir: Path, finding: str
) -> tuple[np.ndarray, np.ndarray]:
    slug = FINDING_TO_SLUG[finding]
    art_dir = cache_dir / "priority4b_artifacts"
    with open(art_dir / f"scaler_{slug}.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(art_dir / f"head_{slug}.pkl", "rb") as f:
        clf = pickle.load(f)

    x_scaled = scaler.transform(embeddings.astype(np.float32))
    pos_idx = list(clf.classes_).index(1) if 1 in getattr(clf, "classes_", [0, 1]) else -1
    lin_scores = clf.predict_proba(x_scaled)[:, pos_idx].astype(np.float64)
    zs_scores = np.linalg.norm(embeddings.astype(np.float64), axis=1)
    return lin_scores, zs_scores


def claim_single_use_lock(lock_path: Path, auth_id: str, prespec_path: Path) -> None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    prespec_sha = hashlib.sha256(prespec_path.read_bytes()).hexdigest() if prespec_path.is_file() else "MISSING"
    payload = {
        "status": "CONSUMED",
        "authorization_id": auth_id,
        "prespec_path": str(prespec_path),
        "prespec_sha256": prespec_sha,
        "consumed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    try:
        with open(lock_path, "x", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    except FileExistsError as exc:
        existing = json.loads(lock_path.read_text())
        raise SystemExit(
            f"SINGLE-USE LOCK VIOLATION: {lock_path} already exists "
            f"(consumed at {existing.get('consumed_at_utc')} under auth {existing.get('authorization_id')})."
        ) from exc


def run_real(args: argparse.Namespace) -> None:
    if not args.authorization_id or not args.authorization_id.strip():
        raise SystemExit("LOCKED: --authorization-id is required for single-use rung1_test evaluation.")

    lock_path = Path(args.lock_file)
    prespec_path = Path(args.prespec_file)
    claim_single_use_lock(lock_path, args.authorization_id.strip(), prespec_path)

    cache_dir = Path(args.cache_dir)
    cal_z = np.load(cache_dir / "biomedclip_calibration.npz", allow_pickle=True)
    tst_z = np.load(args.test_cache, allow_pickle=True)

    chex_root = Path(args.chexpert_root)
    csv_candidates = [
        chex_root / "train.csv",
        chex_root.parent / "train.csv",
        Path("/mnt/v/Projects/Medi-Negation/Datasets/CheXpert-v1.0-small/train.csv"),
    ]
    csv_path = next((c for c in csv_candidates if c.is_file()), None)
    if csv_path is None:
        raise FileNotFoundError("Could not locate CheXpert train.csv")

    findings = list(FINDING_TO_SLUG.keys())
    labels_map = load_chexpert_labels_by_path(csv_path, findings)

    def normalize_lookup(rel_p: str) -> dict[str, float]:
        if rel_p in labels_map:
            return labels_map[rel_p]
        parts = Path(rel_p).parts
        trimmed = "/".join(parts[1:]) if parts and parts[0].lower().startswith("chexpert") else rel_p
        if trimmed in labels_map:
            return labels_map[trimmed]
        prefixed = f"CheXpert-v1.0-small/{trimmed}"
        if prefixed in labels_map:
            return labels_map[prefixed]
        raise KeyError(f"Label row not found for {rel_p}")

    cal_paths = [str(p) for p in cal_z["image_paths"]]
    tst_paths = [str(p) for p in tst_z["image_paths"]]
    cal_emb = cal_z["embeddings"]
    tst_emb = tst_z["embeddings"]

    methods = ["cp_ltt", "hb_rcps", "hoeffding", "wilson", "empirical", "naive_0.5", "youden_j", "zs_cp_ltt"]
    policies = ["blank_as_negative", "strict", "lenient"]
    report = {
        "mode": "real",
        "authorization_id": args.authorization_id.strip(),
        "delta": args.delta,
        "alpha_grid": ALPHA_GRID,
        "n_cal": len(cal_paths),
        "n_rung1_test": len(tst_paths),
        "results": {},
    }

    for finding in findings:
        cal_lin, cal_zs = predict_head_scores(cal_emb, cache_dir, finding)
        tst_lin, tst_zs = predict_head_scores(tst_emb, cache_dir, finding)
        cal_raw = np.array([normalize_lookup(p)[finding] for p in cal_paths], dtype=np.float64)
        tst_raw = np.array([normalize_lookup(p)[finding] for p in tst_paths], dtype=np.float64)

        report["results"][finding] = {}
        for pol in policies:
            cal_valid, cal_y = apply_policy_mask_and_y(cal_raw, pol)
            tst_valid, tst_y = apply_policy_mask_and_y(tst_raw, pol)

            t_youden = select_youden_threshold(cal_lin[cal_valid], cal_y[cal_valid])
            report["results"][finding][pol] = {m: {} for m in methods}

            for alpha in ALPHA_GRID:
                for m in methods:
                    if m == "naive_0.5":
                        t = 0.50
                        s_tst = tst_lin
                    elif m == "youden_j":
                        t = t_youden
                        s_tst = tst_lin
                    elif m == "zs_cp_ltt":
                        t = select_fixed_sequence(cal_zs[cal_valid], cal_y[cal_valid], alpha, args.delta, "cp_ltt")
                        s_tst = tst_zs
                    else:
                        t = select_fixed_sequence(cal_lin[cal_valid], cal_y[cal_valid], alpha, args.delta, m)
                        s_tst = tst_lin

                    report["results"][finding][pol][m][f"{alpha:.2f}"] = eval_threshold(
                        s_tst, tst_y, tst_valid, t, args.delta
                    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"chexpert_rung1_test_baselines_{args.authorization_id.strip()}.json"
    out_file.write_text(json.dumps(report, indent=2))
    print(f"Single-use evaluation complete. Aggregate results written to: {out_file}")


def make_synthetic_finding(
    rng: np.random.Generator, n_cal: int, n_test: int, prevalence: float, sep: float
) -> dict:
    def draw(n: int):
        y = (rng.random(n) < prevalence).astype(int)
        logits = rng.normal(loc=-1.2 + sep * y, scale=1.0, size=n)
        lin_scores = 1.0 / (1.0 + np.exp(-logits))
        zs_logits = rng.normal(loc=0.05 * y, scale=1.0, size=n)
        zs_scores = 1.0 / (1.0 + np.exp(-zs_logits))
        return lin_scores, zs_scores, y

    cal_lin, cal_zs, cal_y = draw(n_cal)
    tst_lin, tst_zs, tst_y = draw(n_test)
    return {
        "cal_lin": cal_lin, "cal_zs": cal_zs, "cal_y": cal_y,
        "tst_lin": tst_lin, "tst_zs": tst_zs, "tst_y": tst_y,
    }


def run_synthetic(out_dir: Path, delta: float = 0.10) -> None:
    rng = np.random.default_rng(20261210)
    specs = {
        "Pleural Effusion": (0.30, 1.95),
        "Cardiomegaly":     (0.14, 1.65),
        "Edema":            (0.24, 1.55),
    }
    methods = ["cp_ltt", "hb_rcps", "hoeffding", "wilson", "empirical", "naive_0.5", "youden_j", "zs_cp_ltt"]
    results = {}
    all_valid = np.ones(9681, dtype=bool)

    for finding, (prev, sep) in specs.items():
        data = make_synthetic_finding(rng, n_cal=9680, n_test=9681, prevalence=prev, sep=sep)
        t_youden = select_youden_threshold(data["cal_lin"], data["cal_y"])
        results[finding] = {m: {} for m in methods}

        for alpha in ALPHA_GRID:
            for m in methods:
                if m == "naive_0.5":
                    t = 0.50
                    scores_t = data["tst_lin"]
                elif m == "youden_j":
                    t = t_youden
                    scores_t = data["tst_lin"]
                elif m == "zs_cp_ltt":
                    t = select_fixed_sequence(data["cal_zs"], data["cal_y"], alpha, delta, "cp_ltt")
                    scores_t = data["tst_zs"]
                else:
                    t = select_fixed_sequence(data["cal_lin"], data["cal_y"], alpha, delta, m)
                    scores_t = data["tst_lin"]

                results[finding][m][f"{alpha:.2f}"] = eval_threshold(scores_t, data["tst_y"], all_valid, t, delta)

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "synthetic_baseline_sweep.json"
    json_path.write_text(json.dumps(results, indent=2))

    print("\n=== SYNTHETIC DRY-RUN SUMMARY (alpha = 0.10, delta = 0.10) ===")
    print(f"{'Finding':<18} {'Method':<12} {'Risk(%)':>8} {'U90(%)':>8} {'Yield(%)':>9} {'Status':>10}")
    print("-" * 70)
    for finding in specs:
        for m in methods:
            r = results[finding][m]["0.10"]
            if r["abstained"]:
                print(f"{finding:<18} {m:<12} {'---':>8} {'---':>8} {'0.0':>9} {'ABSTAIN':>10}")
            else:
                status = "PASS" if r["u90"] <= 0.10 else ("RISK>10%" if r["risk"] > 0.10 else "U90>10%")
                print(
                    f"{finding:<18} {m:<12} {100*r['risk']:>8.2f} {100*r['u90']:>8.2f} "
                    f"{100*r['yield_pool']:>9.1f} {status:>10}"
                )

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), sharey=True)
    plot_cfg = [
        ("cp_ltt",    "CP LTT (Ours)", "#0284c7", "-o"),
        ("hb_rcps",   "HB RCPS",       "#7c3aed", "--s"),
        ("hoeffding", "Hoeffding",     "#059669", ":^"),
        ("wilson",    "Wilson",        "#d97706", "-.d"),
        ("empirical", "Empirical",     "#dc2626", "--x"),
    ]
    for ax, finding in zip(axes, specs.keys()):
        for m, label, color, style in plot_cfg:
            xs, ys = [], []
            for a in ALPHA_GRID:
                rec = results[finding][m][f"{a:.2f}"]
                if not rec["abstained"]:
                    xs.append(100.0 * rec["risk"])
                    ys.append(100.0 * rec["yield_pool"])
            if xs:
                ax.plot(xs, ys, style, color=color, label=label, linewidth=1.1, markersize=3.0)
        for m, label, marker, color in [
            ("naive_0.5", "Naive (0.5)", "P", "#111827"),
            ("youden_j",  "Youden's J",  "*", "#be123c"),
        ]:
            rec = results[finding][m]["0.10"]
            ax.scatter([100.0 * rec["risk"]], [100.0 * rec["yield_pool"]], marker=marker, s=36, color=color, label=label, zorder=5)
        ax.axvline(10.0, color="#dc2626", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.set_title(f"{finding} (Synthetic)", fontsize=8.5)
        ax.set_xlabel("Test Violation Risk (%)")
        ax.grid(True, linestyle="--", alpha=0.3, linewidth=0.5)

    axes[0].set_ylabel("Return Yield (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=False, fontsize=7.2)
    plt.tight_layout(rect=[0, 0, 1, 0.92], pad=0.4)
    fig_path = out_dir / "fig_risk_yield_synthetic.png"
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {json_path} and {fig_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--delta", type=float, default=0.10)
    ap.add_argument("--cache-dir", default="/home/ktz/cache/negation_cxr/chexpert")
    ap.add_argument("--test-cache", default="/home/ktz/cache/negation_cxr/chexpert/biomedclip_rung1_test.npz")
    ap.add_argument("--chexpert-root", default="/home/ktz/data/chexpert/CheXpert-v1.0-small")
    ap.add_argument("--output-dir", default="/tmp/chexpert_baselines_synthetic")
    ap.add_argument("--prespec-file", default="docs/chexpert_rung1_test_prespec_v0.1.md")
    ap.add_argument("--lock-file", default="/home/ktz/cache/negation_cxr/chexpert/rung1_test_consumed_state.json")
    ap.add_argument("--authorization-id", default=None)
    args = ap.parse_args()

    if args.mode == "real":
        run_real(args)
    else:
        run_synthetic(Path(args.output_dir), delta=args.delta)


if __name__ == "__main__":
    main()
