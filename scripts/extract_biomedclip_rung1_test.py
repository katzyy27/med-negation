#!/usr/bin/env python3
"""
Strictly label-blind BiomedCLIP embedding extractor for CheXpert rung1_test (9,681 patients).
Matches biomedclip_calibration.npz schema without reading any finding label columns.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False


def pick_frontal_path(paths: list[str], seed: int) -> str:
    """Deterministic 1-image-per-patient selection matching calibration conventions."""
    frontal = [p for p in paths if "frontal" in p.lower()]
    pool = sorted(frontal if frontal else paths)
    best_p, best_key = pool[0], None
    for p in pool:
        h = hashlib.sha256(f"{seed}:{p}".encode("utf-8")).hexdigest()
        if best_key is None or h < best_key:
            best_key, best_p = h, p
    return best_p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-json", default="results/raw/split_3way_test.json")
    ap.add_argument("--cal-cache", default="/home/ktz/cache/negation_cxr/chexpert/biomedclip_calibration.npz")
    ap.add_argument(
        "--chexpert-root",
        default="/home/ktz/data/chexpert/CheXpert-v1.0-small",
        help="Directory containing train/ and train_cheXPert.csv / train.csv",
    )
    ap.add_argument("--output-npz", default="/home/ktz/cache/negation_cxr/chexpert/biomedclip_rung1_test.npz")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    split_data = json.loads(Path(args.split_json).read_text())
    target_ids = {str(pid).zfill(5) for pid in split_data["rung1_test_patient_ids"]}
    seed = int(split_data.get("seed", 20261106))
    split_hash = str(split_data.get("split_hash", ""))

    cal_z = np.load(args.cal_cache, allow_pickle=True)
    model_name = str(cal_z["model_name"].item())
    model_rev = str(cal_z["model_revision"].item()) if "model_revision" in cal_z.files else ""
    tok_rev = str(cal_z["tokenizer_revision"].item()) if "tokenizer_revision" in cal_z.files else ""

    chex_root = Path(args.chexpert_root)
    # Locate CSV without reading finding label values (only Path column)
    csv_candidates = [
        chex_root / "train.csv",
        chex_root.parent / "train.csv",
        Path("/mnt/v/Projects/Medi-Negation/Datasets/CheXpert-v1.0-small/train.csv"),
    ]
    csv_path = next((c for c in csv_candidates if c.is_file()), None)
    if csv_path is None:
        raise FileNotFoundError("Could not locate CheXpert train.csv")

    by_patient: dict[str, list[str]] = {pid: [] for pid in target_ids}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_path = row.get("Path", "").strip()
            if not raw_path:
                continue
            # Expected CheXpert path: CheXpert-v1.0-small/train/patient00003/study1/view1_frontal.jpg
            parts = Path(raw_path).parts
            pat_token = next((seg for seg in parts if seg.startswith("patient")), None)
            if not pat_token:
                continue
            pid = pat_token.replace("patient", "").zfill(5)
            if pid in by_patient:
                by_patient[pid].append(raw_path)

    missing = [pid for pid, ps in by_patient.items() if not ps]
    if missing:
        raise RuntimeError(f"Missing paths for {len(missing)} rung1_test patients (e.g. {missing[:5]})")

    ordered_pids = sorted(target_ids)
    chosen_rel_paths = [pick_frontal_path(by_patient[pid], seed) for pid in ordered_pids]

    def resolve_local_img(rel_p: str) -> Path:
        p = Path(rel_p)
        if p.is_file():
            return p
        # Strip leading CheXpert-v1.0-small/ if present
        parts = p.parts
        trimmed = Path(*parts[1:]) if parts and parts[0].lower().startswith("chexpert") else p
        for base in [chex_root, Path("/mnt/v/Projects/Medi-Negation/Datasets/CheXpert-v1.0-small")]:
            cand = base / trimmed
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"Image not found for {rel_p}")

    local_imgs = [resolve_local_img(rp) for rp in chosen_rel_paths]

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, device=device)
    model.eval()

    all_embs = []
    with torch.no_grad():
        for start in range(0, len(local_imgs), args.batch_size):
            batch_files = local_imgs[start : start + args.batch_size]
            tensors = []
            for fp in batch_files:
                with Image.open(fp) as im:
                    tensors.append(preprocess(im.convert("RGB")))
            batch_t = torch.stack(tensors).to(device)
            feats = model.encode_image(batch_t)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_embs.append(feats.cpu().numpy().astype(np.float32))

    embeddings = np.concatenate(all_embs, axis=0)
    image_ids = np.array([f"patient{pid}" for pid in ordered_pids], dtype=object)
    image_paths = np.array(chosen_rel_paths, dtype=object)
    path_hash = hashlib.sha256("\n".join(chosen_rel_paths).encode("utf-8")).hexdigest()[:16]

    out_p = Path(args.output_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_p,
        embeddings=embeddings,
        image_ids=image_ids,
        image_paths=image_paths,
        model_name=np.array(model_name),
        path_hash=np.array(path_hash),
        created_at=np.array(dt.datetime.now(dt.timezone.utc).isoformat()),
        embed_dim=np.array(embeddings.shape[1], dtype=np.int64),
        n_images=np.array(len(ordered_pids), dtype=np.int64),
        split_hash=np.array(split_hash),
        selection_seed=np.array(seed, dtype=np.int64),
        selection_method=np.array("fnv1a_1"),
        model_revision=np.array(model_rev),
        tokenizer_revision=np.array(tok_rev),
        device=np.array(device.type),
        batch_size=np.array(args.batch_size, dtype=np.int64),
        n_patients=np.array(len(ordered_pids), dtype=np.int64),
        partition=np.array("rung1_test"),
    )
    print(f"Saved label-blind rung1_test embeddings: {out_p} | shape={embeddings.shape} | path_hash={path_hash}")


if __name__ == "__main__":
    main()
