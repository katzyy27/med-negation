"""Synthetic end-to-end tests for Protocol v0.4 Stage C evaluation and governance gates."""
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import src.independent_test_core as itc
from scripts.extract_biomedclip_mimic import extract_embeddings
from scripts.run_mimic_transfer_evaluation import (
    FINDINGS,
    load_mimic_metadata,
    run_real_mode,
    verify_authorization_id,
)


class _DummyModel:
    def encode_image(self, batch_tensor: torch.Tensor) -> torch.Tensor:
        b = batch_tensor.shape[0]
        means = batch_tensor.reshape(b, -1).mean(dim=1, keepdim=True)
        base = torch.linspace(0.1, 1.0, 512, dtype=torch.float32).unsqueeze(0).repeat(b, 1)
        return base + means * 2.0


def _dummy_preprocess(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.resize((8, 8)), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_synthetic_frozen_artifacts(base_dir: Path, monkeypatch) -> Path:
    """Create valid synthetic Priority 4B artifacts (heads, scalers, grids, manifest, calibration)."""
    art_dir = base_dir / "priority4b_artifacts"
    art_dir.mkdir(parents=True)

    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(40, 512)).astype(np.float32)
    y_train = np.array([0] * 20 + [1] * 20)

    manifest = {
        "biomedclip_revision": itc.BIOMEDCLIP_REVISION,
        "findings": {},
    }
    for finding in FINDINGS:
        f_key = finding.lower().replace(" ", "_")
        scaler = StandardScaler().fit(X_train)
        head = LogisticRegression(max_iter=200, random_state=42).fit(scaler.transform(X_train), y_train)

        head_path = art_dir / f"head_{f_key}.pkl"
        scaler_path = art_dir / f"scaler_{f_key}.pkl"
        grid_path = art_dir / f"grid_{f_key}.json"

        with open(head_path, "wb") as f:
            pickle.dump(head, f)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        grid_path.write_text(json.dumps({"thresholds": [0.1, 0.5, 0.9]}))

        manifest["findings"][finding] = {
            "head_sha256": _sha256(head_path),
            "scaler_sha256": _sha256(scaler_path),
            "grid_sha256": _sha256(grid_path),
        }

    manifest_path = art_dir / "artifact_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    cal_path = base_dir / "priority5a_calibration_blank_as_negative.json"
    cal_path.write_text(json.dumps({"synthetic_calibration": True}))

    monkeypatch.setattr(itc, "compute_sha256", lambda filepath: _sha256(Path(filepath)))
    monkeypatch.setattr(itc, "FROZEN_ARTIFACT_MANIFEST_SHA256", _sha256(manifest_path))
    monkeypatch.setattr(itc, "FROZEN_CALIBRATION_SHA256", _sha256(cal_path))
    return art_dir


def _build_stage_b_fixture(tmp_path: Path):
    """Build synthetic MIMIC-CXR-JPG directory, Stage B extraction, and report label CSV."""
    mimic_root = tmp_path / "mimic_root"
    protected_root = tmp_path / "protected"
    emb_dir = protected_root / "embeddings_out"
    protected_root.mkdir(parents=True)

    # 3 primary subjects (one will lack a study label row to test attrition without replacement) + 2 secondary subjects
    rows = [
        ("10000001", "50000001", "d_p1", "PA", "train", 10),
        ("10000002", "50000002", "d_p2", "AP", "validate", 120),
        ("10000003", "50000003", "d_p3", "PA", "train", 200),
        ("11000001", "51000001", "d_s1", "AP", "test", 40),
        ("11000002", "51000002", "d_s2", "PA", "test", 230),
    ]
    for sid, study_id, dicom_id, _, _, shade in rows:
        img_dir = mimic_root / "files" / f"p{sid[:2]}" / f"p{sid}" / f"s{study_id}"
        img_dir.mkdir(parents=True)
        Image.new("RGB", (16, 16), color=(shade, shade, shade)).save(img_dir / f"{dicom_id}.jpg")

    meta_csv = tmp_path / "mimic-cxr-2.0.0-metadata.csv"
    split_csv = tmp_path / "mimic-cxr-2.0.0-split.csv"
    pd.DataFrame([
        {"subject_id": r[0], "study_id": r[1], "dicom_id": r[2], "ViewPosition": r[3]} for r in rows
    ]).to_csv(meta_csv, index=False)
    pd.DataFrame([
        {"subject_id": r[0], "study_id": r[1], "dicom_id": r[2], "split": r[4]} for r in rows
    ]).to_csv(split_csv, index=False)

    extract_embeddings(
        mimic_root=mimic_root,
        output_dir=emb_dir,
        mimic_metadata_csv=meta_csv,
        mimic_split_csv=split_csv,
        primary_cohort_size=10,
        device="cpu",
        model_override=_DummyModel(),
        preprocess_override=_dummy_preprocess,
    )

    # Labels CSV: omit study 50000003 to test missing-study attrition without replacement
    labels_csv = mimic_root / "mimic-cxr-2.0.0-chexpert.csv"
    pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "Pleural Effusion": 0.0, "Cardiomegaly": 1.0, "Edema": ""},
        {"subject_id": "10000002", "study_id": "50000002", "Pleural Effusion": -1.0, "Cardiomegaly": 0.0, "Edema": 0.0},
        {"subject_id": "11000001", "study_id": "51000001", "Pleural Effusion": 0.0, "Cardiomegaly": 0.0, "Edema": 1.0},
        {"subject_id": "11000002", "study_id": "51000002", "Pleural Effusion": 1.0, "Cardiomegaly": -1.0, "Edema": ""},
    ]).to_csv(labels_csv, index=False)

    auth_log = tmp_path / "auth.jsonl"
    auth_log.write_text(json.dumps({
        "authorization_id": "MIMIC-SYN-001",
        "decision": "Authorized synthetic test",
        "conditions_accepted": ["offline"],
        "timestamp": "2026-12-09T00:00:00Z",
    }) + "\n")

    return mimic_root, protected_root, emb_dir, labels_csv, auth_log


def test_stage_c_end_to_end_and_single_use_lock(tmp_path, monkeypatch):
    mimic_root, protected_root, emb_dir, labels_csv, auth_log = _build_stage_b_fixture(tmp_path)
    art_dir = _build_synthetic_frozen_artifacts(tmp_path / "frozen", monkeypatch)
    out_dir = tmp_path / "results"

    output = run_real_mode(
        mimic_root=mimic_root,
        protected_root=protected_root,
        retry_authorization_id="MIMIC-SYN-001",
        output_dir=out_dir,
        embeddings_dir=emb_dir,
        labels_csv=labels_csv,
        artifacts_dir=art_dir,
        auth_log_path=auth_log,
        governance_checker=lambda _: True,
        require_pinned_model_hashes=False,
    )

    assert output["cohorts_pooled"] is False
    assert set(output["cohorts"].keys()) == {"primary", "secondary"}
    assert output["cohorts"]["primary"]["attrition"] == {
        "n_extracted": 3,
        "n_excluded_missing_study_label": 1,
        "n_joined_with_labels": 2,
    }
    assert output["cohorts"]["secondary"]["attrition"] == {
        "n_extracted": 2,
        "n_excluded_missing_study_label": 0,
        "n_joined_with_labels": 2,
    }

    # Aggregate-only guarantee: no subject_id/study_id/dicom_id leaked into output JSON
    raw_json = json.dumps(output)
    for forbidden in ("10000001", "11000001", "50000001", "d_p1", "d_s1"):
        assert forbidden not in raw_json

    consumed = json.loads((protected_root / "consumed_state.json").read_text())
    assert consumed["consumed"] is True
    assert consumed["completed"] is True

    # Second run must fail closed because consumed_state.json already exists
    with pytest.raises(RuntimeError, match="already consumed"):
        run_real_mode(
            mimic_root=mimic_root,
            protected_root=protected_root,
            retry_authorization_id="MIMIC-SYN-001",
            output_dir=out_dir,
            embeddings_dir=emb_dir,
            labels_csv=labels_csv,
            artifacts_dir=art_dir,
            auth_log_path=auth_log,
            governance_checker=lambda _: True,
            require_pinned_model_hashes=False,
        )


def test_authorization_rejects_0416_and_unknown_without_consuming(tmp_path, monkeypatch):
    mimic_root, protected_root, emb_dir, labels_csv, auth_log = _build_stage_b_fixture(tmp_path)
    art_dir = _build_synthetic_frozen_artifacts(tmp_path / "frozen", monkeypatch)

    with pytest.raises(ValueError, match="forbidden"):
        verify_authorization_id("0416", auth_log_path=auth_log)

    with pytest.raises(ValueError, match="not found"):
        run_real_mode(
            mimic_root=mimic_root,
            protected_root=protected_root,
            retry_authorization_id="UNRECORDED-999",
            output_dir=tmp_path / "results",
            embeddings_dir=emb_dir,
            labels_csv=labels_csv,
            artifacts_dir=art_dir,
            auth_log_path=auth_log,
            governance_checker=lambda _: True,
            require_pinned_model_hashes=False,
        )
    assert not (protected_root / "consumed_state.json").exists()


def test_load_mimic_metadata_fails_closed_on_bad_labels_or_duplicates(tmp_path):
    bad_encoding = tmp_path / "bad_enc.csv"
    pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "Pleural Effusion": 2.0, "Cardiomegaly": 0.0, "Edema": 0.0}
    ]).to_csv(bad_encoding, index=False)
    with pytest.raises(ValueError, match="Invalid label encoding"):
        load_mimic_metadata(tmp_path, labels_csv=bad_encoding)

    dup_study = tmp_path / "dup.csv"
    pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "Pleural Effusion": 1.0, "Cardiomegaly": 0.0, "Edema": 0.0},
        {"subject_id": "10000001", "study_id": "50000001", "Pleural Effusion": 0.0, "Cardiomegaly": 0.0, "Edema": 0.0},
    ]).to_csv(dup_study, index=False)
    with pytest.raises(ValueError, match="Duplicate study_id"):
        load_mimic_metadata(tmp_path, labels_csv=dup_study)
