"""Synthetic tests for Protocol v0.4 Stage A/B cohort selection and BiomedCLIP extraction."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.mimic_transfer_eval import cohort_ranking_hash, select_mimic_cohorts
from scripts.extract_biomedclip_mimic import (
    extract_embeddings,
    resolve_mimic_image_path,
    validate_mimic_metadata,
    verify_biomedclip_snapshot,
    verify_extraction,
)


class _DummyModel:
    def encode_image(self, batch_tensor: torch.Tensor) -> torch.Tensor:
        b = batch_tensor.shape[0]
        # Deterministic nonzero 512-d vectors derived from pixel mean
        means = batch_tensor.reshape(b, -1).mean(dim=1, keepdim=True)
        vec = torch.arange(1, 513, dtype=torch.float32).unsqueeze(0).repeat(b, 1)
        return vec + means


def _dummy_preprocess(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.resize((8, 8)), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def test_protocol_v04_ranking_reference_vectors():
    """Verify exact Section 6.5 synthetic reference vectors."""
    assert cohort_ranking_hash("0") == 0x5C8A9EB3
    assert cohort_ranking_hash("1") == 0x5B8A9D20
    assert cohort_ranking_hash("12345678") == 0x403F8199
    assert cohort_ranking_hash("99999999") == 0xB78080A9


def test_select_mimic_cohorts_disjoint_and_row_order_invariant():
    meta = pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "dicom_id": "d_a1", "ViewPosition": "PA"},
        {"subject_id": "10000001", "study_id": "50000001", "dicom_id": "d_a2", "ViewPosition": "LATERAL"},
        {"subject_id": "10000002", "study_id": "50000002", "dicom_id": "d_b1", "ViewPosition": "AP"},
        {"subject_id": "10000003", "study_id": "50000003", "dicom_id": "d_c1", "ViewPosition": "LATERAL"},
        {"subject_id": "10000004", "study_id": "50000004", "dicom_id": "d_d1", "ViewPosition": "AP"},
        {"subject_id": "10000005", "study_id": "50000005", "dicom_id": "d_e1", "ViewPosition": "PA"},
    ])
    splits = pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "dicom_id": "d_a1", "split": "train"},
        {"subject_id": "10000001", "study_id": "50000001", "dicom_id": "d_a2", "split": "train"},
        {"subject_id": "10000002", "study_id": "50000002", "dicom_id": "d_b1", "split": "validate"},
        {"subject_id": "10000003", "study_id": "50000003", "dicom_id": "d_c1", "split": "train"},
        {"subject_id": "10000004", "study_id": "50000004", "dicom_id": "d_d1", "split": "train"},
        {"subject_id": "10000005", "study_id": "50000005", "dicom_id": "d_e1", "split": "test"},
    ])

    res1 = select_mimic_cohorts(meta, splits, primary_cohort_size=2)
    res2 = select_mimic_cohorts(meta.iloc[::-1].reset_index(drop=True), splits.iloc[::-1].reset_index(drop=True), primary_cohort_size=2)

    assert res1["primary"] == res2["primary"]
    assert res1["secondary"] == res2["secondary"]
    assert len(res1["primary"]) == 2
    assert [r["subject_id"] for r in res1["secondary"]] == ["10000005"]
    assert res1["attrition"]["non_test_excluded_no_frontal"] == 1
    assert set(r["subject_id"] for r in res1["primary"]).isdisjoint(
        set(r["subject_id"] for r in res1["secondary"])
    )


def test_select_mimic_cohorts_rejects_inconsistent_split():
    meta = pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "dicom_id": "d1", "ViewPosition": "PA"},
        {"subject_id": "10000001", "study_id": "50000002", "dicom_id": "d2", "ViewPosition": "AP"},
    ])
    splits = pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "dicom_id": "d1", "split": "train"},
        {"subject_id": "10000001", "study_id": "50000002", "dicom_id": "d2", "split": "test"},
    ])
    with pytest.raises(ValueError, match="Inconsistent split membership"):
        select_mimic_cohorts(meta, splits, primary_cohort_size=10)


def test_stage_b_rejects_label_columns(tmp_path):
    bad_csv = tmp_path / "chexpert_labels.csv"
    pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "dicom_id": "d1", "ViewPosition": "PA", "Pleural Effusion": 1.0}
    ]).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="label-blind violation"):
        validate_mimic_metadata(bad_csv)


def test_verify_biomedclip_snapshot_rejects_tampered_weights(tmp_path):
    (tmp_path / "open_clip_config.json").write_text("{}")
    (tmp_path / "open_clip_pytorch_model.bin").write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_biomedclip_snapshot(tmp_path)


def test_end_to_end_synthetic_extraction_and_tamper_detection(tmp_path):
    mimic_root = tmp_path / "mimic"
    out_dir = tmp_path / "out"

    # Build real nested MIMIC-CXR-JPG paths: files/pXX/pXXXX/sXXXX/dicom.jpg
    rows = [
        ("10000001", "50000001", "dicom_p1", "PA", "train"),
        ("11000002", "51000002", "dicom_s1", "AP", "test"),
    ]
    for sid, study_id, dicom_id, _, _ in rows:
        img_dir = mimic_root / "files" / f"p{sid[:2]}" / f"p{sid}" / f"s{study_id}"
        img_dir.mkdir(parents=True)
        Image.new("RGB", (16, 16), color=(120, 120, 120)).save(img_dir / f"{dicom_id}.jpg")
        assert resolve_mimic_image_path(mimic_root, sid, study_id, dicom_id) == img_dir / f"{dicom_id}.jpg"

    meta_csv = tmp_path / "metadata.csv"
    split_csv = tmp_path / "split.csv"
    pd.DataFrame([
        {"subject_id": r[0], "study_id": r[1], "dicom_id": r[2], "ViewPosition": r[3]} for r in rows
    ]).to_csv(meta_csv, index=False)
    pd.DataFrame([
        {"subject_id": r[0], "study_id": r[1], "dicom_id": r[2], "split": r[4]} for r in rows
    ]).to_csv(split_csv, index=False)

    manifest = extract_embeddings(
        mimic_root=mimic_root,
        output_dir=out_dir,
        mimic_metadata_csv=meta_csv,
        mimic_split_csv=split_csv,
        primary_cohort_size=10,
        device="cpu",
        model_override=_DummyModel(),
        preprocess_override=_dummy_preprocess,
    )

    assert manifest["n_subjects"] == 2
    assert manifest["n_failed_images"] == 0
    meta_out = json.loads((out_dir / "extraction_metadata.json").read_text())
    assert {s["subject_id"] for s in meta_out["subjects"]} == {"10000001", "11000002"}
    assert "unknown" not in {s["subject_id"] for s in meta_out["subjects"]}
    assert verify_extraction(out_dir) is True

    # Tamper with metadata -> verification must fail
    (out_dir / "extraction_metadata.json").write_text(
        (out_dir / "extraction_metadata.json").read_text() + " "
    )
    assert verify_extraction(out_dir) is False
