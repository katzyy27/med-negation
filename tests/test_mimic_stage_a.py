"""Synthetic tests for Protocol v0.4 Stage A preflight and selective URL export."""
import json
import pandas as pd
import pytest

from scripts.prepare_mimic_stage_a import prepare_stage_a


def test_prepare_stage_a_generates_urls_and_blind_structural_check(tmp_path):
    meta_csv = tmp_path / "metadata.csv"
    split_csv = tmp_path / "split.csv"
    labels_csv = tmp_path / "chexpert.csv"
    out_dir = tmp_path / "stage_a"

    pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "dicom_id": "d_p1", "ViewPosition": "PA"},
        {"subject_id": "10000002", "study_id": "50000002", "dicom_id": "d_p2", "ViewPosition": "AP"},
        {"subject_id": "10000003", "study_id": "50000003", "dicom_id": "d_lat", "ViewPosition": "LATERAL"},
        {"subject_id": "11000001", "study_id": "51000001", "dicom_id": "d_s1", "ViewPosition": "AP"},
    ]).to_csv(meta_csv, index=False)

    pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "dicom_id": "d_p1", "split": "train"},
        {"subject_id": "10000002", "study_id": "50000002", "dicom_id": "d_p2", "split": "validate"},
        {"subject_id": "10000003", "study_id": "50000003", "dicom_id": "d_lat", "split": "train"},
        {"subject_id": "11000001", "study_id": "51000001", "dicom_id": "d_s1", "split": "test"},
    ]).to_csv(split_csv, index=False)

    # Include intentionally unparsed clinical text to prove clinical columns are never read
    pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "Pleural Effusion": "UNREAD_VALUE", "Cardiomegaly": "X", "Edema": "Y"},
        {"subject_id": "11000001", "study_id": "51000001", "Pleural Effusion": "UNREAD_VALUE", "Cardiomegaly": "X", "Edema": "Y"},
    ]).to_csv(labels_csv, index=False)

    manifest = prepare_stage_a(
        mimic_metadata_csv=meta_csv,
        mimic_split_csv=split_csv,
        output_dir=out_dir,
        primary_cohort_size=10,
        labels_structure_csv=labels_csv,
    )

    assert manifest["finding_values_read"] is False
    assert manifest["n_primary_selected"] == 2
    assert manifest["n_secondary_selected"] == 1
    assert manifest["n_total_images_to_download"] == 3
    assert manifest["structural_join_check"]["primary"] == {
        "n_selected": 2,
        "n_structural_study_match": 1,
        "n_missing_study_row": 1,
    }
    assert manifest["structural_join_check"]["secondary"] == {
        "n_selected": 1,
        "n_structural_study_match": 1,
        "n_missing_study_row": 0,
    }

    # Aggregate-only manifest must not leak subject/study/dicom IDs
    raw_manifest = json.dumps(manifest)
    for forbidden in ("10000001", "50000001", "d_p1", "d_s1"):
        assert forbidden not in raw_manifest

    urls = (out_dir / "selected_physionet_urls.txt").read_text().strip().splitlines()
    assert len(urls) == 3
    assert "https://physionet.org/files/mimic-cxr-jpg/2.1.0/files/p10/p10000001/s50000001/d_p1.jpg" in urls
    assert "https://physionet.org/files/mimic-cxr-jpg/2.1.0/files/p11/p11000001/s51000001/d_s1.jpg" in urls


def test_prepare_stage_a_rejects_duplicate_study_id_in_labels(tmp_path):
    meta_csv = tmp_path / "metadata.csv"
    split_csv = tmp_path / "split.csv"
    labels_csv = tmp_path / "chexpert_dup.csv"

    pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "dicom_id": "d_p1", "ViewPosition": "PA"},
    ]).to_csv(meta_csv, index=False)
    pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "dicom_id": "d_p1", "split": "train"},
    ]).to_csv(split_csv, index=False)
    pd.DataFrame([
        {"subject_id": "10000001", "study_id": "50000001", "Pleural Effusion": 1.0},
        {"subject_id": "10000001", "study_id": "50000001", "Pleural Effusion": 0.0},
    ]).to_csv(labels_csv, index=False)

    with pytest.raises(ValueError, match="Duplicate study_id"):
        prepare_stage_a(
            mimic_metadata_csv=meta_csv,
            mimic_split_csv=split_csv,
            output_dir=tmp_path / "stage_a",
            labels_structure_csv=labels_csv,
        )
