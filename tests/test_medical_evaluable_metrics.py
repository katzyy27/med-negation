"""Deterministic synthetic regression tests for medical retrieval.

No medical datasets, frozen artifacts, or model loading required.
"""

import numpy as np
import pytest

from src.medical_retrieval import (
    create_medical_engine,
    MedicalRetrievalMode,
)
from src.medical_constants import MedicalLabelPolicy


FINDING = "Pleural Effusion"

MODES = [
    MedicalRetrievalMode.CONVENTIONAL,
    MedicalRetrievalMode.SEMANTIC_EXCLUSION,
    MedicalRetrievalMode.CALIBRATED,
]

POLICIES = [
    MedicalLabelPolicy.STRICT,
    MedicalLabelPolicy.LENIENT,
    MedicalLabelPolicy.BLANK_AS_NEGATIVE,
]


@pytest.fixture
def engine():
    instance = create_medical_engine(
        synthetic_cohort_size=4,
        seed=20261204,
    )
    instance.scores[FINDING] = np.full(
        4, 0.1, dtype=np.float32
    )
    return instance


def retrieve(engine, mode, policy):
    _, results, summary = engine.run_retrieval(
        query_str="no pleural effusion",
        mode=mode,
        top_k=4,
        label_policy=policy,
    )
    return results, summary


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "policy,expected_count,expected_rate",
    [
        (MedicalLabelPolicy.STRICT, 2, 2/3),
        (MedicalLabelPolicy.LENIENT, 1, 1/3),
        (MedicalLabelPolicy.BLANK_AS_NEGATIVE, 2, 2/4),
    ],
)
def test_mixed_reference_denominators(
    engine, mode, policy, expected_count, expected_rate
):
    engine.labels[FINDING] = [1, 0, -1, None]

    results, summary = retrieve(engine, mode, policy)

    assert len(results) == 4
    assert summary.violations[FINDING] == expected_count
    assert summary.violation_rates[FINDING] == pytest.approx(
        expected_rate
    )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "policy,expected_rate",
    [
        (MedicalLabelPolicy.STRICT, None),
        (MedicalLabelPolicy.LENIENT, None),
        (MedicalLabelPolicy.BLANK_AS_NEGATIVE, 0.0),
    ],
)
def test_all_missing_references(
    engine, mode, policy, expected_rate
):
    engine.labels[FINDING] = [None] * 4

    results, summary = retrieve(engine, mode, policy)

    assert len(results) == 4
    assert summary.violations[FINDING] == 0
    assert summary.violation_rates[FINDING] == expected_rate


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "changed_labels",
    [
        [0, 1, None, -1],
        [None, None, None, None],
    ],
)
def test_reference_labels_and_policy_do_not_change_retrieval(
    engine, mode, changed_labels
):
    engine.labels[FINDING] = [1, 0, -1, None]

    baseline, _ = retrieve(
        engine, mode, MedicalLabelPolicy.STRICT
    )

    expected = [
        (r.patient_id, r.study_id, r.rank)
        for r in baseline
    ]

    assert len(expected) == 4
    assert len({r[0] for r in expected}) == 4

    engine.labels[FINDING] = changed_labels

    for policy in POLICIES:
        results, _ = retrieve(engine, mode, policy)

        actual = [
            (r.patient_id, r.study_id, r.rank)
            for r in results
        ]

        assert actual == expected
