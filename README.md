<div align="center">

# Med-Negation

**Risk-Controlled Exclusion Retrieval for Chest Radiographs under Label-Policy and Prevalence Shift**

<p>
  <a href="#key-results"><img src="https://img.shields.io/badge/CP--LTT-%CE%B1%3D%CE%B4%3D0.10-1E6B47?style=for-the-badge" alt="CP-LTT"></a>
  <a href="#quickstart"><img src="https://img.shields.io/badge/Stack-Python%20%7C%20React%20%7C%20FastAPI-0F172A?style=for-the-badge" alt="Stack"></a>
  <a href="#data--governance"><img src="https://img.shields.io/badge/Scope-Research%20Only-B45309?style=for-the-badge" alt="Research Only"></a>
  <a href="#data--governance"><img src="https://img.shields.io/badge/PHI%20%26%20Radiographs-Excluded-B91C1C?style=for-the-badge" alt="No PHI"></a>
</p>

<p>
  <strong>Khitiz Sahoo</strong> · <strong>Kothuru Srinivasulu</strong><br>
  <sub>Department of Computer Science and Engineering, Central University of Karnataka</sub>
</p>

<p>
  <a href="#overview">Overview</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#key-results">Key Results</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#provenance">Provenance</a> •
  <a href="#citation">Citation</a>
</p>

</div>

---

> [!IMPORTANT]
> **Research & auditing software only — not a clinical diagnostic tool.**  
> No patient radiographs, DICOM/study IDs, or credentialed CheXpert / MIMIC-CXR records are redistributed in this repository. All UI previews use synthetic schematics or aggregate-only frozen telemetry.

---

## Overview

Contrastive vision–language models exhibit strong **affirmation bias**: asking for *"chest radiographs without pleural effusion"* routinely retrieves images containing the excluded finding. Standard top-$k$ ranking metrics neither bound how often returned items violate the exclusion nor tell a system when to abstain.

**Med-Negation** reframes exclusion retrieval as modular, finite-sample risk control:
- **Deterministic exclusion parsing** isolates the forbidden concept with zero LLM parsing variance.
- **Frozen-backbone presence scoring** pairs compact L2 linear heads over frozen 512-d BiomedCLIP embeddings (no encoder retraining).
- **Exact-binomial fixed-sequence calibration (CP-LTT)** certifies a threshold $\hat{t}$ at target risk $\alpha = 0.10$ and error level $\delta = 0.10$—or outputs first-class **`ABSTAIN`**.
- **Label-blind external governance (Protocol v0.4)** evaluates frozen CheXpert heads and thresholds once, offline, without recalibration on MIMIC-CXR-JPG v2.1.0.

---

## Architecture

```mermaid
flowchart LR
    Q["Query: 'no pleural effusion'"] --> P["Deterministic Parser"]
    P -->|compound / unsupported| R1["Explicit Refusal"]
    P -->|single-concept AST| S["Frozen BiomedCLIP + L2 Head"]
    S --> C{"CP-LTT Calibration<br/>U(k, n; δ) ≤ α"}
    C -->|fails grid| R2["First-Class ABSTAIN"]
    C -->|certified t̂| O{"OOD / Policy Gate"}
    O -->|shift / uncalibrated| R3["Lock / Flag Uncalibrated"]
    O -->|in-domain| OUT["Certified Return Set<br/>(Risk r̂, Yield ŷ, U₉₀)"]

    style R1 fill:#fef2f2,stroke:#b91c1c,color:#7f1d1d
    style R2 fill:#f8fafc,stroke:#475569,color:#1e293b
    style R3 fill:#fffbeb,stroke:#b45309,color:#78350f
    style OUT fill:#ecfdf5,stroke:#047857,color:#064e3b
```

*(Tip: Once you add a high-res `assets/fig0_pipeline.png` or `assets/demo.gif`, you can embed it right above this diagram.)*

---

## Key Results

### 1. Held-Out Internal Validation — CheXpert (`N = 9,681`, $\alpha = \delta = 0.10$)

Under pre-specified **Strict** and **Lenient** policies, CP-LTT abstains on calibration rather than returning uncertified sets. Under exploratory **Blank-as-Negative**, CP-LTT keeps held-out empirical risk under 10% across all three findings:

| Method | Pleural Effusion (`Risk / U₉₀ / Yield`) | Cardiomegaly (`Risk / U₉₀ / Yield`) | Edema (`Risk / U₉₀ / Yield`) |
| :--- | :---: | :---: | :---: |
| **CP-LTT (Ours)** | **9.93% / 10.57% / 40.2%** | **8.84% / 9.28% / 78.0%** | **8.85% / 9.40% / 48.1%** |
| Hoeffding LTT | `ABSTAIN` | 8.38% / 8.81% / 74.2% | 8.85% / 9.40% / 48.1% |
| Empirical Cutoff | 10.78% / 11.42% / 43.0% | 9.38% / 9.81% / 81.3% | 9.69% / 10.25% / 51.3% |
| Fixed `0.50` | 10.40% / 11.04% / 42.3% | 3.84% / 4.28% / 37.4% | 6.90% / 7.46% / 39.4% |
| Youden's J | 14.20% / 14.83% / 55.8% | 6.68% / 7.13% / 58.3% | 8.85% / 9.40% / 48.1% |

### 2. Zero-Recalibration External Transfer — MIMIC-CXR-JPG v2.1.0 (Protocol v0.4)

| Cohort | Finding (Blank-as-Neg) | Returned ($n$) | Empirical Risk $\hat{r}$ | Yield $\hat{y}$ | $U_{90}$ | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Primary (`N = 2,543`)** | **Pleural Effusion** | 1,676 | **2.45%** | 65.9% | 3.00% | **Supported** |
| **Primary (`N = 2,543`)** | **Edema** | 1,973 | **2.84%** | 77.6% | 3.38% | **Supported** |
| **Primary (`N = 2,543`)** | Cardiomegaly | 2,150 | 9.49% | 84.5% | 10.35% | Inconclusive |
| **Secondary (`N = 289`)** | Pleural Effusion | 86 | 6.98% | 29.8% | 11.92% | Inconclusive |
| **Secondary (`N = 289`)** | Cardiomegaly / Edema | 172 / 140 | 18.02% / 10.71% | 59.5% / 48.4% | 22.35% / 14.86% | Not Supported |

<details>
<summary><strong>Expand label-policy sensitivity breakdown (Strict vs. Lenient on MIMIC Primary)</strong></summary>

All **6 / 6** Strict and Lenient sensitivity checks on MIMIC Primary (`N = 2,543`) are **Not Supported**, illustrating how report-label policies redefine the statistical estimand:
- **Pleural Effusion** (`n = 247` explicitly labeled returns): **16.60%** Strict vs. **11.34%** Lenient (vs. 2.45% Blank-as-Negative, where `k = 41` violations are diluted across `1,676` returns).
- **Cardiomegaly** (`n = 353`): **57.79%** Strict vs. **50.14%** Lenient.
- **Edema** (`n = 245`): **22.86%** Strict vs. **10.20%** Lenient.

</details>

---

## Quickstart

### 1. Interactive Research Workbench (`frontend/`)
Static React + TypeScript + Vite workbench with synthetic SVG schematics, `Strict` default abstention, and frozen Recharts reliability plots:

```bash
git clone https://github.com/katzyy27/med-negation.git
cd med-negation/frontend
npm ci
npm run dev
```

### 2. Run Verification & Guard Tests
```bash
pytest tests/
```

<details>
<summary><strong>Repository Layout</strong></summary>

```text
med-negation/
├── frontend/          # Static React + TypeScript + Vite research workbench
├── src/               # Deterministic parser, scoring, and CP-LTT calibration modules
├── scripts/           # Calibration, baseline benchmarking, and Protocol v0.4 runners
├── tests/             # Unit tests and governance/path guard verification
├── docs/              # Pre-specifications, governance protocols, and audit logs
└── results/           # Frozen aggregate-only metrics and manifest records
```

</details>

---

## Provenance

| Artifact | SHA-256 Prefix | Scope |
| :--- | :--- | :--- |
| Frozen linear heads (`liblinear`, BiomedCLIP rev. `9f341de2`) | `97b980ba` | CheXpert dev (`N = 45,173`) |
| Strict calibration manifest | `74337d0f` | CheXpert cal (`N = 9,680`) |
| Exploratory Blank-as-Negative calibration manifest | `c97418b5` | CheXpert cal (`N = 9,680`) |
| MIMIC-CXR Protocol v0.4 aggregate transfer output | `d236b5d2` | Primary (`2,543`) / Secondary (`289`) |

---

## Data & Governance

- **CheXpert-v1.0-small** and **MIMIC-CXR-JPG v2.1.0** are governed by Stanford AIMI and PhysioNet credentialed data-use agreements and must be obtained directly from their official portals.
- MIMIC-CXR experiments were executed offline inside an encrypted container with single-use label unblinding; only aggregate counts and bounds leave the protected volume.
- **COCO val2017** (Stage A natural-image warm-up) is publicly available.

---

## Citation

If you build on this framework, governance protocol, or evaluation benchmark, please cite:

```bibtex
@misc{sahoo2026mednegation,
  title  = {Med-Negation: Risk-Controlled Exclusion Retrieval for Chest Radiographs under Label-Policy and Prevalence Shift},
  author = {Sahoo, Khitiz and Srinivasulu, Kothuru},
  year   = {2026},
  url    = {https://github.com/katzyy27/med-negation}
}
```
