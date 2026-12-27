// Frozen constants - single source of truth. Never recompute aggregates here.

export const FROZEN = {
  // Operating point & splits
  alpha: 0.10,
  delta: 0.10,
  bonferroniDelta: 0.10 / 3,
  calibrationGridQuantiles: 29,
  calibrationFloorN: 50,
  externalVerdictFloorN: 30,
  seed: 20261106,

  // CheXpert-v1.0-small splits
  chexpert: {
    splitHash: '1af4489b5428c44e',
    devN: 45173,
    calibrationN: 9680,
    heldOutTestN: 9681,
    radiologistCheckN: 200,
    findings: ['Pleural Effusion', 'Cardiomegaly', 'Edema'] as const,
    excludedFinding: 'Atelectasis',
  },

  // BiomedCLIP backbone & artifacts
  biomedclip: {
    modelId: 'microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
    modelHash: '9f341de24bfb00180f1b847274256e9b65a3a32e',
    tokenizerHash: 'd673b8835373c6fa116d6d8006b33d48734e305d',
    headsManifestHash: '97b980bad69053ff8307e6e1f46dd0522225b825e0036e4140b0884f00d17836',
    strictCalibrationHash: '74337d0fb90650cdd8e47c56545c0e17f484486294cf062a5f28afd549f30bed',
    blankAsNegativeCalibrationHash: 'c97418b56e9619a04dc6aad1de07d76984051184bbd70fc602509cd5d56285f6',
  },

  // Dev AUROC (linear heads vs zero-shot BiomedCLIP)
  devAUROC: {
    'Pleural Effusion': { linear: 0.906, zeroShot: 0.504 },
    'Cardiomegaly': { linear: 0.881, zeroShot: 0.509 },
    'Edema': { linear: 0.852, zeroShot: 0.500 },
  },

  // CheXpert Calibration (Blank-as-negative, N = 9,680)
  chexpertCalibrationBlankAsNegative: {
    'Pleural Effusion': { threshold: 0.4200, k: 347, n: 3893, risk: 0.0891, yield: 0.402, u90: 0.0953 },
    'Cardiomegaly': { threshold: 0.9083, k: 703, n: 7724, risk: 0.0910, yield: 0.798, u90: 0.0954 },
    'Edema': { threshold: 0.6216, k: 425, n: 4885, risk: 0.0870, yield: 0.505, u90: 0.0924 },
  },

  // CheXpert Held-out Internal Test (N = 9,681) - Blank-as-negative CP LTT
  chexpertHeldOutTestBlankAsNegative: {
    'Pleural Effusion': { risk: 0.0993, u90: 0.1057, yield: 0.402 },
    'Cardiomegaly': { risk: 0.0884, u90: 0.0928, yield: 0.780 },
    'Edema': { risk: 0.0885, u90: 0.0940, yield: 0.481 },
  },

  // MIMIC-CXR Protocol v0.4 - Cohort sizes (planned, not executed)
  // No MIMIC-CXR evaluation has been run (PhysioNet access blocked per CLAUDE.md)
  // These are design-time cohort sizes from the protocol specification only
  mimicProtocol: {
    primaryN: 2543,
    secondaryN: 289,
  },

  // COCO Stage A benchmarks
  cocoStageA: {
    clipVsYolo: {
      dog: { clip: 0.571, yolo: 0.929 },
      horse: { clip: 0.563, yolo: 0.938 },
      bicycle: { clip: 0.364, yolo: 0.636 },
      bus: { clip: 0.556, yolo: 0.833 },
    },
    indoorToOutdoorShift: 'directional summary',
  },

  // Policy labels
  policies: [
    { id: 'strict', label: 'Strict (Primary)', description: 'Primary estimand, requires threshold guarantee' },
    { id: 'lenient', label: 'Lenient (Sensitivity)', description: 'Sensitivity analysis, lower threshold' },
    { id: 'blankAsNegative', label: 'Blank-as-negative (Exploratory, post-hoc)', description: 'Exploratory post-hoc analysis' },
  ] as const,
} as const;

export type Finding = typeof FROZEN.chexpert.findings[number];
export type PolicyId = typeof FROZEN.policies[number]['id'];