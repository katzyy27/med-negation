// Deterministic rule-based parser & 3-policy evaluator
// Patterns: "no X", "without X", "excluding X", "free of X"
// Single-concept only across 3 canonical findings and their exact synonyms

import { FROZEN, type Finding, type PolicyId } from './constants';

export interface ParsedQuery {
  finding: Finding | null;
  isSupported: boolean;
  rawQuery: string;
  normalizedQuery: string;
  error?: string;
}

export interface PolicyResult {
  policy: PolicyId;
  threshold: number | null;
  k: number | null;
  n: number | null;
  risk: number | null;
  yield: number | null;
  u90: number | null;
  verdict: 'Supported' | 'Inconclusive' | 'Not supported' | 'Abstained' | null;
  abstentionReason?: string;
}

// Synonyms from src/medical_query_parser.py (canonical findings only)
const SYNONYMS: Record<Finding, string[]> = {
  'Pleural Effusion': ['pleural effusion', 'effusion', 'pleural fluid'],
  'Cardiomegaly': ['cardiomegaly', 'enlarged heart', 'heart enlargement'],
  'Edema': ['edema', 'pulmonary edema', 'lung edema'],
};

const NEGATION_PATTERNS = [
  /\bno\s+(.+)$/i,
  /\bwithout\s+(.+)$/i,
  /\bexcluding\s+(.+)$/i,
  /\bfree\s+of\s+(.+)$/i,
];

function normalizeQuery(query: string): string {
  return query.trim().toLowerCase().replace(/\s+/g, ' ');
}

function findFinding(normalized: string): Finding | null {
  for (const [finding, synonyms] of Object.entries(SYNONYMS)) {
    for (const synonym of synonyms) {
      if (normalized === synonym || normalized.includes(synonym)) {
        return finding as Finding;
      }
    }
  }
  return null;
}

export function parseQuery(query: string): ParsedQuery {
  const normalized = normalizeQuery(query);

  // Check for negation pattern
  let matchedConcept = '';
  let matched = false;
  for (const pattern of NEGATION_PATTERNS) {
    const match = normalized.match(pattern);
    if (match) {
      matched = true;
      matchedConcept = match[1].trim();
      break;
    }
  }

  if (!matched) {
    return {
      finding: null,
      isSupported: false,
      rawQuery: query,
      normalizedQuery: normalized,
      error: 'Query must start with a negation pattern: "no X", "without X", "excluding X", or "free of X"',
    };
  }

  const finding = findFinding(matchedConcept);

  if (!finding) {
    return {
      finding: null,
      isSupported: false,
      rawQuery: query,
      normalizedQuery: normalized,
      error: `Unsupported finding: "${matchedConcept}". Supported findings: Pleural Effusion, Cardiomegaly, Edema (and their synonyms).`,
    };
  }

  // Check for compound queries (multiple findings)
  const remainingConcepts = FROZEN.chexpert.findings.filter(f => f !== finding);
  for (const otherFinding of remainingConcepts) {
    for (const synonym of SYNONYMS[otherFinding]) {
      if (normalized.includes(synonym)) {
        return {
          finding: null,
          isSupported: false,
          rawQuery: query,
          normalizedQuery: normalized,
          error: 'Compound queries are not supported. Please specify only one finding.',
        };
      }
    }
  }

  return {
    finding,
    isSupported: true,
    rawQuery: query,
    normalizedQuery: normalized,
  };
}

export function evaluatePolicy(
  finding: Finding,
  policyId: PolicyId
): PolicyResult {
  const baseResult: PolicyResult = {
    policy: policyId,
    threshold: null,
    k: null,
    n: null,
    risk: null,
    yield: null,
    u90: null,
    verdict: null,
  };

  if (policyId === 'strict' || policyId === 'lenient') {
    // Both Strict and Lenient abstained on calibration - no threshold met the guarantee
    return {
      ...baseResult,
      verdict: 'Abstained',
      abstentionReason: `No threshold met the guarantee at α = δ = 0.10, N = 9,680`,
    };
  }

  if (policyId === 'blankAsNegative') {
    const cal = FROZEN.chexpertCalibrationBlankAsNegative[finding];
    const heldOut = FROZEN.chexpertHeldOutTestBlankAsNegative[finding];

    return {
      ...baseResult,
      threshold: cal.threshold,
      k: cal.k,
      n: cal.n,
      risk: heldOut.risk, // Use held-out test risk for display
      yield: heldOut.yield,
      u90: heldOut.u90,
      verdict: 'Supported', // On held-out test, these met the target
    };
  }

  return baseResult;
}

export function getPolicyResults(finding: Finding): PolicyResult[] {
  return FROZEN.policies.map(p => evaluatePolicy(finding, p.id));
}