"use client"

import { Card, CardContent } from "@/components/ui/card"
import { HoverCard, HoverCardTrigger, HoverCardContent } from "@/components/ui/hover-card"
import { AlertTriangle } from "lucide-react"
import { FROZEN } from "@/lib/constants"

function PipelineStage({ number, title, description, details }: {
  number: number
  title: string
  description: string
  details: string[]
}) {
  return (
    <Card className="flex-1 min-w-[200px] card-surface rounded-2xl border border-[#EBE3E1]">
      <CardContent className="pt-6">
        <div className="flex items-start gap-3">
          <div className="flex-shrink-0 w-8 h-8 rounded-full bg-rose-50 text-rose-600 flex items-center justify-center font-semibold text-sm">
            {number}
          </div>
          <div className="flex-1 min-w-0">
            <h4 className="font-semibold text-[#141414]">{title}</h4>
            <p className="text-sm text-[#6B6563] mt-1">{description}</p>
            <ul className="mt-3 space-y-1.5 text-xs text-[#6B6563]">
              {details.map((d, i) => (
                <li key={i} className="flex items-start gap-2">
                  <span className="text-rose-600">•</span>
                  <span>{d}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}

function DatasetPartitionCard() {
  return (
    <Card className="card-surface rounded-2xl border border-[#EBE3E1]">
      <CardContent className="pt-6">
        <h3 className="font-semibold text-[#141414] mb-4">Dataset partitions</h3>
        <div className="space-y-4">
          <div>
            <h4 className="font-medium text-[#141414] mb-2">CheXpert-v1.0-small</h4>
            <div className="grid gap-2 sm:grid-cols-4 text-sm">
              <div className="p-3 rounded-xl bg-[#FAF7F6] border border-[#EBE3E1]">
                <div className="font-mono font-semibold text-[#141414]">45,173</div>
                <div className="text-[#6B6563]">Dev (training)</div>
              </div>
              <div className="p-3 rounded-xl bg-[#FAF7F6] border border-[#EBE3E1]">
                <div className="font-mono font-semibold text-[#141414]">9,680</div>
                <div className="text-[#6B6563]">Calibration</div>
              </div>
              <div className="p-3 rounded-xl bg-[#FAF7F6] border border-[#EBE3E1]">
                <div className="font-mono font-semibold text-[#141414]">9,681</div>
                <div className="text-[#6B6563]">Held-out internal test</div>
              </div>
              <div className="p-3 rounded-xl bg-[#FAF7F6] border border-[#EBE3E1]">
                <div className="font-mono font-semibold text-[#141414]">200</div>
                <div className="text-[#6B6563]">Radiologist check (single-use)</div>
              </div>
            </div>
            <p className="text-xs text-[#A8A09D] mt-2">
              Seed = 20261106 · Split hash = {FROZEN.chexpert.splitHash} · Frontal-eligible patients only
            </p>
          </div>

          <div className="pt-4 border-t border-[#EBE3E1]">
            <h4 className="font-medium text-[#141414] mb-2">MIMIC-CXR-JPG v2.1.0 (Protocol v0.4) — Not evaluated</h4>
            <div className="grid gap-2 sm:grid-cols-2 text-sm">
              <div className="p-3 rounded-xl bg-[#FAF7F6] border border-[#EBE3E1]">
                <div className="font-mono font-semibold text-[#141414]">2,543</div>
                <div className="text-[#6B6563]">Primary cohort (non-test subjects) — planned</div>
              </div>
              <div className="p-3 rounded-xl bg-[#FAF7F6] border border-[#EBE3E1]">
                <div className="font-mono font-semibold text-[#141414]">289</div>
                <div className="text-[#6B6563]">Secondary cohort (official test subjects) — planned</div>
              </div>
            </div>
            <p className="text-xs text-[#A8A09D] mt-2">
              MIMIC-CXR external transfer has NOT been executed (PhysioNet access blocked per CLAUDE.md).
              Cohort sizes are design-time protocol specifications only.
            </p>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}

function ProvenanceHashes() {
  const hashes = [
    { label: 'BiomedCLIP model', hash: FROZEN.biomedclip.modelHash, prefix: '9f341de2…' },
    { label: 'BiomedCLIP tokenizer', hash: FROZEN.biomedclip.tokenizerHash, prefix: 'd673b883…' },
    { label: 'Linear heads manifest', hash: FROZEN.biomedclip.headsManifestHash, prefix: '97b980ba…' },
    { label: 'Strict calibration', hash: FROZEN.biomedclip.strictCalibrationHash, prefix: '74337d0f…' },
    { label: 'Blank-as-negative calibration', hash: FROZEN.biomedclip.blankAsNegativeCalibrationHash, prefix: 'c97418b5…' },
    { label: 'CheXpert split', hash: FROZEN.chexpert.splitHash, prefix: '1af4489b…' },
  ]

  return (
    <Card className="card-surface rounded-2xl border border-[#EBE3E1]">
      <CardContent className="pt-6">
        <h3 className="font-semibold text-[#141414] mb-4">Frozen SHA-256 provenance</h3>
        <div className="space-y-2">
          {hashes.map((h) => (
            <HoverCard key={h.label}>
              <HoverCardTrigger asChild>
                <div className="flex items-center justify-between p-3 rounded-xl bg-[#FAF7F6] border border-[#EBE3E1] group">
                  <span className="text-sm text-[#6B6563]">{h.label}</span>
                  <span className="font-mono text-xs text-[#A8A09D] group-hover:text-[#141414] transition-colors">
                    {h.prefix}
                  </span>
                </div>
              </HoverCardTrigger>
              <HoverCardContent align="start" className="w-96 card-surface shadow-soft border border-[#EBE3E1]">
                <div className="font-mono text-xs text-[#6B6563] break-all">{h.hash}</div>
              </HoverCardContent>
            </HoverCard>
          ))}
        </div>
        <p className="text-xs text-[#A8A09D] mt-3">
          All hashes are frozen. Any change to data, model, or pipeline invalidates the evaluation.
        </p>
      </CardContent>
    </Card>
  )
}

function Limitations() {
  const limitations = [
    'Blank-as-negative calibration is exploratory and post-hoc — not pre-specified in the protocol.',
    'Strict and Lenient policies abstained on CheXpert calibration (no threshold met the α = δ = 0.10 guarantee at N = 9,680).',
    'MIMIC-CXR external transfer NOT executed (PhysioNet access blocked per CLAUDE.md); cohort sizes are protocol design specifications only.',
    'All radiographs shown are synthetic schematic diagrams — no patient images are displayed or accessible.',
    'The deterministic parser supports only three findings (Pleural Effusion, Cardiomegaly, Edema) and their exact synonyms. Compound queries and unsupported findings are explicitly refused.',
    'Model presence scores are not clinical probabilities. Never use for clinical decision-making.',
    'Single-use 200-patient radiologist check on CheXpert held-out test has not been re-run; results are frozen.',
    'COCO Stage A benchmarks use CLIP vs. YOLO11n on val2017 — directional indoor-to-outdoor shift summary only.',
  ]

  return (
    <Card className="card-surface rounded-2xl border border-amber-200 bg-amber-50/50">
      <CardContent className="pt-6">
        <div className="flex items-start gap-3">
          <AlertTriangle className="h-5 w-5 text-amber-600 flex-shrink-0 mt-0.5" />
          <div>
            <h3 className="font-semibold text-amber-900">Methodological limitations</h3>
            <ul className="mt-3 space-y-2 text-sm text-amber-800">
              {limitations.map((l, i) => (
                <li key={i} className="flex items-start gap-2">
                  <span className="font-mono text-amber-600">{i + 1}.</span>
                  <span>{l}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}

export function AboutTab() {
  return (
    <div className="mx-auto max-w-[1200px] px-4 py-6 space-y-6 relative" style={{ zIndex: 1 }}>
      {/* Header */}
      <div>
        <h2 className="text-lg font-semibold text-[#141414]">About the study</h2>
        <p className="text-sm text-[#6B6563] mt-1">
          Risk-controlled exclusion retrieval for chest radiography — methodology, provenance, and limitations.
        </p>
      </div>

      {/* 4-Stage Pipeline */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <PipelineStage
          number={1}
          title="Cohort & splits"
          description="Patient-level partitioning with frozen seeds"
          details={[
            'CheXpert: Dev 45,173 / Cal 9,680 / Test 9,681 / Rad check 200 (seed 20261106)',
            'MIMIC-CXR: Protocol v0.4 Primary 2,543 / Secondary 289 (no pooling)',
            'All splits by patient, saved to disk, hash-verified',
          ]}
        />
        <PipelineStage
          number={2}
          title="Backbone & heads"
          description="Frozen BiomedCLIP + linear probes"
          details={[
            'BiomedCLIP: microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 (SHA-256 9f341de2…)',
            'Linear heads trained on CheXpert Dev (N = 45,173) for 3 findings',
            'Atelectasis excluded during development per protocol',
            'Head manifest SHA-256: 97b980ba…',
          ]}
        />
        <PipelineStage
          number={3}
          title="Calibration & thresholds"
          description="Clopper-Pearson lower tolerance thresholds (LTT)"
          details={[
            'Risk target α = 0.10, confidence δ = 0.10, Bonferroni δ/3',
            '29-quantile grid, calibration floor n ≥ 50, external verdict floor n ≥ 30',
            'Strict/Lenient: abstained (no threshold met guarantee)',
            'Blank-as-negative: exploratory post-hoc thresholds on Cal N = 9,680',
          ]}
        />
        <PipelineStage
          number={4}
          title="Evaluation & governance"
          description="Held-out internal + external transfer, single-use gates"
          details={[
            'CheXpert held-out test (N = 9,681): CP LTT risks reported',
            'MIMIC-CXR Protocol v0.4: NOT evaluated (PhysioNet access blocked per CLAUDE.md)',
            '200-patient radiologist check: single-use, no retry',
            'All aggregates frozen; SHA-256 manifest for reproducibility',
          ]}
        />
      </div>

      {/* Dataset partitions */}
      <DatasetPartitionCard />

      {/* Provenance hashes */}
      <ProvenanceHashes />

      {/* Limitations */}
      <Limitations />

      {/* Footer note */}
      <div className="text-xs text-[#A8A09D] text-center py-4 border-t border-[#EBE3E1]">
        v0.4 · Frozen BiomedCLIP + linear heads + Clopper-Pearson LTT · No patient images displayed
      </div>
    </div>
  )
}