"use client"

import * as React from "react"
import { motion, AnimatePresence } from "motion/react"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { HoverCard, HoverCardTrigger, HoverCardContent } from "@/components/ui/hover-card"
import { cn } from "@/lib/utils"
import { ChevronDown, CheckCircle, XCircle, AlertTriangle, Search, ArrowUpRight, Info, ArrowRight } from "lucide-react"
import { FROZEN, type Finding, type PolicyId } from "@/lib/constants"
import { parseQuery, getPolicyResults, type PolicyResult } from "@/lib/parser"
import { syntheticCases, getCasesForFinding, schematicDataUri, standardPASVG } from "@/data/syntheticSamples"

interface CompareTabProps {
  query: string
  policy: PolicyId
  onPolicyChange: (policy: PolicyId) => void
}

function PolicyPillSwitcher({ activePolicy, onChange }: { activePolicy: PolicyId; onChange: (p: PolicyId) => void }) {
  return (
    <div className="flex items-center justify-end gap-1 p-1 bg-white rounded-full border border-[#EBE3E1]" role="group" aria-label="Label policy">
      {FROZEN.policies.map((p) => (
        <button
          key={p.id}
          onClick={() => onChange(p.id)}
          className={cn(
            "px-4 py-1.5 text-sm font-medium rounded-full transition-colors whitespace-nowrap",
            "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D9F950]",
            activePolicy === p.id
              ? "bg-[#141414] text-white"
              : "text-[#6B6563] hover:text-[#141414] hover:bg-[#FAF7F6]"
          )}
          aria-pressed={activePolicy === p.id}
        >
          {p.label.replace(' (Primary)', ' (Primary)').replace(' (Exploratory post-hoc)', '')}
        </button>
      ))}
    </div>
  )
}

function ExploratoryNotice({ onBack }: { onBack: () => void }) {
  return (
    <motion.div
      initial={{ opacity: 0, height: 0 }}
      animate={{ opacity: 1, height: 'auto' }}
      exit={{ opacity: 0, height: 0 }}
      className="mb-4 p-4 rounded-2xl border border-amber-200 bg-amber-50"
    >
      <div className="flex items-start gap-3">
        <AlertTriangle className="h-5 w-5 text-amber-600 flex-shrink-0 mt-0.5" />
        <div className="flex-1">
          <p className="text-sm font-medium text-amber-800">Exploratory post-hoc analysis</p>
          <p className="text-sm text-amber-700 mt-1">
            Blank-as-negative calibration was not pre-specified. Thresholds are derived post-hoc on the
            same calibration set (N = 9,680). Aggregate risk/yield/U90 figures are shown on the
            <span className="text-[#9F3A38] underline cursor-pointer hover:text-[#9F3A38]/80"
              onClick={() => window.dispatchEvent(new CustomEvent('set-tab', { detail: 'reliability' }))}>
              Reliability tab
            </span>.
          </p>
        </div>
        <Button variant="ghost" size="sm" onClick={onBack} className="btn-ghost-subtle text-amber-700 hover:bg-amber-100/50">
          ← Back to Strict (primary)
        </Button>
      </div>
    </motion.div>
  )
}

function SyntheticCaseCard({
  case: c,
  policyResult,
  showScores,
  showExcluded,
  onInspect,
}: {
  case: typeof syntheticCases[0]
  policyResult: PolicyResult
  showScores: boolean
  showExcluded: boolean
  onInspect?: () => void
}) {
  const isExcluded = policyResult.threshold !== null && c.score >= policyResult.threshold
  const wouldReturn = isExcluded

  // For Strict/Lenient (abstained), nothing is excluded
  const actuallyExcluded = policyResult.threshold !== null ? isExcluded : false

  if (!showExcluded && !wouldReturn && policyResult.threshold !== null) {
    return null
  }

  const imgSrc = schematicDataUri(standardPASVG, c.finding, c.label, true)

  return (
    <Card className={cn(
      "overflow-hidden card-surface-hover transition-colors rounded-2xl border border-[#EBE3E1]",
      actuallyExcluded ? "ring-1 ring-rose-200" : ""
    )}>
      <div className="relative schematic-frame rounded-t-2xl overflow-hidden bg-[#FBF4F3]">
        <img
          src={imgSrc}
          alt={`${c.finding} schematic - ${c.label}`}
          className="w-full h-40 object-cover object-center opacity-90"
          style={{ background: 'transparent' }}
        />
        {/* Status pill top-right */}
        {actuallyExcluded && (
          <span className="absolute top-3 right-3 px-2.5 py-1 text-xs font-medium rounded-full pill-violation bg-[#FFF1F2]/90 backdrop-blur-sm">
            Excluded (violation)
          </span>
        )}
        {!actuallyExcluded && wouldReturn && policyResult.threshold !== null && (
          <span className="absolute top-3 right-3 px-2.5 py-1 text-xs font-medium rounded-full pill-nonviolation bg-[#ECFDF5]/90 backdrop-blur-sm">
            Returned (non-violation)
          </span>
        )}
        {policyResult.threshold === null && (
          <span className="absolute top-3 right-3 px-2.5 py-1 text-xs font-medium rounded-full pill-excluded bg-white/80 backdrop-blur-sm">
            Abstained
          </span>
        )}
      </div>
      <CardContent className="p-4">
        <div className="flex items-start justify-between gap-3">
          <div className="flex-1 min-w-0">
            <p className="font-medium text-[#141414] text-sm">{c.finding}</p>
            <p className="text-sm text-[#6B6563] mt-0.5 line-clamp-2 leading-snug">{c.description}</p>
            <div className="flex items-center gap-2 mt-3 flex-wrap">
              <span className={cn(
                "px-2 py-0.5 text-xs font-medium rounded-full border",
                c.label === 'Positive'
                  ? "bg-rose-50 text-rose-700 border-rose-200"
                  : "bg-emerald-50 text-emerald-700 border-emerald-200"
              )}>
                Reference: {c.label}
              </span>
              {showScores && (
                <span className="px-2 py-0.5 text-xs font-mono bg-[#FAF7F6] border border-[#EBE3E1] text-[#6B6563] rounded-full">
                  {c.score.toFixed(3)}
                </span>
              )}
              {policyResult.threshold !== null && showScores && (
                <span className="px-2 py-0.5 text-xs font-mono bg-[#FAF7F6] border border-[#EBE3E1] text-[#6B6563] rounded-full">
                  Cutoff {policyResult.threshold.toFixed(4)}
                </span>
              )}
            </div>
          </div>
          {/* Diagonal inspect arrow */}
          <button
            onClick={onInspect}
            aria-label={`Inspect ${c.id}`}
            className="flex-shrink-0 w-7 h-7 rounded-full bg-white border border-[#EBE3E1] flex items-center justify-center text-[#6B6563] hover:text-[#141414] hover:border-[#141414] hover:bg-[#D9F950]/10 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D9F950]"
          >
            <ArrowUpRight className="h-3.5 w-3.5" />
          </button>
        </div>
        {/* Bottom bar with monospace ID */}
        <div className="flex items-center justify-between mt-3 pt-3 border-t border-[#EBE3E1]">
          <span className="font-mono text-xs text-[#6B6563]">{c.id}</span>
        </div>
      </CardContent>
    </Card>
  )
}

function AbstentionCard({ onExploreBlankAsNegative, onOpenReliability }: {
  onExploreBlankAsNegative: () => void
  onOpenReliability: () => void
}) {
  return (
    <Card className="card-surface rounded-2xl border border-[#EBE3E1] shadow-soft overflow-hidden">
      <CardContent className="p-8">
        <div className="flex flex-col items-start gap-4">
          {/* Circular Info icon */}
          <div className="w-12 h-12 rounded-full bg-white border border-[#EBE3E1] flex items-center justify-center flex-shrink-0 shadow-xs">
            <Info className="h-5 w-5 text-[#6B6563]" />
          </div>

          <h3 className="text-lg font-semibold text-[#141414] leading-snug">
            No threshold met the guarantee
          </h3>

          <p className="text-sm text-[#6B6563] leading-relaxed">
            α = 0.10, 90% confidence, N = 9,680
          </p>

          {/* Minimal track */}
          <div className="w-full space-y-2">
            <div className="flex items-center justify-between text-xs text-[#6B6563]">
              <span>Strict calibration: 0 certified cutoffs</span>
            </div>
            <div className="h-1.5 bg-[#FAF7F6] border border-[#EBE3E1] rounded-full overflow-hidden">
              <div className="h-full w-0 bg-[#141414] rounded-full" />
            </div>
          </div>

          {/* Full-width lime CTA */}
          <Button
            onClick={onExploreBlankAsNegative}
            className="pill-accent w-full rounded-full h-12 text-sm font-semibold flex items-center justify-between px-6 shadow-none hover:shadow-none"
          >
            <span>Explore Blank-as-negative</span>
            <span className="flex items-center justify-center w-7 h-7 rounded-full bg-[#141414] text-white flex-shrink-0 ml-3">
              <ArrowRight className="h-4 w-4" />
            </span>
          </Button>

          {/* Reliability link */}
          <button
            onClick={onOpenReliability}
            className="text-sm text-[#6B6563] hover:text-[#141414] transition-colors underline-offset-2 hover:underline"
          >
            Open reliability charts →
          </button>
        </div>
      </CardContent>
    </Card>
  )
}

function HowThisWasParsedDisclosure({ finding }: { finding: Finding }) {
  const [open, setOpen] = React.useState(false)

  return (
    <HoverCard open={open} onOpenChange={setOpen}>
      <HoverCardTrigger asChild>
        <Button variant="ghost" size="sm" className="btn-ghost-subtle text-xs font-medium p-0 h-auto">
          How this was parsed
          <ChevronDown className="ml-1 h-3.5 w-3.5" />
        </Button>
      </HoverCardTrigger>
      <HoverCardContent align="start" className="w-80 card-surface shadow-soft">
        <div className="space-y-3 text-sm">
          <div className="font-medium text-[#141414]">Parser rules</div>
          <ul className="space-y-1.5 text-[#6B6563] pl-4 list-disc">
            <li>Patterns: "no X", "without X", "excluding X", "free of X"</li>
            <li>Single-concept only across 3 canonical findings</li>
            <li>Exact synonyms from medical_query_parser.py</li>
            <li>Explicit refusal on compound/unsupported queries</li>
          </ul>
          <div className="font-medium text-[#141414]">Matched finding</div>
          <p className="text-[#6B6563] font-mono text-xs">{finding}</p>
          <div className="font-medium text-[#141414]">Policy evaluator</div>
          <p className="text-[#6B6563]">
            3-policy deterministic evaluator using frozen CheXpert calibration thresholds.
            Strict/Lenient: abstained (no threshold met guarantee at α=δ=0.10).
            Blank-as-negative: exploratory post-hoc thresholds.
          </p>
        </div>
      </HoverCardContent>
    </HoverCard>
  )
}

export function CompareTab({ query, policy, onPolicyChange }: CompareTabProps) {
  const parsedQuery = parseQuery(query)
  const [showScores, setShowScores] = React.useState(false)
  const [showExcluded, setShowExcluded] = React.useState(false)

  if (!parsedQuery.isSupported || !parsedQuery.finding) {
    return (
      <div className="mx-auto max-w-[1200px] px-4 py-8">
        <Card className="card-surface rounded-2xl border-rose-200 bg-rose-50/50">
          <CardContent className="pt-6">
            <div className="flex items-start gap-3">
              <XCircle className="h-5 w-5 text-rose-600 flex-shrink-0 mt-0.5" />
              <div className="flex-1">
                <p className="font-medium text-rose-900">Unsupported query</p>
                <p className="text-sm text-rose-700 mt-1">{parsedQuery.error}</p>
                <div className="flex gap-2 mt-4 flex-wrap">
                  {['Chest radiographs without pleural effusion', 'Chest radiographs without cardiomegaly', 'Chest radiographs without edema'].map(q => (
                    <button
                      key={q}
                      onClick={() => window.dispatchEvent(new CustomEvent('set-query', { detail: q }))}
                      className="px-3 py-1.5 text-sm font-medium rounded-full bg-white border border-rose-200 text-rose-700 hover:bg-rose-50 transition-colors"
                    >
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>
    )
  }

  const finding = parsedQuery.finding
  const policyResults = getPolicyResults(finding)
  const activePolicyResult = policyResults.find(p => p.policy === policy)!
  const cases = getCasesForFinding(finding)

  const isAbstained = activePolicyResult.threshold === null

  return (
    <div className="mx-auto max-w-[1200px] px-4 py-6 space-y-6 relative" style={{ zIndex: 1 }}>
      {/* Intro */}
      <p className="text-sm text-[#6B6563] max-w-2xl leading-relaxed">
        Risk-controlled exclusion retrieval for chest radiography. Enter an exclusion query to see
        how Baseline (all images) compares to Negation-aware (filtered by calibrated threshold).
      </p>

      {/* Full-width pill search bar with inline status */}
      <div className="relative">
        <Search className="absolute left-4 top-1/2 -translate-y-1/2 h-4 w-4 text-[#A8A09D] pointer-events-none" />
        <input
          type="text"
          value={query}
          onChange={(e) => window.dispatchEvent(new CustomEvent('set-query', { detail: e.target.value }))}
          className="input-search w-full pl-11 pr-48 py-3 text-sm bg-white text-[#141414] placeholder:text-[#A8A09D] focus:outline-none"
          placeholder="Chest radiographs without pleural effusion"
        />
        {/* Inline right-aligned status pill */}
        <div className="absolute right-3 top-1/2 -translate-y-1/2 flex items-center gap-2">
          {parsedQuery.isSupported && parsedQuery.finding ? (
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium bg-emerald-50 border border-emerald-200 text-emerald-800 whitespace-nowrap">
              <CheckCircle className="h-3.5 w-3.5" />
              Exclude: {parsedQuery.finding.toLowerCase()} ✓
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium bg-rose-50 border border-rose-200 text-rose-800 whitespace-nowrap">
              <XCircle className="h-3.5 w-3.5" />
              Unsupported query
            </span>
          )}
        </div>
      </div>

      {/* Single row: example chips left, policy switcher right */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div className="flex flex-wrap gap-2 items-center">
          <span className="text-xs font-medium text-[#6B6563] mr-1">Examples:</span>
          <button
            onClick={() => window.dispatchEvent(new CustomEvent('set-query', { detail: 'Chest radiographs without pleural effusion' }))}
            className={cn(
              "px-3 py-1.5 text-xs font-medium rounded-full border transition-colors whitespace-nowrap",
              query === 'Chest radiographs without pleural effusion'
                ? "bg-[#141414] text-white border-[#141414]"
                : "bg-white text-[#141414] border-[#EBE3E1] hover:border-[#141414] hover:bg-[#FAF7F6]"
            )}
          >
            + without pleural effusion
          </button>
          <button
            onClick={() => window.dispatchEvent(new CustomEvent('set-query', { detail: 'Chest radiographs without cardiomegaly' }))}
            className="px-3 py-1.5 text-xs font-medium rounded-full bg-white text-[#141414] border border-[#EBE3E1] hover:border-[#141414] hover:bg-[#FAF7F6] transition-colors whitespace-nowrap"
          >
            + without cardiomegaly
          </button>
          <button
            onClick={() => window.dispatchEvent(new CustomEvent('set-query', { detail: 'Chest radiographs free of edema' }))}
            className="px-3 py-1.5 text-xs font-medium rounded-full bg-white text-[#141414] border border-[#EBE3E1] hover:border-[#141414] hover:bg-[#FAF7F6] transition-colors whitespace-nowrap"
          >
            + free of edema
          </button>
          <button
            onClick={() => window.dispatchEvent(new CustomEvent('set-query', { detail: 'Chest radiographs without pneumonia' }))}
            className="px-3 py-1.5 text-xs font-medium rounded-full bg-white text-[#141414] border border-[#EBE3E1] hover:border-[#141414] hover:bg-[#FAF7F6] transition-colors whitespace-nowrap"
          >
            + without pneumonia
          </button>
          <HowThisWasParsedDisclosure finding={finding} />
        </div>
        <PolicyPillSwitcher activePolicy={policy} onChange={onPolicyChange} />
      </div>

      {/* Exploratory notice for Blank-as-negative */}
      <AnimatePresence mode="wait">
        {policy === 'blankAsNegative' && (
          <ExploratoryNotice onBack={() => onPolicyChange('strict')} />
        )}
      </AnimatePresence>

      {/* Results columns */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Baseline column */}
        <Card className="card-surface rounded-2xl border border-[#EBE3E1] overflow-hidden">
          <CardContent className="p-5">
            <div className="flex items-center justify-between mb-4">
              <h3 className="font-semibold text-[#141414]">Baseline</h3>
              <span className="text-xs text-[#6B6563] font-mono">{cases.length} synthetic cases</span>
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              {cases.map(c => (
                <SyntheticCaseCard
                  key={c.id}
                  case={c}
                  policyResult={{ ...activePolicyResult, threshold: null }} // Baseline shows all
                  showScores={showScores}
                  showExcluded={showExcluded}
                  onInspect={() => window.dispatchEvent(new CustomEvent('set-tab', { detail: 'imageDetail' }))}
                />
              ))}
            </div>
          </CardContent>
        </Card>

        {/* Negation-aware column */}
        {isAbstained ? (
          <div className="space-y-4">
            <div>
              <h3 className="font-semibold text-[#141414] mb-1">Negation-aware</h3>
              <p className="text-xs text-[#6B6563] font-mono">Abstained — no cutoff certified</p>
            </div>
            <AbstentionCard
              onExploreBlankAsNegative={() => onPolicyChange('blankAsNegative')}
              onOpenReliability={() => window.dispatchEvent(new CustomEvent('set-tab', { detail: 'reliability' }))}
            />
          </div>
        ) : (
          <Card className="card-surface rounded-2xl border border-[#EBE3E1] overflow-hidden">
            <CardContent className="p-5">
              <div className="flex items-center justify-between mb-4">
                <h3 className="font-semibold text-[#141414]">Negation-aware</h3>
                <span className="text-xs text-[#6B6563] font-mono">
                  Cutoff {activePolicyResult.threshold?.toFixed(4)}
                </span>
              </div>
              <div className="grid gap-4 sm:grid-cols-2">
                {cases.map(c => (
                  <SyntheticCaseCard
                    key={c.id}
                    case={c}
                    policyResult={activePolicyResult}
                    showScores={showScores}
                    showExcluded={showExcluded}
                    onInspect={() => window.dispatchEvent(new CustomEvent('set-tab', { detail: 'imageDetail' }))}
                  />
                ))}
              </div>
            </CardContent>
          </Card>
        )}
      </div>

      {/* Toggle controls */}
      <div className="flex items-center gap-4 text-sm text-[#6B6563] border-t border-[#EBE3E1] pt-4">
        <label className="flex items-center gap-2 cursor-pointer">
          <input
            type="checkbox"
            checked={showScores}
            onChange={(e) => setShowScores(e.target.checked)}
            className="h-4 w-4 rounded border-[#EBE3E1] text-[#141414] focus:ring-[#D9F950]"
          />
          Show scores
        </label>
        <label className="flex items-center gap-2 cursor-pointer">
          <input
            type="checkbox"
            checked={showExcluded}
            onChange={(e) => setShowExcluded(e.target.checked)}
            className="h-4 w-4 rounded border-[#EBE3E1] text-[#141414] focus:ring-[#D9F950]"
          />
          Show excluded images
        </label>
        <button
          onClick={() => window.dispatchEvent(new CustomEvent('set-tab', { detail: 'reliability' }))}
          className="text-xs text-[#6B6563] hover:text-[#141414] ml-auto transition-colors"
        >
          Measured reliability for {finding} →
        </button>
      </div>
    </div>
  )
}