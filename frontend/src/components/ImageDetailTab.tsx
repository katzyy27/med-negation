"use client"

import { motion } from "motion/react"
import { ReactCompareSlider } from "react-compare-slider"
import { Card, CardContent } from "@/components/ui/card"
import { HoverCard, HoverCardTrigger, HoverCardContent } from "@/components/ui/hover-card"
import { cn } from "@/lib/utils"
import { FROZEN, type Finding, type PolicyId } from "@/lib/constants"
import { parseQuery, getPolicyResults, type PolicyResult } from "@/lib/parser"
import { standardPASVG, invertedContrastSVG, schematicDataUri } from "@/data/syntheticSamples"

interface ImageDetailTabProps {
  query: string
  policy: PolicyId
}

function PresenceScoreBar({ score, threshold, finding, policy }: { score: number; threshold: number | null; finding: Finding; policy: string }) {
  return (
    <div className="mt-4 space-y-2">
      <div className="flex items-center justify-between text-sm">
        <span className="text-[#6B6563]">Model presence score</span>
        <span className="font-mono font-medium text-[#141414]">{score.toFixed(3)}</span>
      </div>
      <div className="relative h-3 bg-[#FAF7F6] border border-[#EBE3E1] rounded-full overflow-hidden">
        {/* Threshold marker */}
        {threshold !== null && (
          <div
            className="absolute top-0 bottom-0 w-px bg-[#141414]"
            style={{ left: `${threshold * 100}%` }}
          />
        )}
        {/* Score indicator */}
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${Math.max(score * 100, 2)}%` }}
          transition={{ duration: 0.5, delay: 0.2 }}
          className="absolute top-0 bottom-0 bg-[#141414] rounded-full"
        />
        {/* Threshold label */}
        {threshold !== null && (
          <HoverCard>
            <HoverCardTrigger asChild>
              <div className="absolute top-[-22px] left-1/2 -translate-x-1/2">
                <span className="px-2 py-0.5 text-xs font-mono bg-[#141414] text-white rounded">
                  Cutoff: {threshold.toFixed(4)}
                </span>
              </div>
            </HoverCardTrigger>
            <HoverCardContent align="center" sideOffset={8} className="card-surface shadow-soft">
              <p className="text-sm text-[#6B6563]">
                Calibrated threshold for {finding} under {policy}.
                Scores ≥ cutoff are excluded (predicted positive for the finding).
              </p>
            </HoverCardContent>
          </HoverCard>
        )}
      </div>
      <div className="flex justify-between text-xs text-[#A8A09D] font-mono">
        <span>0.000</span>
        <span>1.000</span>
      </div>
    </div>
  )
}

function PolicyAnnotationTable({ finding: _finding, policyResults }: { finding: Finding; policyResults: PolicyResult[] }) {
  return (
    <Card className="card-surface rounded-2xl border border-[#EBE3E1]">
      <CardContent className="pt-6">
        <h4 className="font-semibold text-[#141414] mb-4">3-Policy reference annotation</h4>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-[#EBE3E1]">
                <th className="text-left py-3 font-medium text-[#6B6563]">Policy</th>
                <th className="text-right py-3 font-medium text-[#6B6563]">Threshold</th>
                <th className="text-right py-3 font-medium text-[#6B6563]">k / n</th>
                <th className="text-right py-3 font-medium text-[#6B6563]">Risk (held-out)</th>
                <th className="text-right py-3 font-medium text-[#6B6563]">Yield</th>
                <th className="text-right py-3 font-medium text-[#6B6563]">U90</th>
                <th className="text-left py-3 font-medium text-[#6B6563]">Verdict</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#EBE3E1]">
              {policyResults.map((p) => (
                <tr key={p.policy} className="hover:bg-[#FAF7F6]/50">
                  <td className="py-3 font-medium text-[#141414]">
                    {FROZEN.policies.find(fp => fp.id === p.policy)?.label}
                  </td>
                  <td className="py-3 text-right font-mono text-[#6B6563]">
                    {p.threshold !== null ? p.threshold.toFixed(4) : '—'}
                  </td>
                  <td className="py-3 text-right font-mono text-[#6B6563]">
                    {p.k !== null && p.n !== null ? `${p.k} / ${p.n}` : '—'}
                  </td>
                  <td className="py-3 text-right font-mono text-[#6B6563]">
                    {p.risk !== null ? `${(p.risk * 100).toFixed(2)}%` : '—'}
                  </td>
                  <td className="py-3 text-right font-mono text-[#6B6563]">
                    {p.yield !== null ? `${(p.yield * 100).toFixed(1)}%` : '—'}
                  </td>
                  <td className="py-3 text-right font-mono text-[#6B6563]">
                    {p.u90 !== null ? `${(p.u90 * 100).toFixed(2)}%` : '—'}
                  </td>
                  <td className="py-3">
                    {p.verdict && (
                      <span className={cn(
                        "px-2.5 py-1 text-xs font-medium rounded-full border",
                        p.verdict === 'Supported' ? "bg-emerald-50 text-emerald-700 border-emerald-200" :
                        p.verdict === 'Inconclusive' ? "bg-amber-50 text-amber-700 border-amber-200" :
                        p.verdict === 'Not supported' ? "bg-rose-50 text-rose-700 border-rose-200" :
                        "bg-[#FAF7F6] text-[#6B6563] border-[#EBE3E1]"
                      )}>
                        {p.verdict}
                      </span>
                    )}
                    {p.abstentionReason && !p.verdict && (
                      <span className="text-xs text-[#6B6563]">{p.abstentionReason}</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-xs text-[#A8A09D] mt-3">
          All values are frozen aggregates from pre-specified evaluations. Blank-as-negative is exploratory post-hoc.
          Risk/Yield/U90 from CheXpert held-out internal test (N = 9,681). k/n from calibration (N = 9,680).
          Never use for clinical decision-making.
        </p>
      </CardContent>
    </Card>
  )
}

export function ImageDetailTab({ query, policy }: ImageDetailTabProps) {
  const parsedQuery = parseQuery(query)

  if (!parsedQuery.isSupported || !parsedQuery.finding) {
    return (
      <div className="mx-auto max-w-[1200px] px-4 py-8 text-center text-[#6B6563]">
        <p>Enter a supported exclusion query in the Compare tab to view image detail.</p>
      </div>
    )
  }

  const finding = parsedQuery.finding
  const policyResults = getPolicyResults(finding)
  const activePolicyResult = policyResults.find(p => p.policy === policy)!

  // Build data URIs for the Compare slider
  const showIndicators = true
  const paPositiveSrc = schematicDataUri(standardPASVG, finding, 'Positive', showIndicators)
  const paNegativeSrc = schematicDataUri(standardPASVG, finding, 'Negative', showIndicators)
  const invPositiveSrc = schematicDataUri(invertedContrastSVG, finding, 'Positive', showIndicators)
  const invNegativeSrc = schematicDataUri(invertedContrastSVG, finding, 'Negative', showIndicators)

  return (
    <div className="mx-auto max-w-[1200px] px-4 py-6 space-y-6 relative" style={{ zIndex: 1 }}>
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold text-[#141414]">Image detail — {finding}</h2>
          <p className="text-sm text-[#6B6563]">Interactive synthetic schematics with compare slider and policy annotations</p>
        </div>
        <span className={cn(
          "px-2.5 py-1 text-xs font-medium rounded-full font-mono border",
          policy === 'blankAsNegative'
            ? "bg-amber-50 text-amber-700 border-amber-200"
            : "bg-[#FAF7F6] text-[#6B6563] border-[#EBE3E1]"
        )}>
          {FROZEN.policies.find(p => p.id === policy)?.label}
        </span>
      </div>

      {/* Compare slider with synthetic schematics */}
      <Card className="card-surface rounded-2xl border border-[#EBE3E1] overflow-hidden">
        <CardContent className="p-0">
          <div className="grid gap-4 md:grid-cols-2">
            {/* Standard PA compare */}
            <div>
              <div className="text-sm font-medium text-[#6B6563] mb-2 px-4 pt-4">Standard PA</div>
              <ReactCompareSlider
                itemOne={<img src={paPositiveSrc} alt="Standard PA schematic - positive" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />}
                itemTwo={<img src={paNegativeSrc} alt="Standard PA schematic - negative" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />}
                position={50}
                className="w-full aspect-[4/5] bg-[#FBF4F3] border-0 mx-4 mb-4 rounded-xl"
              />
            </div>

            {/* Inverted Contrast compare */}
            <div>
              <div className="text-sm font-medium text-[#6B6563] mb-2 px-4 pt-4">Inverted Contrast</div>
              <ReactCompareSlider
                itemOne={<img src={invPositiveSrc} alt="Inverted Contrast schematic - positive" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />}
                itemTwo={<img src={invNegativeSrc} alt="Inverted Contrast schematic - negative" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />}
                position={50}
                className="w-full aspect-[4/5] bg-[#141414] border-0 mx-4 mb-4 rounded-xl"
              />
            </div>
          </div>
          <div className="px-4 pb-4 border-t border-[#EBE3E1] flex items-center justify-between text-sm text-[#6B6563]">
            <span>Positive (reference)</span>
            <span>Negative (reference)</span>
          </div>
        </CardContent>
      </Card>

      {/* Presence score bar + threshold */}
      <Card className="card-surface rounded-2xl border border-[#EBE3E1]">
        <CardContent className="pt-6">
          {/* Show score for a positive case */}
          <PresenceScoreBar
            score={0.892}
            threshold={activePolicyResult.threshold}
            finding={finding}
            policy={FROZEN.policies.find(p => p.id === policy)?.label || policy}
          />
        </CardContent>
      </Card>

      {/* 3-Policy reference annotation table */}
      <PolicyAnnotationTable finding={finding} policyResults={policyResults} />
    </div>
  )
}