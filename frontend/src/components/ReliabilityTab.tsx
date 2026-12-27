"use client"

import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
  Area,
} from "recharts"
import { Card, CardContent } from "@/components/ui/card"
import { HoverCard, HoverCardTrigger, HoverCardContent } from "@/components/ui/hover-card"
import { FROZEN, type Finding } from "@/lib/constants"
import { chexpertRiskYieldSweep } from "@/data/frozenMetrics"
import { AlertTriangle, Info } from "lucide-react"

type PolicyFilter = 'strict' | 'blankAsNegative'

interface ReliabilityTabProps {
  policy: PolicyFilter
  onPolicyChange: (policy: PolicyFilter) => void
}

function RiskYieldCurve({ finding }: { finding: Finding }) {
  const sweep = chexpertRiskYieldSweep[finding]
  const targetAlpha = FROZEN.alpha
  const targetPoint = sweep.find(p => p.alpha === targetAlpha)

  // Custom tooltip
  const CustomTooltip = ({ active, payload, label }: any) => {
    if (active && payload && payload.length) {
      return (
        <div className="recharts-tooltip-wrapper p-3">
          <p className="font-mono text-xs text-[#6B6563] mb-1">α = {parseFloat(label).toFixed(2)}</p>
          {payload.map((entry: any, index: number) => (
            <p key={index} className="text-xs" style={{ color: entry.color }}>
              <span className="font-medium">{entry.name}: </span>
              {entry.name === 'Yield'
                ? `${(entry.value * 100).toFixed(1)}%`
                : `${(entry.value * 100).toFixed(2)}%`}
            </p>
          ))}
        </div>
      )
    }
    return null
  }

  return (
    <Card className="card-surface rounded-2xl border border-[#EBE3E1]">
      <CardContent className="pt-6">
        <div className="flex items-center justify-between mb-4">
          <h4 className="font-semibold text-[#141414]">{finding} — CheXpert Calibration Risk–Yield Curve</h4>
          <HoverCard>
            <HoverCardTrigger asChild>
              <button className="text-[#6B6563] hover:text-[#141414] p-1" aria-label="About this chart">
                <Info className="h-4 w-4" />
              </button>
            </HoverCardTrigger>
            <HoverCardContent align="end" className="w-72 card-surface shadow-soft">
              <p className="text-sm text-[#6B6563]">
                Blank-as-negative (exploratory post-hoc) sweep across α ∈ [0.02, 0.20].
                Dashed line at α = 0.10. Calibration N = 9,680; held-out test N = 9,681.
                Not pre-specified — interpret with caution.
              </p>
            </HoverCardContent>
          </HoverCard>
        </div>

        <div className="h-[300px]">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={sweep} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#EBE3E1" vertical={false} />
              <XAxis
                dataKey="alpha"
                tickFormatter={(v) => v.toFixed(2)}
                stroke="#D9CED6"
                fontSize={12}
                fontFamily="'JetBrains Mono', monospace"
                tick={{ fill: '#6B6563' }}
                axisLine={{ stroke: '#EBE3E1' }}
              />
              <YAxis
                orientation="left"
                stroke="#D9CED6"
                fontSize={12}
                fontFamily="'JetBrains Mono', monospace"
                tick={{ fill: '#6B6563' }}
                axisLine={{ stroke: '#EBE3E1' }}
                tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
                domain={[0, 'dataMax + 0.05']}
              />
              <YAxis
                yAxisId="yield"
                orientation="right"
                stroke="#D9CED6"
                fontSize={12}
                fontFamily="'JetBrains Mono', monospace"
                tick={{ fill: '#6B6563' }}
                axisLine={{ stroke: '#EBE3E1' }}
                tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
                domain={[0, 1]}
              />
              <Tooltip content={<CustomTooltip />} />
              <Legend
                wrapperStyle={{ paddingTop: 20 }}
                formatter={(value) => (
                  <span style={{ fontFamily: "'Plus Jakarta Sans', sans-serif", fontSize: 12, color: '#6B6563' }}>{value}</span>
                )}
              />
              {/* Target alpha reference line */}
              <XAxis
                dataKey="alpha"
                type="number"
                domain={[targetAlpha, targetAlpha]}
                hide={true}
              />
              <Area
                type="monotone"
                dataKey="risk"
                name="Risk (empirical)"
                stroke="#BE123C"
                strokeWidth={2}
                fill="#BE123C"
                fillOpacity={0.1}
                dot={{ r: 4, strokeWidth: 2, stroke: '#BE123C', fill: '#FFFFFF' }}
                activeDot={{ r: 6, strokeWidth: 2, stroke: '#BE123C', fill: '#FFFFFF' }}
              />
              <Line
                type="monotone"
                dataKey="u90"
                name="U90 (Clopper-Pearson)"
                stroke="#B45309"
                strokeWidth={2}
                strokeDasharray="5 5"
                dot={{ r: 4, strokeWidth: 2, stroke: '#B45309', fill: '#FFFFFF' }}
                activeDot={{ r: 6, strokeWidth: 2, stroke: '#B45309', fill: '#FFFFFF' }}
              />
              <Line
                yAxisId="yield"
                type="monotone"
                dataKey="yield"
                name="Yield"
                stroke="#047857"
                strokeWidth={2}
                dot={{ r: 4, strokeWidth: 2, stroke: '#047857', fill: '#FFFFFF' }}
                activeDot={{ r: 6, strokeWidth: 2, stroke: '#047857', fill: '#FFFFFF' }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* Legend / key metrics at alpha=0.10 */}
        {targetPoint && (
          <div className="mt-4 grid grid-cols-3 gap-4 text-sm">
            <div className="text-center p-3 rounded-xl bg-rose-50/50 border border-rose-100">
              <div className="font-mono font-semibold text-rose-700">{(targetPoint.risk * 100).toFixed(2)}%</div>
              <div className="text-[#6B6563]">Empirical Risk</div>
            </div>
            <div className="text-center p-3 rounded-xl bg-amber-50/50 border border-amber-100">
              <div className="font-mono font-semibold text-amber-700">{(targetPoint.u90 * 100).toFixed(2)}%</div>
              <div className="text-[#6B6563]">U90 Bound</div>
            </div>
            <div className="text-center p-3 rounded-xl bg-emerald-50/50 border border-emerald-100">
              <div className="font-mono font-semibold text-emerald-700">{(targetPoint.yield * 100).toFixed(1)}%</div>
              <div className="text-[#6B6563]">Yield</div>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  )
}

function MimicNotice() {
  return (
    <Card className="card-surface rounded-2xl border border-amber-200 bg-amber-50/50">
      <CardContent className="pt-6">
        <div className="flex items-start gap-3">
          <AlertTriangle className="h-5 w-5 text-amber-600 flex-shrink-0 mt-0.5" />
          <div>
            <h4 className="font-semibold text-amber-900">MIMIC-CXR Protocol v0.4 — Not evaluated</h4>
            <p className="text-sm text-amber-800 mt-1">
              No MIMIC-CXR external transfer evaluation has been executed. PhysioNet dataset access
              is blocked per project governance (CLAUDE.md). Cohort sizes shown are design-time
              specifications only (Primary N = 2,543, Secondary N = 289).
            </p>
            <p className="text-xs text-amber-700 mt-2">
              When authorized, frozen CheXpert blank-as-negative thresholds would be applied without
              recalibration, and Primary/Secondary cohorts would be reported separately (never pooled).
            </p>
          </div>
        </div>
      </CardContent>
    </Card>
  )
}

function CocoBenchmarkCards() {
  const { clipVsYolo, indoorToOutdoorShift } = FROZEN.cocoStageA

  return (
    <Card className="card-surface rounded-2xl border border-[#EBE3E1]">
      <CardContent className="pt-6">
        <h4 className="font-semibold text-[#141414] mb-4">Stage A COCO val2017 Benchmarks</h4>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {Object.entries(clipVsYolo).map(([object, recalls]) => (
            <div key={object} className="p-4 rounded-xl bg-[#FAF7F6] border border-[#EBE3E1]">
              <div className="font-medium text-[#141414] capitalize mb-2">{object}</div>
              <div className="flex items-center justify-between text-sm">
                <div className="text-center">
                  <div className="font-mono font-semibold text-rose-600">{(recalls.clip * 100).toFixed(1)}%</div>
                  <div className="text-[#6B6563]">CLIP</div>
                </div>
                <div className="text-center">
                  <div className="font-mono font-semibold text-emerald-600">{(recalls.yolo * 100).toFixed(1)}%</div>
                  <div className="text-[#6B6563]">YOLO11n</div>
                </div>
              </div>
            </div>
          ))}
        </div>
        <p className="text-xs text-[#A8A09D] mt-3">
          Test recall comparison. Directional indoor-to-outdoor shift: {indoorToOutdoorShift}.
        </p>
      </CardContent>
    </Card>
  )
}

export function ReliabilityTab({ policy, onPolicyChange }: ReliabilityTabProps) {
  const findings = FROZEN.chexpert.findings

  return (
    <div className="mx-auto max-w-[1200px] px-4 py-6 space-y-6 relative" style={{ zIndex: 1 }}>
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-semibold text-[#141414]">Reliability</h2>
          <p className="text-sm text-[#6B6563]">
            Interactive risk–yield curves from frozen CheXpert calibration evaluation.
          </p>
        </div>
        <div className="flex items-center gap-4">
          {/* Policy filter */}
          <div className="flex items-center gap-2">
            <label className="text-sm text-[#6B6563]">Policy:</label>
            <select
              value={policy}
              onChange={(e) => onPolicyChange(e.target.value as PolicyFilter)}
              className="px-3 py-1.5 text-sm border border-[#EBE3E1] rounded-xl bg-white focus:border-[#D9F950] focus:ring-2 focus:ring-[#D9F950]/20 outline-none text-[#141414] bg-white appearance-none cursor-pointer"
            >
              <option value="strict">Strict (Primary)</option>
              <option value="blankAsNegative">Blank-as-negative (Exploratory)</option>
            </select>
          </div>
        </div>
      </div>

      {/* Strict policy - show abstention */}
      {policy === 'strict' && (
        <Card className="card-surface rounded-2xl border border-[#EBE3E1] bg-[#FAF7F6]/50">
          <CardContent className="pt-6">
            <div className="flex items-start gap-3">
              <svg className="h-5 w-5 text-[#A8A09D] flex-shrink-0 mt-0.5" viewBox="0 0 20 20" fill="currentColor">
                <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clipRule="evenodd" />
              </svg>
              <div>
                <p className="font-medium text-[#141414]">Strict (Primary) — Abstained</p>
                <p className="text-sm text-[#6B6563] mt-1">
                  No threshold met the guarantee at α = δ = 0.10 with N = 9,680 calibration patients
                  for any of the three findings (Pleural Effusion, Cardiomegaly, Edema).
                  Select <span className="font-medium">Blank-as-negative (Exploratory)</span> to view
                  post-hoc calibrated curves.
                </p>
              </div>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Blank-as-negative policy - show charts */}
      {policy === 'blankAsNegative' && (
        <>
          {/* CheXpert Risk-Yield Curves */}
          <div className="space-y-6">
            <h3 className="font-semibold text-[#141414]">CheXpert Calibration (Blank-as-negative, exploratory post-hoc)</h3>
            <div className="grid gap-6 lg:grid-cols-3">
              {findings.map(finding => (
                <RiskYieldCurve key={finding} finding={finding} />
              ))}
            </div>
          </div>

          {/* MIMIC notice */}
          <div className="pt-6 border-t border-[#EBE3E1]">
            <MimicNotice />
          </div>

          {/* COCO Benchmarks */}
          <div className="pt-6 border-t border-[#EBE3E1]">
            <CocoBenchmarkCards />
          </div>
        </>
      )}
    </div>
  )
}