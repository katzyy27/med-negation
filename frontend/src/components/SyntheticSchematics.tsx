"use client"

import * as React from "react"
import { standardPASVG, invertedContrastSVG } from "@/data/syntheticSamples"

interface SyntheticSchematicsProps {
  finding: 'Pleural Effusion' | 'Cardiomegaly' | 'Edema'
  label: 'Positive' | 'Negative'
}

function SchematicPanel({ title, svg, finding, label, inverted }: {
  title: string
  svg: string
  finding: string
  label: 'Positive' | 'Negative'
  inverted: boolean
}) {
  const [showIndicators, setShowIndicators] = React.useState(true)

  // Create enhanced SVG with indicators
  const enhancedSVG = React.useMemo(() => {
    const parser = new DOMParser()
    const doc = parser.parseFromString(svg, "image/svg+xml")

    if (label === 'Positive' && showIndicators) {
      if (finding === 'Pleural Effusion') {
        const ids = inverted ? ['pe-left-inv', 'pe-right-inv'] : ['pe-left', 'pe-right']
        ids.forEach(id => {
          const el = doc.getElementById(id)
          if (el) el.setAttribute('opacity', '1')
        })
      } else if (finding === 'Cardiomegaly') {
        const ids = inverted ? ['cm-indicator-inv'] : ['cm-indicator']
        ids.forEach(id => {
          const el = doc.getElementById(id)
          if (el) el.setAttribute('opacity', '1')
        })
      } else if (finding === 'Edema') {
        const ids = inverted ? ['edema-indicators-inv'] : ['edema-indicators']
        ids.forEach(id => {
          const el = doc.getElementById(id)
          if (el) el.setAttribute('opacity', '1')
        })
      }
    }

    return new XMLSerializer().serializeToString(doc)
  }, [svg, finding, label, inverted, showIndicators])

  return (
    <div className="flex flex-col items-center gap-2">
      <h4 className="font-medium text-[#141414] text-sm">{title}</h4>
      <div className="relative w-full max-w-xs aspect-[4/5] card-surface rounded-xl border border-[#EBE3E1] overflow-hidden">
        <div className="absolute inset-0" dangerouslySetInnerHTML={{ __html: enhancedSVG }} />
        <div className="absolute top-2 left-2 z-10">
          <span className={`px-2 py-1 text-xs font-medium rounded bg-white/90 backdrop-blur-sm border ${
            label === 'Positive'
              ? 'text-rose-700 bg-rose-50 border-rose-200'
              : 'text-emerald-700 bg-emerald-50 border-emerald-200'
          }`}>
            {label}
          </span>
        </div>
      </div>
      <label className="flex items-center gap-1.5 text-xs text-[#6B6563] cursor-pointer">
        <input
          type="checkbox"
          checked={showIndicators}
          onChange={(e) => setShowIndicators(e.target.checked)}
          className="h-3.5 w-3.5 rounded border-[#D9CED6] text-rose-600 focus:ring-rose-600"
        />
        Show finding indicators
      </label>
    </div>
  )
}

export function SyntheticSchematics({ finding, label }: SyntheticSchematicsProps) {
  return (
    <div className="grid gap-6 md:grid-cols-2">
      <SchematicPanel
        title="Standard PA"
        svg={standardPASVG}
        finding={finding}
        label={label}
        inverted={false}
      />
      <SchematicPanel
        title="Inverted Contrast"
        svg={invertedContrastSVG}
        finding={finding}
        label={label}
        inverted={true}
      />
    </div>
  )
}