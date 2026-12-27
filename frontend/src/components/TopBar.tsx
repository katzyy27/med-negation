"use client"

import * as React from "react"
import { motion, AnimatePresence } from "motion/react"
import { Command, CommandInput, CommandList, CommandGroup, CommandItem, CommandSeparator } from "@/components/ui/command"
import * as DialogPrimitive from "@radix-ui/react-dialog"
import { DialogContent, DialogHeader, DialogTitle, DialogDescription } from "@/components/ui/dialog"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import { Search } from "lucide-react"
import { FROZEN, type PolicyId } from "@/lib/constants"

const Dialog = DialogPrimitive.Root

type TabId = 'compare' | 'imageDetail' | 'reliability' | 'about'

const TABS: { id: TabId; label: string }[] = [
  { id: 'compare', label: 'Compare' },
  { id: 'imageDetail', label: 'Image detail' },
  { id: 'reliability', label: 'Reliability' },
  { id: 'about', label: 'About the study' },
]

const EXAMPLE_QUERIES = [
  'Chest radiographs without pleural effusion',
  'Chest radiographs without cardiomegaly',
  'Chest radiographs without edema',
  'Chest radiographs without pneumonia',
]

const POLICY_ACTIONS = FROZEN.policies.map(p => ({
  id: p.id,
  label: p.label,
  description: p.description,
}))

export function TopBar({
  activeTab,
  onTabChange,
  query,
  onQueryChange,
  policy,
  onPolicyChange,
}: {
  activeTab: TabId
  onTabChange: (tab: TabId) => void
  query: string
  onQueryChange: (query: string) => void
  policy: PolicyId
  onPolicyChange: (policy: PolicyId) => void
}) {
  const [cmdOpen, setCmdOpen] = React.useState(false)
  const [disclaimerOpen, setDisclaimerOpen] = React.useState(false)

  // Handle Cmd+K
  React.useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault()
        setCmdOpen(true)
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [])

  const handleCommandSelect = (action: { type: 'tab' | 'query' | 'policy'; value: string }) => {
    switch (action.type) {
      case 'tab':
        onTabChange(action.value as TabId)
        break
      case 'query':
        onQueryChange(action.value)
        break
      case 'policy':
        onPolicyChange(action.value as PolicyId)
        break
    }
    setCmdOpen(false)
  }

  return (
    <>
      {/* Watermark - subtle rose-pink anatomical ribcage */}
      <svg className="watermark" viewBox="0 0 200 400" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        {/* Rib cage left */}
        <path d="M20 50 Q5 100 20 150 Q3 200 20 250 Q5 300 20 350" fill="none" stroke="#9F3A38" stroke-width="1.2" opacity="0.6"/>
        {/* Rib cage right */}
        <path d="M180 50 Q195 100 180 150 Q197 200 180 250 Q195 300 180 350" fill="none" stroke="#9F3A38" stroke-width="1.2" opacity="0.6"/>
        {/* Clavicles */}
        <path d="M40 60 Q100 45 160 60" fill="none" stroke="#9F3A38" stroke-width="1.5" opacity="0.5"/>
        {/* Heart shadow */}
        <path d="M80 120 Q60 150 70 220 Q80 260 110 240 Q140 220 130 150 Q120 120 80 120" fill="none" stroke="#9F3A38" stroke-width="1" opacity="0.3"/>
        {/* Diaphragm */}
        <path d="M20 320 Q50 300 100 305 Q150 300 180 320" fill="none" stroke="#9F3A38" stroke-width="1.2" opacity="0.5"/>
      </svg>

      <header className="sticky top-0 z-40 h-14 bg-[#FAF7F6]/90 backdrop-blur-md border-b border-[#EBE3E1]">
        <div className="relative mx-auto max-w-[1200px] h-full flex items-center gap-4 px-4">
          {/* Brand mark - split wordmark */}
          <div className="flex items-center gap-1.5 flex-shrink-0" style={{ zIndex: 1 }}>
            <span className="text-base font-semibold text-[#141414] tracking-wider">MEDI</span>
            <span className="px-2 py-0.5 text-[10px] font-semibold text-[#141414] rounded bg-[#D9F950]">v0.4</span>
            <span className="text-base font-semibold text-[#141414] tracking-wider">NEGATION</span>
          </div>

          {/* Tabs with motion underline */}
          <nav className="flex-1 flex items-center justify-center gap-0.5 relative" role="tablist" aria-label="Main navigation" style={{ zIndex: 1 }}>
            <AnimatePresence mode="wait">
              {TABS.map((tab) => (
                <motion.button
                  key={tab.id}
                  onClick={() => onTabChange(tab.id)}
                  className={cn(
                    "relative px-4 py-2 text-sm font-medium transition-colors whitespace-nowrap",
                    "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D9F950]",
                    activeTab === tab.id
                      ? "text-[#141414]"
                      : "text-[#6B6563] hover:text-[#141414]"
                  )}
                  role="tab"
                  aria-selected={activeTab === tab.id}
                  aria-controls={`panel-${tab.id}`}
                  layoutId="active-tab"
                  style={{ position: 'relative', zIndex: activeTab === tab.id ? 2 : 1 }}
                >
                  {tab.label}
                  {activeTab === tab.id && (
                    <motion.div
                      layoutId="active-tab"
                      className="tab-underline"
                      transition={{ type: "spring", stiffness: 500, damping: 30 }}
                    />
                  )}
                </motion.button>
              ))}
            </AnimatePresence>
          </nav>

          {/* Right side: ⌘K command palette button + Research use only pill */}
          <div className="flex items-center gap-3 flex-shrink-0" style={{ zIndex: 1 }}>
            {/* ⌘K Command palette trigger */}
            <Button
              variant="ghost"
              size="sm"
              className="btn-ghost-subtle"
              onClick={() => setCmdOpen(true)}
              aria-label="Command palette (⌘K)"
            >
              <span className="keycap">⌘K</span>
            </Button>

            {cmdOpen && (
              <div className="fixed inset-0 z-40" onClick={() => setCmdOpen(false)}>
                <div className="absolute right-4 top-14 z-50 w-[360px] card-surface shadow-soft"
                     onClick={(e) => e.stopPropagation()}>
                  <Command>
                    <CommandInput
                      placeholder="Search… (⌘K)"
                      value={query}
                      onValueChange={onQueryChange}
                      className="w-full pl-10 pr-4 h-9 text-sm border-b border-[#EBE3E1] rounded-t-xl bg-white focus:border-[#D9F950] focus:ring-2 focus:ring-[#D9F950]/20 outline-none"
                    />
                    <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-[#A8A09D]" />
                    <CommandList>
                      <CommandGroup heading="Tabs">
                        {TABS.map((tab) => (
                          <CommandItem
                            key={tab.id}
                            onSelect={() => handleCommandSelect({ type: 'tab', value: tab.id })}
                          >
                            {tab.label}
                          </CommandItem>
                        ))}
                      </CommandGroup>
                      <CommandSeparator />
                      <CommandGroup heading="Example queries">
                        {EXAMPLE_QUERIES.map((q) => (
                          <CommandItem
                            key={q}
                            onSelect={() => handleCommandSelect({ type: 'query', value: q })}
                            className={cn(query === q && "bg-[#D9F950]/10")}
                          >
                            {q}
                          </CommandItem>
                        ))}
                      </CommandGroup>
                      <CommandSeparator />
                      <CommandGroup heading="Policies">
                        {POLICY_ACTIONS.map((p) => (
                          <CommandItem
                            key={p.id}
                            onSelect={() => handleCommandSelect({ type: 'policy', value: p.id })}
                            className={cn(policy === p.id && "bg-[#D9F950]/10")}
                          >
                            <div>
                              <div className="font-medium">{p.label}</div>
                              <div className="text-xs text-[#6B6563]">{p.description}</div>
                            </div>
                          </CommandItem>
                        ))}
                      </CommandGroup>
                    </CommandList>
                  </Command>
                </div>
              </div>
            )}

            {/* Research use only pill */}
            <Button
              variant="ghost"
              size="sm"
              className="pill-research whitespace-nowrap"
              onClick={() => setDisclaimerOpen(true)}
            >
              Research use only
            </Button>

            {/* Disclaimer Dialog */}
            <Dialog open={disclaimerOpen} onOpenChange={setDisclaimerOpen}>
              <DialogContent className="max-w-md card-surface">
                <DialogHeader>
                  <DialogTitle className="text-[#141414]">Research use only</DialogTitle>
                  <DialogDescription className="text-[#6B6563]">
                    This workbench demonstrates risk-controlled exclusion retrieval for research purposes.
                    It does not provide diagnostic output and must not be used for clinical decision-making.
                  </DialogDescription>
                </DialogHeader>
                <div className="space-y-3 text-sm text-[#6B6563]">
                  <p>No patient images are displayed. All radiographs shown are synthetic schematic diagrams.</p>
                  <p>All metrics are frozen aggregates from pre-specified evaluations (CheXpert held-out internal validation).</p>
                  <p>MIMIC-CXR Protocol v0.4 external transfer has NOT been evaluated (PhysioNet access blocked per CLAUDE.md).</p>
                  <p className="font-medium">Frozen backbone: BiomedCLIP (SHA-256 9f341de2…) + linear heads (SHA-256 97b980ba…)</p>
                </div>
              </DialogContent>
            </Dialog>
          </div>
        </div>
      </header>
    </>
  )
}