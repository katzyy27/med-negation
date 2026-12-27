"use client"

import * as React from "react"
import { motion, AnimatePresence } from "motion/react"
import { TopBar } from "@/components/TopBar"
import { CompareTab } from "@/components/CompareTab"
import { ImageDetailTab } from "@/components/ImageDetailTab"
import { ReliabilityTab } from "@/components/ReliabilityTab"
import { AboutTab } from "@/components/AboutTab"
import { type PolicyId } from "@/lib/constants"

type TabId = 'compare' | 'imageDetail' | 'reliability' | 'about'

export default function App() {
  const [activeTab, setActiveTab] = React.useState<TabId>('compare')
  const [query, setQuery] = React.useState('Chest radiographs without pleural effusion')
  const [policy, setPolicy] = React.useState<PolicyId>('strict')

  // Handle custom events from components
  React.useEffect(() => {
    const handleSetQuery = (e: CustomEvent<string>) => {
      setQuery(e.detail)
      // If we're not on compare tab, switch to it
      if (activeTab !== 'compare') {
        setActiveTab('compare')
      }
    }

    window.addEventListener('set-query', handleSetQuery as EventListener)
    return () => window.removeEventListener('set-query', handleSetQuery as EventListener)
  }, [activeTab])

  // Determine policy type for reliability tab
  const reliabilityPolicy = policy === 'strict' || policy === 'lenient' ? 'strict' : 'blankAsNegative'

  return (
    <div className="min-h-screen bg-[#FAF7F6]">
      <TopBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        query={query}
        onQueryChange={setQuery}
        policy={policy}
        onPolicyChange={setPolicy}
      />

      <main className="mx-auto max-w-[1200px] px-4 pb-12">
        <AnimatePresence mode="wait">
          {activeTab === 'compare' && (
            <motion.div
              key="compare"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.15 }}
            >
              <CompareTab query={query} policy={policy} onPolicyChange={setPolicy} />
            </motion.div>
          )}
          {activeTab === 'imageDetail' && (
            <motion.div
              key="imageDetail"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.15 }}
            >
              <ImageDetailTab query={query} policy={policy} />
            </motion.div>
          )}
          {activeTab === 'reliability' && (
            <motion.div
              key="reliability"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.15 }}
            >
              <ReliabilityTab policy={reliabilityPolicy} onPolicyChange={(p) => {
                if (p === 'strict') setPolicy('strict')
                else setPolicy('blankAsNegative')
              }} />
            </motion.div>
          )}
          {activeTab === 'about' && (
            <motion.div
              key="about"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.15 }}
            >
              <AboutTab />
            </motion.div>
          )}
        </AnimatePresence>
      </main>

      {/* Footer */}
      <footer className="border-t border-[#EBE3E1] bg-white">
        <div className="mx-auto max-w-[1200px] px-4 py-3">
          <p className="text-xs text-[#A8A09D] text-center">
            v0.4 · Frozen BiomedCLIP + linear heads + Clopper-Pearson LTT · No patient images displayed
          </p>
        </div>
      </footer>
    </div>
  )
}