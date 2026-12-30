/**
 * The executor UI: two tabs, matching the two things you do with an executor.
 *
 * Agents is a test bench for one agent at a time. Runs is an inspector for a
 * whole workflow. Neither uses a socket -- the run state already carries
 * everything worth showing, so this polls and diffs.
 */

import { useEffect, useState } from 'react'
import { api } from './api'
import { AgentBench } from './components/AgentBench'
import { RunInspector } from './components/RunInspector'

type Tab = 'agents' | 'runs'

export default function App() {
  const [tab, setTab] = useState<Tab>('agents')
  const [health, setHealth] = useState<Record<string, unknown> | null>(null)

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null))
  }, [])

  const llm = health?.llm as { model?: string; concurrency?: number } | undefined

  return (
    <div className="app">
      <header className="topbar">
        <h1>Workflow Executor</h1>
        <nav className="tabs">
          <button
            className={tab === 'agents' ? 'is-active' : ''}
            onClick={() => setTab('agents')}
          >
            Agents
          </button>
          <button className={tab === 'runs' ? 'is-active' : ''} onClick={() => setTab('runs')}>
            Runs
          </button>
        </nav>
        <div className="status">
          <span className={`dot ${health ? 'ok' : 'off'}`} />
          {health ? (
            <>
              <span className="muted">{String(health.agents)} agents</span>
              {llm?.model && <span className="muted">{llm.model}</span>}
              {/* Surfaced because a graph arriving from elsewhere can contain
                  arbitrary Python, and whether that will run is worth knowing
                  at a glance rather than discovering. */}
              {health.python_code_enabled === false && (
                <span className="pill">python_code off</span>
              )}
            </>
          ) : (
            <span className="muted">cannot reach the executor</span>
          )}
        </div>
      </header>

      <main className="body">{tab === 'agents' ? <AgentBench /> : <RunInspector />}</main>
    </div>
  )
}
