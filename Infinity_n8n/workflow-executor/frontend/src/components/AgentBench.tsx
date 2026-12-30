/**
 * The test bench: one agent, in isolation.
 *
 * The pin is the part that earns its keep. Testing a downstream agent normally
 * means running everything upstream of it first; pinning an output lets you keep
 * a real result and paste it straight into the next agent's input, so you can
 * work on the fifth block of a workflow without running the first four.
 */

import { useCallback, useEffect, useMemo, useState } from 'react'
import { api } from '../api'
import type { AgentSpec, AgentSummary, InvokeResult } from '../types'
import { SchemaForm } from './SchemaForm'

interface Pin {
  agent: string
  at: number
  output: unknown
}

export function AgentBench() {
  const [agents, setAgents] = useState<AgentSummary[]>([])
  const [filter, setFilter] = useState('')
  const [selected, setSelected] = useState<string | null>(null)
  const [spec, setSpec] = useState<AgentSpec | null>(null)

  const [config, setConfig] = useState<Record<string, unknown>>({})
  const [inputs, setInputs] = useState<Record<string, unknown>>({})
  const [result, setResult] = useState<InvokeResult | null>(null)
  const [running, setRunning] = useState(false)
  const [problem, setProblem] = useState<string | null>(null)
  const [pins, setPins] = useState<Pin[]>([])

  useEffect(() => {
    api.agents().then(setAgents).catch(() => setProblem('cannot reach the executor'))
  }, [])

  useEffect(() => {
    if (!selected) return
    setSpec(null)
    setResult(null)
    setConfig({})
    setInputs({})
    api.agent(selected).then(setSpec).catch(() => setProblem(`cannot load ${selected}`))
  }, [selected])

  const visible = useMemo(() => {
    const needle = filter.trim().toLowerCase()
    if (!needle) return agents
    return agents.filter(
      (agent) =>
        agent.name.includes(needle) ||
        agent.description.toLowerCase().includes(needle) ||
        agent.tags.some((tag) => tag.includes(needle)),
    )
  }, [agents, filter])

  const run = useCallback(async () => {
    if (!selected) return
    setRunning(true)
    setProblem(null)
    try {
      setResult(await api.invoke(selected, config, inputs))
    } catch (exc) {
      setProblem(exc instanceof Error ? exc.message : String(exc))
      setResult(null)
    } finally {
      setRunning(false)
    }
  }, [selected, config, inputs])

  return (
    <div className="bench">
      <aside className="agent-list">
        <input
          className="filter"
          placeholder="filter agents"
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
        />
        {visible.map((agent) => (
          <button
            key={agent.name}
            className={`agent-row ${selected === agent.name ? 'is-selected' : ''}`}
            onClick={() => setSelected(agent.name)}
          >
            <span className="agent-name">{agent.name}</span>
            <span className="agent-tags">{agent.tags.join(' · ')}</span>
          </button>
        ))}
        {!visible.length && <p className="muted pad">no agents match</p>}
      </aside>

      <div className="bench-main">
        {!spec ? (
          <div className="empty">
            <p>Pick an agent to test it on its own.</p>
            <p className="muted">
              No workflow needed — give it an input, run it, and inspect what comes back.
            </p>
          </div>
        ) : (
          <>
            <header className="bench-header">
              <div>
                <h2>
                  {spec.name} <span className="muted">v{spec.version}</span>
                </h2>
                <p className="description">{spec.description}</p>
              </div>
              <button className="primary" disabled={running} onClick={run}>
                {running ? 'running...' : 'run'}
              </button>
            </header>

            <div className="bench-columns">
              <section>
                <h3>Config</h3>
                <SchemaForm
                  schema={spec.config_schema}
                  value={config}
                  onChange={setConfig}
                  emptyNote="this agent takes no config"
                />

                <h3>Input</h3>
                <SchemaForm
                  schema={spec.input_schema}
                  value={inputs}
                  onChange={setInputs}
                  emptyNote="this agent takes no input"
                />

                {pins.length > 0 && (
                  <>
                    <h3>Pinned outputs</h3>
                    <p className="muted small">
                      Real results from earlier runs, so you can feed one agent's output
                      into the next without running the whole workflow.
                    </p>
                    {pins.map((pin) => (
                      <div className="pin" key={pin.at}>
                        <span className="pin-agent">{pin.agent}</span>
                        <button
                          className="ghost small"
                          onClick={() =>
                            navigator.clipboard.writeText(JSON.stringify(pin.output, null, 2))
                          }
                        >
                          copy
                        </button>
                        <button
                          className="ghost small"
                          onClick={() => setPins((all) => all.filter((p) => p.at !== pin.at))}
                        >
                          remove
                        </button>
                        <pre className="json small">{JSON.stringify(pin.output, null, 2)}</pre>
                      </div>
                    ))}
                  </>
                )}
              </section>

              <section>
                <h3>Result</h3>
                {problem && <div className="banner error">{problem}</div>}

                {result ? (
                  <>
                    <div className={`result-status ${result.ok ? 'ok' : 'failed'}`}>
                      {result.ok ? 'succeeded' : `${result.error_type}: ${result.error}`}
                    </div>

                    {result.ok && (
                      <>
                        <div className="result-actions">
                          <button
                            className="ghost small"
                            onClick={() =>
                              setPins((all) => [
                                { agent: spec.name, at: Date.now(), output: result.output },
                                ...all,
                              ])
                            }
                          >
                            pin this output
                          </button>
                          <button
                            className="ghost small"
                            onClick={() =>
                              navigator.clipboard.writeText(
                                JSON.stringify(result.output, null, 2),
                              )
                            }
                          >
                            copy
                          </button>
                        </div>
                        <pre className="json">{JSON.stringify(result.output, null, 2)}</pre>
                      </>
                    )}

                    {result.logs.length > 0 && (
                      <>
                        <h3>What it reported</h3>
                        <ul className="logs">
                          {result.logs.map((log, index) => (
                            <li key={index} className={log.level}>
                              {log.kind === 'progress'
                                ? `${log.done}/${log.total ?? '?'}`
                                : log.message}
                            </li>
                          ))}
                        </ul>
                      </>
                    )}
                  </>
                ) : (
                  <p className="muted">nothing run yet</p>
                )}

                <h3>Declared output</h3>
                <pre className="json small">
                  {JSON.stringify(spec.output_schema.properties ?? {}, null, 2)}
                </pre>
              </section>
            </div>
          </>
        )}
      </div>
    </div>
  )
}
