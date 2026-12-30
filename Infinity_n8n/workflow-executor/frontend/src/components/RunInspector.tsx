/**
 * Watching a whole workflow run.
 *
 * Paste a graph, validate it, run it, and watch the nodes change colour as the
 * poll loop returns updated state. Clicking a node shows what its bindings
 * actually evaluated to -- which is the thing you need when a workflow produced
 * the wrong answer and the graph looks fine.
 *
 * Once a run exists, a Report view sits beside the graph: summary, a timeline of
 * every step on one time axis, the final outputs, and downloads. A run started
 * here switches to it when it finishes.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Background,
  Controls,
  Handle,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { ApiError, api, useRunPolling } from '../api'
import type { Workflow } from '../graph'
import { layout } from '../layout'
import { RunReport } from './RunReport'
import type { NodeState, RunSummary, ValidationIssue } from '../types'
import { durationOf, isTerminal } from '../types'

interface RunNodeData extends Record<string, unknown> {
  title: string
  subtitle: string
  state?: NodeState
}

function RunBlock({ data, selected }: NodeProps) {
  const { title, subtitle, state } = data as RunNodeData
  const status = state?.status ?? 'pending'
  const progress = state?.progress

  return (
    <div className={`block run-${status} ${selected ? 'is-selected' : ''}`}>
      <Handle type="target" position={Position.Top} />
      <div className="block-title">{title}</div>
      <div className="block-subtitle">{subtitle}</div>
      <div className="block-status">
        <span className={`status-dot ${status}`} />
        {status}
        {progress && (
          <span className="muted">
            {' '}
            {progress.done}/{progress.total ?? '?'}
          </span>
        )}
        {state?.attempt ? <span className="muted"> retry {state.attempt}</span> : null}
      </div>
      <Handle type="source" position={Position.Bottom} />
    </div>
  )
}

function RunContainer({ data }: NodeProps) {
  const { title, subtitle, state } = data as RunNodeData
  return (
    <div className={`container run-${state?.status ?? 'pending'}`}>
      <Handle type="target" position={Position.Top} />
      <div className="container-header">
        <span className="container-title">{title}</span>
        <span className="container-subtitle">{subtitle}</span>
        {state?.progress && (
          <span className="container-subtitle">
            {state.progress.done}/{state.progress.total ?? '?'}
          </span>
        )}
      </div>
      <Handle type="source" position={Position.Bottom} />
    </div>
  )
}

const NODE_TYPES = { block: RunBlock, container: RunContainer }

export function RunInspector() {
  const [text, setText] = useState('')
  const [issues, setIssues] = useState<ValidationIssue[]>([])
  const [validated, setValidated] = useState<boolean | null>(null)
  const [problem, setProblem] = useState<string | null>(null)
  const [runId, setRunId] = useState<string | null>(null)
  const [history, setHistory] = useState<RunSummary[]>([])
  const [selected, setSelected] = useState<string | null>(null)

  const [nodes, setNodes] = useState<Node[]>([])
  const [edges, setEdges] = useState<Edge[]>([])

  const { run, cancel } = useRunPolling(runId)
  const [view, setView] = useState<'graph' | 'report'>('graph')
  const [runWorkflow, setRunWorkflow] = useState<Workflow | null>(null)
  // Set when this page starts a run, so the report opens once that run finishes.
  const openReportWhenDone = useRef(false)

  const parsed = useMemo(() => {
    if (!text.trim()) return null
    try {
      return JSON.parse(text)
    } catch {
      return null
    }
  }, [text])

  useEffect(() => {
    api.runs().then(setHistory).catch(() => undefined)
  }, [runId, run?.status])

  // The graph a run was started with never changes, so it is fetched once per run.
  useEffect(() => {
    setRunWorkflow(null)
    if (!runId) return
    let cancelled = false
    api
      .runWorkflow(runId)
      .then((workflow) => !cancelled && setRunWorkflow(workflow))
      .catch(() => undefined)
    return () => {
      cancelled = true
    }
  }, [runId])

  useEffect(() => {
    if (run && isTerminal(run.status) && openReportWhenDone.current) {
      openReportWhenDone.current = false
      setView('report')
    }
  }, [run])

  // The layout only depends on the graph, so it is not recomputed on every poll.
  useEffect(() => {
    if (!parsed) {
      setNodes([])
      setEdges([])
      return
    }
    let cancelled = false
    layout(parsed).then((result) => {
      if (cancelled) return
      setNodes(result.nodes)
      setEdges(result.edges)
    })
    return () => {
      cancelled = true
    }
  }, [parsed])

  // Statuses are merged into the existing nodes rather than triggering a
  // relayout, so nothing jumps around while the run progresses.
  const liveNodes = useMemo(
    () =>
      nodes.map((node) => ({
        ...node,
        data: { ...node.data, state: run?.nodes[node.id] },
      })),
    [nodes, run],
  )

  const validate = useCallback(async () => {
    if (!parsed) return setProblem('that is not valid JSON')
    setProblem(null)
    try {
      const report = await api.validate(parsed)
      setValidated(report.ok)
      setIssues([...report.errors, ...report.warnings])
    } catch (exc) {
      setProblem(exc instanceof Error ? exc.message : String(exc))
    }
  }, [parsed])

  const start = useCallback(async () => {
    if (!parsed) return setProblem('that is not valid JSON')
    setProblem(null)
    setIssues([])
    try {
      const { run_id } = await api.startRun(parsed)
      openReportWhenDone.current = true
      setRunId(run_id)
      setSelected(null)
      setView('graph')
    } catch (exc) {
      if (exc instanceof ApiError) {
        setIssues(exc.issues)
        setProblem(exc.message)
      } else {
        setProblem(String(exc))
      }
    }
  }, [parsed])

  const selectedState = selected && run ? run.nodes[selected] : null
  // An executor restarted since the run (or an older one) cannot say which graph
  // it ran; the pasted one stands in when it is the same workflow.
  const reportWorkflow =
    runWorkflow ?? (run && parsed && parsed.id === run.workflow_id ? (parsed as Workflow) : null)

  return (
    <div className="inspector-layout">
      <aside className="run-side">
        <h3>Workflow</h3>
        <textarea
          className="graph-input"
          rows={10}
          placeholder="paste a workflow JSON, or drop one in"
          value={text}
          onChange={(event) => {
            setText(event.target.value)
            setValidated(null)
          }}
          onDrop={async (event) => {
            event.preventDefault()
            const file = event.dataTransfer.files[0]
            if (file) setText(await file.text())
          }}
          onDragOver={(event) => event.preventDefault()}
        />
        <div className="row">
          <button className="ghost" onClick={validate} disabled={!parsed}>
            validate
          </button>
          <button className="primary" onClick={start} disabled={!parsed}>
            run
          </button>
          {run && !isTerminal(run.status) && (
            <button className="danger" onClick={cancel}>
              cancel
            </button>
          )}
        </div>

        {validated === true && issues.length === 0 && (
          <div className="banner ok">valid against this executor</div>
        )}
        {problem && <div className="banner error">{problem}</div>}
        {issues.map((issue, index) => (
          <div key={index} className={`banner ${issue.severity}`}>
            <strong>{issue.code}</strong>
            {issue.node_id ? ` at ${issue.node_id}` : ''}: {issue.message}
          </div>
        ))}

        {run && (
          <>
            <h3>This run</h3>
            <dl className="facts">
              <dt>status</dt>
              <dd className={`status-text ${run.status}`}>{run.status}</dd>
              <dt>id</dt>
              <dd>
                <code>{run.run_id}</code>
              </dd>
              <dt>revision</dt>
              <dd>{run.revision}</dd>
            </dl>
            {run.error && <div className="banner error">{run.error}</div>}
          </>
        )}

        {history.length > 0 && (
          <>
            <h3>Earlier runs</h3>
            <p className="muted small">Held in memory — gone when the executor restarts.</p>
            {history.slice(0, 12).map((row) => (
              <button
                key={row.run_id}
                className={`run-row ${row.run_id === runId ? 'is-selected' : ''}`}
                onClick={() => {
                  setRunId(row.run_id)
                  setSelected(null)
                  setView('report')
                }}
              >
                <span className={`status-dot ${row.status}`} />
                <span className="run-name">{row.workflow_name}</span>
                <span className="muted">
                  {row.duration_ms ? `${(row.duration_ms / 1000).toFixed(1)}s` : ''}
                </span>
              </button>
            ))}
          </>
        )}
      </aside>

      <div className="run-canvas">
        {run && (
          <div className="view-bar">
            <div className="switch" role="tablist" aria-label="run view">
              <button
                role="tab"
                aria-selected={view === 'graph'}
                className={view === 'graph' ? 'is-active' : ''}
                onClick={() => setView('graph')}
              >
                Graph
              </button>
              <button
                role="tab"
                aria-selected={view === 'report'}
                className={view === 'report' ? 'is-active' : ''}
                onClick={() => setView('report')}
              >
                Report
              </button>
            </div>
            <span className="muted small">
              <span className={`status-dot ${run.status}`} />
              {run.workflow_name} · {run.status}
            </span>
          </div>
        )}
        {run && view === 'report' ? (
          <div className="run-view report-scroll">
            <RunReport run={run} workflow={reportWorkflow} />
          </div>
        ) : (
          <div className="run-view">
            {liveNodes.length ? (
              <ReactFlow
                nodes={liveNodes}
                edges={edges}
                nodeTypes={NODE_TYPES}
                onNodeClick={(_, node) => setSelected(node.id)}
                onPaneClick={() => setSelected(null)}
                fitView
                minZoom={0.1}
                proOptions={{ hideAttribution: true }}
              >
                <Background gap={16} size={1} />
                <Controls showInteractive={false} />
              </ReactFlow>
            ) : (
              <div className="empty">
                <p>Paste a workflow to see it here.</p>
                <p className="muted">
                  The planner produces these — download the JSON there and drop it in.
                </p>
              </div>
            )}

            {selectedState && (
              <aside className="inspector">
                <header className="panel-header">
                  <span className="panel-title">{selectedState.node_id}</span>
                  <button className="ghost" onClick={() => setSelected(null)}>
                    ×
                  </button>
                </header>
                <div className="panel-body">
                  <dl className="facts">
                    <dt>status</dt>
                    <dd className={`status-text ${selectedState.status}`}>
                      {selectedState.status}
                    </dd>
                    {selectedState.agent && (
                      <>
                        <dt>agent</dt>
                        <dd>
                          <code>{selectedState.agent}</code>
                        </dd>
                      </>
                    )}
                    <dt>took</dt>
                    <dd>
                      {durationOf(selectedState)
                        ? `${durationOf(selectedState)!.toFixed(0)}ms`
                        : '—'}
                    </dd>
                    {selectedState.attempt > 0 && (
                      <>
                        <dt>retries</dt>
                        <dd>{selectedState.attempt}</dd>
                      </>
                    )}
                  </dl>

                  {selectedState.error && (
                    <div className="banner error">{selectedState.error}</div>
                  )}

                  {selectedState.resolved_inputs && (
                    <>
                      <h4>What its inputs evaluated to</h4>
                      <pre className="json small">
                        {JSON.stringify(selectedState.resolved_inputs, null, 2)}
                      </pre>
                    </>
                  )}

                  {selectedState.output !== null && selectedState.output !== undefined && (
                    <>
                      <h4>Output</h4>
                      <pre className="json small">
                        {JSON.stringify(selectedState.output, null, 2)}
                      </pre>
                    </>
                  )}

                  {selectedState.logs.length > 0 && (
                    <>
                      <h4>Log</h4>
                      <ul className="logs">
                        {selectedState.logs.map((line, index) => (
                          <li key={index} className={line.level}>
                            {line.message}
                          </li>
                        ))}
                      </ul>
                    </>
                  )}
                </div>
              </aside>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
