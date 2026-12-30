/**
 * The planner UI.
 *
 * Left: what the model is doing -- reasoning, research, the plan in prose.
 * Right: what it produced -- the graph, and the JSON you hand to the executor.
 *
 * The two services are decoupled, so there is no Run button here. Downloading
 * the JSON and opening it in the executor is the handoff, and that round trip
 * through a file is the proof the projects share only the contract.
 *
 * Once a workflow is on the canvas it can be edited by hand (useEditor.ts):
 * a block's inputs, label and config in the inspector, a block added from the
 * catalogue or imagined, deleted or moved. Each edit is checked by the planner;
 * the JSON, copy and download follow the edited workflow, and a revise starts
 * from it.
 */

import { useCallback, useEffect, useMemo, useState } from 'react'
import { loadAgents } from './agents'
import { AddBlockDialog, type NewBlock } from './components/AddBlockDialog'
import { ClarificationModal } from './components/ClarificationModal'
import { GraphCanvas } from './components/GraphCanvas'
import { NodeInspector } from './components/NodeInspector'
import { SearchFeed } from './components/SearchFeed'
import { ThinkingPanel } from './components/ThinkingPanel'
import {
  addImagined,
  deleteBlock,
  deleteEffects,
  insertNode,
  moveBlock,
  newAgentNode,
  replaceNode,
  siblingsInOrder,
  type Placement,
} from './editing'
import { usePlanner } from './usePlanner'
import { useEditor } from './useEditor'
import type { AgentInfo, Phase, ValidationIssue, Workflow, WorkflowNode } from './types'

/** A failed run sends no "done", so its last phase would otherwise stay up. */
function PhaseLabel({ phase, failed }: { phase: Phase | null; failed: boolean }) {
  if (!phase) return null
  if (failed) return <span className="phase failed">✕ failed</span>
  return <span className={`phase ${phase}`}>{phase}</span>
}

/** Imagined blocks get their own neutral note: nothing is wrong, a piece is missing. */
function ImaginedNote({ ids }: { ids: string[] }) {
  if (ids.length === 0) return null
  const one = ids.length === 1
  return (
    <div className="banner imagined">
      <strong>
        ✦ {ids.length} imagined block{one ? '' : 's'}
      </strong>{' '}
      (grey, hatched): no real agent does {one ? 'this step' : 'these steps'} yet. The planner
      checks the blocks around {one ? 'it' : 'them'}, but the executor will refuse to run the
      workflow until each one is built or replaced.
      <p>{ids.join(', ')}</p>
    </div>
  )
}

const EXAMPLES = [
  'Fetch a web page and summarise it in three bullet points',
  'Search for the top competitors in a market, read each result, and write a brief',
  'Call an API, and if it returns more than ten items, summarise each of them',
]

/** Where a new block goes by default: after the selected block, else after the last one. */
function defaultPlacement(workflow: Workflow, selectedId: string | null): Placement {
  const selected = workflow.nodes.find((node) => node.id === selectedId)
  if (selected) return { after: selected.id, parent: selected.parent ?? null }
  const top = siblingsInOrder(workflow, null)
  return { after: top[top.length - 1] ?? null, parent: null }
}

/** The check's state, in a few words, beside "edited by hand". */
function CheckChip({ checking, errors, parsed }: { checking: boolean; errors: number; parsed: boolean }) {
  if (checking) return <span className="check-chip">checking…</span>
  if (!parsed) return <span className="check-chip bad">✕ cannot be read</span>
  if (errors) return <span className="check-chip bad">✕ {errors} problem{errors === 1 ? '' : 's'}</span>
  return <span className="check-chip good">✓ checks out</span>
}

export default function App() {
  const planner = usePlanner()
  const editor = useEditor(planner.workflow)
  const workflow = editor.current
  const [goal, setGoal] = useState('')
  const [allowSearch, setAllowSearch] = useState(true)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [editingId, setEditingId] = useState<string | null>(null)
  const [adding, setAdding] = useState(false)
  const [notice, setNotice] = useState<{ text: string; lines?: string[] } | null>(null)
  const [copied, setCopied] = useState(false)
  const [revision, setRevision] = useState('')
  const [showJson, setShowJson] = useState(false)
  const [agents, setAgents] = useState<Map<string, AgentInfo>>(new Map())

  useEffect(() => {
    let live = true
    void loadAgents().then((found) => live && setAgents(found))
    return () => {
      live = false
    }
  }, [])

  // A new workflow from the planner: nothing is being edited any more.
  useEffect(() => {
    setEditingId(null)
    setNotice(null)
  }, [planner.workflow])

  const selected = workflow?.nodes.find((node) => node.id === selectedId) ?? null

  const json = useMemo(() => (workflow ? JSON.stringify(workflow, null, 2) : ''), [workflow])

  const download = useCallback(() => {
    if (!workflow) return
    const blob = new Blob([json], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `${workflow.id || 'workflow'}${editor.edited ? '-edited' : ''}.json`
    link.click()
    URL.revokeObjectURL(url)
  }, [json, workflow, editor.edited])

  const copy = useCallback(() => {
    void navigator.clipboard.writeText(json).then(() => {
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1500)
    })
  }, [json])

  // Edited: the planner's check of the edits. Otherwise the planner's own.
  const errors: ValidationIssue[] = editor.edited ? (editor.check?.errors ?? []) : planner.errors
  const warnings: ValidationIssue[] = editor.edited ? (editor.check?.warnings ?? []) : planner.warnings
  const issues = [...errors, ...warnings]
  // Imagined blocks get their own neutral note; the amber banner is for the rest.
  const imagined = workflow?.meta?.imagined ?? {}
  const imaginedIds = Object.keys(imagined)
  const otherWarnings = warnings.filter((issue) => issue.code !== 'imagined_block')
  const canEdit = Boolean(workflow) && !planner.running

  const addBlock = (block: NewBlock) => {
    if (!workflow) return
    setAdding(false)
    let next: Workflow
    let id: string
    if (block.kind === 'imagined') {
      ;({ workflow: next, id } = addImagined(workflow, block.name, block.does, block.label, block.placement))
    } else {
      const node = newAgentNode(workflow, block.name, block.label)
      id = node.id
      next = insertNode(workflow, node, block.placement)
    }
    const where = block.placement.after ? `after ${block.placement.after}` : block.placement.parent ? `first inside ${block.placement.parent}` : 'at the start'
    editor.apply(next, `added ${block.kind === 'imagined' ? 'imagined block' : 'block'} ${id} (${block.name}) ${where}`)
    setSelectedId(id)
    setEditingId(id)
    setShowJson(false)
    setNotice({ text: `Added ${id}. Fill in its inputs on the right, then save.` })
  }

  const sendRevise = () => {
    if (!revision.trim()) return
    planner.revise(
      revision,
      editor.edited && workflow ? { workflow, edits: editor.edits } : undefined,
    )
    setRevision('')
    setEditingId(null)
  }

  return (
    <div className="app">
      <header className="topbar">
        <h1>Workflow Planner</h1>
        <div className="status">
          <span className={`dot ${planner.connected ? 'ok' : 'off'}`} />
          {planner.session ? (
            <>
              <span>{planner.session.model}</span>
              <span className="muted">{planner.session.agent_count} agents</span>
              {planner.session.search_provider && (
                <span className="muted">via {planner.session.search_provider}</span>
              )}
            </>
          ) : (
            <span className="muted">
              {planner.connected ? 'connected' : 'connecting to the planner...'}
            </span>
          )}
          <PhaseLabel
            phase={planner.phase}
            failed={!planner.running && planner.errors.length > 0}
          />
        </div>
      </header>

      <main className="columns">
        <div className="left">
          <section className="panel">
            <div className="panel-body">
              <textarea
                className="goal"
                rows={3}
                value={goal}
                placeholder="What should this workflow do?"
                onChange={(event) => setGoal(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
                    planner.start(goal, allowSearch)
                  }
                }}
              />
              <div className="goal-actions">
                <label className="checkbox">
                  <input
                    type="checkbox"
                    checked={allowSearch}
                    onChange={(event) => setAllowSearch(event.target.checked)}
                  />
                  let it search the web
                </label>
                {planner.running ? (
                  <button className="danger" onClick={planner.cancel}>
                    stop
                  </button>
                ) : (
                  <button
                    className="primary"
                    disabled={!goal.trim() || !planner.connected}
                    onClick={() => planner.start(goal, allowSearch)}
                  >
                    plan it
                  </button>
                )}
              </div>

              {!planner.session && !planner.running && (
                <div className="examples">
                  {EXAMPLES.map((example) => (
                    <button key={example} className="example" onClick={() => setGoal(example)}>
                      {example}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </section>

          {planner.problem && (
            <div className="banner error">
              <strong>{planner.problem.code}</strong> {planner.problem.message}
            </div>
          )}

          {planner.errors.length > 0 && (
            <div className="banner error">
              <strong>The planner could not produce a valid graph.</strong>
              {planner.draft && (
                <p>
                  Its last try is drawn on the right as a draft, with the problems marked.
                  Fix them by hand (click a block, then “edit”), or use “change something” under it.
                </p>
              )}
              <ul>
                {planner.errors.map((issue, index) => (
                  <li key={index}>
                    {issue.node_id ? `${issue.node_id}: ` : ''}
                    {issue.message}
                  </li>
                ))}
              </ul>
            </div>
          )}

          <ThinkingPanel
            thinking={planner.thinking}
            narration={planner.narration}
            running={planner.running}
            supported={planner.session?.thinking_supported ?? true}
          />

          <SearchFeed searches={planner.searches} />
        </div>

        <div className="right">
          {workflow ? (
            <>
              <div className="canvas-bar">
                <div className="canvas-title">
                  <strong>{workflow.name}</strong>
                  <span className="muted">
                    {' '}
                    {workflow.nodes.length} blocks
                    {!planner.draft && ` · revision ${planner.revision}`}
                  </span>
                  {planner.draft && !editor.edited && (
                    <span className="draft-tag" title="It still has problems, so it cannot run yet">
                      ✕ draft, cannot run
                    </span>
                  )}
                  {editor.edited && (
                    <>
                      <span className="edited-tag" title={editor.edits.join('\n')}>
                        ✎ edited by hand · {editor.edits.length} edit{editor.edits.length === 1 ? '' : 's'}
                      </span>
                      <CheckChip
                        checking={editor.checking}
                        errors={editor.check?.errors.length ?? 0}
                        parsed={editor.check?.parsed ?? true}
                      />
                    </>
                  )}
                </div>
                <div className="canvas-actions">
                  {editor.canUndo && (
                    <button className="ghost" onClick={editor.undo} title={`undo: ${editor.edits[editor.edits.length - 1] ?? ''}`}>
                      ↶ undo
                    </button>
                  )}
                  {editor.edited && (
                    <button
                      className="ghost"
                      onClick={() => {
                        editor.discard()
                        setEditingId(null)
                        setNotice(null)
                      }}
                      title="go back to the planner's workflow"
                    >
                      discard my edits
                    </button>
                  )}
                  <button className="add" disabled={!canEdit} onClick={() => setAdding(true)}>
                    + add block
                  </button>
                  <button className="ghost" onClick={() => setShowJson((v) => !v)}>
                    {showJson ? 'canvas' : 'json'}
                  </button>
                  <button className="ghost" onClick={download}>
                    download
                  </button>
                  <button className="ghost" onClick={copy}>
                    {copied ? 'copied ✓' : 'copy'}
                  </button>
                </div>
              </div>

              {notice && (
                <div className="banner notice">
                  <button className="link close" onClick={() => setNotice(null)} aria-label="close">
                    ×
                  </button>
                  {notice.text}
                  {notice.lines && notice.lines.length > 0 && (
                    <ul>
                      {notice.lines.map((line) => (
                        <li key={line}>{line}</li>
                      ))}
                    </ul>
                  )}
                </div>
              )}

              {editor.edited && errors.length > 0 && (
                <div className="banner error edits">
                  <strong>
                    {editor.check?.parsed === false
                      ? 'The edited workflow cannot be read:'
                      : `Your edits leave ${errors.length} problem${errors.length === 1 ? '' : 's'} (marked on the blocks):`}
                  </strong>
                  <ul>
                    {errors.slice(0, 6).map((issue, index) => (
                      <li key={index}>
                        {issue.node_id ? `${issue.node_id}: ` : ''}
                        {issue.message}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              <ImaginedNote ids={imaginedIds} />

              {otherWarnings.length > 0 && (
                <div className="banner warning">
                  {otherWarnings.map((issue, index) => (
                    <div key={index}>
                      {issue.node_id ? `${issue.node_id}: ` : ''}
                      {issue.message}
                    </div>
                  ))}
                </div>
              )}

              <div className="canvas">
                {showJson ? (
                  <pre className="json full">{json}</pre>
                ) : (
                  <GraphCanvas
                    workflow={workflow}
                    issues={issues}
                    selectedId={selectedId}
                    onSelect={(node: WorkflowNode | null) => {
                      setSelectedId(node?.id ?? null)
                      if (node?.id !== editingId) setEditingId(null)
                    }}
                  />
                )}
                {selected && !showJson && (
                  <NodeInspector
                    key={selected.id}
                    node={selected}
                    imagined={imagined[selected.id]}
                    issues={issues.filter((issue) => issue.node_id === selected.id)}
                    onClose={() => {
                      setSelectedId(null)
                      setEditingId(null)
                    }}
                    edits={
                      canEdit
                        ? {
                            workflow,
                            agents,
                            editing: editingId === selected.id,
                            setEditing: (on) => setEditingId(on ? selected.id : null),
                            onSave: (node, does, what) => {
                              editor.apply(replaceNode(workflow, node, does), what)
                              setEditingId(null)
                              setNotice(null)
                            },
                            onMove: (direction) => {
                              const moved = moveBlock(workflow, selected.id, direction)
                              if (moved.problem) {
                                setNotice({ text: `Not moved: ${moved.problem}.` })
                                return
                              }
                              editor.apply(moved.workflow, `moved ${selected.id} ${direction < 0 ? 'earlier' : 'later'}`)
                              setNotice(null)
                            },
                            deleteEffects: () => deleteEffects(workflow, selected.id),
                            onDelete: () => {
                              const { workflow: next, lost } = deleteBlock(workflow, selected.id)
                              editor.apply(next, `deleted ${selected.id}`)
                              setSelectedId(null)
                              setEditingId(null)
                              setNotice({
                                text: `Deleted ${selected.id}.${lost.length ? ' This changed:' : ''} Undo brings it back.`,
                                lines: lost,
                              })
                            },
                          }
                        : undefined
                    }
                  />
                )}
              </div>

              <div className="revise">
                <input
                  value={revision}
                  placeholder={
                    editor.edited
                      ? 'change something — the planner starts from your edited workflow'
                      : 'change something — e.g. add a step that emails the result'
                  }
                  onChange={(event) => setRevision(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' && revision.trim() && !planner.running) {
                      sendRevise()
                    }
                  }}
                />
                <button
                  className="ghost"
                  disabled={!revision.trim() || planner.running}
                  onClick={sendRevise}
                >
                  revise
                </button>
              </div>
            </>
          ) : (
            <div className="empty">
              <p>The workflow appears here once the planner has finished.</p>
              <p className="muted">
                Download the JSON and open it in the executor to run it — the two
                services never talk to each other.
              </p>
            </div>
          )}
        </div>
      </main>

      {adding && workflow && (
        <AddBlockDialog
          workflow={workflow}
          agents={agents}
          placement={defaultPlacement(workflow, selectedId)}
          onAdd={addBlock}
          onClose={() => setAdding(false)}
        />
      )}

      {planner.clarification && (
        <ClarificationModal
          request={planner.clarification}
          onAnswer={planner.answer}
          onCancel={planner.cancel}
        />
      )}
    </div>
  )
}
