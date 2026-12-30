/**
 * One block, in detail.
 *
 * The bindings get the most space because they are what people actually need to
 * check. "Where does this input come from" is the question a graph diagram
 * cannot answer on its own, and it is where a plausible-looking workflow turns
 * out to be wired to the wrong field.
 */

import { useState } from 'react'
import type { AgentInfo, Binding, Ref, ValidationIssue, Workflow, WorkflowNode } from '../types'
import { NodeEditor } from './NodeEditor'

function describeBinding(binding: Binding): { kind: string; text: string } {
  if (binding !== null && typeof binding === 'object') {
    if ('from' in binding) {
      const ref = binding as Ref
      return { kind: 'from', text: `${ref.from}.${ref.path}` }
    }
    return { kind: 'constant', text: JSON.stringify((binding as { value: unknown }).value) }
  }
  if (typeof binding === 'string' && binding.includes('{{')) {
    return { kind: 'template', text: binding }
  }
  return { kind: 'constant', text: JSON.stringify(binding) }
}

/** What the inspector can do to the workflow; absent while the planner is busy. */
export interface InspectorEdits {
  workflow: Workflow
  agents: Map<string, AgentInfo>
  editing: boolean
  setEditing: (on: boolean) => void
  onSave: (node: WorkflowNode, does: string | undefined, what: string) => void
  onMove: (direction: -1 | 1) => void
  /** What deleting would cost, in words, for the warning. */
  deleteEffects: () => string[]
  onDelete: () => void
}

export function NodeInspector({
  node,
  imagined,
  issues = [],
  edits,
  onClose,
}: {
  node: WorkflowNode
  /** Set when this is an imagined block: what it should do. */
  imagined?: string
  /** The check's problems on this block. */
  issues?: ValidationIssue[]
  edits?: InspectorEdits
  onClose: () => void
}) {
  const inputs = 'inputs' in node ? (node.inputs ?? {}) : {}
  const config = node.kind === 'agent' ? (node.config ?? {}) : {}
  const [confirming, setConfirming] = useState<string[] | null>(null)
  const shown = issues.filter((issue) => issue.code !== 'imagined_block')

  if (edits?.editing) {
    return (
      <aside className="inspector is-editing">
        <header className="panel-header">
          <span className="panel-title">✎ {node.label ?? node.id}</span>
          <button className="ghost" onClick={() => edits.setEditing(false)} aria-label="stop editing">
            ×
          </button>
        </header>
        <div className="panel-body">
          <NodeEditor
            key={node.id}
            node={node}
            workflow={edits.workflow}
            agents={edits.agents}
            imagined={imagined}
            onSave={edits.onSave}
            onCancel={() => edits.setEditing(false)}
          />
        </div>
      </aside>
    )
  }

  return (
    <aside className="inspector">
      <header className="panel-header">
        <span className="panel-title">{node.label ?? node.id}</span>
        <button className="ghost" onClick={onClose} aria-label="close">
          ×
        </button>
      </header>

      <div className="panel-body">
        {edits && (
          <div className="inspector-actions">
            <button className="primary" onClick={() => edits.setEditing(true)}>
              ✎ edit
            </button>
            <button title="run one step earlier" onClick={() => edits.onMove(-1)}>
              ↑ earlier
            </button>
            <button title="run one step later" onClick={() => edits.onMove(1)}>
              ↓ later
            </button>
            <button className="danger-ghost" onClick={() => setConfirming(edits.deleteEffects())}>
              delete
            </button>
          </div>
        )}
        {edits && confirming && (
          <div className="banner error confirm">
            <strong>Delete {node.id}?</strong>
            {confirming.length ? (
              <>
                <p>This also changes other blocks:</p>
                <ul>
                  {confirming.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ul>
              </>
            ) : (
              <p>No other block reads from it.</p>
            )}
            <div className="confirm-actions">
              <button className="ghost" onClick={() => setConfirming(null)}>
                keep it
              </button>
              <button
                className="danger"
                onClick={() => {
                  setConfirming(null)
                  edits.onDelete()
                }}
              >
                delete
              </button>
            </div>
          </div>
        )}
        {shown.length > 0 && (
          <div className="inspector-issues">
            {shown.map((issue, index) => (
              <div key={index} className={`block-issue ${issue.severity}`}>
                <span aria-hidden>{issue.severity === 'error' ? '✕ ' : '⚠ '}</span>
                {issue.message}
              </div>
            ))}
          </div>
        )}
        {imagined !== undefined && (
          <div className="banner imagined">
            <strong>✦ Imagined block.</strong> No real agent does this yet: the
            executor will refuse to run the workflow until one is built or this
            step is replaced.
            {imagined && <p>It should: {imagined}</p>}
          </div>
        )}
        <dl className="facts">
          <dt>id</dt>
          <dd>
            <code>{node.id}</code>
          </dd>
          <dt>type</dt>
          <dd>{node.kind === 'agent' ? node.agent : `${node.control} (control)`}</dd>
          {node.parent && (
            <>
              <dt>inside</dt>
              <dd>
                <code>{node.parent}</code>
              </dd>
            </>
          )}
          {node.kind === 'agent' && node.credential_id && (
            <>
              <dt>credential</dt>
              <dd>
                <code>{node.credential_id}</code>
                <span className="muted"> (resolved by the executor)</span>
              </dd>
            </>
          )}
        </dl>

        {Object.keys(inputs).length > 0 && (
          <>
            <h4>Inputs</h4>
            <table className="bindings">
              <tbody>
                {Object.entries(inputs).map(([name, binding]) => {
                  const described = describeBinding(binding)
                  return (
                    <tr key={name}>
                      <td className="binding-name">{name}</td>
                      <td>
                        <span className={`binding-kind ${described.kind}`}>
                          {described.kind}
                        </span>
                        <code className="binding-value">{described.text}</code>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </>
        )}

        {Object.keys(config).length > 0 && (
          <>
            <h4>Config</h4>
            <pre className="json">{JSON.stringify(config, null, 2)}</pre>
          </>
        )}

        {node.kind === 'control' && node.control === 'branch' && (
          <>
            <h4>Routing</h4>
            <ul className="cases">
              {node.cases.map((c, index) => (
                <li key={index}>
                  <code>{c.when}</code> → <strong>{c.target}</strong>
                </li>
              ))}
              {node.default && (
                <li className="muted">
                  otherwise → <strong>{node.default}</strong>
                </li>
              )}
            </ul>
          </>
        )}

        {node.kind === 'control' && node.control === 'while' && (
          <>
            <h4>Loop</h4>
            <p>
              repeats while <code>{node.cond}</code>, at most{' '}
              <strong>{node.max_iterations}</strong> times
            </p>
          </>
        )}

        {node.kind === 'control' && node.control === 'foreach' && (
          <>
            <h4>Loop</h4>
            <p>
              once per item of{' '}
              <code>
                {node.over.from}.{node.over.path}
              </code>
              , up to {node.max_concurrency} at a time, capped at {node.max_items} items
            </p>
          </>
        )}
      </div>
    </aside>
  )
}
