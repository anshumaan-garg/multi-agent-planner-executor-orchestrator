/**
 * Add a block by hand: a real one from the catalogue, or an imagined one.
 *
 * Real blocks are searchable and grouped by business area, in the area colours
 * the canvas uses. An imagined block is a name and one sentence of what it
 * should do; it is listed in the workflow's `meta.imagined` exactly like the
 * planner's own, so the executor refuses to run it until it is built or
 * replaced. Either way the block's inputs are filled in next, in the inspector.
 */

import { useMemo, useState, type CSSProperties } from 'react'
import { areaOf, areaRank, controlName, runOrder, type Area } from '../areas'
import { safeName, type Placement } from '../editing'
import type { AgentInfo, Workflow } from '../types'

export interface NewBlock {
  kind: 'real' | 'imagined'
  /** The agent, or the imagined block's name. */
  name: string
  label: string
  /** An imagined block's one sentence. */
  does: string
  placement: Placement
}

function firstSentence(text: string): string {
  const first = text.trim().split('. ')[0].replace(/\.$/, '')
  return first.length > 140 ? `${first.slice(0, 139)}…` : first
}

/** "after:<id>", "first:<loop id>", or "first:" for the very start. */
function encode(placement: Placement): string {
  return placement.after ? `after:${placement.after}` : `first:${placement.parent ?? ''}`
}

function decode(value: string, workflow: Workflow): Placement {
  const [how, id] = [value.slice(0, value.indexOf(':')), value.slice(value.indexOf(':') + 1)]
  if (how === 'after') {
    const node = workflow.nodes.find((n) => n.id === id)
    return { after: id, parent: node?.parent ?? null }
  }
  return { after: null, parent: id || null }
}

export function AddBlockDialog({
  workflow,
  agents,
  placement,
  onAdd,
  onClose,
}: {
  workflow: Workflow
  agents: Map<string, AgentInfo>
  /** Where it goes unless the person picks somewhere else. */
  placement: Placement
  onAdd: (block: NewBlock) => void
  onClose: () => void
}) {
  const [kind, setKind] = useState<'real' | 'imagined'>('real')
  const [query, setQuery] = useState('')
  const [picked, setPicked] = useState<string | null>(null)
  const [name, setName] = useState('')
  const [does, setDoes] = useState('')
  const [label, setLabel] = useState('')
  const [where, setWhere] = useState(encode(placement))

  const groups = useMemo(() => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean)
    const found = [...agents.values()].filter((agent) => {
      const text = `${agent.name} ${agent.description} ${agent.tags.join(' ')} ${agent.domain ?? ''} ${agent.subdomain ?? ''}`.toLowerCase()
      return words.every((word) => text.includes(word))
    })
    const byArea = new Map<string, { area: Area; agents: AgentInfo[] }>()
    for (const agent of found) {
      const area = areaOf(agent)
      const group = byArea.get(area.key) ?? { area, agents: [] }
      group.agents.push(agent)
      byArea.set(area.key, group)
    }
    return [...byArea.values()]
      .sort((a, b) => areaRank(a.area.key) - areaRank(b.area.key))
      .map((group) => ({ ...group, agents: group.agents.sort((a, b) => a.name.localeCompare(b.name)) }))
  }, [agents, query])

  const places = useMemo(() => {
    const steps = runOrder(workflow)
    const ordered = [...workflow.nodes].sort((a, b) => (steps.get(a.id) ?? 0) - (steps.get(b.id) ?? 0))
    const options: { value: string; text: string }[] = [{ value: 'first:', text: 'At the very start' }]
    for (const node of ordered) {
      const inside = node.parent ? `   (inside ${node.parent})` : ''
      options.push({ value: `after:${node.id}`, text: `After ${steps.get(node.id)} · ${node.label ?? node.id}${inside}` })
      if (node.kind === 'control' && (node.control === 'foreach' || node.control === 'while')) {
        options.push({ value: `first:${node.id}`, text: `First inside ${controlName(node)} · ${node.label ?? node.id}` })
      }
    }
    return options
  }, [workflow])

  const safe = safeName(name)
  const clash = safe && agents.has(safe) ? `“${safe}” is a real block: pick it from the catalogue instead` : ''
  const ready = kind === 'real' ? picked !== null : Boolean(safe) && !clash && does.trim().length > 0

  const add = () =>
    onAdd({
      kind,
      name: kind === 'real' ? (picked ?? '') : safe,
      label,
      does: does.trim(),
      placement: decode(where, workflow),
    })

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal add-block" role="dialog" aria-label="Add a block" onClick={(event) => event.stopPropagation()}>
        <h2>Add a block</h2>
        <p className="muted">Pick a real block, or sketch one that does not exist yet. You fill in its inputs next.</p>

        <div className="tabs" role="tablist">
          <button role="tab" aria-selected={kind === 'real'} className={kind === 'real' ? 'is-on' : ''} onClick={() => setKind('real')}>
            Real block
          </button>
          <button
            role="tab"
            aria-selected={kind === 'imagined'}
            className={kind === 'imagined' ? 'is-on' : ''}
            onClick={() => setKind('imagined')}
          >
            ✦ Imagined block
          </button>
        </div>

        {kind === 'real' ? (
          <>
            <input
              className="search"
              autoFocus
              value={query}
              placeholder="Search: payment, web page, summarise…"
              onChange={(event) => setQuery(event.target.value)}
            />
            <div className="catalogue">
              {groups.length === 0 && (
                <p className="muted">
                  {agents.size === 0
                    ? 'The block list could not be loaded from the planner.'
                    : 'Nothing matches. Try other words, or add an imagined block.'}
                </p>
              )}
              {groups.map(({ area, agents: listed }) => (
                <section key={area.key} className="catalogue-group">
                  <h3 style={{ '--block-colour': area.colour } as CSSProperties}>
                    <span className="swatch" style={{ background: area.colour }} aria-hidden />
                    {area.name} <span className="muted">{listed.length}</span>
                  </h3>
                  {listed.map((agent) => (
                    <button
                      key={agent.name}
                      className={`catalogue-item${picked === agent.name ? ' is-on' : ''}`}
                      style={{ '--block-colour': area.colour } as CSSProperties}
                      onClick={() => setPicked(agent.name)}
                    >
                      <code>{agent.name}</code>
                      {agent.subdomain && <span className="muted"> · {agent.subdomain}</span>}
                      <span className="catalogue-text">{firstSentence(agent.description)}</span>
                    </button>
                  ))}
                </section>
              ))}
            </div>
          </>
        ) : (
          <div className="imagined-form">
            <label className="edit-label">
              <span>Name</span>
              <input autoFocus value={name} placeholder="request approval" onChange={(event) => setName(event.target.value)} />
            </label>
            <div className="field-note">
              {safe ? (
                <>
                  Block name: <code>{safe}</code>
                </>
              ) : (
                'Letters and digits; spaces become _.'
              )}
            </div>
            {clash && <div className="field-error">✕ {clash}</div>}
            <label className="edit-label">
              <span>What should it do?</span>
              <input value={does} placeholder="Ask a manager to approve the payment before it is sent" onChange={(event) => setDoes(event.target.value)} />
            </label>
            <div className="banner imagined">
              ✦ An imagined block is drawn grey and hatched and listed in the workflow’s <code>meta.imagined</code>. The
              planner checks the blocks around it, but <strong>the executor will refuse to run the workflow</strong> until
              it is built or replaced.
            </div>
          </div>
        )}

        <div className="add-where">
          <label className="edit-label">
            <span>Where</span>
            <select value={where} onChange={(event) => setWhere(event.target.value)}>
              {places.map((place) => (
                <option key={place.value} value={place.value}>
                  {place.text}
                </option>
              ))}
            </select>
          </label>
          <label className="edit-label">
            <span>Label (optional)</span>
            <input value={label} placeholder="what it is called on the canvas" onChange={(event) => setLabel(event.target.value)} />
          </label>
        </div>

        <footer>
          <button className="ghost" onClick={onClose}>
            cancel
          </button>
          <button className="primary" disabled={!ready} onClick={add}>
            {kind === 'real' ? (picked ? `add ${picked}` : 'choose a block') : 'add imagined block'}
          </button>
        </footer>
      </div>
    </div>
  )
}
