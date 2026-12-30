/**
 * One block, edited by hand: its label, each input, and its config options.
 *
 * Each input of a real block is listed from its agent's input schema (GET
 * /agents), required ones marked, and can be:
 *   - a fixed value: text, a number, true/false, a choice, or JSON for lists
 *     and objects (checked as you type);
 *   - a value from an earlier block: pick the block, then one of its outputs;
 *   - text with values filled in: `{{ block.output.field }}`.
 * An imagined block has no schema, so its inputs are free name/value pairs.
 *
 * Nothing changes until "save", which makes the whole change one undo step.
 * The planner then checks the workflow and marks any problem on the block.
 */

import { useMemo, useState } from 'react'
import { controlName } from '../areas'
import { describeBinding, isLiteral, isRef, isTemplate, readableSources } from '../editing'
import type { AgentInfo, Binding, FieldInfo, Workflow, WorkflowNode } from '../types'

type Mode = 'unset' | 'fixed' | 'from' | 'text'

function modeOf(binding: Binding | undefined): Mode {
  if (binding === undefined) return 'unset'
  if (isRef(binding)) return 'from'
  if (isTemplate(binding)) return 'text'
  return 'fixed'
}

function fixedValue(binding: Binding | undefined): unknown {
  if (binding === undefined) return undefined
  if (isLiteral(binding)) return binding.value
  if (isRef(binding)) return undefined
  return binding
}

/** Types written as JSON in a text box. */
function isJsonType(type: string): boolean {
  return type === 'array' || type === 'object'
}

function initialText(value: unknown, type: string): string {
  if (value === undefined || value === null) return ''
  if (isJsonType(type)) return JSON.stringify(value, null, 1)
  if (type === 'any') return typeof value === 'string' ? value : JSON.stringify(value)
  return String(value)
}

/**
 * Read what was typed. `error` is set when it cannot be used yet; for "any"
 * (an imagined block's input) JSON is used when it parses, else plain text.
 */
function readTyped(text: string, field: FieldInfo): { value?: unknown; error?: string; note?: string } {
  const type = field.type
  if (type === 'number' || type === 'integer') {
    if (text.trim() === '') return { error: 'type a number' }
    const value = Number(text)
    if (!Number.isFinite(value)) return { error: 'not a number' }
    if (type === 'integer' && !Number.isInteger(value)) return { error: 'must be a whole number' }
    return { value }
  }
  if (type === 'boolean') return { value: text === 'true' }
  if (isJsonType(type)) {
    if (text.trim() === '') return { error: `type a JSON ${type === 'array' ? 'list, like ["a", "b"]' : 'object, like {"key": "value"}'}` }
    try {
      const value = JSON.parse(text)
      if (type === 'array' && !Array.isArray(value)) return { error: 'must be a list: [ ... ]' }
      if (type === 'object' && (value === null || typeof value !== 'object' || Array.isArray(value))) {
        return { error: 'must be an object: { ... }' }
      }
      return { value }
    } catch (error) {
      return { error: `not valid JSON yet: ${(error as Error).message}` }
    }
  }
  if (type === 'any') {
    const trimmed = text.trim()
    if (/^[[{"\d-]|^(true|false|null)$/.test(trimmed)) {
      try {
        const value = JSON.parse(trimmed)
        return { value, note: Array.isArray(value) ? 'read as a list' : value === null ? 'read as null' : `read as ${typeof value === 'object' ? 'an object' : `a ${typeof value}`}` }
      } catch {
        // plain text, below
      }
    }
    return { value: text, note: 'read as text' }
  }
  return { value: text }
}

interface Source {
  id: string
  title: string
  /** Paths offered for it, like "output.text"; empty means "type one". */
  paths: { path: string; hint?: string }[]
}

function sourcesFor(
  workflow: Workflow,
  node: WorkflowNode,
  agents: Map<string, AgentInfo>,
  imagined: Record<string, string>,
): Source[] {
  const containing = new Set<string>()
  for (let parent = node.parent; parent; ) {
    containing.add(parent)
    parent = workflow.nodes.find((n) => n.id === parent)?.parent ?? undefined
  }
  return readableSources(workflow, node).map((other) => {
    const title = `${other.id}${other.label ? ` · ${other.label}` : ''}`
    if (other.kind === 'control') {
      if (other.control === 'foreach') {
        return containing.has(other.id)
          ? { id: other.id, title: `${title} (this loop)`, paths: [{ path: 'item', hint: 'the item this round' }, { path: 'index', hint: 'its number, from 0' }] }
          : { id: other.id, title, paths: [{ path: `output.${other.collect_as || 'results'}`, hint: 'every round’s results' }] }
      }
      return { id: other.id, title, paths: [] }
    }
    if (other.id in imagined) return { id: other.id, title: `${title} ✦`, paths: [] }
    const outputs = agents.get(other.agent)?.outputs ?? []
    return {
      id: other.id,
      title,
      paths: outputs.map((field) => ({ path: `output.${field.name}`, hint: `${field.type}${field.bundle ? ', whole reply' : ''}` })),
    }
  })
}

// ------------------------------------------------------------------ pieces

function ValuePicker({
  sources,
  value,
  onChange,
}: {
  sources: Source[]
  value: { from: string; path: string }
  onChange: (value: { from: string; path: string }) => void
}) {
  const source = sources.find((s) => s.id === value.from)
  const listed = source?.paths.some((p) => p.path === value.path) ?? false
  const [typing, setTyping] = useState(!listed && value.path !== '')
  if (sources.length === 0) {
    return <div className="field-note">No block runs before this one. Add one, or move this block later.</div>
  }
  return (
    <div className="picker">
      <select
        value={value.from}
        onChange={(event) => {
          const next = sources.find((s) => s.id === event.target.value)
          setTyping(!next?.paths.length)
          onChange({ from: event.target.value, path: next?.paths[0]?.path ?? 'output.' })
        }}
      >
        <option value="" disabled>
          choose a block…
        </option>
        {sources.map((s) => (
          <option key={s.id} value={s.id}>
            {s.title}
          </option>
        ))}
      </select>
      {source && source.paths.length > 0 && !typing ? (
        <select
          value={listed ? value.path : ''}
          onChange={(event) => {
            if (event.target.value === '__other') {
              setTyping(true)
              return
            }
            onChange({ ...value, path: event.target.value })
          }}
        >
          {!listed && <option value="">choose an output…</option>}
          {source.paths.map((p) => (
            <option key={p.path} value={p.path}>
              {p.path}
              {p.hint ? `  (${p.hint})` : ''}
            </option>
          ))}
          <option value="__other">another path…</option>
        </select>
      ) : (
        source && (
          <input
            value={value.path}
            placeholder="output.field"
            title="A path starting with output., item or index"
            onChange={(event) => onChange({ ...value, path: event.target.value.trim() })}
          />
        )
      )}
    </div>
  )
}

function FixedInput({
  field,
  text,
  onText,
}: {
  field: FieldInfo
  text: string
  onText: (text: string) => void
}) {
  if (field.enum && field.enum.length) {
    return (
      <select value={text} onChange={(event) => onText(event.target.value)}>
        <option value="" disabled>
          choose…
        </option>
        {field.enum.map((option) => (
          <option key={String(option)} value={String(option)}>
            {String(option)}
          </option>
        ))}
      </select>
    )
  }
  if (field.type === 'boolean') {
    return (
      <select value={text || 'false'} onChange={(event) => onText(event.target.value)}>
        <option value="true">true</option>
        <option value="false">false</option>
      </select>
    )
  }
  if (field.type === 'number' || field.type === 'integer') {
    return <input type="number" value={text} step={field.type === 'integer' ? 1 : 'any'} onChange={(event) => onText(event.target.value)} />
  }
  if (isJsonType(field.type) || field.type === 'any') {
    return (
      <textarea
        className="mono"
        rows={isJsonType(field.type) ? 3 : 2}
        value={text}
        placeholder={field.type === 'array' ? '["a", "b"]' : field.type === 'object' ? '{"key": "value"}' : 'text, or JSON'}
        onChange={(event) => onText(event.target.value)}
      />
    )
  }
  return <input value={text} placeholder={field.default !== undefined ? `default: ${String(field.default)}` : ''} onChange={(event) => onText(event.target.value)} />
}

/** An enum value typed as text, turned back into the option's own type. */
function enumValue(field: FieldInfo, text: string): unknown {
  return field.enum?.find((option) => String(option) === text) ?? text
}

interface RowState {
  mode: Mode
  text: string
  from: { from: string; path: string }
  template: string
}

function rowFrom(binding: Binding | undefined, field: FieldInfo): RowState {
  const mode = modeOf(binding)
  return {
    mode,
    text: initialText(fixedValue(binding), field.type),
    from: isRef(binding) ? { from: binding.from, path: binding.path } : { from: '', path: '' },
    template: isTemplate(binding) ? binding : '',
  }
}

/** The binding a row stands for, or an error saying why it cannot be saved yet. */
function bindingOf(row: RowState, field: FieldInfo): { binding?: Binding; error?: string; note?: string } {
  switch (row.mode) {
    case 'unset':
      return {}
    case 'fixed': {
      if (field.enum?.length) return row.text ? { binding: { value: enumValue(field, row.text) } } : { error: 'choose a value' }
      const read = readTyped(row.text, field)
      return read.error ? { error: read.error } : { binding: { value: read.value }, note: read.note }
    }
    case 'from':
      if (!row.from.from) return { error: 'choose a block' }
      if (!/^(output|item|index)(\.[A-Za-z0-9_-]+)*$/.test(row.from.path)) {
        return { error: 'the path must be output, item or index, then .field names' }
      }
      return { binding: { from: row.from.from, path: row.from.path } }
    case 'text':
      return row.template.trim() ? { binding: row.template } : { error: 'type the text' }
  }
}

function InputRow({
  name,
  field,
  row,
  sources,
  onRow,
  onRemove,
  stray,
}: {
  name: string
  field: FieldInfo
  row: RowState
  sources: Source[]
  onRow: (row: RowState) => void
  onRemove?: () => void
  /** Set when the block's agent has no input by this name. */
  stray?: boolean
}) {
  const result = bindingOf(row, field)
  const [insert, setInsert] = useState({ from: '', path: '' })
  return (
    <div className={`edit-row${result.error ? ' has-error' : ''}`}>
      <div className="edit-row-head">
        <code className="edit-name" title={field.description}>
          {name}
          {field.required && (
            <span className="required" title="required">
              {' '}
              *
            </span>
          )}
        </code>
        <span className="edit-type">{field.type}</span>
        {stray && <span className="edit-stray">not an input of this block</span>}
        {onRemove && (
          <button className="link" onClick={onRemove} title="remove this input">
            remove
          </button>
        )}
      </div>
      {field.description && <div className="field-note">{field.description}</div>}
      <div className="mode-tabs" role="radiogroup" aria-label={`${name}: where its value comes from`}>
        {(
          [
            ['unset', 'not set'],
            ['fixed', 'fixed value'],
            ['from', 'from a block'],
            ['text', 'text with values'],
          ] as [Mode, string][]
        ).map(([mode, label]) => (
          <button
            key={mode}
            role="radio"
            aria-checked={row.mode === mode}
            className={row.mode === mode ? 'is-on' : ''}
            onClick={() => onRow({ ...row, mode })}
          >
            {label}
          </button>
        ))}
      </div>
      {row.mode === 'fixed' && <FixedInput field={field} text={row.text} onText={(text) => onRow({ ...row, text })} />}
      {row.mode === 'from' && <ValuePicker sources={sources} value={row.from} onChange={(from) => onRow({ ...row, from })} />}
      {row.mode === 'text' && (
        <>
          <textarea
            rows={2}
            value={row.template}
            placeholder="Summary of {{ page.output.title }}"
            onChange={(event) => onRow({ ...row, template: event.target.value })}
          />
          {sources.length > 0 && (
            <div className="insert-value">
              <span className="muted">insert a value:</span>
              <ValuePicker sources={sources} value={insert} onChange={setInsert} />
              <button
                disabled={!insert.from || !insert.path || insert.path.endsWith('.')}
                onClick={() => onRow({ ...row, template: `${row.template}{{ ${insert.from}.${insert.path} }}` })}
              >
                insert
              </button>
            </div>
          )}
        </>
      )}
      {result.error && row.mode !== 'unset' && <div className="field-error">✕ {result.error}</div>}
      {!result.error && result.note && <div className="field-note">{result.note}</div>}
      {row.mode === 'unset' && field.required && <div className="field-error">✕ required: the check will fail until it is set</div>}
    </div>
  )
}

/** A config option: a fixed value, or left to its default. */
function ConfigRow({ field, text, set, onChange }: { field: FieldInfo; text: string; set: boolean; onChange: (set: boolean, text: string) => void }) {
  const read = set ? (field.enum?.length ? { value: enumValue(field, text) } : readTyped(text, field)) : {}
  return (
    <div className={`edit-row${read.error ? ' has-error' : ''}`}>
      <div className="edit-row-head">
        <code className="edit-name" title={field.description}>
          {field.name}
          {field.required && <span className="required"> *</span>}
        </code>
        <span className="edit-type">{field.type}</span>
        <label className="checkbox config-set">
          <input type="checkbox" checked={set} onChange={(event) => onChange(event.target.checked, text)} />
          {set ? 'set' : field.default !== undefined ? `default: ${JSON.stringify(field.default)}` : 'not set'}
        </label>
      </div>
      {field.description && <div className="field-note">{field.description}</div>}
      {set && <FixedInput field={field} text={text} onText={(next) => onChange(true, next)} />}
      {read.error && <div className="field-error">✕ {read.error}</div>}
    </div>
  )
}

// ------------------------------------------------------------------ editor

const ANY: Omit<FieldInfo, 'name'> = { type: 'any', required: false }

export function NodeEditor({
  node,
  workflow,
  agents,
  imagined,
  onSave,
  onCancel,
}: {
  node: WorkflowNode
  workflow: Workflow
  agents: Map<string, AgentInfo>
  /** What it should do, when this is an imagined block. */
  imagined?: string
  onSave: (node: WorkflowNode, does: string | undefined, what: string) => void
  onCancel: () => void
}) {
  const imaginedMap = useMemo(() => workflow.meta?.imagined ?? {}, [workflow])
  const isImagined = imagined !== undefined
  const agent = node.kind === 'agent' && !isImagined ? agents.get(node.agent) : undefined
  // Decisions and imagined blocks take any names; a real block takes its own.
  const freeNames = isImagined || (node.kind === 'control' && node.control !== 'foreach') || (node.kind === 'agent' && !agent)
  const hasInputs = 'inputs' in node

  const schemaFields = useMemo<FieldInfo[]>(() => agent?.inputs ?? [], [agent])
  const current = 'inputs' in node ? (node.inputs ?? {}) : {}
  const [label, setLabel] = useState(node.label ?? '')
  const [does, setDoes] = useState(imagined ?? '')
  const [rows, setRows] = useState<Record<string, RowState>>(() => {
    const names = [...schemaFields.map((f) => f.name), ...Object.keys(current).filter((n) => !schemaFields.some((f) => f.name === n))]
    return Object.fromEntries(
      names.map((name) => [name, rowFrom(current[name], schemaFields.find((f) => f.name === name) ?? { name, ...ANY })]),
    )
  })
  const [newName, setNewName] = useState('')
  const configFields = agent?.config ?? []
  const currentConfig = node.kind === 'agent' ? (node.config ?? {}) : {}
  const [config, setConfig] = useState<Record<string, { set: boolean; text: string }>>(() =>
    Object.fromEntries(
      configFields.map((f) => [f.name, { set: f.name in currentConfig, text: initialText(currentConfig[f.name], f.type) }]),
    ),
  )

  const sources = useMemo(() => sourcesFor(workflow, node, agents, imaginedMap), [workflow, node, agents, imaginedMap])
  const fieldOf = (name: string): FieldInfo => schemaFields.find((f) => f.name === name) ?? { name, ...ANY }

  const results = Object.entries(rows).map(([name, row]) => [name, bindingOf(row, fieldOf(name))] as const)
  const configResults = configFields.map((field) => {
    const entry = config[field.name]
    if (!entry?.set) return [field.name, {}] as const
    return [field.name, field.enum?.length ? { value: enumValue(field, entry.text) } : readTyped(entry.text, field)] as const
  })
  const blocked = results.some(([name, r]) => r.error !== undefined && rows[name].mode !== 'unset')
  const configBlocked = configResults.some(([, r]) => 'error' in r && r.error)
  const nameProblem =
    newName && !/^[A-Za-z_][A-Za-z0-9_]{0,63}$/.test(newName)
      ? 'letters, digits and _ only, starting with a letter'
      : newName in rows
        ? 'already an input'
        : ''

  const save = () => {
    const next = structuredClone(node) as WorkflowNode
    next.label = label.trim() || null
    const changed: string[] = []
    if ((node.label ?? '') !== (label.trim() || '')) changed.push('label')
    if (hasInputs && 'inputs' in next) {
      const inputs: Record<string, Binding> = {}
      for (const [name, result] of results) if (result.binding !== undefined) inputs[name] = result.binding
      const before = JSON.stringify(current)
      next.inputs = inputs
      if (JSON.stringify(inputs) !== before) {
        const touched = new Set([...Object.keys(inputs), ...Object.keys(current)])
        const which = [...touched].filter((name) => JSON.stringify(inputs[name]) !== JSON.stringify(current[name]))
        changed.push(`inputs ${which.join(', ')}`)
      }
    }
    if (next.kind === 'agent' && configFields.length) {
      const values: Record<string, unknown> = { ...(next.config ?? {}) }
      for (const [name, read] of configResults) {
        if ('value' in read && read.value !== undefined) values[name] = read.value
        else delete values[name]
      }
      if (JSON.stringify(values) !== JSON.stringify(next.config ?? {})) changed.push('config')
      next.config = values
    }
    if (isImagined && does.trim() !== (imagined ?? '').trim()) changed.push('what it should do')
    onSave(next, isImagined ? does : undefined, `edited ${node.id}: ${changed.join('; ') || 'no change'}`)
  }

  const kind = node.kind === 'agent' ? (isImagined ? '✦ imagined block' : node.agent) : controlName(node)

  return (
    <div className="editor">
      <div className="editor-intro">
        Editing <code>{node.id}</code> <span className="muted">({kind})</span>. Nothing changes until you save; undo takes it back.
      </div>

      <label className="edit-label">
        <span>Label</span>
        <input value={label} placeholder={node.id} onChange={(event) => setLabel(event.target.value)} />
      </label>

      {isImagined && (
        <label className="edit-label">
          <span>What it should do</span>
          <input value={does} placeholder="one sentence" onChange={(event) => setDoes(event.target.value)} />
        </label>
      )}

      {hasInputs && (
        <>
          <h4>
            Inputs{' '}
            {schemaFields.some((f) => f.required) && <span className="muted normal">* required</span>}
          </h4>
          {node.kind === 'agent' && !isImagined && !agent && (
            <div className="field-note">This block’s inputs are not known to the planner, so any names are allowed.</div>
          )}
          {Object.keys(rows).length === 0 && <div className="field-note">No inputs yet.</div>}
          {Object.entries(rows).map(([name, row]) => {
            const known = schemaFields.some((f) => f.name === name)
            return (
              <InputRow
                key={name}
                name={name}
                field={fieldOf(name)}
                row={row}
                sources={sources}
                stray={!freeNames && !known}
                onRow={(next) => setRows((all) => ({ ...all, [name]: next }))}
                onRemove={
                  freeNames || !known
                    ? () =>
                        setRows((all) => {
                          const rest = { ...all }
                          delete rest[name]
                          return rest
                        })
                    : undefined
                }
              />
            )
          })}
          {freeNames && (
            <div className="add-input">
              <input
                value={newName}
                placeholder="new input name, e.g. amount"
                onChange={(event) => setNewName(event.target.value.trim())}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && newName && !nameProblem) {
                    setRows((all) => ({ ...all, [newName]: { ...rowFrom(undefined, { name: newName, ...ANY }), mode: 'fixed' } }))
                    setNewName('')
                  }
                }}
              />
              <button
                disabled={!newName || Boolean(nameProblem)}
                onClick={() => {
                  setRows((all) => ({ ...all, [newName]: { ...rowFrom(undefined, { name: newName, ...ANY }), mode: 'fixed' } }))
                  setNewName('')
                }}
              >
                + add input
              </button>
              {nameProblem && <div className="field-error">✕ {nameProblem}</div>}
            </div>
          )}
        </>
      )}

      {configFields.length > 0 && (
        <>
          <h4>Config</h4>
          {configFields.map((field) => (
            <ConfigRow
              key={field.name}
              field={field}
              set={config[field.name]?.set ?? false}
              text={config[field.name]?.text ?? ''}
              onChange={(set, text) => setConfig((all) => ({ ...all, [field.name]: { set, text } }))}
            />
          ))}
        </>
      )}

      {node.kind === 'control' && (
        <div className="field-note">
          {node.control === 'branch'
            ? 'A decision’s conditions and paths are not editable here yet; ask for a change with “change something”.'
            : 'What a loop repeats over is not editable here yet; ask for a change with “change something”.'}
        </div>
      )}

      <div className="editor-actions">
        <button className="ghost" onClick={onCancel}>
          cancel
        </button>
        <button className="primary" disabled={blocked || configBlocked} onClick={save}>
          save
        </button>
      </div>
      {(blocked || configBlocked) && <div className="field-error">Fix the marked values first.</div>}
      {!blocked && Object.entries(rows).some(([, row]) => row.mode !== 'unset') && (
        <div className="field-note">
          Saved as:{' '}
          {results
            .filter(([, r]) => r.binding !== undefined)
            .map(([name, r]) => `${name} = ${describeBinding(r.binding as Binding)}`)
            .join(' · ')}
        </div>
      )}
    </div>
  )
}
