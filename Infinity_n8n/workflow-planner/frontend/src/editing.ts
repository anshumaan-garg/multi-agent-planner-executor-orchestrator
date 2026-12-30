/**
 * Editing a workflow by hand: pure functions from one workflow to the next.
 *
 * Every function returns a new workflow and leaves the one it was given alone,
 * so the page can keep the earlier ones for undo. None of them checks the
 * result: after each edit the page asks the planner (POST /workflows/check),
 * which runs the same checker the planner uses on its own designs.
 *
 * Lines between blocks matter here. The run order follows the data a block
 * reads, but also the "data" lines drawn between blocks (shared/infinity_shared
 * /graph/deps.py), and the canvas numbers the steps from the lines. So adding a
 * block "after" another draws a line to it, and a block put between two others
 * takes over the line that joined them.
 */

import { runOrder } from './areas'
import type { Binding, Edge, LiteralValue, Ref, Workflow, WorkflowNode } from './types'

/** `{{ node.output.path }}` in a text binding; the same pattern the server uses. */
export const TEMPLATE_RE =
  /\{\{\s*([A-Za-z_][A-Za-z0-9_-]*)\.((?:output|item|index)(?:\.[A-Za-z0-9_-]+)*)\s*\}\}/g

const MAX_NAME = 60

/**
 * A name made safe as both a block id and an agent name: lower case, letters,
 * digits and _, starting with a letter. "Request approval!" -> "request_approval".
 */
export function safeName(text: string): string {
  let name = text
    .toLowerCase()
    .replace(/[^a-z0-9_]+/g, '_')
    .replace(/_+/g, '_')
    .replace(/^_+|_+$/g, '')
  if (!name) return ''
  if (!/^[a-z]/.test(name)) name = `block_${name}`
  return name.slice(0, MAX_NAME).replace(/_+$/, '')
}

export function uniqueId(base: string, taken: Set<string>): string {
  if (!taken.has(base)) return base
  for (let n = 2; ; n += 1) {
    const candidate = `${base}_${n}`
    if (!taken.has(candidate)) return candidate
  }
}

/** Short words written in capitals in a label. */
const ACRONYMS = new Set(['llm', 'http', 'fx', 'erp', 'npi', 'iban', 'hl7', 'phi', 'eta', 'api', 'url', 'id'])

/** "fetch_page" -> "Fetch page", "llm_classify" -> "LLM classify", for a block's first label. */
export function humanize(name: string): string {
  const words = name
    .replace(/[_.-]+/g, ' ')
    .trim()
    .split(/\s+/)
    .map((word) => (ACRONYMS.has(word.toLowerCase()) ? word.toUpperCase() : word))
    .join(' ')
  return words ? words[0].toUpperCase() + words.slice(1) : name
}

function copy(workflow: Workflow): Workflow {
  return structuredClone(workflow)
}

// ---------------------------------------------------------------- bindings

export function isRef(binding: unknown): binding is Ref {
  return binding !== null && typeof binding === 'object' && 'from' in binding && 'path' in binding
}

export function isLiteral(binding: unknown): binding is LiteralValue {
  return binding !== null && typeof binding === 'object' && 'value' in binding && !('from' in binding)
}

export function isTemplate(binding: unknown): binding is string {
  return typeof binding === 'string' && binding.includes('{{')
}

/** Every value a binding reads from another block. */
export function refsOf(binding: unknown): Ref[] {
  if (isRef(binding)) return [binding]
  if (typeof binding !== 'string') return []
  return [...binding.matchAll(TEMPLATE_RE)].map((match) => ({ from: match[1], path: match[2] }))
}

export function inputsOf(node: WorkflowNode): Record<string, Binding> {
  return 'inputs' in node ? (node.inputs ?? {}) : {}
}

/** The blocks a block reads from, by id. */
export function sourcesOf(node: WorkflowNode): Set<string> {
  const found = new Set<string>()
  for (const binding of Object.values(inputsOf(node))) for (const ref of refsOf(binding)) found.add(ref.from)
  if (node.kind === 'control' && node.control === 'foreach') found.add(node.over.from)
  found.delete(node.id)
  return found
}

/** One line for a binding, as the inspector writes it. */
export function describeBinding(binding: Binding): string {
  if (isRef(binding)) return `${binding.from}.${binding.path}`
  if (isLiteral(binding)) return JSON.stringify(binding.value)
  if (typeof binding === 'string') return binding
  return JSON.stringify(binding)
}

// ------------------------------------------------------------------- order

/** The blocks directly inside `parent` (null: the top level), in run order. */
export function siblingsInOrder(workflow: Workflow, parent: string | null): string[] {
  const steps = runOrder(workflow)
  return workflow.nodes
    .filter((node) => (node.parent ?? null) === parent)
    .map((node) => node.id)
    .sort((a, b) => (steps.get(a) ?? 0) - (steps.get(b) ?? 0))
}

/** The loops a block sits inside, innermost first. */
export function enclosingLoops(workflow: Workflow, node: WorkflowNode): WorkflowNode[] {
  const byId = new Map(workflow.nodes.map((n) => [n.id, n]))
  const loops: WorkflowNode[] = []
  let parent = node.parent ? byId.get(node.parent) : undefined
  while (parent && !loops.includes(parent)) {
    loops.push(parent)
    parent = parent.parent ? byId.get(parent.parent) : undefined
  }
  return loops
}

/**
 * The blocks `node` may read from: those that run before it at its own level or
 * in a level around it. A block inside a loop is not offered to one outside it
 * (read the loop's collected results instead).
 */
export function readableSources(workflow: Workflow, node: WorkflowNode): WorkflowNode[] {
  const steps = runOrder(workflow)
  const own = steps.get(node.id) ?? Number.MAX_SAFE_INTEGER
  const scopes = new Set<string | null>([null, ...enclosingLoops(workflow, node).map((loop) => loop.id)])
  scopes.add(node.parent ?? null)
  return workflow.nodes
    .filter((other) => other.id !== node.id && scopes.has(other.parent ?? null))
    .filter((other) => (steps.get(other.id) ?? 0) < own)
    .sort((a, b) => (steps.get(a.id) ?? 0) - (steps.get(b.id) ?? 0))
}

// ------------------------------------------------------------------- lines

function lineId(source: string, target: string, taken: Set<string>): string {
  return uniqueId(`${source}_to_${target}`, taken)
}

/**
 * Draw a data line wherever a block reads another one at the same level and
 * none is drawn yet: the canvas draws only lines, and numbers steps by them.
 */
export function joinByData(workflow: Workflow): Workflow {
  const byId = new Map(workflow.nodes.map((node) => [node.id, node]))
  const joined = new Set(workflow.edges.map((edge) => `${edge.source}>${edge.target}`))
  const taken = new Set(workflow.edges.map((edge) => edge.id))
  const added: Edge[] = []
  for (const node of workflow.nodes) {
    for (const source of [...sourcesOf(node)].sort()) {
      const other = byId.get(source)
      if (!other || (other.parent ?? null) !== (node.parent ?? null)) continue
      if (joined.has(`${source}>${node.id}`)) continue
      const id = lineId(source, node.id, taken)
      added.push({ id, source, target: node.id, kind: 'data' })
      joined.add(`${source}>${node.id}`)
      taken.add(id)
    }
  }
  return added.length ? { ...workflow, edges: [...workflow.edges, ...added] } : workflow
}

/**
 * Take a block out of the chain of data lines: lines into and out of it are
 * removed, and each block before it is joined to each block after it.
 * Decision paths (case and default lines) are left alone.
 */
function detach(workflow: Workflow, id: string): Workflow {
  const into = workflow.edges.filter((edge) => edge.target === id && edge.kind === 'data').map((e) => e.source)
  const outOf = workflow.edges.filter((edge) => edge.source === id && edge.kind === 'data').map((e) => e.target)
  const byId = new Map(workflow.nodes.map((node) => [node.id, node]))
  const kept = workflow.edges.filter((edge) => !(edge.kind === 'data' && (edge.source === id || edge.target === id)))
  const joined = new Set(kept.map((edge) => `${edge.source}>${edge.target}`))
  const taken = new Set(kept.map((edge) => edge.id))
  for (const before of into) {
    for (const after of outOf) {
      if (before === after || joined.has(`${before}>${after}`)) continue
      if ((byId.get(before)?.parent ?? null) !== (byId.get(after)?.parent ?? null)) continue
      const lid = lineId(before, after, taken)
      kept.push({ id: lid, source: before, target: after, kind: 'data' })
      joined.add(`${before}>${after}`)
      taken.add(lid)
    }
  }
  return { ...workflow, edges: kept }
}

// --------------------------------------------------------------- placement

/** Where a new or moved block goes: just after a block, or first at a level. */
export interface Placement {
  /** The block it follows, or null for "first". */
  after: string | null
  /** The loop it is inside, or null for the top level. */
  parent: string | null
}

/** Put a block in, after `placement.after`, taking over that block's outgoing data lines. */
export function insertNode(workflow: Workflow, node: WorkflowNode, placement: Placement): Workflow {
  const next = copy(workflow)
  const placed = structuredClone(node) as WorkflowNode
  if (placement.parent) placed.parent = placement.parent
  else delete placed.parent

  const nodes = next.nodes
  const anchor = placement.after ?? placement.parent
  const at = anchor ? nodes.findIndex((n) => n.id === anchor) + 1 : 0
  nodes.splice(at, 0, placed)

  const taken = new Set(next.edges.map((edge) => edge.id))
  const level = (id: string) => nodes.find((n) => n.id === id)?.parent ?? null
  if (placement.after) {
    // In between: what followed the anchor now follows the new block.
    next.edges = next.edges.map((edge) => {
      if (edge.source !== placement.after || edge.kind !== 'data' || level(edge.target) !== (placement.parent ?? null)) {
        return edge
      }
      const id = lineId(placed.id, edge.target, taken)
      taken.add(id)
      return { ...edge, id, source: placed.id }
    })
    const id = lineId(placement.after, placed.id, taken)
    next.edges.push({ id, source: placement.after, target: placed.id, kind: 'data' })
  } else {
    // First at its level: it goes before what was first.
    const first = siblingsInOrder(workflow, placement.parent)[0]
    if (first) next.edges.push({ id: lineId(placed.id, first, taken), source: placed.id, target: first, kind: 'data' })
  }
  return next
}

/** A new block, ready to be placed. Its inputs are filled in afterwards. */
export function newAgentNode(workflow: Workflow, agent: string, label: string, id?: string): WorkflowNode {
  const taken = new Set(workflow.nodes.map((node) => node.id))
  return {
    id: uniqueId(id || safeName(agent) || 'block', taken),
    kind: 'agent',
    agent,
    label: label.trim() || humanize(agent),
    inputs: {},
  }
}

/**
 * Add an imagined block: a block nobody has built yet, listed in
 * `meta.imagined` with what it should do, exactly as the planner marks its own.
 * Its id and agent name are the same, as the planner's are.
 */
export function addImagined(
  workflow: Workflow,
  name: string,
  does: string,
  label: string,
  placement: Placement,
): { workflow: Workflow; id: string } {
  const taken = new Set(workflow.nodes.map((node) => node.id))
  const id = uniqueId(safeName(name) || 'imagined_block', taken)
  const node: WorkflowNode = { id, kind: 'agent', agent: id, label: label.trim() || humanize(id), inputs: {} }
  const next = insertNode(workflow, node, placement)
  next.meta = { ...(next.meta ?? {}), imagined: { ...(next.meta?.imagined ?? {}), [id]: does.trim() } }
  return { workflow: next, id }
}

/** Replace one block (same id), and what it should do if it is imagined. */
export function replaceNode(workflow: Workflow, node: WorkflowNode, imagined?: string): Workflow {
  const next = copy(workflow)
  next.nodes = next.nodes.map((n) => (n.id === node.id ? structuredClone(node) : n))
  if (imagined !== undefined && next.meta?.imagined && node.id in next.meta.imagined) {
    next.meta.imagined = { ...next.meta.imagined, [node.id]: imagined.trim() }
  }
  return next
}

// ------------------------------------------------------------------ delete

/**
 * What deleting a block would do to the rest, in words: each input that
 * loses its value, each decision path that goes, each block moved out of a loop.
 */
export function deleteEffects(workflow: Workflow, id: string): string[] {
  return deleteBlock(workflow, id).lost
}

export function deleteBlock(workflow: Workflow, id: string): { workflow: Workflow; lost: string[] } {
  const lost: string[] = []
  const gone = workflow.nodes.find((node) => node.id === id)
  if (!gone) return { workflow, lost }
  let next = detach(copy(workflow), id)

  next.nodes = next.nodes
    .filter((node) => node.id !== id)
    .map((node) => {
      const changed = structuredClone(node) as WorkflowNode
      if (changed.parent === id) {
        // A loop's blocks stay, one level up.
        if (gone.parent) changed.parent = gone.parent
        else delete changed.parent
        lost.push(`${changed.id} is moved out of the deleted loop`)
      }
      if ('inputs' in changed && changed.inputs) {
        for (const [name, binding] of Object.entries(changed.inputs)) {
          if (refsOf(binding).some((ref) => ref.from === id)) {
            delete changed.inputs[name]
            lost.push(`${changed.id}.${name} loses its input (it read ${describeBinding(binding)})`)
          }
        }
      }
      if (changed.kind === 'control' && changed.control === 'foreach' && changed.over.from === id) {
        lost.push(`${changed.id} repeats over ${id}'s output: choose another list for it`)
      }
      if (changed.kind === 'control' && changed.control === 'branch') {
        const before = changed.cases.length
        changed.cases = changed.cases.filter((path) => path.target !== id)
        if (changed.cases.length < before) lost.push(`decision ${changed.id} loses its path to ${id}`)
        if (changed.cases.length === 0) lost.push(`decision ${changed.id} has no path left: delete it or give it one`)
        if (changed.default === id) {
          changed.default = null
          lost.push(`decision ${changed.id} loses its "otherwise" path`)
        }
      }
      if (changed.kind === 'agent' && changed.on_error === `route:${id}`) {
        changed.on_error = 'fail'
        lost.push(`${changed.id} now stops the run on an error instead of going to ${id}`)
      }
      return changed
    })
  next.edges = next.edges.filter((edge) => edge.source !== id && edge.target !== id)
  if (next.meta?.imagined && id in next.meta.imagined) {
    const imagined = { ...next.meta.imagined }
    delete imagined[id]
    next.meta = { ...next.meta, imagined }
  }
  next = joinByData(next)
  return { workflow: next, lost }
}

// -------------------------------------------------------------------- move

/**
 * Move a block one place earlier (-1) or later (+1) among the blocks at its
 * level. Refused, with the reason, when the block reads the one it would jump
 * (or is read by it), since the data would put it straight back.
 */
export function moveBlock(
  workflow: Workflow,
  id: string,
  direction: -1 | 1,
): { workflow: Workflow; problem?: string } {
  const node = workflow.nodes.find((n) => n.id === id)
  if (!node) return { workflow, problem: `there is no block ${id}` }
  const parent = node.parent ?? null
  const siblings = siblingsInOrder(workflow, parent)
  const at = siblings.indexOf(id)
  const neighbour = siblings[at + direction]
  if (neighbour === undefined) {
    return { workflow, problem: `${id} is already the ${direction < 0 ? 'first' : 'last'} block at its level` }
  }
  const other = workflow.nodes.find((n) => n.id === neighbour)!
  if (direction < 0 && sourcesOf(node).has(neighbour)) {
    return { workflow, problem: `${id} reads from ${neighbour}, so it has to run after it` }
  }
  if (direction > 0 && sourcesOf(other).has(id)) {
    return { workflow, problem: `${neighbour} reads from ${id}, so ${id} has to run before it` }
  }
  const anchor = direction < 0 ? (siblings[at - 2] ?? null) : neighbour
  const detached = detach(workflow, id)
  const without = { ...detached, nodes: detached.nodes.filter((n) => n.id !== id) }
  return { workflow: insertNode(without, node, { after: anchor, parent }) }
}
