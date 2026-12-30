/**
 * Colour on the canvas has one job: which business area a block belongs to.
 *
 * The hues and their order are a validated categorical palette, checked for
 * colour-blind separation in light and dark mode against this page's own
 * surfaces (13 Dec 2026). An area keeps its colour whatever else is on the
 * canvas: colour follows the area, never its position on screen.
 *
 * Decisions and loops are not areas, so they get a neutral colour and their own
 * shape. Problems keep the status red or amber, always with an icon and text.
 * In light mode four of the hues are under 3:1 against white, so every block
 * also names its area in text, and the legend lists them -- colour is never the
 * only way to tell.
 *
 * The values live in styles.css as --area-1 ... --area-7.
 */

import type { AgentInfo, Workflow, WorkflowNode } from './types'

/** Fixed slots. The first three (general, ERP, finance) are the safest set. */
const SLOTS: Record<string, number> = {
  general: 1,
  erp: 2,
  fintech: 3,
  ecommerce: 4,
  healthcare: 5,
  logistics: 6,
  edtech: 7,
}

const NAMES: Record<string, string> = {
  general: 'General',
  erp: 'ERP',
  fintech: 'Finance',
  ecommerce: 'E-commerce',
  healthcare: 'Healthcare',
  logistics: 'Logistics',
  edtech: 'Education',
  other: 'Other',
}

export interface Area {
  /** Key for grouping: a known domain, or "other". */
  key: string
  name: string
  /** e.g. "payments", shown beside the area name. */
  detail: string | null
  /** A CSS colour (a variable), usable in styles and in the mini-map. */
  colour: string
}

export const OTHER: Area = { key: 'other', name: NAMES.other, detail: null, colour: 'var(--area-other)' }

/** The order areas are listed in the legend: by slot, "other" last. */
export function areaRank(key: string): number {
  return SLOTS[key] ?? 99
}

export function areaOf(agent: AgentInfo | undefined): Area {
  if (!agent) return OTHER
  // A planner older than 13 Dec 2026 sends no domain at all; then a domain
  // agent's first matching tag names it. No domain means general-purpose.
  const domain =
    agent.domain !== undefined
      ? (agent.domain ?? 'general')
      : (agent.tags.find((tag) => tag in SLOTS) ?? 'general')
  const slot = SLOTS[domain]
  if (!slot) return OTHER
  return {
    key: domain,
    name: NAMES[domain],
    detail: agent.subdomain ?? null,
    colour: `var(--area-${slot})`,
  }
}

/**
 * Step numbers: the order the blocks can run in, from the lines between them,
 * the branches' paths and the loops' contents. Blocks that can run side by side
 * get consecutive numbers in the order the workflow lists them.
 */
export function runOrder(workflow: Workflow): Map<string, number> {
  const ids = workflow.nodes.map((node) => node.id)
  const position = new Map(ids.map((id, index) => [id, index]))
  const waiting = new Map(ids.map((id) => [id, 0]))
  const after = new Map<string, string[]>(ids.map((id) => [id, []]))

  for (const [from, to] of mustRunBefore(workflow)) {
    if (from === to || !waiting.has(from) || !waiting.has(to)) continue
    after.get(from)!.push(to)
    waiting.set(to, waiting.get(to)! + 1)
  }

  const order = new Map<string, number>()
  let ready = ids.filter((id) => waiting.get(id) === 0)
  while (ready.length) {
    ready.sort((a, b) => position.get(a)! - position.get(b)!)
    const id = ready.shift()!
    order.set(id, order.size + 1)
    for (const next of after.get(id)!) {
      waiting.set(next, waiting.get(next)! - 1)
      if (waiting.get(next) === 0) ready.push(next)
    }
  }
  // A cycle cannot pass the planner's checks, but number the rest anyway.
  for (const id of ids) if (!order.has(id)) order.set(id, order.size + 1)
  return order
}

/** Pairs [a, b] where block a must run before block b. */
function mustRunBefore(workflow: Workflow): [string, string][] {
  const pairs: [string, string][] = workflow.edges.map((edge) => [edge.source, edge.target])
  for (const node of workflow.nodes) {
    if (node.parent) pairs.push([node.parent, node.id])
    if (node.kind === 'control' && node.control === 'branch') {
      const targets = [...node.cases.map((path) => path.target), node.default]
      for (const target of targets) if (target) pairs.push([node.id, target])
    }
  }
  return pairs
}

/** What a control block is called on the canvas, with its glyph. */
export function controlName(node: WorkflowNode): string | null {
  if (node.kind !== 'control') return null
  switch (node.control) {
    case 'branch':
      return '◆ Decision'
    case 'foreach':
      return '⟳ Repeat for each'
    case 'while':
      return '⟳ Repeat while'
  }
}
