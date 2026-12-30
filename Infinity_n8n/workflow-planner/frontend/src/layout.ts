/**
 * Turning a workflow into a laid-out React Flow graph.
 *
 * The planner deliberately does not emit canvas positions -- they are advisory,
 * and every field in the emit schema is one more thing a small local model can
 * spend tokens getting wrong. So the layout happens here.
 *
 * ELK's layered algorithm is used rather than dagre because of one specific
 * property: it handles hierarchy. A `foreach` is a real container with children
 * inside it, and ELK lays the children out *within* the parent's box and sizes
 * the parent to fit. Dagre would need the container faked as a plain node and
 * the children positioned by hand.
 */

import type { Edge as FlowEdge, Node as FlowNode } from '@xyflow/react'
import { isContainer, nodeSubtitle, nodeTitle, type Workflow, type WorkflowNode } from './types'

// ELK is around 1.3MB of the bundle and nothing needs it until a graph exists,
// so it is loaded on first layout rather than at startup. The promise is cached
// so a second graph does not pay for the import again.
interface ElkLike {
  layout: (graph: unknown) => Promise<unknown>
}

let elkInstance: Promise<ElkLike> | null = null

function getElk(): Promise<ElkLike> {
  if (!elkInstance) {
    elkInstance = import('elkjs/lib/elk.bundled.js').then(
      (module) => new module.default() as unknown as ElkLike,
    )
  }
  return elkInstance
}

// Keep in step with .block in styles.css.
const NODE_WIDTH = 212
const NODE_HEIGHT = 92
/** One more line of text in a block (a decision's extra conditions). */
const LINE_HEIGHT = 18
const CONTAINER_PADDING = 20
/** Room for a container's header line above its children. */
const CONTAINER_HEADER = 26

/** A decision lists at most this many conditions; the rest are counted. */
export const MAX_CONDITIONS = 3

/** How many condition lines a decision block shows (0 for any other block). */
export function conditionLines(node: WorkflowNode): number {
  if (node.kind !== 'control' || node.control !== 'branch') return 0
  const count = node.cases.length
  return count > MAX_CONDITIONS ? MAX_CONDITIONS + 1 : count
}

function blockHeight(node: WorkflowNode): number {
  return NODE_HEIGHT + Math.max(0, conditionLines(node) - 1) * LINE_HEIGHT
}

// ELK does not pass these down to a container's children, so each container
// gets them again; without that, blocks inside a loop sat 20px apart.
const SPACING = {
  // Left to right, like a flow chart read in order: step 1 on the left.
  'elk.direction': 'RIGHT',
  // Tight enough that a long flow still reads at a useful size; the lines
  // between layers carry only short labels ("yes", "no", "1", "else").
  'elk.spacing.nodeNode': '32',
  'elk.layered.spacing.nodeNodeBetweenLayers': '64',
  'elk.layered.considerModelOrder.strategy': 'NODE_AND_EDGES',
}

const OPTIONS = {
  'elk.algorithm': 'layered',
  ...SPACING,
  'elk.hierarchyHandling': 'INCLUDE_CHILDREN',
  'elk.padding': `[top=${CONTAINER_PADDING + CONTAINER_HEADER},left=${CONTAINER_PADDING},bottom=${CONTAINER_PADDING},right=${CONTAINER_PADDING}]`,
}

interface ElkNode {
  id: string
  width?: number
  height?: number
  children?: ElkNode[]
  layoutOptions?: Record<string, string>
  x?: number
  y?: number
}

function buildTree(workflow: Workflow): ElkNode[] {
  const byParent = new Map<string | null, WorkflowNode[]>()
  for (const node of workflow.nodes) {
    const key = node.parent ?? null
    byParent.set(key, [...(byParent.get(key) ?? []), node])
  }

  const build = (node: WorkflowNode): ElkNode => {
    const children = byParent.get(node.id) ?? []
    if (!children.length) {
      return { id: node.id, width: NODE_WIDTH, height: blockHeight(node) }
    }
    return {
      id: node.id,
      children: children.map(build),
      layoutOptions: { ...SPACING, 'elk.padding': OPTIONS['elk.padding'] },
    }
  }

  return (byParent.get(null) ?? []).map(build)
}

/** ELK reports child coordinates relative to the parent, which React Flow also expects. */
function collect(nodes: ElkNode[], into: Map<string, { x: number; y: number; w: number; h: number }>) {
  for (const node of nodes) {
    into.set(node.id, {
      x: node.x ?? 0,
      y: node.y ?? 0,
      w: node.width ?? NODE_WIDTH,
      h: node.height ?? NODE_HEIGHT,
    })
    if (node.children) collect(node.children, into)
  }
}

type WorkflowEdge = Workflow['edges'][number]

/**
 * The lines the canvas draws: the workflow's own, one from each decision to
 * each place it can go, and no shortcuts.
 */
function linesToDraw(workflow: Workflow): WorkflowEdge[] {
  return withoutShortcuts(withDecisionLines(workflow))
}

/**
 * The workflow's lines plus one from each decision to each place it can go.
 *
 * The planner asks the model for no lines at all and draws only data lines
 * itself, so without this a decision would sit there with nothing leaving it.
 * Conditions that lead to the same block share one line (labelled "3, 4"). A
 * data line between a decision and one of its targets is replaced by the
 * labelled path, so the pair is not drawn twice.
 */
function withDecisionLines(workflow: Workflow): WorkflowEdge[] {
  const ids = new Set(workflow.nodes.map((node) => node.id))
  const paths: WorkflowEdge[] = []
  for (const node of workflow.nodes) {
    if (node.kind !== 'control' || node.control !== 'branch') continue
    const exits: { target: string; kind: 'case' | 'default'; case?: number }[] = [
      ...node.cases.map((c, index) => ({ target: c.target, kind: 'case' as const, case: index })),
      ...(node.default ? [{ target: node.default, kind: 'default' as const }] : []),
    ]
    const seen = new Set<string>()
    for (const exit of exits) {
      if (seen.has(exit.target) || !ids.has(exit.target)) continue
      seen.add(exit.target)
      paths.push({ id: `${node.id}__to__${exit.target}`, source: node.id, ...exit })
    }
  }

  const pair = (edge: WorkflowEdge) => `${edge.source}->${edge.target}`
  const drawn = new Set(workflow.edges.filter((e) => e.kind !== 'data').map(pair))
  const missing = paths.filter((path) => !drawn.has(pair(path)))
  const replaced = new Set(missing.map(pair))
  const taken = new Set(workflow.edges.map((edge) => edge.id))

  return [
    ...workflow.edges.filter((edge) => edge.kind !== 'data' || !replaced.has(pair(edge))),
    ...missing.filter((path) => !taken.has(path.id)),
  ]
}

/**
 * Drop a data line when the flow already leads from its start to its end by a
 * longer way. "Convert" feeding "Pay" directly, when Pay already comes after
 * Convert -> Categorise -> Decision, only adds a line that crosses the others.
 * The run order does not change (it comes from the data), and the inspector
 * still says where each input comes from.
 */
function withoutShortcuts(lines: WorkflowEdge[]): WorkflowEdge[] {
  const out = new Map<string, WorkflowEdge[]>()
  for (const line of lines) out.set(line.source, [...(out.get(line.source) ?? []), line])

  const otherWay = (skip: WorkflowEdge): boolean => {
    const seen = new Set([skip.source])
    const queue = [skip.source]
    for (let index = 0; index < queue.length; index++) {
      for (const line of out.get(queue[index]) ?? []) {
        if (line === skip || seen.has(line.target)) continue
        if (line.target === skip.target) return true
        seen.add(line.target)
        queue.push(line.target)
      }
    }
    return false
  }

  return lines.filter((line) => line.kind !== 'data' || !otherWay(line))
}

export async function layout(
  workflow: Workflow,
): Promise<{ nodes: FlowNode[]; edges: FlowEdge[] }> {
  const lines = linesToDraw(workflow)
  const graph = {
    id: 'root',
    layoutOptions: OPTIONS,
    children: buildTree(workflow),
    edges: lines.map((edge) => ({
      id: edge.id,
      sources: [edge.source],
      targets: [edge.target],
    })),
  }

  let placed = new Map<string, { x: number; y: number; w: number; h: number }>()
  try {
    const elk = await getElk()
    const result = (await elk.layout(graph)) as ElkNode
    collect(result.children ?? [], placed)
  } catch {
    // A layout failure should not blank the canvas -- a rough grid is far more
    // useful than an empty panel and a console error.
    placed = new Map(
      workflow.nodes.map((node, index) => [
        node.id,
        { x: (index % 3) * 260, y: Math.floor(index / 3) * 140, w: NODE_WIDTH, h: NODE_HEIGHT },
      ]),
    )
  }

  const nodes: FlowNode[] = workflow.nodes.map((node) => {
    const box = placed.get(node.id) ?? { x: 0, y: 0, w: NODE_WIDTH, h: NODE_HEIGHT }
    const container = isContainer(node)

    return {
      id: node.id,
      type: container ? 'container' : 'block',
      position: { x: box.x, y: box.y },
      parentId: node.parent ?? undefined,
      extent: node.parent ? ('parent' as const) : undefined,
      // Containers must be drawn before their children or React Flow renders
      // the child at the wrong offset on the first frame.
      style: container ? { width: box.w, height: box.h } : undefined,
      data: {
        node,
        title: nodeTitle(node),
        subtitle: nodeSubtitle(node),
      },
    }
  })

  // Children have to come after their parent in the array for React Flow's
  // parent/extent handling to resolve.
  nodes.sort((a, b) => (a.parentId ? 1 : 0) - (b.parentId ? 1 : 0))

  const edges: FlowEdge[] = lines.map((edge) => ({
    id: edge.id,
    source: edge.source,
    target: edge.target,
    // A decision's paths use the 'path' edge in GraphCanvas.tsx, which puts the
    // label next to the block the path leads to.
    type: edge.kind === 'case' || edge.kind === 'default' ? 'path' : 'smoothstep',
    animated: edge.kind === 'loop',
    label: edgeLabel(workflow, edge),
    className: `edge-${edge.kind}`,
  }))

  return { nodes, edges }
}

/**
 * A decision's paths carry short labels; the conditions themselves are written
 * on the decision block, where there is room for them. One condition reads as a
 * question, "yes" or "no"; several are numbered in the order the block lists
 * them, with "else" for the default. A line shared by several conditions names
 * them all ("3, 4").
 */
function edgeLabel(workflow: Workflow, edge: WorkflowEdge): string | undefined {
  if (edge.kind !== 'case' && edge.kind !== 'default') return undefined
  const branch = workflow.nodes.find((node) => node.id === edge.source)
  if (branch?.kind !== 'control' || branch.control !== 'branch') {
    return edge.kind === 'default' ? 'else' : String((edge.case ?? 0) + 1)
  }
  const single = branch.cases.length === 1
  const names = branch.cases.flatMap((c, index) =>
    c.target === edge.target ? [single ? 'yes' : String(index + 1)] : [],
  )
  if (branch.default === edge.target) names.push(single ? 'no' : 'else')
  return names.join(', ') || undefined
}
