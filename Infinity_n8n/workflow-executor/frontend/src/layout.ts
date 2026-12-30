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
import {
  isContainer,
  nodeSubtitle,
  nodeTitle,
  type Workflow,
  type WorkflowNode,
} from './graph'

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

const NODE_WIDTH = 210
const NODE_HEIGHT = 64
const CONTAINER_PADDING = 28

const OPTIONS = {
  'elk.algorithm': 'layered',
  'elk.direction': 'DOWN',
  // Wide enough that parallel branches read as parallel rather than as a queue.
  'elk.spacing.nodeNode': '48',
  'elk.layered.spacing.nodeNodeBetweenLayers': '72',
  'elk.layered.considerModelOrder.strategy': 'NODE_AND_EDGES',
  'elk.hierarchyHandling': 'INCLUDE_CHILDREN',
  'elk.padding': `[top=${CONTAINER_PADDING + 18},left=${CONTAINER_PADDING},bottom=${CONTAINER_PADDING},right=${CONTAINER_PADDING}]`,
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
      return { id: node.id, width: NODE_WIDTH, height: NODE_HEIGHT }
    }
    return {
      id: node.id,
      children: children.map(build),
      layoutOptions: { 'elk.padding': OPTIONS['elk.padding'] },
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

export async function layout(
  workflow: Workflow,
): Promise<{ nodes: FlowNode[]; edges: FlowEdge[] }> {
  const graph = {
    id: 'root',
    layoutOptions: OPTIONS,
    children: buildTree(workflow),
    edges: workflow.edges.map((edge) => ({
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

  const edges: FlowEdge[] = workflow.edges.map((edge) => ({
    id: edge.id,
    source: edge.source,
    target: edge.target,
    animated: edge.kind === 'loop',
    label: edge.kind === 'case' ? `case ${edge.case ?? ''}` : edge.kind === 'default' ? 'else' : undefined,
    className: `edge-${edge.kind}`,
  }))

  return { nodes, edges }
}
