/**
 * The workflow graph, as this UI reads it.
 *
 * Duplicated from the planner UI rather than shared through a package. These are
 * two independent apps that happen to render the same format; a shared frontend
 * package would couple two otherwise-separate projects for the sake of a hundred
 * lines, and the format itself is pinned by the committed JSON Schema either way.
 */

export interface Ref {
  from: string
  path: string
}

export interface LiteralValue {
  value: unknown
}

/** A bare scalar is shorthand for a literal; a bare string is a template. */
export type Binding = Ref | LiteralValue | string | number | boolean

export interface Position {
  x: number
  y: number
}

export interface BaseNode {
  id: string
  label?: string | null
  parent?: string | null
  position?: Position | null
}

export interface AgentNode extends BaseNode {
  kind: 'agent'
  agent: string
  agent_version?: string | null
  config?: Record<string, unknown>
  inputs?: Record<string, Binding>
  credential_id?: string | null
  retry?: { max: number; backoff_s: number }
  timeout_s?: number | null
  on_error?: string
}

export interface BranchNode extends BaseNode {
  kind: 'control'
  control: 'branch'
  inputs?: Record<string, Binding>
  cases: { when: string; target: string }[]
  default?: string | null
}

export interface ForeachNode extends BaseNode {
  kind: 'control'
  control: 'foreach'
  over: Ref
  collect_as: string
  max_concurrency: number
  max_items: number
}

export interface WhileNode extends BaseNode {
  kind: 'control'
  control: 'while'
  inputs?: Record<string, Binding>
  cond: string
  max_iterations: number
}

export type WorkflowNode = AgentNode | BranchNode | ForeachNode | WhileNode

export interface Edge {
  id: string
  source: string
  target: string
  kind: 'data' | 'case' | 'default' | 'loop'
  case?: number | null
}

export interface Workflow {
  version: string
  id: string
  name: string
  description?: string | null
  nodes: WorkflowNode[]
  edges: Edge[]
  credentials?: { id: string; type: string; label?: string | null }[]
  meta?: {
    layout?: string
    assumptions?: string[]
    open_questions?: string[]
    [key: string]: unknown
  }
}


/** True for control nodes, which the canvas draws differently. */
export function isControl(
  node: WorkflowNode,
): node is BranchNode | ForeachNode | WhileNode {
  return node.kind === 'control'
}

/** Containers are drawn as boxes their children sit inside. */
export function isContainer(node: WorkflowNode): boolean {
  return isControl(node) && (node.control === 'foreach' || node.control === 'while')
}

export function nodeTitle(node: WorkflowNode): string {
  if (node.label) return node.label
  return node.kind === 'agent' ? node.agent : node.control
}

export function nodeSubtitle(node: WorkflowNode): string {
  switch (node.kind) {
    case 'agent':
      return node.agent
    case 'control':
      switch (node.control) {
        case 'branch':
          return `${node.cases.length} case${node.cases.length === 1 ? '' : 's'}`
        case 'foreach':
          return `each of ${node.over.from}.${node.over.path}`
        case 'while':
          return `until: ${node.cond}`
      }
  }
}
