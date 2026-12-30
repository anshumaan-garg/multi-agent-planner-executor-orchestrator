/**
 * The planner's socket contract, from the UI's side.
 *
 * These mirror `shared/contracts/events.schema.json`, which is generated from
 * the pydantic models. They are written out by hand rather than generated
 * because only a fraction of the schema is actually consumed here, and a
 * hand-written subset that is read every day stays more honest than a generated
 * file nobody opens. To regenerate the full set:
 *
 *   cd shared && python -m infinity_shared.export
 *   npx json-schema-to-typescript contracts/events.schema.json
 */

export type Phase =
  | 'understanding'
  | 'researching'
  | 'clarifying'
  | 'designing'
  | 'validating'
  | 'done'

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
    /**
     * Blocks the planner found no real agent for: node id -> what the block
     * should do. Drawn grey and hatched; none of them can run yet.
     */
    imagined?: Record<string, string>
    [key: string]: unknown
  }
}

export interface ValidationIssue {
  code: string
  message: string
  node_id?: string | null
  field?: string | null
  severity: 'error' | 'warning'
}

export interface SearchResultItem {
  title: string
  url: string
  snippet?: string | null
  content?: string | null
}

export interface SearchBatch {
  query: string
  provider: string
  results: SearchResultItem[]
}

export interface QuestionOption {
  value: string
  label: string
  description?: string | null
}

export interface ClarificationQuestion {
  id: string
  text: string
  kind: 'choice' | 'text'
  options: QuestionOption[]
  multi: boolean
  optional: boolean
}

export interface Clarification {
  session_id: string
  question_id: string
  questions: ClarificationQuestion[]
  round: number
}

export interface SessionReady {
  session_id: string
  model: string
  thinking_supported: boolean
  agent_count: number
  search_provider?: string | null
}

/**
 * One input, output or config option of an agent, as GET /agents lists it for
 * the editor (planner/editing.py). `type` is one word: string, number,
 * integer, boolean, array, object or any.
 */
export interface FieldInfo {
  name: string
  type: string
  required: boolean
  nullable?: boolean
  description?: string
  default?: unknown
  enum?: unknown[]
  /** An output holding a whole reply or record. */
  bundle?: boolean
}

/**
 * One entry of the planner's GET /agents. `domain` is missing from planners
 * before 13 Dec 2026; `inputs`, `outputs` and `config` from planners before
 * 29 Dec 2026.
 */
export interface AgentInfo {
  name: string
  description: string
  tags: string[]
  domain?: string | null
  subdomain?: string | null
  inputs?: FieldInfo[]
  outputs?: FieldInfo[]
  config?: FieldInfo[]
  credential_types?: string[]
}

/** The answer of POST /workflows/check. */
export interface CheckResult {
  ok: boolean
  parsed: boolean
  errors: ValidationIssue[]
  warnings: ValidationIssue[]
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
