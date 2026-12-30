/**
 * The executor's HTTP contract, from the UI's side.
 *
 * Mirrors `shared/contracts/run.schema.json` and the agent manifest. The graph
 * types are duplicated from the planner UI deliberately: these are two separate
 * apps that happen to render the same format, and wiring a shared frontend
 * package between them would couple two projects that are otherwise independent
 * for the sake of eighty lines.
 */

export type NodeStatus =
  | 'pending'
  | 'running'
  | 'succeeded'
  | 'failed'
  | 'skipped'
  | 'cancelled'

export type RunStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled'

export interface LogLine {
  ts: number
  level: 'debug' | 'info' | 'warning' | 'error'
  message: string
}

export interface Progress {
  done: number
  total: number | null
}

export interface NodeState {
  node_id: string
  agent: string | null
  status: NodeStatus
  attempt: number
  iteration: number | null
  started_at: number | null
  ended_at: number | null
  resolved_inputs: Record<string, unknown> | null
  output: unknown
  error: string | null
  logs: LogLine[]
  progress: Progress | null
}

export interface RunState {
  run_id: string
  workflow_id: string
  workflow_name: string
  status: RunStatus
  /** Bumped on every mutation, so an unchanged poll can skip re-rendering. */
  revision: number
  started_at: number | null
  ended_at: number | null
  nodes: Record<string, NodeState>
  error: string | null
}

export interface RunSummary {
  run_id: string
  workflow_id: string
  workflow_name: string
  status: RunStatus
  revision: number
  started_at: number | null
  ended_at: number | null
  duration_ms: number | null
  counts: Record<string, number>
}

export interface JsonSchema {
  type?: string
  title?: string
  description?: string
  properties?: Record<string, JsonSchema>
  required?: string[]
  items?: JsonSchema
  enum?: unknown[]
  default?: unknown
  anyOf?: JsonSchema[]
  minimum?: number
  maximum?: number
  [key: string]: unknown
}

export interface AgentSpec {
  name: string
  version: string
  description: string
  tags: string[]
  config_schema: JsonSchema
  input_schema: JsonSchema
  output_schema: JsonSchema
  credential_types: string[]
  deprecated: boolean
}

export interface AgentSummary {
  name: string
  version: string
  description: string
  tags: string[]
  deprecated: boolean
}

export interface InvokeResult {
  ok: boolean
  output?: unknown
  error?: string
  error_type?: string
  logs: { kind: string; message?: string; done?: number; total?: number; level?: string }[]
}

export interface ValidationIssue {
  code: string
  message: string
  node_id?: string | null
  field?: string | null
  severity: 'error' | 'warning'
}

export function durationOf(node: NodeState): number | null {
  if (node.started_at == null) return null
  const end = node.ended_at ?? Date.now() / 1000
  return (end - node.started_at) * 1000
}

export function isTerminal(status: RunStatus): boolean {
  return status === 'succeeded' || status === 'failed' || status === 'cancelled'
}
