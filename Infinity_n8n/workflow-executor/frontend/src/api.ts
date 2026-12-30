/**
 * Talking to the executor, and the polling loop.
 *
 * There is no socket here. The run state already contains everything the UI
 * shows -- every node's status, resolved inputs, output, log tail and timings --
 * so one GET returns the whole picture and this diffs it.
 *
 * Two things make that cheap enough to do twice a second:
 *
 * `revision` is compared before any state is set. It moves only when something
 * actually changed, so during a ninety-second model call almost every poll is a
 * no-op and React never re-renders.
 *
 * The interval backs off once the run is finished. A terminal run cannot change,
 * and hammering it forever would be the one thing that made polling look like
 * the wrong choice.
 */

import { useCallback, useEffect, useRef, useState } from 'react'
import type {
  AgentSpec,
  AgentSummary,
  InvokeResult,
  RunState,
  RunSummary,
  ValidationIssue,
} from './types'
import { isTerminal } from './types'
import type { Workflow } from './graph'

const ACTIVE_MS = 500
const IDLE_MS = 3000

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { 'content-type': 'application/json', ...(init?.headers ?? {}) },
  })
  if (!response.ok) {
    let detail: unknown = await response.text()
    try {
      detail = JSON.parse(detail as string)
    } catch {
      /* the body was not JSON; the text is the best we have */
    }
    throw new ApiError(response.status, detail)
  }
  return (await response.json()) as T
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public detail: unknown,
  ) {
    super(`request failed with ${status}`)
  }

  /** Validation issues, when the failure was a graph the executor refused. */
  get issues(): ValidationIssue[] {
    const detail = this.detail as { detail?: { issues?: ValidationIssue[] } }
    return detail?.detail?.issues ?? []
  }

  get message(): string {
    const detail = this.detail as {
      detail?: { message?: string } | string
    }
    if (typeof detail?.detail === 'string') return detail.detail
    if (detail?.detail?.message) return detail.detail.message
    return `request failed with ${this.status}`
  }
}

export const api = {
  health: () => request<Record<string, unknown>>('/health'),
  agents: () => request<AgentSummary[]>('/agents'),
  agent: (name: string) => request<AgentSpec>(`/agents/${name}`),

  invoke: (name: string, config: unknown, inputs: unknown) =>
    request<InvokeResult>(`/agents/${name}/invoke`, {
      method: 'POST',
      body: JSON.stringify({ config, inputs }),
    }),

  validate: (workflow: unknown) =>
    request<{ ok: boolean; errors: ValidationIssue[]; warnings: ValidationIssue[] }>(
      '/workflows/validate',
      { method: 'POST', body: JSON.stringify(workflow) },
    ),

  startRun: (workflow: unknown) =>
    request<{ run_id: string }>('/runs', {
      method: 'POST',
      body: JSON.stringify({ workflow }),
    }),

  runs: () => request<RunSummary[]>('/runs'),
  run: (runId: string) => request<RunState>(`/runs/${runId}`),
  /** The graph the run was started with; the run report reads loops and bindings from it. */
  runWorkflow: (runId: string) => request<Workflow>(`/runs/${runId}/workflow`),
  cancel: (runId: string) =>
    request<{ cancelled: boolean; reason?: string }>(`/runs/${runId}/cancel`, {
      method: 'POST',
    }),
}

/** Follows one run until it stops changing. */
export function useRunPolling(runId: string | null) {
  const [run, setRun] = useState<RunState | null>(null)
  const [error, setError] = useState<string | null>(null)
  const revision = useRef(-1)

  useEffect(() => {
    if (!runId) {
      setRun(null)
      revision.current = -1
      return
    }

    let stopped = false
    let timer: number | undefined

    const tick = async () => {
      if (stopped) return
      try {
        const next = await api.run(runId)
        setError(null)
        // The whole point of the revision: most polls during a slow node return
        // an identical run, and re-rendering it would be pure waste.
        if (next.revision !== revision.current) {
          revision.current = next.revision
          setRun(next)
        }
        timer = window.setTimeout(tick, isTerminal(next.status) ? IDLE_MS : ACTIVE_MS)
      } catch (exc) {
        setError(exc instanceof Error ? exc.message : String(exc))
        timer = window.setTimeout(tick, IDLE_MS)
      }
    }

    void tick()
    return () => {
      stopped = true
      if (timer) window.clearTimeout(timer)
    }
  }, [runId])

  const cancel = useCallback(async () => {
    if (runId) await api.cancel(runId)
  }, [runId])

  return { run, error, cancel }
}
