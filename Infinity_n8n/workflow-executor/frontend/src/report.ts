/**
 * The run report: what a finished (or running) run did, as plain data and as
 * three downloadable files.
 *
 * Everything here is a pure function of a `RunState`, the graph it ran (when it
 * is known) and a clock, so it can be tested without a browser and the page and
 * the downloaded files always agree. No React and no DOM in this file.
 *
 * Imports are type-only on purpose: the tests run this file directly with
 * Node's type stripping, which drops `import type` lines.
 */

import type { NodeState, NodeStatus, RunState, RunStatus } from './types'
import type { Workflow, WorkflowNode } from './graph'

// --------------------------------------------------------------------------- //
// Shapes
// --------------------------------------------------------------------------- //

export const STATUSES: NodeStatus[] = [
  'succeeded',
  'failed',
  'skipped',
  'cancelled',
  'running',
  'pending',
]

/** Paired with every status colour, so status never rests on colour alone. */
export const STATUS_ICON: Record<NodeStatus | RunStatus, string> = {
  succeeded: '✓',
  failed: '✕',
  skipped: '↷',
  cancelled: '⊘',
  running: '●',
  pending: '○',
  queued: '○',
}

export interface ReportSummary {
  workflowId: string
  workflowName: string
  runId: string
  status: RunStatus
  /** Epoch seconds, as the executor reports them. */
  startedAt: number | null
  endedAt: number | null
  durationMs: number | null
  steps: number
  counts: Record<NodeStatus, number>
  /** Extra attempts over all steps (a step that succeeded on its 2nd try adds 1). */
  retries: number
  error: string | null
  failedSteps: { id: string; error: string | null }[]
}

export interface TimelineRow {
  id: string
  label: string
  /** The agent's name, or the control kind (branch, foreach, while). */
  block: string
  status: NodeStatus
  /** 0 for top-level steps, 1 for a step inside a loop, and so on. */
  depth: number
  parent: string | null
  /** Milliseconds after the run started; null when the step never started. */
  startMs: number | null
  durationMs: number | null
  attempt: number
  error: string | null
}

export interface Timeline {
  rows: TimelineRow[]
  /** Length of the run on the shared axis, in milliseconds. */
  totalMs: number
  /** The axis runs from 0 to this; a round number at or above `totalMs`. */
  domainMs: number
  ticks: number[]
}

export interface FinalOutput {
  id: string
  label: string
  block: string
  status: NodeStatus
  output: unknown
  error: string | null
}

export interface RunReport {
  generatedAt: string
  summary: ReportSummary
  timeline: Timeline
  /** Null when the graph is not known, so the end points cannot be worked out. */
  finalOutputs: FinalOutput[] | null
  run: RunState
  workflow: Workflow | null
}

// --------------------------------------------------------------------------- //
// Reading the graph
// --------------------------------------------------------------------------- //

/** Same rule as `TEMPLATE_REF_RE` in shared/infinity_shared/graph/mapping.py. */
const TEMPLATE_REF = /\{\{\s*([A-Za-z_][A-Za-z0-9_-]*)\.(?:output|item|index)(?:\.[A-Za-z0-9_-]+)*\s*\}\}/g

/** Node ids a binding reads: `{"from": id}` refs and `{{ id.output.x }}` placeholders. */
export function refsIn(binding: unknown): string[] {
  if (typeof binding === 'string') {
    return [...binding.matchAll(TEMPLATE_REF)].map((match) => match[1])
  }
  if (Array.isArray(binding)) return binding.flatMap(refsIn)
  if (binding && typeof binding === 'object') {
    const record = binding as Record<string, unknown>
    if (typeof record.from === 'string' && typeof record.path === 'string') return [record.from]
    // A literal is data, not a template: `{"value": "{{ x }}"}` reads nothing.
    if ('value' in record && Object.keys(record).length === 1) return []
    return Object.values(record).flatMap(refsIn)
  }
  return []
}

/** For every node, the ids of the nodes it reads. */
export function readsOf(workflow: Workflow): Map<string, Set<string>> {
  const reads = new Map<string, Set<string>>()
  for (const node of workflow.nodes) {
    const ids = new Set<string>()
    if ('inputs' in node && node.inputs) {
      for (const binding of Object.values(node.inputs)) refsIn(binding).forEach((id) => ids.add(id))
    }
    if (node.kind === 'control' && node.control === 'foreach' && node.over) {
      ids.add(node.over.from)
    }
    reads.set(node.id, ids)
  }
  return reads
}

function parentMap(workflow: Workflow): Map<string, string | null> {
  return new Map(workflow.nodes.map((node) => [node.id, node.parent ?? null]))
}

function isInside(id: string, ancestor: string, parents: Map<string, string | null>): boolean {
  let current = parents.get(id) ?? null
  const seen = new Set<string>()
  while (current && !seen.has(current)) {
    if (current === ancestor) return true
    seen.add(current)
    current = parents.get(current) ?? null
  }
  return false
}

/**
 * The workflow's end points: top-level steps whose output no other step reads.
 *
 * Steps inside a loop are left out (the loop collects them, and the loop itself
 * is the end point). A step inside a loop reading `loop.item` does not count as
 * reading the loop's output. Branch nodes are left out: their output is only the
 * name of the path taken.
 */
export function endPoints(workflow: Workflow): string[] {
  const reads = readsOf(workflow)
  const parents = parentMap(workflow)
  const readBy = new Map<string, Set<string>>()
  for (const [reader, ids] of reads) {
    for (const id of ids) {
      if (id === reader || isInside(reader, id, parents)) continue
      if (!readBy.has(id)) readBy.set(id, new Set())
      readBy.get(id)!.add(reader)
    }
  }
  return workflow.nodes
    .filter((node) => !node.parent)
    .filter((node) => !(node.kind === 'control' && node.control === 'branch'))
    .filter((node) => !readBy.has(node.id))
    .map((node) => node.id)
}

function labelOf(node: WorkflowNode | undefined, id: string): string {
  return node?.label || id
}

function blockOf(node: WorkflowNode | undefined, state: NodeState | undefined): string {
  if (node) return node.kind === 'agent' ? node.agent : node.control
  return state?.agent ?? 'control'
}

// --------------------------------------------------------------------------- //
// Summary and timeline
// --------------------------------------------------------------------------- //

function emptyCounts(): Record<NodeStatus, number> {
  return { succeeded: 0, failed: 0, skipped: 0, cancelled: 0, running: 0, pending: 0 }
}

/** Every step id: the graph's (so steps never reached still show), then any extra the run has. */
function stepIds(run: RunState, workflow: Workflow | null): string[] {
  const ids = workflow ? workflow.nodes.map((node) => node.id) : []
  for (const id of Object.keys(run.nodes)) if (!ids.includes(id)) ids.push(id)
  return ids
}

/**
 * Where a step with no end time stops on the axis: now while the run is going,
 * the run's own end once it has finished. (After a failure the engine can leave
 * a sibling step recorded as running with no end time.)
 */
function openEnd(run: RunState, nowS: number): number {
  return run.ended_at ?? nowS
}

function runEdges(run: RunState, nowS: number): { t0: number | null; t1: number | null } {
  const starts: number[] = []
  const ends: number[] = []
  if (run.started_at != null) starts.push(run.started_at)
  if (run.ended_at != null) ends.push(run.ended_at)
  for (const node of Object.values(run.nodes)) {
    if (node.started_at != null) {
      starts.push(node.started_at)
      ends.push(Math.max(node.started_at, node.ended_at ?? openEnd(run, nowS)))
    }
  }
  if (!starts.length) return { t0: null, t1: null }
  const t0 = Math.min(...starts)
  const finished = run.ended_at != null
  const t1 = finished ? Math.max(...ends, run.ended_at!) : Math.max(...ends, nowS)
  return { t0, t1 }
}

export function buildSummary(run: RunState, workflow: Workflow | null, nowS: number): ReportSummary {
  const counts = emptyCounts()
  let retries = 0
  const failedSteps: { id: string; error: string | null }[] = []
  const ids = stepIds(run, workflow)
  for (const id of ids) {
    const state = run.nodes[id]
    const status: NodeStatus = state?.status ?? 'pending'
    counts[status] += 1
    retries += state?.attempt ?? 0
    if (status === 'failed') failedSteps.push({ id, error: state?.error ?? null })
  }
  const { t0, t1 } = runEdges(run, nowS)
  return {
    workflowId: run.workflow_id,
    workflowName: run.workflow_name,
    runId: run.run_id,
    status: run.status,
    startedAt: run.started_at ?? t0,
    endedAt: run.ended_at,
    durationMs: t0 != null && t1 != null ? (t1 - t0) * 1000 : null,
    steps: ids.length,
    counts,
    retries,
    error: run.error,
    failedSteps,
  }
}

/** Round axis ticks (1, 2 or 5 times a power of ten) covering 0..totalMs. */
export function niceTicks(totalMs: number, maxTicks = 7): { domainMs: number; ticks: number[] } {
  const total = totalMs > 0 ? totalMs : 1
  const rough = total / Math.max(1, maxTicks - 1)
  const power = Math.pow(10, Math.floor(Math.log10(rough)))
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => total / s <= maxTicks - 1) ?? 10 * power
  const domainMs = Math.ceil(total / step - 1e-9) * step
  const ticks: number[] = []
  for (let t = 0; t <= domainMs + step / 2; t += step) ticks.push(round(t))
  return { domainMs: round(domainMs), ticks }
}

function round(value: number): number {
  return Math.round(value * 1e6) / 1e6
}

export function buildTimeline(run: RunState, workflow: Workflow | null, nowS: number): Timeline {
  const { t0, t1 } = runEdges(run, nowS)
  const byId = new Map((workflow?.nodes ?? []).map((node) => [node.id, node]))
  const parents = workflow ? parentMap(workflow) : new Map<string, string | null>()
  const ids = stepIds(run, workflow)
  const order = new Map(ids.map((id, index) => [id, index]))

  const start = (id: string) => run.nodes[id]?.started_at ?? Infinity
  // Siblings in the order they started (never-started last), ties in graph order;
  // each loop's steps directly under it.
  const children = new Map<string | null, string[]>()
  for (const id of ids) {
    const parent = parents.get(id) ?? null
    const key = parent && order.has(parent) ? parent : null
    if (!children.has(key)) children.set(key, [])
    children.get(key)!.push(id)
  }
  for (const list of children.values()) {
    list.sort((a, b) => start(a) - start(b) || order.get(a)! - order.get(b)!)
  }

  const rows: TimelineRow[] = []
  const visit = (parent: string | null, depth: number, seen: Set<string>) => {
    for (const id of children.get(parent) ?? []) {
      if (seen.has(id)) continue
      seen.add(id)
      const state = run.nodes[id]
      const node = byId.get(id)
      const began = state?.started_at ?? null
      const ended = state?.ended_at ?? (began != null ? Math.max(began, openEnd(run, nowS)) : null)
      rows.push({
        id,
        label: labelOf(node, id),
        block: blockOf(node, state),
        status: state?.status ?? 'pending',
        depth,
        parent: parents.get(id) ?? null,
        startMs: began != null && t0 != null ? (began - t0) * 1000 : null,
        durationMs: began != null && ended != null ? Math.max(0, (ended - began) * 1000) : null,
        attempt: state?.attempt ?? 0,
        error: state?.error ?? null,
      })
      visit(id, depth + 1, seen)
    }
  }
  visit(null, 0, new Set())

  const totalMs = t0 != null && t1 != null ? Math.max(0, (t1 - t0) * 1000) : 0
  const { domainMs, ticks } = niceTicks(totalMs)
  return { rows, totalMs, domainMs, ticks }
}

export function buildFinalOutputs(run: RunState, workflow: Workflow | null): FinalOutput[] | null {
  if (!workflow) return null
  const byId = new Map(workflow.nodes.map((node) => [node.id, node]))
  return endPoints(workflow).map((id) => {
    const state = run.nodes[id]
    return {
      id,
      label: labelOf(byId.get(id), id),
      block: blockOf(byId.get(id), state),
      status: state?.status ?? 'pending',
      output: state?.output ?? null,
      error: state?.error ?? null,
    }
  })
}

export function buildReport(run: RunState, workflow: Workflow | null, now: Date): RunReport {
  const nowS = now.getTime() / 1000
  return {
    generatedAt: now.toISOString(),
    summary: buildSummary(run, workflow, nowS),
    timeline: buildTimeline(run, workflow, nowS),
    finalOutputs: buildFinalOutputs(run, workflow),
    run,
    workflow,
  }
}

// --------------------------------------------------------------------------- //
// Formatting
// --------------------------------------------------------------------------- //

export function formatMs(ms: number | null): string {
  if (ms == null) return '—'
  if (ms < 0.1) return '<0.1 ms'
  if (ms < 10) return `${ms.toFixed(1)} ms`
  if (ms < 1000) return `${Math.round(ms)} ms`
  if (ms < 60_000) return `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`
  const minutes = Math.floor(ms / 60_000)
  const seconds = Math.round((ms % 60_000) / 1000)
  return `${minutes} min ${seconds} s`
}

/** A short axis label: 0, 250 ms, 1.5 s. */
export function formatTick(ms: number): string {
  if (ms === 0) return '0'
  if (ms < 1000) return `${round(ms)} ms`
  if (ms < 60_000) return `${round(ms / 1000)} s`
  return `${round(ms / 60_000)} min`
}

/** Local wall-clock time with milliseconds, e.g. 2026-12-29 14:03:07.512. */
export function formatTime(epochS: number | null): string {
  if (epochS == null) return '—'
  const d = new Date(epochS * 1000)
  const pad = (n: number, w = 2) => String(n).padStart(w, '0')
  return (
    `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ` +
    `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}.${pad(d.getMilliseconds(), 3)}`
  )
}

export function statusWord(status: NodeStatus | RunStatus): string {
  return `${STATUS_ICON[status]} ${status}`
}

export function prettyJson(value: unknown): string {
  if (value === undefined) return 'null'
  try {
    return JSON.stringify(value, null, 2) ?? 'null'
  } catch {
    return String(value)
  }
}

/** Safe for both element text and attribute values. */
export function escapeHtml(value: unknown): string {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

/** File-name safe: letters, digits, dash, underscore, dot. */
export function safeName(value: string): string {
  return value.replace(/[^A-Za-z0-9_.-]+/g, '_').slice(0, 80) || 'unnamed'
}

export function reportFileName(report: RunReport, ext: 'json' | 'html' | 'md'): string {
  return `report-${safeName(report.summary.workflowId)}-${safeName(report.summary.runId)}.${ext}`
}

function countsLine(summary: ReportSummary): string {
  const parts = STATUSES.filter(
    (s) => summary.counts[s] > 0 || ['succeeded', 'failed', 'skipped', 'cancelled'].includes(s),
  ).map((s) => `${summary.counts[s]} ${s}`)
  return `${summary.steps} (${parts.join(', ')})`
}

/** Shown under the timeline when a step sits inside a loop. */
export const LOOP_NOTE =
  'A step inside a loop shows only the last pass recorded: the run keeps one record per step, not one per item.'

function hasLoopSteps(timeline: Timeline): boolean {
  return timeline.rows.some((row) => row.depth > 0)
}

function generatedLine(report: RunReport): string {
  return formatTime(new Date(report.generatedAt).getTime() / 1000)
}

// --------------------------------------------------------------------------- //
// JSON
// --------------------------------------------------------------------------- //

export function toJson(report: RunReport): string {
  const { summary, timeline } = report
  return JSON.stringify(
    {
      report_version: 1,
      generated_at: report.generatedAt,
      summary: {
        workflow_id: summary.workflowId,
        workflow_name: summary.workflowName,
        run_id: summary.runId,
        status: summary.status,
        started_at: summary.startedAt,
        ended_at: summary.endedAt,
        duration_ms: summary.durationMs,
        steps: summary.steps,
        counts: summary.counts,
        retries: summary.retries,
        error: summary.error,
        failed_steps: summary.failedSteps,
      },
      timeline: {
        total_ms: timeline.totalMs,
        rows: timeline.rows.map((row) => ({
          id: row.id,
          label: row.label,
          block: row.block,
          status: row.status,
          depth: row.depth,
          parent: row.parent,
          start_offset_ms: row.startMs,
          duration_ms: row.durationMs,
          retries: row.attempt,
          error: row.error,
        })),
      },
      final_outputs: report.finalOutputs,
      run: report.run,
      workflow: report.workflow,
    },
    null,
    2,
  )
}

// --------------------------------------------------------------------------- //
// Markdown
// --------------------------------------------------------------------------- //

function mdCell(value: unknown): string {
  return String(value).replace(/\\/g, '\\\\').replace(/\|/g, '\\|').replace(/\r?\n/g, ' ')
}

/** A code fence longer than any run of backticks inside the text. */
function fenced(text: string, lang = 'json'): string {
  const longest = Math.max(2, ...[...text.matchAll(/`+/g)].map((m) => m[0].length))
  const fence = '`'.repeat(longest + 1)
  return `${fence}${lang}\n${text}\n${fence}`
}

/** A 30-character text bar: where in the run the step sat, and for how long. */
export function textBar(row: TimelineRow, domainMs: number, width = 30): string {
  if (row.startMs == null || row.durationMs == null || domainMs <= 0) return ''
  const from = Math.min(width - 1, Math.floor((row.startMs / domainMs) * width))
  const length = Math.max(1, Math.round((row.durationMs / domainMs) * width))
  const to = Math.min(width, from + length)
  return '·'.repeat(from) + '█'.repeat(to - from) + '·'.repeat(width - to)
}

export function toMarkdown(report: RunReport): string {
  const { summary, timeline } = report
  const lines: string[] = []
  lines.push(`# Run report: ${mdCell(summary.workflowName)}`, '')
  lines.push(`Generated ${generatedLine(report)} (local time) by the workflow executor.`, '')
  lines.push('## Summary', '')
  lines.push('| | |', '|---|---|')
  lines.push(`| Workflow | ${mdCell(summary.workflowName)} (\`${mdCell(summary.workflowId)}\`) |`)
  lines.push(`| Run id | \`${mdCell(summary.runId)}\` |`)
  lines.push(`| Status | ${statusWord(summary.status)} |`)
  lines.push(`| Started | ${formatTime(summary.startedAt)} |`)
  lines.push(`| Finished | ${formatTime(summary.endedAt)} |`)
  lines.push(`| Duration | ${formatMs(summary.durationMs)} |`)
  lines.push(`| Steps | ${countsLine(summary)} |`)
  lines.push(`| Retries | ${summary.retries} |`)
  if (summary.error) lines.push(`| Error | ${mdCell(summary.error)} |`)
  lines.push('')
  for (const failed of summary.failedSteps) {
    lines.push(`- **${mdCell(failed.id)} failed:** ${mdCell(failed.error ?? 'no message')}`)
  }
  if (summary.failedSteps.length) lines.push('')

  lines.push('## Timeline', '')
  lines.push(`Shared axis from 0 to ${formatTick(timeline.domainMs)}; the run took ${formatMs(timeline.totalMs)}.`, '')
  if (hasLoopSteps(timeline)) lines.push(LOOP_NOTE, '')
  lines.push('| Step | Block | Status | Starts at | Duration | Retries | When |')
  lines.push('|---|---|---|---:|---:|---:|---|')
  for (const row of timeline.rows) {
    const indent = row.depth ? `${'↳ '.repeat(row.depth)}` : ''
    const bar = textBar(row, timeline.domainMs)
    lines.push(
      `| ${indent}${mdCell(row.label)}${row.label !== row.id ? ` (\`${mdCell(row.id)}\`)` : ''} | \`${mdCell(row.block)}\` | ${statusWord(row.status)} | ${row.startMs == null ? '—' : formatMs(row.startMs)} | ${formatMs(row.durationMs)} | ${row.attempt} | ${bar ? `\`${bar}\`` : 'not run'} |`,
    )
  }
  lines.push('')

  lines.push('## Final outputs', '')
  if (report.finalOutputs == null) {
    lines.push('The graph for this run was not available, so its end points could not be worked out.', '')
  } else if (!report.finalOutputs.length) {
    lines.push('No step is an end point.', '')
  } else {
    lines.push('Outputs of the steps nothing else in the workflow reads.', '')
    for (const out of report.finalOutputs) {
      lines.push(`### ${mdCell(out.label)} (\`${mdCell(out.id)}\`, ${statusWord(out.status)})`, '')
      if (out.error) lines.push(`Error: ${mdCell(out.error)}`, '')
      lines.push(fenced(prettyJson(out.output)), '')
    }
  }

  lines.push('## Steps in detail', '')
  for (const row of timeline.rows) {
    const state = report.run.nodes[row.id]
    lines.push(`### ${mdCell(row.label)} (\`${mdCell(row.id)}\`)`, '')
    lines.push(`${statusWord(row.status)} · \`${mdCell(row.block)}\` · ${formatMs(row.durationMs)}${row.attempt ? ` · ${row.attempt} retries` : ''}`, '')
    if (!state) {
      lines.push('Not started.', '')
      continue
    }
    if (state.error) lines.push(`Error: ${mdCell(state.error)}`, '')
    if (state.resolved_inputs) lines.push('Inputs:', '', fenced(prettyJson(state.resolved_inputs)), '')
    if (state.output != null) lines.push('Output:', '', fenced(prettyJson(state.output)), '')
    if (state.logs.length) {
      lines.push('Log:', '', fenced(state.logs.map((l) => `[${l.level}] ${l.message}`).join('\n'), 'text'), '')
    }
  }
  return lines.join('\n')
}

// --------------------------------------------------------------------------- //
// HTML (one self-contained, printable file)
// --------------------------------------------------------------------------- //

const HTML_STATUS_COLOUR: Record<NodeStatus, string> = {
  succeeded: '#2f9e44',
  failed: '#d64545',
  cancelled: '#e8a33d',
  running: '#3b5bdb',
  skipped: '#b8b8c2',
  pending: '#b8b8c2',
}

/** The timeline as an inline SVG: one axis, solid hairline grid, text in ink colours. */
export function timelineSvg(timeline: Timeline): string {
  const labelW = 230
  const statusW = 110
  const durationW = 80
  const plotW = 560
  const rowH = 26
  const top = 26
  const width = labelW + statusW + plotW + durationW
  const height = top + timeline.rows.length * rowH + 8
  const x = (ms: number) => labelW + statusW + (timeline.domainMs ? (ms / timeline.domainMs) * plotW : 0)
  const parts: string[] = []
  parts.push(
    `<svg class="timeline" viewBox="0 0 ${width} ${height}" width="100%" role="img" aria-label="Timeline of each step on one shared time axis" xmlns="http://www.w3.org/2000/svg">`,
  )
  for (const tick of timeline.ticks) {
    const tx = x(tick).toFixed(1)
    parts.push(`<line x1="${tx}" x2="${tx}" y1="${top - 4}" y2="${height - 6}" stroke="#e7e7e7" stroke-width="1"/>`)
    parts.push(
      `<text x="${tx}" y="${top - 10}" text-anchor="middle" font-size="11" fill="#666666">${escapeHtml(formatTick(tick))}</text>`,
    )
  }
  timeline.rows.forEach((row, index) => {
    const y = top + index * rowH
    const mid = y + rowH / 2
    const name = `${row.depth ? '↳ ' : ''}${row.label}`
    const tip =
      `${row.id} · ${row.block} · ${row.status}` +
      (row.startMs != null ? ` · starts at ${formatMs(row.startMs)} · took ${formatMs(row.durationMs)}` : ' · not run')
    parts.push(`<g><title>${escapeHtml(tip)}</title>`)
    parts.push(`<rect x="0" y="${y}" width="${width}" height="${rowH}" fill="transparent"/>`)
    parts.push(
      `<text x="${8 + row.depth * 16}" y="${mid + 4}" font-size="12" fill="#191919">${escapeHtml(truncate(name, 30 - row.depth * 2))}</text>`,
    )
    parts.push(
      `<text x="${labelW}" y="${mid + 4}" font-size="12" fill="#191919">${escapeHtml(statusWord(row.status))}</text>`,
    )
    if (row.startMs != null && row.durationMs != null) {
      const bx = x(row.startMs)
      const bw = Math.max(3, x(row.startMs + row.durationMs) - bx)
      parts.push(
        `<rect x="${bx.toFixed(1)}" y="${mid - 6}" width="${bw.toFixed(1)}" height="12" rx="4" fill="${HTML_STATUS_COLOUR[row.status]}"/>`,
      )
    } else {
      parts.push(
        `<text x="${x(0) + 4}" y="${mid + 4}" font-size="11" fill="#666666">not run</text>`,
      )
    }
    parts.push(
      `<text x="${width - 6}" y="${mid + 4}" text-anchor="end" font-size="12" fill="#191919">${escapeHtml(formatMs(row.durationMs))}</text>`,
    )
    parts.push('</g>')
  })
  parts.push('</svg>')
  return parts.join('\n')
}

function truncate(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text
}

const HTML_CSS = `
:root { color-scheme: light; }
body { font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; color: #191919; background: #fff; margin: 0; }
main { max-width: 1040px; margin: 0 auto; padding: 28px 24px 60px; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 32px 0 10px; padding-bottom: 6px; border-bottom: 1px solid #e7e7e7; }
h3 { font-size: 14px; margin: 18px 0 6px; }
.muted { color: #666; }
code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }
pre { background: #f6f6f8; border: 1px solid #e7e7e7; border-radius: 8px; padding: 10px 12px; overflow: auto; white-space: pre-wrap; word-break: break-word; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid #e7e7e7; vertical-align: top; }
th { color: #666; font-weight: 600; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.facts { display: grid; grid-template-columns: max-content 1fr; gap: 4px 18px; margin: 0; }
.facts dt { color: #666; }
.facts dd { margin: 0; }
.error { color: #b42318; border: 1px solid #d64545; background: #fdf0f0; border-radius: 8px; padding: 8px 12px; margin: 10px 0; }
.timeline text { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
details { border: 1px solid #e7e7e7; border-radius: 8px; padding: 6px 12px; margin: 8px 0; }
summary { cursor: pointer; font-weight: 600; }
.output h3 { margin-bottom: 4px; }
@media print {
  main { padding: 0; max-width: none; }
  h2 { break-after: avoid; }
  details, pre, tr { break-inside: avoid; }
}
`

function htmlBlock(title: string, value: unknown): string {
  return `<h4>${escapeHtml(title)}</h4><pre>${escapeHtml(prettyJson(value))}</pre>`
}

export function toHtml(report: RunReport): string {
  const { summary, timeline } = report
  const out: string[] = []
  out.push('<!DOCTYPE html>', '<html lang="en">', '<head>', '<meta charset="utf-8">')
  out.push('<meta name="viewport" content="width=device-width, initial-scale=1">')
  out.push(`<title>${escapeHtml(`Run report: ${summary.workflowName} (${summary.runId})`)}</title>`)
  out.push(`<style>${HTML_CSS}</style>`, '</head>', '<body>', '<main>')
  out.push(`<h1>Run report: ${escapeHtml(summary.workflowName)}</h1>`)
  out.push(`<p class="muted">Generated ${escapeHtml(generatedLine(report))} (local time) by the workflow executor.</p>`)

  out.push('<h2>Summary</h2>', '<dl class="facts">')
  const fact = (k: string, v: string) => out.push(`<dt>${escapeHtml(k)}</dt><dd>${v}</dd>`)
  fact('Workflow', `${escapeHtml(summary.workflowName)} <code>${escapeHtml(summary.workflowId)}</code>`)
  fact('Run id', `<code>${escapeHtml(summary.runId)}</code>`)
  fact('Status', `<strong>${escapeHtml(statusWord(summary.status))}</strong>`)
  fact('Started', escapeHtml(formatTime(summary.startedAt)))
  fact('Finished', escapeHtml(formatTime(summary.endedAt)))
  fact('Duration', escapeHtml(formatMs(summary.durationMs)))
  fact('Steps', escapeHtml(countsLine(summary)))
  fact('Retries', escapeHtml(summary.retries))
  out.push('</dl>')
  if (summary.error) out.push(`<div class="error">${escapeHtml(summary.error)}</div>`)
  for (const failed of summary.failedSteps) {
    out.push(`<div class="error"><strong>${escapeHtml(failed.id)} failed:</strong> ${escapeHtml(failed.error ?? 'no message')}</div>`)
  }

  out.push('<h2>Timeline</h2>')
  out.push(
    `<p class="muted">Each bar runs from the step's start to its finish, on one time axis from the start of the run. Steps side by side ran at the same time. Hover a row for its numbers.</p>`,
  )
  out.push(timelineSvg(timeline))
  if (hasLoopSteps(timeline)) out.push(`<p class="muted">${escapeHtml(LOOP_NOTE)}</p>`)
  out.push('<table>', '<thead><tr><th>Step</th><th>Block</th><th>Status</th><th class="num">Starts at</th><th class="num">Duration</th><th class="num">Retries</th></tr></thead>', '<tbody>')
  for (const row of timeline.rows) {
    out.push(
      `<tr><td style="padding-left:${10 + row.depth * 18}px">${row.depth ? '↳ ' : ''}${escapeHtml(row.label)}${row.label !== row.id ? ` <code>${escapeHtml(row.id)}</code>` : ''}</td>` +
        `<td><code>${escapeHtml(row.block)}</code></td><td>${escapeHtml(statusWord(row.status))}</td>` +
        `<td class="num">${escapeHtml(row.startMs == null ? '—' : formatMs(row.startMs))}</td>` +
        `<td class="num">${escapeHtml(formatMs(row.durationMs))}</td><td class="num">${row.attempt}</td></tr>`,
    )
  }
  out.push('</tbody></table>')

  out.push('<h2>Final outputs</h2>')
  if (report.finalOutputs == null) {
    out.push('<p class="muted">The graph for this run was not available, so its end points could not be worked out.</p>')
  } else if (!report.finalOutputs.length) {
    out.push('<p class="muted">No step is an end point.</p>')
  } else {
    out.push('<p class="muted">Outputs of the steps nothing else in the workflow reads.</p>')
    for (const item of report.finalOutputs) {
      out.push('<section class="output">')
      out.push(
        `<h3>${escapeHtml(item.label)} <code>${escapeHtml(item.id)}</code> <span class="muted">${escapeHtml(statusWord(item.status))}</span></h3>`,
      )
      if (item.error) out.push(`<div class="error">${escapeHtml(item.error)}</div>`)
      out.push(`<pre>${escapeHtml(prettyJson(item.output))}</pre>`)
      out.push('</section>')
    }
  }

  out.push('<h2>Steps in detail</h2>')
  out.push('<p class="muted">Inputs are what each step\'s bindings evaluated to. Printing opens every section.</p>')
  for (const row of timeline.rows) {
    const state = report.run.nodes[row.id]
    out.push('<details>')
    out.push(
      `<summary>${escapeHtml(row.label)} <code>${escapeHtml(row.id)}</code> · ${escapeHtml(statusWord(row.status))} · ${escapeHtml(formatMs(row.durationMs))}</summary>`,
    )
    if (!state) {
      out.push('<p class="muted">Not started.</p>')
    } else {
      if (state.error) out.push(`<div class="error">${escapeHtml(state.error)}</div>`)
      if (state.resolved_inputs) out.push(htmlBlock('Inputs', state.resolved_inputs))
      if (state.output != null) out.push(htmlBlock('Output', state.output))
      if (state.logs.length) {
        out.push(
          `<h4>Log</h4><pre>${escapeHtml(state.logs.map((l) => `[${l.level}] ${l.message}`).join('\n'))}</pre>`,
        )
      }
    }
    out.push('</details>')
  }
  out.push('</main>')
  // Closed <details> do not print; open them all for printing.
  out.push(
    '<script>window.addEventListener("beforeprint",function(){document.querySelectorAll("details").forEach(function(d){d.open=true})})</script>',
  )
  out.push('</body>', '</html>')
  return out.join('\n')
}
