/**
 * The run report on the Runs tab: a summary, every step on one shared time axis,
 * and the outputs of the workflow's end points, plus downloads.
 *
 * All the numbers come from `../report.ts`, which also writes the downloaded
 * files, so the page and the files cannot disagree.
 */

import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import type { Workflow } from '../graph'
import {
  buildReport,
  formatMs,
  formatTick,
  formatTime,
  LOOP_NOTE,
  prettyJson,
  reportFileName,
  STATUS_ICON,
  toHtml,
  toJson,
  toMarkdown,
  type RunReport as Report,
  type TimelineRow,
} from '../report'
import type { NodeStatus, RunState } from '../types'
import { isTerminal } from '../types'

function StatusWord({ status }: { status: NodeStatus | RunState['status'] }) {
  return (
    <span className={`status-word ${status}`}>
      <span className="status-icon" aria-hidden="true">
        {STATUS_ICON[status]}
      </span>
      {status}
    </span>
  )
}

function download(name: string, text: string, type: string) {
  const url = URL.createObjectURL(new Blob([text], { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = name
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text)
    return true
  } catch {
    // Older browsers, or a page not served from localhost/https.
    const area = document.createElement('textarea')
    area.value = text
    document.body.appendChild(area)
    area.select()
    const ok = document.execCommand('copy')
    area.remove()
    return ok
  }
}

function CopyButton({ text }: { text: string }) {
  const [done, setDone] = useState<string | null>(null)
  return (
    <button
      className="ghost small"
      onClick={async () => {
        setDone((await copyText(text)) ? 'copied' : 'copy failed')
        window.setTimeout(() => setDone(null), 1500)
      }}
    >
      {done ?? 'copy'}
    </button>
  )
}

interface Hover {
  row: TimelineRow
  x: number
  y: number
}

function TimelineChart({ report }: { report: Report }) {
  const { rows, domainMs, ticks } = report.timeline
  const box = useRef<HTMLDivElement>(null)
  const [hover, setHover] = useState<Hover | null>(null)
  const pct = (ms: number) => `${domainMs ? (ms / domainMs) * 100 : 0}%`

  const track = (gridOnly = false, row?: TimelineRow) => (
    <div className="tl-track">
      {ticks.map((tick) => (
        <span key={tick} className="tl-grid" style={{ left: pct(tick) }} />
      ))}
      {!gridOnly && row && row.startMs != null && row.durationMs != null && (
        <span
          className={`tl-bar ${row.status}`}
          style={{ left: pct(row.startMs), width: pct(row.durationMs) }}
        />
      )}
      {!gridOnly && row && row.startMs == null && <span className="tl-none muted">not run</span>}
    </div>
  )

  return (
    <div
      className="tl"
      ref={box}
      role="img"
      aria-label="Timeline of each step on one shared time axis; the table view has the same numbers"
      onMouseLeave={() => setHover(null)}
    >
      <div className="tl-row tl-axis" aria-hidden="true">
        <span className="tl-head">step</span>
        <span className="tl-head">status</span>
        <div className="tl-track">
          {ticks.map((tick, index) => (
            <span
              key={tick}
              className={`tl-tick ${index === ticks.length - 1 ? 'last' : ''} ${index === 0 ? 'first' : ''}`}
              style={{ left: pct(tick) }}
            >
              {formatTick(tick)}
            </span>
          ))}
        </div>
        <span className="tl-head num">took</span>
      </div>
      {rows.map((row) => (
        <div
          key={row.id}
          className={`tl-row ${hover?.row.id === row.id ? 'is-hover' : ''}`}
          onMouseMove={(event) => {
            const rect = box.current?.getBoundingClientRect()
            if (rect) setHover({ row, x: event.clientX - rect.left, y: event.clientY - rect.top })
          }}
        >
          <span className="tl-name" style={{ paddingLeft: row.depth * 18 }} title={row.id}>
            {row.depth > 0 && <span className="muted">↳ </span>}
            {row.label}
          </span>
          <span className="tl-status">
            <StatusWord status={row.status} />
          </span>
          {track(false, row)}
          <span className="tl-duration num">{formatMs(row.durationMs)}</span>
        </div>
      ))}
      {hover && (
        <div
          className="tl-tooltip"
          style={{
            left: Math.min(hover.x + 14, (box.current?.clientWidth ?? 600) - 250),
            top: hover.y + 16,
          }}
        >
          <div className="tl-tooltip-title">{hover.row.label}</div>
          <dl className="facts">
            <dt>step</dt>
            <dd>
              <code>{hover.row.id}</code>
            </dd>
            <dt>block</dt>
            <dd>
              <code>{hover.row.block}</code>
            </dd>
            <dt>status</dt>
            <dd>
              <StatusWord status={hover.row.status} />
            </dd>
            <dt>starts at</dt>
            <dd>{hover.row.startMs == null ? '—' : formatMs(hover.row.startMs)}</dd>
            <dt>took</dt>
            <dd>{formatMs(hover.row.durationMs)}</dd>
            {hover.row.attempt > 0 && (
              <>
                <dt>retries</dt>
                <dd>{hover.row.attempt}</dd>
              </>
            )}
          </dl>
        </div>
      )}
    </div>
  )
}

function TimelineTable({ report }: { report: Report }) {
  return (
    <table className="report-table">
      <thead>
        <tr>
          <th>step</th>
          <th>block</th>
          <th>status</th>
          <th className="num">starts at</th>
          <th className="num">took</th>
          <th className="num">retries</th>
        </tr>
      </thead>
      <tbody>
        {report.timeline.rows.map((row) => (
          <tr key={row.id}>
            <td style={{ paddingLeft: 8 + row.depth * 18 }}>
              {row.depth > 0 && <span className="muted">↳ </span>}
              {row.label}
              {row.label !== row.id && <code className="muted"> {row.id}</code>}
            </td>
            <td>
              <code>{row.block}</code>
            </td>
            <td>
              <StatusWord status={row.status} />
            </td>
            <td className="num">{row.startMs == null ? '—' : formatMs(row.startMs)}</td>
            <td className="num">{formatMs(row.durationMs)}</td>
            <td className="num">{row.attempt}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export function RunReport({ run, workflow }: { run: RunState; workflow: Workflow | null }) {
  const live = !isTerminal(run.status)
  const [now, setNow] = useState(() => new Date())
  const [view, setView] = useState<'chart' | 'table'>('chart')

  // While the run is going, bars of running steps grow with the clock.
  useEffect(() => {
    if (!live) return
    const timer = window.setInterval(() => setNow(new Date()), 500)
    return () => window.clearInterval(timer)
  }, [live])

  const report = useMemo(() => buildReport(run, workflow, live ? now : new Date()), [run, workflow, live, now])
  const { summary } = report

  const save = (kind: 'json' | 'html' | 'md') => {
    const fresh = buildReport(run, workflow, new Date())
    const name = reportFileName(fresh, kind)
    if (kind === 'json') download(name, toJson(fresh), 'application/json')
    if (kind === 'html') download(name, toHtml(fresh), 'text/html')
    if (kind === 'md') download(name, toMarkdown(fresh), 'text/markdown')
  }

  const tiles: [string, ReactNode][] = [
    ['status', <StatusWord key="s" status={summary.status} />],
    ['duration', formatMs(summary.durationMs)],
    ['steps', summary.steps],
    ['succeeded', summary.counts.succeeded],
    ['failed', summary.counts.failed],
    ['skipped', summary.counts.skipped],
    ['cancelled', summary.counts.cancelled],
    ['retries', summary.retries],
  ]

  return (
    <div className="report">
      <header className="report-header">
        <div>
          <h2>
            Run report <span className="muted">· {summary.workflowName}</span>
          </h2>
          {live && <p className="muted small">Still running — this report updates as steps finish.</p>}
        </div>
        <div className="download-group" role="group" aria-label="download report">
          <span className="muted small">download report</span>
          <button className="small" onClick={() => save('json')} title="summary, timeline numbers and the full run state">
            JSON
          </button>
          <button className="small" onClick={() => save('html')} title="one readable, printable file">
            HTML
          </button>
          <button className="small" onClick={() => save('md')} title="the same content as text and tables">
            Markdown
          </button>
        </div>
      </header>

      <section>
        <h3>Summary</h3>
        <div className="tiles">
          {tiles.map(([label, value]) => (
            <div key={label} className="tile">
              <div className="tile-label">{label}</div>
              <div className="tile-value">{value}</div>
            </div>
          ))}
        </div>
        <dl className="facts report-facts">
          <dt>workflow</dt>
          <dd>
            {summary.workflowName} <code className="muted">{summary.workflowId}</code>
          </dd>
          <dt>run id</dt>
          <dd>
            <code>{summary.runId}</code>
          </dd>
          <dt>started</dt>
          <dd>{formatTime(summary.startedAt)}</dd>
          <dt>finished</dt>
          <dd>{formatTime(summary.endedAt)}</dd>
        </dl>
        {summary.error && <div className="banner error">{summary.error}</div>}
        {!live && summary.counts.running > 0 && (
          <div className="banner warning report-note">
            {summary.counts.running} step{summary.counts.running === 1 ? ' was' : 's were'} still
            recorded as running when the run ended; {summary.counts.running === 1 ? 'its bar stops' : 'their bars stop'} at
            the run's end.
          </div>
        )}
        {summary.failedSteps.map((failed) => (
          <div key={failed.id} className="banner error">
            <strong>{failed.id} failed:</strong> {failed.error ?? 'no message'}
          </div>
        ))}
      </section>

      <section>
        <div className="section-head">
          <h3>Timeline</h3>
          <div className="switch" role="group" aria-label="timeline view">
            <button className={view === 'chart' ? 'is-active' : ''} onClick={() => setView('chart')}>
              chart
            </button>
            <button className={view === 'table' ? 'is-active' : ''} onClick={() => setView('table')}>
              table
            </button>
          </div>
        </div>
        <p className="muted small">
          Each bar runs from a step's start to its finish, on one axis from the start of the run
          ({formatMs(report.timeline.totalMs)} in all). Bars side by side ran at the same time.
        </p>
        {view === 'chart' ? <TimelineChart report={report} /> : <TimelineTable report={report} />}
        {report.timeline.rows.some((row) => row.depth > 0) && <p className="muted small">{LOOP_NOTE}</p>}
      </section>

      <section>
        <h3>Final outputs</h3>
        {report.finalOutputs == null ? (
          <p className="muted small">
            The graph for this run is not available (the executor was restarted, or it is an older
            one), so the end points cannot be worked out. Paste the same workflow on the left to see
            them.
          </p>
        ) : report.finalOutputs.length === 0 ? (
          <p className="muted small">No step is an end point.</p>
        ) : (
          <>
            <p className="muted small">Outputs of the steps nothing else in the workflow reads.</p>
            {report.finalOutputs.map((item) => {
              const text = prettyJson(item.output)
              return (
                <div key={item.id} className="output-card">
                  <div className="output-head">
                    <strong>{item.label}</strong>
                    <code className="muted">{item.id}</code>
                    <StatusWord status={item.status} />
                    <span className="spacer" />
                    {item.status !== 'skipped' && <CopyButton text={text} />}
                  </div>
                  {item.error && <div className="banner error">{item.error}</div>}
                  {item.status === 'skipped' ? (
                    <p className="muted small pad">Skipped, so it has no output.</p>
                  ) : (
                    <pre className="json small">{text}</pre>
                  )}
                </div>
              )
            })}
          </>
        )}
      </section>
    </div>
  )
}
