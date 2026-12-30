/**
 * Tests for src/report.ts, run with Node's own test runner and type stripping
 * (Node 22.6+; no extra packages): `npm test`.
 *
 * The workflows are the real example files; the run states are shaped like what
 * GET /runs/{id} returns.
 */

import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  buildReport,
  endPoints,
  escapeHtml,
  niceTicks,
  refsIn,
  reportFileName,
  toHtml,
  toJson,
  toMarkdown,
} from '../src/report.ts'

const example = (name: string) =>
  JSON.parse(readFileSync(new URL(`../../examples/${name}`, import.meta.url), 'utf8'))

const T0 = 1_800_000_000

function node(id: string, status: string, start: number | null, end: number | null, extra: object = {}) {
  return {
    node_id: id,
    agent: null,
    status,
    attempt: 0,
    iteration: null,
    started_at: start == null ? null : T0 + start,
    ended_at: end == null ? null : T0 + end,
    resolved_inputs: null,
    output: null,
    error: null,
    logs: [],
    progress: null,
    ...extra,
  }
}

function run(workflow: { id: string; name: string }, nodes: ReturnType<typeof node>[], extra: object = {}) {
  return {
    run_id: 'run_test',
    workflow_id: workflow.id,
    workflow_name: workflow.name,
    status: 'succeeded',
    revision: 9,
    started_at: T0,
    ended_at: T0 + Math.max(...nodes.map((n) => (n.ended_at ?? T0) - T0)),
    nodes: Object.fromEntries(nodes.map((n) => [n.node_id, n])),
    error: null,
    ...extra,
  } as any
}

const NOW = new Date((T0 + 100) * 1000)

test('refs and placeholders are read; literals are not', () => {
  assert.deepEqual(refsIn({ from: 'a', path: 'output.x' }), ['a'])
  assert.deepEqual(refsIn('Hi {{ b.output.name }} and {{c.item}}'), ['b', 'c'])
  assert.deepEqual(refsIn({ value: '{{ d.output.x }}' }), [])
  assert.deepEqual(refsIn('no placeholders'), [])
})

test('end points are the steps nothing else reads', () => {
  assert.deepEqual(endPoints(example('linear.json')), ['pick'])
  // join reads only left, so right's output is unread too.
  assert.deepEqual(endPoints(example('parallel.json')), ['right', 'join'])
  // The branch itself is not an end point; both paths are.
  assert.deepEqual(endPoints(example('branch.json')), ['work', 'nothing'])
  // The loop's own step reads loop.item, which is not reading the loop's output.
  assert.deepEqual(endPoints(example('foreach.json')), ['loop'])
})

test('parallel steps share the axis and overlap', () => {
  const wf = example('parallel.json')
  const report = buildReport(
    run(wf, [
      node('seed', 'succeeded', 0.001, 0.002),
      node('left', 'succeeded', 0.003, 1.004),
      node('right', 'succeeded', 0.003, 1.005),
      node('join', 'succeeded', 1.006, 1.007),
    ]),
    wf,
    NOW,
  )
  const rows = Object.fromEntries(report.timeline.rows.map((r) => [r.id, r]))
  assert.equal(rows.left.startMs!.toFixed(0), '3')
  assert.equal(rows.right.startMs!.toFixed(0), '3')
  assert.ok(rows.left.durationMs! > 990 && rows.right.durationMs! > 990)
  assert.ok(rows.join.startMs! >= rows.left.startMs! + rows.left.durationMs!)
  assert.equal(report.timeline.domainMs >= report.timeline.totalMs, true)
  assert.deepEqual(report.timeline.rows.map((r) => r.id), ['seed', 'left', 'right', 'join'])
})

test('a skipped path is a skipped row with no bar, and is counted', () => {
  const wf = example('branch.json')
  const report = buildReport(
    run(wf, [
      node('seed', 'succeeded', 0, 0.001),
      node('route', 'succeeded', 0.001, 0.002),
      node('work', 'succeeded', 0.002, 0.003, { output: { value: 'processed' } }),
      node('nothing', 'skipped', null, null),
    ]),
    wf,
    NOW,
  )
  const nothing = report.timeline.rows.find((r) => r.id === 'nothing')!
  assert.equal(nothing.status, 'skipped')
  assert.equal(nothing.startMs, null)
  assert.equal(report.timeline.rows.at(-1)!.id, 'nothing')
  assert.equal(report.summary.counts.skipped, 1)
  assert.equal(report.summary.counts.succeeded, 3)
  assert.deepEqual(
    report.finalOutputs!.map((o) => [o.id, o.status]),
    [['work', 'succeeded'], ['nothing', 'skipped']],
  )
})

test('a loop step sits indented under its loop', () => {
  const wf = example('foreach.json')
  const report = buildReport(
    run(wf, [
      node('seed', 'succeeded', 0, 0.001),
      node('loop', 'succeeded', 0.001, 0.004, { output: { names: [{ result: 'ALPHA' }] } }),
      node('shout', 'succeeded', 0.002, 0.003, { attempt: 2 }),
    ]),
    wf,
    NOW,
  )
  assert.deepEqual(
    report.timeline.rows.map((r) => [r.id, r.depth]),
    [['seed', 0], ['loop', 0], ['shout', 1]],
  )
  assert.equal(report.summary.retries, 2)
  assert.deepEqual(report.finalOutputs!.map((o) => o.id), ['loop'])
})

test('without the graph, the report still has a timeline but no end points', () => {
  const report = buildReport(
    run({ id: 'wf', name: 'x' }, [node('b', 'succeeded', 0.5, 0.6), node('a', 'failed', 0, 0.1, { error: 'boom' })], {
      status: 'failed',
      error: 'a failed',
    }),
    null,
    NOW,
  )
  assert.deepEqual(report.timeline.rows.map((r) => r.id), ['a', 'b'])
  assert.equal(report.finalOutputs, null)
  assert.deepEqual(report.summary.failedSteps, [{ id: 'a', error: 'boom' }])
})

test('a running step is drawn up to now', () => {
  const report = buildReport(
    run({ id: 'wf', name: 'x' }, [node('a', 'running', 0, null)], { status: 'running', ended_at: null }),
    null,
    new Date((T0 + 2) * 1000),
  )
  assert.equal(Math.round(report.timeline.rows[0].durationMs!), 2000)
  assert.equal(Math.round(report.summary.durationMs!), 2000)
})

test('a step left running after the run ended stops at the run end', () => {
  // Seen for real: a step fails, the run ends failed, and a sibling that was
  // still sleeping stays recorded as running with no end time.
  const report = buildReport(
    run({ id: 'wf', name: 'x' }, [node('a', 'failed', 0, 0.002), node('b', 'running', 0.001, null)], {
      status: 'failed',
      ended_at: T0 + 0.002,
    }),
    null,
    new Date((T0 + 5) * 1000),
  )
  assert.equal(Math.round(report.summary.durationMs!), 2)
  assert.equal(Math.round(report.timeline.rows.find((r) => r.id === 'b')!.durationMs!), 1)
})

test('axis ticks are round and cover the run', () => {
  assert.deepEqual(niceTicks(1007), { domainMs: 1200, ticks: [0, 200, 400, 600, 800, 1000, 1200] })
  assert.deepEqual(niceTicks(4).ticks.at(-1), 4)
  assert.deepEqual(niceTicks(0).domainMs, 1)
})

test('everything written into the HTML is escaped', () => {
  const wf = example('linear.json')
  const evil = '<script>alert("x")</script>'
  const report = buildReport(
    run(wf, [
      node('seed', 'succeeded', 0, 0.001, { logs: [{ ts: T0, level: 'info', message: evil }] }),
      node('pick', 'succeeded', 0.001, 0.002, { output: { result: evil }, resolved_inputs: { data: evil } }),
    ], { workflow_name: evil }),
    wf,
    NOW,
  )
  const html = toHtml(report)
  assert.ok(!html.includes('<script>alert'))
  assert.ok(html.includes('&lt;script&gt;alert'))
  // Only the report's own print helper is a script.
  assert.equal(html.split('<script>').length - 1, 1)
  assert.equal(escapeHtml(`a&b<"'>`), 'a&amp;b&lt;&quot;&#39;&gt;')
})

test('markdown fences survive outputs holding backticks; json holds the full run', () => {
  const wf = example('linear.json')
  const report = buildReport(
    run(wf, [node('seed', 'succeeded', 0, 0.001), node('pick', 'succeeded', 0.001, 0.002, { output: { md: '```js\nx\n```' } })]),
    wf,
    NOW,
  )
  const md = toMarkdown(report)
  assert.ok(md.includes('````json'))
  assert.ok(md.includes('| Status | ✓ succeeded |'))
  const parsed = JSON.parse(toJson(report))
  assert.equal(parsed.run.run_id, 'run_test')
  assert.equal(parsed.timeline.rows.length, 2)
  assert.equal(parsed.final_outputs[0].id, 'pick')
  assert.equal(reportFileName(report, 'html'), 'report-wf_linear-run_test.html')
})
