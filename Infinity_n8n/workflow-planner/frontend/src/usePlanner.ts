/**
 * The socket connection, as a hook.
 *
 * Two details here are the difference between this feeling responsive and
 * feeling broken.
 *
 * Reasoning text is appended into a ref and flushed to React state on an
 * interval, not on every event. The server already batches deltas into ~50ms
 * frames; re-rendering a growing string on each of those still costs a full
 * reconcile per frame, and over a twenty-thousand-token trace that is what makes
 * a browser tab stop responding to scrolling.
 *
 * Stop actually sends `session.cancel` rather than just closing the panel. The
 * server aborts its HTTP stream to the model in response, so a fanless laptop
 * stops generating instead of quietly finishing a reply nobody will read.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { io, type Socket } from 'socket.io-client'
import type {
  Clarification,
  Phase,
  SearchBatch,
  SessionReady,
  ValidationIssue,
  Workflow,
} from './types'

const NAMESPACE = '/planner'
const FLUSH_MS = 120

export interface PlannerState {
  connected: boolean
  session: SessionReady | null
  phase: Phase | null
  running: boolean
  thinking: string
  narration: string
  searches: SearchBatch[]
  clarification: Clarification | null
  workflow: Workflow | null
  warnings: ValidationIssue[]
  errors: ValidationIssue[]
  problem: { code: string; message: string } | null
  revision: number
  /**
   * True when `workflow` is the planner's last try, which still has problems:
   * drawn so they can be seen and fixed with a revise, but it cannot run.
   */
  draft: boolean
}

const EMPTY: PlannerState = {
  connected: false,
  session: null,
  phase: null,
  running: false,
  thinking: '',
  narration: '',
  searches: [],
  clarification: null,
  workflow: null,
  warnings: [],
  errors: [],
  problem: null,
  revision: 0,
  draft: false,
}

export function usePlanner() {
  const [state, setState] = useState<PlannerState>(EMPTY)
  const socketRef = useRef<Socket | null>(null)

  // Buffered outside React so a burst of frames costs one render, not thirty.
  const thinkingBuffer = useRef('')
  const narrationBuffer = useRef('')
  const dirty = useRef(false)

  useEffect(() => {
    const socket = io(NAMESPACE, { path: '/socket.io', transports: ['websocket', 'polling'] })
    socketRef.current = socket

    const patch = (fields: Partial<PlannerState>) =>
      setState((current) => ({ ...current, ...fields }))

    socket.on('connect', () => patch({ connected: true }))
    socket.on('disconnect', () => patch({ connected: false, running: false }))

    socket.on('session.ready', (data: SessionReady) =>
      patch({ session: data, running: true, problem: null }),
    )
    socket.on('phase', (data: { phase: Phase }) => patch({ phase: data.phase }))

    socket.on('thinking.delta', (data: { text: string }) => {
      thinkingBuffer.current += data.text
      dirty.current = true
    })
    socket.on('assistant.delta', (data: { text: string }) => {
      narrationBuffer.current += data.text
      dirty.current = true
    })

    socket.on('search.results', (data: SearchBatch) =>
      setState((current) => ({ ...current, searches: [...current.searches, data] })),
    )
    socket.on('clarification.request', (data: Clarification) =>
      patch({ clarification: data }),
    )

    socket.on(
      'graph.final',
      (data: { workflow: Workflow; warnings: ValidationIssue[]; revision: number }) =>
        patch({
          workflow: data.workflow,
          warnings: data.warnings ?? [],
          errors: [],
          revision: data.revision,
          draft: false,
        }),
    )
    // Out of tries: the last draft, drawn with its problems marked. The
    // validation.failed that follows carries the same errors.
    socket.on(
      'graph.draft',
      (data: { workflow: Workflow; errors: ValidationIssue[]; warnings: ValidationIssue[] }) =>
        patch({
          workflow: data.workflow,
          errors: data.errors ?? [],
          warnings: data.warnings ?? [],
          draft: true,
        }),
    )
    socket.on('validation.failed', (data: { errors: ValidationIssue[] }) =>
      patch({ errors: data.errors ?? [] }),
    )
    // A refused request (a revise while busy, an edited workflow the planner
    // cannot read) gets no "session.done": it never started.
    const REFUSED = new Set(['busy', 'no_session', 'no_instruction', 'edited_workflow_invalid', 'nothing_to_revise'])
    socket.on('error', (data: { code: string; message: string }) =>
      setState((current) => ({
        ...current,
        problem: data,
        running: REFUSED.has(data.code) ? false : current.running,
      })),
    )
    socket.on('session.done', () => patch({ running: false, clarification: null }))

    const timer = window.setInterval(() => {
      if (!dirty.current) return
      dirty.current = false
      setState((current) => ({
        ...current,
        thinking: thinkingBuffer.current,
        narration: narrationBuffer.current,
      }))
    }, FLUSH_MS)

    return () => {
      window.clearInterval(timer)
      socket.close()
    }
  }, [])

  const start = useCallback((goal: string, allowWebSearch: boolean) => {
    thinkingBuffer.current = ''
    narrationBuffer.current = ''
    setState({ ...EMPTY, connected: true, running: true })
    socketRef.current?.emit('session.start', { goal, allow_web_search: allowWebSearch })
  }, [])

  const answer = useCallback((questionId: string, answers: Record<string, unknown>) => {
    setState((current) => ({ ...current, clarification: null }))
    // No session id needed: the server keys sessions by connection, so the
    // socket you answer on is the session you are answering.
    socketRef.current?.emit('session.answer', { question_id: questionId, answers })
  }, [])

  const cancel = useCallback(() => {
    socketRef.current?.emit('session.cancel', {})
    setState((current) => ({ ...current, running: false }))
  }, [])

  /**
   * Ask for a change. When the workflow was edited by hand, the edited one goes
   * with it (and a few words on each edit), so the change starts from what is
   * on the page. The server refuses an edited workflow it cannot read.
   */
  const revise = useCallback(
    (instruction: string, edited?: { workflow: Workflow; edits: string[] }) => {
      setState((current) => ({ ...current, running: true, errors: [], problem: null }))
      socketRef.current?.emit(
        'session.revise',
        edited ? { instruction, workflow: edited.workflow, edits: edited.edits } : { instruction },
      )
    },
    [],
  )

  return useMemo(
    () => ({ ...state, start, answer, cancel, revise }),
    [state, start, answer, cancel, revise],
  )
}
