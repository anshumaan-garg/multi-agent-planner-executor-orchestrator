/**
 * Hand edits on top of the planner's workflow, with undo and a check after each.
 *
 * `base` is the planner's latest workflow. Edits are kept beside it, not in it:
 * the page shows `current` (the edited one, if any), and a new workflow from
 * the planner (a new plan, or a revise that used these edits) starts afresh.
 * A revise that fails leaves the edits as they were.
 *
 * After every edit the planner checks the workflow (POST /workflows/check), with
 * the same checker it uses on its own designs, and the problems are drawn on
 * the blocks as the planner's own are.
 */

import { useCallback, useEffect, useMemo, useState } from 'react'
import { joinByData } from './editing'
import type { CheckResult, Workflow } from './types'

/** How many edits "undo" can walk back. */
const HISTORY = 30

interface Snapshot {
  workflow: Workflow | null
  edits: string[]
}

interface EditorState extends Snapshot {
  history: Snapshot[]
}

const FRESH: EditorState = { workflow: null, edits: [], history: [] }

export function useEditor(base: Workflow | null) {
  const [state, setState] = useState<EditorState>(FRESH)
  const [check, setCheck] = useState<CheckResult | null>(null)
  const [checking, setChecking] = useState(false)

  // A new workflow from the planner replaces whatever was edited.
  useEffect(() => {
    setState(FRESH)
    setCheck(null)
  }, [base])

  useEffect(() => {
    const edited = state.workflow
    if (!edited) {
      setCheck(null)
      setChecking(false)
      return
    }
    let live = true
    setChecking(true)
    fetch('/workflows/check', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workflow: edited }),
    })
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error(`HTTP ${response.status}`))))
      .then((result: CheckResult) => live && setCheck(result))
      .catch(() => {
        if (!live) return
        setCheck({
          ok: false,
          parsed: true,
          errors: [],
          warnings: [
            {
              code: 'check_unavailable',
              message: 'the planner could not be reached to check this edit; it is not checked yet',
              severity: 'warning',
            },
          ],
        })
      })
      .finally(() => live && setChecking(false))
    return () => {
      live = false
    }
  }, [state.workflow])

  /** Make an edit: `next` is the whole new workflow, `what` says what was done. */
  const apply = useCallback((next: Workflow, what: string) => {
    setState((current) => ({
      workflow: joinByData(next),
      edits: [...current.edits, what],
      history: [...current.history, { workflow: current.workflow, edits: current.edits }].slice(-HISTORY),
    }))
  }, [])

  const undo = useCallback(() => {
    setState((current) => {
      const previous = current.history[current.history.length - 1]
      if (!previous) return current
      return { ...previous, history: current.history.slice(0, -1) }
    })
  }, [])

  const discard = useCallback(() => setState(FRESH), [])

  return useMemo(
    () => ({
      /** What the page shows, copies and downloads. */
      current: state.workflow ?? base,
      edited: state.workflow !== null,
      edits: state.edits,
      canUndo: state.history.length > 0,
      check,
      checking,
      apply,
      undo,
      discard,
    }),
    [state, base, check, checking, apply, undo, discard],
  )
}
