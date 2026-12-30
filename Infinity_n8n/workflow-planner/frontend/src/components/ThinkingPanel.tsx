/**
 * The reasoning stream.
 *
 * Auto-scrolls, but stops the moment the user scrolls up. Yanking someone back
 * to the bottom while they are reading an earlier thought is the fastest way to
 * make a live panel useless, and a reasoning trace is exactly the kind of thing
 * people scroll back through.
 */

import { useEffect, useRef, useState } from 'react'

interface Props {
  thinking: string
  narration: string
  running: boolean
  supported: boolean
}

export function ThinkingPanel({ thinking, narration, running, supported }: Props) {
  const scroller = useRef<HTMLDivElement>(null)
  const [follow, setFollow] = useState(true)
  const [open, setOpen] = useState(true)

  useEffect(() => {
    if (!follow || !open) return
    const element = scroller.current
    if (element) element.scrollTop = element.scrollHeight
  }, [thinking, narration, follow, open])

  const onScroll = () => {
    const element = scroller.current
    if (!element) return
    const atBottom = element.scrollHeight - element.scrollTop - element.clientHeight < 40
    setFollow(atBottom)
  }

  const words = thinking ? thinking.trim().split(/\s+/).length : 0

  return (
    <section className="panel thinking">
      <header className="panel-header" onClick={() => setOpen((v) => !v)}>
        <span className="panel-title">Thinking</span>
        {running && <span className="pulse" aria-label="working" />}
        <span className="panel-meta">
          {supported ? `${words} words` : 'this model does not think out loud'}
        </span>
        <button className="ghost" aria-label={open ? 'collapse' : 'expand'}>
          {open ? '−' : '+'}
        </button>
      </header>

      {open && (
        <div className="panel-body" ref={scroller} onScroll={onScroll}>
          {thinking ? (
            <pre className="thinking-text">{thinking}</pre>
          ) : (
            <p className="muted">{running ? 'waiting for the model...' : 'nothing yet'}</p>
          )}
          {narration && (
            <>
              <div className="divider">the plan</div>
              <pre className="narration-text">{narration}</pre>
            </>
          )}
          {!follow && (
            <button className="follow-again" onClick={() => setFollow(true)}>
              jump to latest
            </button>
          )}
        </div>
      )}
    </section>
  )
}
