/**
 * The planner asking for a decision.
 *
 * Every question in one modal, because the loop batches them -- being asked five
 * things at once is a far better experience than five separate interruptions,
 * and the server enforces the batching so the UI can rely on it.
 */

import { useState } from 'react'
import type { Clarification } from '../types'

interface Props {
  request: Clarification
  onAnswer: (questionId: string, answers: Record<string, unknown>) => void
  onCancel: () => void
}

export function ClarificationModal({ request, onAnswer, onCancel }: Props) {
  const [answers, setAnswers] = useState<Record<string, unknown>>({})

  const set = (id: string, value: unknown) =>
    setAnswers((current) => ({ ...current, [id]: value }))

  const toggle = (id: string, value: string) =>
    setAnswers((current) => {
      const list = Array.isArray(current[id]) ? (current[id] as string[]) : []
      return {
        ...current,
        [id]: list.includes(value) ? list.filter((v) => v !== value) : [...list, value],
      }
    })

  const unanswered = request.questions.filter((q) => !q.optional && !answers[q.id])

  return (
    <div className="modal-backdrop">
      <div className="modal">
        <h2>The planner needs to know</h2>
        <p className="muted">
          Round {request.round}. Answering these shapes the workflow it builds.
        </p>

        {request.questions.map((question) => (
          <div className="question" key={question.id}>
            <label>{question.text}</label>

            {question.kind === 'choice' ? (
              <div className="options">
                {question.options.map((option) => {
                  const selected = question.multi
                    ? Array.isArray(answers[question.id]) &&
                      (answers[question.id] as string[]).includes(option.value)
                    : answers[question.id] === option.value
                  return (
                    <button
                      key={option.value}
                      className={`option ${selected ? 'is-selected' : ''}`}
                      onClick={() =>
                        question.multi
                          ? toggle(question.id, option.value)
                          : set(question.id, option.value)
                      }
                    >
                      <span className="option-label">{option.label}</span>
                      {option.description && (
                        <span className="option-description">{option.description}</span>
                      )}
                    </button>
                  )
                })}
              </div>
            ) : (
              <textarea
                rows={2}
                value={(answers[question.id] as string) ?? ''}
                onChange={(event) => set(question.id, event.target.value)}
                placeholder="your answer"
              />
            )}
          </div>
        ))}

        <footer>
          <button className="ghost" onClick={onCancel}>
            stop planning
          </button>
          <button
            className="primary"
            disabled={unanswered.length > 0}
            onClick={() => onAnswer(request.question_id, answers)}
          >
            {unanswered.length > 0 ? `${unanswered.length} left to answer` : 'send answers'}
          </button>
        </footer>
      </div>
    </div>
  )
}
