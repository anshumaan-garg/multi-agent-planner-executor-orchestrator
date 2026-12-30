/**
 * A form, generated from an agent's JSON Schema.
 *
 * Written rather than pulled in from react-jsonschema-form, which is a
 * deliberate trade: the schemas here come from pydantic models that are
 * overwhelmingly flat -- strings, numbers, booleans, enums, and the occasional
 * object or list. Handling those well is about a hundred lines, and it means the
 * fields look like the rest of the app instead of like a different library.
 *
 * Anything the generator does not recognise falls back to a JSON textarea rather
 * than being dropped. A field silently missing from a form is much worse than a
 * field you have to type JSON into.
 */

import type { JsonSchema } from '../types'

interface Props {
  schema: JsonSchema
  value: Record<string, unknown>
  onChange: (next: Record<string, unknown>) => void
  emptyNote?: string
}

/** `str | None` arrives as anyOf[T, null]; the interesting branch is the non-null one. */
function unwrap(schema: JsonSchema): JsonSchema {
  if (!schema.anyOf) return schema
  const real = schema.anyOf.find((option) => option.type !== 'null')
  return real ? { ...real, description: schema.description ?? real.description } : schema
}

function Field({
  name,
  schema,
  value,
  required,
  onChange,
}: {
  name: string
  schema: JsonSchema
  value: unknown
  required: boolean
  onChange: (next: unknown) => void
}) {
  const resolved = unwrap(schema)
  const label = (
    <label className="field-label">
      {name}
      {required && <span className="required">*</span>}
      {resolved.description && <span className="field-help">{resolved.description}</span>}
    </label>
  )

  if (resolved.enum) {
    return (
      <div className="field">
        {label}
        <select
          value={String(value ?? resolved.default ?? '')}
          onChange={(event) => onChange(event.target.value)}
        >
          {!required && <option value="">(not set)</option>}
          {resolved.enum.map((option) => (
            <option key={String(option)} value={String(option)}>
              {String(option)}
            </option>
          ))}
        </select>
      </div>
    )
  }

  if (resolved.type === 'boolean') {
    return (
      <div className="field field-inline">
        <input
          type="checkbox"
          checked={Boolean(value ?? resolved.default ?? false)}
          onChange={(event) => onChange(event.target.checked)}
        />
        {label}
      </div>
    )
  }

  if (resolved.type === 'integer' || resolved.type === 'number') {
    return (
      <div className="field">
        {label}
        <input
          type="number"
          value={value === undefined || value === null ? '' : String(value)}
          min={resolved.minimum}
          max={resolved.maximum}
          step={resolved.type === 'integer' ? 1 : 'any'}
          placeholder={resolved.default !== undefined ? String(resolved.default) : ''}
          onChange={(event) => {
            const raw = event.target.value
            onChange(raw === '' ? undefined : Number(raw))
          }}
        />
      </div>
    )
  }

  if (resolved.type === 'string') {
    const long = /prompt|code|text|expression|body|instructions/i.test(name)
    return (
      <div className="field">
        {label}
        {long ? (
          <textarea
            rows={4}
            value={String(value ?? '')}
            placeholder={resolved.default !== undefined ? String(resolved.default) : ''}
            onChange={(event) => onChange(event.target.value || undefined)}
          />
        ) : (
          <input
            type="text"
            value={String(value ?? '')}
            placeholder={resolved.default !== undefined ? String(resolved.default) : ''}
            onChange={(event) => onChange(event.target.value || undefined)}
          />
        )}
      </div>
    )
  }

  // Objects, lists and anything untyped: a JSON box, with the parse error shown
  // rather than swallowed.
  const text =
    value === undefined ? '' : typeof value === 'string' ? value : JSON.stringify(value, null, 2)
  let invalid = false
  if (text.trim()) {
    try {
      JSON.parse(text)
    } catch {
      invalid = true
    }
  }

  return (
    <div className="field">
      {label}
      <textarea
        className={invalid ? 'invalid' : ''}
        rows={4}
        value={text}
        placeholder={resolved.type === 'array' ? '[]' : '{}'}
        onChange={(event) => {
          const raw = event.target.value
          if (!raw.trim()) return onChange(undefined)
          try {
            onChange(JSON.parse(raw))
          } catch {
            // Held as a string while it is mid-edit, so typing does not fight
            // the parser on every keystroke.
            onChange(raw)
          }
        }}
      />
      {invalid && <span className="field-error">not valid JSON yet</span>}
    </div>
  )
}

export function SchemaForm({ schema, value, onChange, emptyNote }: Props) {
  const properties = schema.properties ?? {}
  const required = new Set(schema.required ?? [])
  const names = Object.keys(properties)

  if (!names.length) {
    return <p className="muted">{emptyNote ?? 'nothing to set'}</p>
  }

  return (
    <div className="schema-form">
      {names.map((name) => (
        <Field
          key={name}
          name={name}
          schema={properties[name]}
          value={value[name]}
          required={required.has(name)}
          onChange={(next) => {
            const updated = { ...value }
            if (next === undefined) delete updated[name]
            else updated[name] = next
            onChange(updated)
          }}
        />
      ))}
    </div>
  )
}
