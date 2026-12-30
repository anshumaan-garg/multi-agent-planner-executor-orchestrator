/**
 * What the planner looked up.
 *
 * Each result is labelled with whether the page was actually read or only its
 * snippet seen. That distinction is worth surfacing rather than hiding: a plan
 * built on snippets is a plan built on headlines, and knowing which happened
 * tells you how much to trust what the model concluded.
 */

import type { SearchBatch } from '../types'

export function SearchFeed({ searches }: { searches: SearchBatch[] }) {
  if (!searches.length) return null

  return (
    <section className="panel">
      <header className="panel-header">
        <span className="panel-title">Research</span>
        <span className="panel-meta">
          {searches.length} search{searches.length === 1 ? '' : 'es'}
        </span>
      </header>
      <div className="panel-body">
        {searches.map((batch, index) => (
          <div className="search-batch" key={`${batch.query}-${index}`}>
            <div className="search-query">
              <span className="provider">{batch.provider}</span> {batch.query}
            </div>
            {batch.results.map((result) => (
              <a
                className="search-result"
                key={result.url}
                href={result.url}
                target="_blank"
                rel="noreferrer"
              >
                <span className={`badge ${result.content ? 'read' : 'snippet'}`}>
                  {result.content ? 'read' : 'snippet'}
                </span>
                <span className="search-title">{result.title}</span>
                {result.snippet && <span className="search-snippet">{result.snippet}</span>}
              </a>
            ))}
          </div>
        ))}
      </div>
    </section>
  )
}
