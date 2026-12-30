/**
 * The planner's agent list (GET /agents), fetched once per page.
 *
 * The canvas uses it for colours and hints; the editor for each agent's inputs,
 * outputs and config options. The list cannot change while the page is open.
 * A failed fetch is not kept, so the next caller tries again.
 */

import type { AgentInfo } from './types'

let agentsOnce: Promise<Map<string, AgentInfo>> | null = null

export function loadAgents(): Promise<Map<string, AgentInfo>> {
  agentsOnce ??= fetch('/agents')
    .then((response) => (response.ok ? response.json() : Promise.reject(new Error('no /agents'))))
    .then((body: { agents?: AgentInfo[] }) => new Map((body.agents ?? []).map((a) => [a.name, a])))
    .catch(() => {
      agentsOnce = null
      return new Map<string, AgentInfo>()
    })
  return agentsOnce
}
