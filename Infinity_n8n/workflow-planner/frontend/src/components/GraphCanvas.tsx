/**
 * The workflow, drawn.
 *
 * Two custom node types rather than React Flow's default: a block, and a
 * container that `foreach` and `while` render as. The container is a real
 * parent, so its children sit inside it and move with it -- which is the whole
 * reason control flow is modelled as node types in the graph format rather than
 * as a side-channel structure.
 *
 * Each block is tinted by its business area (see ../areas.ts) and numbered in
 * run order; a legend names the colours, the mini-map repeats them, and the
 * lines touching the selected block light up. Colour never works alone: every
 * block also names its area, and every problem carries an icon and its text.
 *
 * An imagined block -- a step the planner found no real agent for -- has no
 * area. It is grey, hatched and dashed, says "✦ Imagined" in text, and has its
 * own legend entry, so a missing piece is plain to see without reading colours.
 *
 * A long flow is not shrunk until it fits: it opens at a size the text can be
 * read at, from step 1, and the mini-map and the fit button show the rest.
 */

import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import {
  Background,
  BaseEdge,
  Controls,
  EdgeLabelRenderer,
  Handle,
  MarkerType,
  MiniMap,
  Panel,
  Position,
  ReactFlow,
  getSmoothStepPath,
  useNodesInitialized,
  useNodesState,
  useReactFlow,
  useStore,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeProps,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { loadAgents } from '../agents'
import { areaOf, areaRank, controlName, runOrder, type Area } from '../areas'
import { MAX_CONDITIONS, layout } from '../layout'
import type { AgentInfo, BranchNode, ValidationIssue, Workflow, WorkflowNode } from '../types'

interface BlockData extends Record<string, unknown> {
  node: WorkflowNode
  title: string
  subtitle: string
  issue?: ValidationIssue
  /** Agents only; control blocks have no business area. */
  area?: Area
  step?: number
  /** The agent's description, shown when hovering the block. */
  hint?: string
  active?: boolean
  /** Set on an imagined block: what it should do. No real agent does it yet. */
  imagined?: string
}

function IssueLine({ issue }: { issue: ValidationIssue }) {
  return (
    <div className={`block-issue ${issue.severity}`}>
      <span aria-hidden>{issue.severity === 'error' ? '✕ ' : '⚠ '}</span>
      {issue.message}
    </div>
  )
}

/**
 * What a decision tests, written on the block; its lines are labelled to match
 * ("yes"/"no" for one condition, numbers for several -- see edgeLabel in
 * ../layout.ts).
 */
function Conditions({ cases }: { cases: BranchNode['cases'] }) {
  if (cases.length === 1) {
    return <div className="block-subtitle" title={`if ${cases[0].when}`}>if {cases[0].when}</div>
  }
  return (
    <>
      {cases.slice(0, MAX_CONDITIONS).map((c, index) => (
        <div key={`${index}-${c.when}`} className="block-subtitle" title={c.when}>
          <b>{index + 1}</b> {c.when}
        </div>
      ))}
      {cases.length > MAX_CONDITIONS && (
        <div className="block-subtitle">+{cases.length - MAX_CONDITIONS} more (open the block)</div>
      )}
    </>
  )
}

function Block({ data }: NodeProps) {
  const { node, title, subtitle, issue, area, step, hint, active, imagined } = data as BlockData
  const control = controlName(node)
  const isImagined = imagined !== undefined
  const colour = isImagined ? 'var(--imagined)' : (area?.colour ?? 'var(--control)')
  const classes = [
    'block',
    control ? 'block-control' : 'block-agent',
    isImagined ? 'is-imagined' : '',
    active ? 'is-selected' : '',
    issue ? `has-${issue.severity}` : '',
  ]

  return (
    <div
      className={classes.join(' ')}
      style={{ '--block-colour': colour } as CSSProperties}
      title={hint}
    >
      <Handle type="target" position={Position.Left} />
      <div className="block-head">
        {step !== undefined && <span className="block-step">{step}</span>}
        <span className="block-title">{title}</span>
      </div>
      {node.kind === 'control' && node.control === 'branch' ? (
        <Conditions cases={node.cases} />
      ) : (
        <div className="block-subtitle">{subtitle}</div>
      )}
      <div className="block-area">
        {control ??
          (isImagined ? (
            <>
              <span className="swatch swatch-imagined" aria-hidden />
              <b>✦ Imagined</b>
              <span className="muted"> · not built yet</span>
            </>
          ) : (
            <>
              <span className="swatch" aria-hidden />
              {area?.name}
              {area?.detail && <span className="muted"> · {area.detail}</span>}
            </>
          ))}
      </div>
      {issue && <IssueLine issue={issue} />}
      <Handle type="source" position={Position.Right} />
    </div>
  )
}

function Container({ data }: NodeProps) {
  const { node, title, subtitle, step, active } = data as BlockData
  const control = node.kind === 'control' ? node.control : 'group'

  return (
    <div className={`container container-${control} ${active ? 'is-selected' : ''}`}>
      <Handle type="target" position={Position.Left} />
      <div className="container-header">
        {step !== undefined && <span className="block-step">{step}</span>}
        <span className="container-kind">{controlName(node)}</span>
        <span className="container-title">{title}</span>
        <span className="container-subtitle">{subtitle}</span>
      </div>
      <Handle type="source" position={Position.Right} />
    </div>
  )
}

const NODE_TYPES = { block: Block, container: Container }

/**
 * A decision's path. Its label ("yes", "2", "else") sits just before the block
 * the path leads to: the paths share one trunk out of the decision, and labels
 * in the middle of it stacked on top of each other.
 */
function PathEdge({ id, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, label, markerEnd, style }: EdgeProps) {
  const [path] = getSmoothStepPath({ sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition })
  return (
    <>
      <BaseEdge id={id} path={path} markerEnd={markerEnd} style={style} />
      {label && (
        <EdgeLabelRenderer>
          <div
            className="path-label"
            style={{ transform: `translate(-100%, -100%) translate(${targetX - 12}px, ${targetY - 3}px)` }}
          >
            {label}
          </div>
        </EdgeLabelRenderer>
      )}
    </>
  )
}

const EDGE_TYPES = { path: PathEdge }

/** Below this zoom the block text is too small to read. */
const READABLE_ZOOM = 0.8
const VIEW_MARGIN = 32
/** Clears the one-row legend along the top of the canvas. */
const TOP_MARGIN = 64

/**
 * Show each new layout once: the whole flow if it fits at a readable size,
 * otherwise readable, from the left, so step 1 is the first thing seen.
 */
function FirstView({ layout: laidOut }: { layout: Node[] }) {
  const flow = useReactFlow()
  const measured = useNodesInitialized()
  const current = useStore((state) => state.nodes)
  const width = useStore((state) => state.width)
  const height = useStore((state) => state.height)
  const shown = useRef<Node[] | null>(null)

  useEffect(() => {
    if (!measured || !width || !height || !laidOut.length || shown.current === laidOut) return
    // Wait until the canvas holds this layout rather than the one before it.
    const at = new Map(current.map((node) => [node.id, node.position]))
    const arrived = laidOut.every(
      (node) => at.get(node.id)?.x === node.position.x && at.get(node.id)?.y === node.position.y,
    )
    if (!arrived) return
    shown.current = laidOut

    const box = flow.getNodesBounds(current)
    const fit = Math.min(
      (width - 2 * VIEW_MARGIN) / box.width,
      (height - TOP_MARGIN - VIEW_MARGIN) / box.height,
    )
    if (fit >= READABLE_ZOOM) {
      void flow.fitView({ padding: 0.1, maxZoom: 1.1 })
      return
    }
    const zoom = READABLE_ZOOM
    const tall = box.height * zoom > height - TOP_MARGIN - VIEW_MARGIN
    void flow.setViewport({
      x: VIEW_MARGIN - box.x * zoom,
      y: tall ? TOP_MARGIN - box.y * zoom : (height - box.height * zoom) / 2 - box.y * zoom,
      zoom,
    })
  }, [measured, current, width, height, laidOut, flow])

  return null
}

function Legend({
  areas,
  controls,
  imagined,
}: {
  areas: [Area, number][]
  controls: string[]
  imagined: number
}) {
  return (
    <div className="legend">
      {imagined > 0 && areas.length > 0 && <div className="legend-row muted">Real blocks, by area:</div>}
      {areas.map(([area, count]) => (
        <div key={area.key} className="legend-row">
          <span className="swatch" style={{ background: area.colour }} aria-hidden />
          {area.name}
          <span className="muted">{count}</span>
        </div>
      ))}
      {imagined > 0 && (
        <div className="legend-row legend-imagined" title="No real agent does these yet. The workflow cannot run until each is built or replaced.">
          <span className="swatch swatch-imagined" aria-hidden />
          <b>✦ Imagined</b>
          <span>· no real block</span>
          <span className="muted">{imagined}</span>
        </div>
      )}
      {controls.map((name) => (
        <div key={name} className="legend-row legend-control">
          {name}
        </div>
      ))}
      <div className="legend-row muted">
        <span className="block-step">1</span> run order
      </div>
    </div>
  )
}

/** Mini-map: blocks in their area colour, loops as outlines, imagined blocks faint. */
function miniMapFill(node: Node): string {
  if (node.type === 'container') return 'transparent'
  const data = node.data as BlockData
  if (data.imagined !== undefined) return 'color-mix(in srgb, var(--imagined) 30%, transparent)'
  return data.area?.colour ?? 'var(--control)'
}

/** Imagined blocks also get a grey outline, dashed by styles.css. */
function miniMapOutline(node: Node): string {
  if (node.type === 'container') return 'var(--control)'
  return (node.data as BlockData).imagined === undefined ? 'transparent' : 'var(--imagined)'
}

interface Props {
  workflow: Workflow
  issues: ValidationIssue[]
  /** The block open in the inspector, if any; its lines are highlighted. */
  selectedId?: string | null
  onSelect: (node: WorkflowNode | null) => void
}

export function GraphCanvas({ workflow, issues, selectedId = null, onSelect }: Props) {
  const [placed, setPlaced] = useState<{ nodes: Node[]; edges: Edge[] }>({ nodes: [], edges: [] })
  const [nodes, setNodes, onNodesChange] = useNodesState<Node>([])
  const [agents, setAgents] = useState<Map<string, AgentInfo>>(new Map())

  useEffect(() => {
    let live = true
    void loadAgents().then((found) => live && setAgents(found))
    return () => {
      live = false
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    void layout(workflow).then((result) => {
      if (!cancelled) setPlaced(result)
    })
    return () => {
      cancelled = true
    }
  }, [workflow])

  const issueByNode = useMemo(() => {
    const map = new Map<string, ValidationIssue>()
    for (const issue of issues) {
      // An imagined block already says so on its own label.
      if (issue.code === 'imagined_block') continue
      // Errors win over warnings when a node has both; showing the milder one
      // would hide the reason the graph will not run.
      if (issue.node_id && (!map.has(issue.node_id) || issue.severity === 'error')) {
        map.set(issue.node_id, issue)
      }
    }
    return map
  }, [issues])

  const steps = useMemo(() => runOrder(workflow), [workflow])
  const imaginedBlocks = useMemo(() => workflow.meta?.imagined ?? {}, [workflow])

  const decorated = useMemo(
    () =>
      placed.nodes.map((node) => {
        const block = (node.data as BlockData).node
        const agent = block.kind === 'agent' ? agents.get(block.agent) : undefined
        const imagined = block.kind === 'agent' ? imaginedBlocks[node.id] : undefined
        return {
          ...node,
          data: {
            ...node.data,
            issue: issueByNode.get(node.id),
            area: block.kind === 'agent' && imagined === undefined ? areaOf(agent) : undefined,
            step: steps.get(node.id),
            hint:
              imagined !== undefined
                ? `Imagined block, not built yet. It should: ${imagined || (node.data as BlockData).title}`
                : agent?.description,
            active: node.id === selectedId,
            imagined,
          },
        }
      }),
    [placed, agents, issueByNode, steps, selectedId, imaginedBlocks],
  )

  // React Flow measures each block and reports the size through onNodesChange.
  // The size has to stay on our copy of the node: a copy without it is taken
  // as a new, unmeasured block, which left the mini-map empty and the first
  // view waiting for sizes that never came.
  useEffect(() => {
    setNodes((previous) => {
      const sizes = new Map(previous.map((node) => [node.id, node.measured]))
      return decorated.map((node) => ({ ...node, measured: sizes.get(node.id) ?? node.measured }))
    })
  }, [decorated, setNodes])

  const edges = useMemo(
    () =>
      placed.edges.map((edge) => {
        const active = selectedId !== null && (edge.source === selectedId || edge.target === selectedId)
        return {
          ...edge,
          animated: edge.animated || active,
          className: `${edge.className ?? ''}${active ? ' is-active' : ''}`,
          markerEnd: {
            type: MarkerType.ArrowClosed,
            width: 16,
            height: 16,
            color: active ? 'var(--accent)' : 'var(--edge)',
          },
        }
      }),
    [placed, selectedId],
  )

  const legend = useMemo(() => {
    const counts = new Map<string, [Area, number]>()
    const controls = new Set<string>()
    let imagined = 0
    for (const node of decorated) {
      const { area, node: block } = node.data as BlockData
      if (area) counts.set(area.key, [area, (counts.get(area.key)?.[1] ?? 0) + 1])
      if ((node.data as BlockData).imagined !== undefined) imagined += 1
      const name = controlName(block)
      if (name) controls.add(name)
    }
    const areas = [...counts.values()].sort((a, b) => areaRank(a[0].key) - areaRank(b[0].key))
    return { areas, controls: [...controls], imagined }
  }, [decorated])

  const handleSelect = useCallback(
    (_: unknown, node: Node) => onSelect((node.data as BlockData).node),
    [onSelect],
  )

  return (
    <ReactFlow
      nodes={nodes}
      edges={edges}
      nodeTypes={NODE_TYPES}
      edgeTypes={EDGE_TYPES}
      onNodesChange={onNodesChange}
      // The layout places every block; dragging one would be undone by the
      // next update. Dragging anywhere, blocks included, moves the view.
      nodesDraggable={false}
      onNodeClick={handleSelect}
      onPaneClick={() => onSelect(null)}
      // Scrolling moves around the flow like a page; pinch or Ctrl+scroll zooms.
      panOnScroll
      minZoom={0.1}
      colorMode="system"
      proOptions={{ hideAttribution: true }}
    >
      <FirstView layout={placed.nodes} />
      <Background gap={18} size={1.2} />
      <Controls showInteractive={false} fitViewOptions={{ padding: 0.1 }} />
      <MiniMap
        pannable
        zoomable
        nodeBorderRadius={6}
        nodeColor={miniMapFill}
        nodeStrokeColor={miniMapOutline}
        nodeClassName={(node) => ((node.data as BlockData).imagined !== undefined ? 'is-imagined' : '')}
        nodeStrokeWidth={3}
      />
      {nodes.length > 0 && (
        <Panel position="top-left">
          <Legend areas={legend.areas} controls={legend.controls} imagined={legend.imagined} />
        </Panel>
      )}
    </ReactFlow>
  )
}
