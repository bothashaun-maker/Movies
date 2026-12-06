import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { CATEGORY_COLORS, NODE_DEFS, defaultValues, defsByCategory } from '../lib/nodeDefs';
import { LAYOUT, allDefs, nodeHeight, nodeRows, portPosition, widgetTop } from '../lib/graph';
import type { GNode, Graph, Widget } from '../types';

type Props = {
  graph: Graph;
  onChange: (graph: Graph) => void;
  template: string;
  onTemplate: (kind: string) => void;
  onImport: (file: File) => void;
  onExport: () => void;
  onValidate: () => void;
  onQueue: () => void;
  busy: boolean;
  hint: { tone: 'ok' | 'warn' | 'err'; text: string } | null;
};

const TYPE_COLORS: Record<string, string> = {
  MODEL: '#8b6dff',
  CLIP: '#6fb1ff',
  VAE: '#6fe0c8',
  CONDITIONING: '#c58bff',
  LATENT: '#f4a45f',
  NOISE: '#9aa7b8',
  GUIDER: '#ffb36b',
  SIGMAS: '#ffd36b',
  SAMPLER: '#ff8b9d',
  IMAGE: '#5fd0a0',
  AUDIO: '#6fd6ff',
  VIDEO: '#ff6d9d',
  MASK: '#b9c6d6',
  LINK: '#7d8b9d',
};

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));
const portColor = (type: string) => TYPE_COLORS[type] ?? '#7d8b9d';

type Drag =
  | { kind: 'pan'; startX: number; startY: number; originX: number; originY: number }
  | { kind: 'node'; id: string; dx: number; dy: number }
  | { kind: 'link'; from: string; fromSlot: number }
  | null;

export function Canvas({ graph, onChange, template, onTemplate, onImport, onExport, onValidate, onQueue, busy, hint }: Props) {
  const shellRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<Drag>(null);
  const [view, setView] = useState({ x: 24, y: 16, z: 0.66 });
  const [selected, setSelected] = useState<string | null>(null);
  const [linking, setLinking] = useState<{ from: string; fromSlot: number; x: number; y: number } | null>(null);
  const [dropActive, setDropActive] = useState(false);

  const graphRef = useRef(graph);
  const viewRef = useRef(view);
  const changeRef = useRef(onChange);
  graphRef.current = graph;
  viewRef.current = view;
  changeRef.current = onChange;

  const defs = useMemo(() => allDefs(graph), [graph]);
  const selectedNode = graph.nodes.find((node) => node.id === selected) ?? null;
  const selectedDef = selectedNode ? defs[selectedNode.type] : null;

  const toWorld = useCallback((clientX: number, clientY: number) => {
    const rect = shellRef.current?.getBoundingClientRect();
    const current = viewRef.current;
    return {
      x: (clientX - (rect?.left ?? 0) - current.x) / current.z,
      y: (clientY - (rect?.top ?? 0) - current.y) / current.z,
    };
  }, []);

  const fit = useCallback(() => {
    const element = shellRef.current;
    const nodes = graphRef.current.nodes;
    if (!element) return;
    if (!nodes.length) {
      setView({ x: 40, y: 24, z: 0.8 });
      return;
    }
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const node of nodes) {
      const def = allDefs(graphRef.current)[node.type];
      if (!def) continue;
      minX = Math.min(minX, node.x);
      minY = Math.min(minY, node.y);
      maxX = Math.max(maxX, node.x + LAYOUT.width);
      maxY = Math.max(maxY, node.y + nodeHeight(def));
    }
    if (!Number.isFinite(minX)) return;
    const padding = 36;
    const zoom = clamp(
      Math.min((element.clientWidth - padding * 2) / (maxX - minX), (element.clientHeight - padding * 2) / (maxY - minY)),
      0.18,
      1.05,
    );
    setView({ x: padding - minX * zoom, y: padding - minY * zoom, z: zoom });
  }, []);

  useEffect(() => {
    const id = requestAnimationFrame(fit);
    return () => cancelAnimationFrame(id);
  }, [template, fit]);

  const updateNodeValue = (nodeId: string, name: string, value: string | number | boolean) => {
    changeRef.current({
      ...graphRef.current,
      nodes: graphRef.current.nodes.map((node) =>
        node.id === nodeId ? { ...node, values: { ...node.values, [name]: value } } : node,
      ),
    });
  };

  const connect = (from: string, fromSlot: number, to: string, toSlot: number) => {
    if (from === to) return;
    const targetDef = defs[graphRef.current.nodes.find((node) => node.id === to)?.type ?? ''];
    const sourceDef = defs[graphRef.current.nodes.find((node) => node.id === from)?.type ?? ''];
    if (!targetDef || !sourceDef) return;
    const sourceType = sourceDef.outputs[fromSlot]?.type;
    const targetType = targetDef.inputs[toSlot]?.type;
    if (sourceType && targetType && sourceType !== targetType) return;
    const links = graphRef.current.links.filter((link) => !(link.to === to && link.toSlot === toSlot));
    changeRef.current({
      ...graphRef.current,
      links: [...links, { id: `l${Date.now().toString(36)}`, from, fromSlot, to, toSlot }],
    });
  };

  useEffect(() => {
    const onMove = (event: PointerEvent) => {
      const drag = dragRef.current;
      if (!drag) return;
      if (drag.kind === 'pan') {
        setView((current) => ({
          ...current,
          x: drag.originX + (event.clientX - drag.startX),
          y: drag.originY + (event.clientY - drag.startY),
        }));
        return;
      }
      if (drag.kind === 'node') {
        const world = toWorld(event.clientX, event.clientY);
        changeRef.current({
          ...graphRef.current,
          nodes: graphRef.current.nodes.map((node) =>
            node.id === drag.id ? { ...node, x: Math.round(world.x - drag.dx), y: Math.round(world.y - drag.dy) } : node,
          ),
        });
        return;
      }
      if (drag.kind === 'link') {
        const world = toWorld(event.clientX, event.clientY);
        setLinking({ from: drag.from, fromSlot: drag.fromSlot, x: world.x, y: world.y });
      }
    };

    const onUp = (event: PointerEvent) => {
      const drag = dragRef.current;
      dragRef.current = null;
      if (drag?.kind !== 'link') return;
      setLinking(null);
      const element = document.elementFromPoint(event.clientX, event.clientY)?.closest('[data-socket]') as HTMLElement | null;
      if (!element) return;
      if (element.dataset.kind !== 'in') return;
      const to = element.dataset.node;
      const slot = Number(element.dataset.slot);
      if (!to || Number.isNaN(slot)) return;
      connect(drag.from, drag.fromSlot, to, slot);
    };

    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [toWorld]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (/INPUT|TEXTAREA|SELECT/.test(target.tagName)) return;
      if ((event.key === 'Delete' || event.key === 'Backspace') && selected) {
        event.preventDefault();
        changeRef.current({
          ...graphRef.current,
          nodes: graphRef.current.nodes.filter((node) => node.id !== selected),
          links: graphRef.current.links.filter((link) => link.from !== selected && link.to !== selected),
        });
        setSelected(null);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [selected]);

  const addNode = (type: string) => {
    const def = defs[type];
    if (!def) return;
    const element = shellRef.current;
    const center = element
      ? toWorld(element.getBoundingClientRect().left + element.clientWidth / 2, element.getBoundingClientRect().top + element.clientHeight / 2)
      : { x: 80, y: 80 };
    const id = String(Math.max(0, ...graph.nodes.map((node) => Number(node.id) || 0)) + 1);
    changeRef.current({
      ...graph,
      nodes: [...graph.nodes, { id, type, x: Math.round(center.x - LAYOUT.width / 2 + (graph.nodes.length % 4) * 24), y: Math.round(center.y - 80 + (graph.nodes.length % 4) * 18), values: defaultValues(def) }],
    });
    setSelected(id);
  };

  const removeSelected = () => {
    if (!selected) return;
    onChange({
      ...graph,
      nodes: graph.nodes.filter((node) => node.id !== selected),
      links: graph.links.filter((link) => link.from !== selected && link.to !== selected),
    });
    setSelected(null);
  };

  const linkPaths = graph.links.map((link) => {
    const fromNode = graph.nodes.find((node) => node.id === link.from);
    const toNode = graph.nodes.find((node) => node.id === link.to);
    if (!fromNode || !toNode) return null;
    const fromDef = defs[fromNode.type];
    const toDef = defs[toNode.type];
    if (!fromDef || !toDef) return null;
    const start = portPosition(fromNode, fromDef, 'out', link.fromSlot);
    const end = portPosition(toNode, toDef, 'in', link.toSlot);
    const dx = Math.max(46, Math.abs(end.x - start.x) * 0.45);
    return {
      id: link.id,
      d: `M ${start.x} ${start.y} C ${start.x + dx} ${start.y}, ${end.x - dx} ${end.y}, ${end.x} ${end.y}`,
      color: portColor(fromDef.outputs[link.fromSlot]?.type ?? 'LINK'),
    };
  });

  const tempPath = (() => {
    if (!linking) return null;
    const fromNode = graph.nodes.find((node) => node.id === linking.from);
    const fromDef = fromNode ? defs[fromNode.type] : null;
    if (!fromNode || !fromDef) return null;
    const start = portPosition(fromNode, fromDef, 'out', linking.fromSlot);
    const dx = Math.max(46, Math.abs(linking.x - start.x) * 0.45);
    return `M ${start.x} ${start.y} C ${start.x + dx} ${start.y}, ${linking.x - dx} ${linking.y}, ${linking.x} ${linking.y}`;
  })();

  const renderWidget = (node: GNode, widget: Widget) => {
    const value = node.values[widget.name];
    const stop = (event: { stopPropagation: () => void }) => event.stopPropagation();
    if (widget.kind === 'text') {
      return (
        <label className="w-text" key={widget.name} onPointerDown={stop}>
          <span>{widget.label}</span>
          <textarea
            value={String(value ?? '')}
            spellCheck={false}
            onChange={(event) => updateNodeValue(node.id, widget.name, event.target.value)}
            onPointerDown={stop}
          />
        </label>
      );
    }
    if (widget.kind === 'select') {
      const options = widget.options ?? [];
      const current = String(value ?? '');
      return (
        <label className="w-field" key={widget.name} onPointerDown={stop}>
          <span>{widget.label}</span>
          <select value={current} onChange={(event) => updateNodeValue(node.id, widget.name, event.target.value)} onPointerDown={stop}>
            {!options.includes(current) && current !== '' ? <option value={current}>{current}</option> : null}
            {options.map((option) => (
              <option key={option} value={option}>
                {option}
              </option>
            ))}
          </select>
        </label>
      );
    }
    return (
      <label className="w-field" key={widget.name} onPointerDown={stop}>
        <span>{widget.label}</span>
        <input
          type={widget.kind === 'number' || widget.kind === 'seed' ? 'number' : 'text'}
          value={String(value ?? '')}
          step={widget.step}
          min={widget.min}
          max={widget.max}
          spellCheck={false}
          onChange={(event) =>
            updateNodeValue(node.id, widget.name, widget.kind === 'number' || widget.kind === 'seed' ? Number(event.target.value) : event.target.value)
          }
          onPointerDown={stop}
        />
      </label>
    );
  };

  const palette = useMemo(() => {
    const imported = Object.values(graph.defs ?? {}).filter((def) => def.category === 'Imported');
    if (!imported.length) return defsByCategory();
    return [...defsByCategory(), { category: 'Imported', defs: imported }];
  }, [graph.defs]);

  return (
    <div className="canvas-view">
      <div className="canvas-toolbar">
        <div className="group">
          <select value={template} onChange={(event) => onTemplate(event.target.value)} className="select">
            <option value="h3">MiniMax H3 · dual T4</option>
            <option value="taomate">H3 TaoMate · 3 step</option>
            <option value="ltx">LTX-2.5 · lip-sync (tunnel)</option>
            <option value="blank">Blank canvas</option>
            {!['h3', 'taomate', 'ltx', 'blank'].includes(template) ? <option value={template}>Imported workflow</option> : null}
          </select>
          <label className={`btn ghost file ${dropActive ? 'drop' : ''}`}
            onDragOver={(event) => {
              event.preventDefault();
              setDropActive(true);
            }}
            onDragLeave={() => setDropActive(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDropActive(false);
              const file = event.dataTransfer.files?.[0];
              if (file) onImport(file);
            }}
          >
            Import workflow
            <input
              type="file"
              accept=".json,application/json"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) onImport(file);
                event.target.value = '';
              }}
            />
          </label>
          <button className="btn ghost" onClick={onExport}>Export JSON</button>
        </div>
        <div className="group">
          <button className="btn ghost" onClick={fit}>Fit</button>
          <button className="btn ghost" onClick={onValidate} disabled={busy}>Validate</button>
          <button className="btn primary" onClick={onQueue} disabled={busy}>
            {busy ? 'Working…' : 'Queue prompt'}
          </button>
        </div>
      </div>

      <div className="canvas-body">
        <aside className="palette">
          <div className="palette-title">Nodes</div>
          <div className="palette-scroll">
            {palette.map((group) => (
              <div key={group.category} className="palette-group">
                <div className="palette-cat" style={{ color: CATEGORY_COLORS[group.category] ?? '#9aa7b8' }}>
                  {group.category}
                </div>
                {group.defs.map((def) => (
                  <button key={def.type} className="palette-item" onClick={() => addNode(def.type)} title={def.type}>
                    {def.title}
                  </button>
                ))}
              </div>
            ))}
          </div>
        </aside>

        <div
          ref={shellRef}
          className="canvas-shell"
          style={{
            backgroundSize: `${24 * view.z}px ${24 * view.z}px`,
            backgroundPosition: `${view.x}px ${view.y}px`,
          }}
          onPointerDown={(event) => {
            if ((event.target as HTMLElement).dataset.canvas !== 'true') return;
            setSelected(null);
            dragRef.current = { kind: 'pan', startX: event.clientX, startY: event.clientY, originX: view.x, originY: view.y };
          }}
          onWheel={(event) => {
            event.preventDefault();
            const rect = shellRef.current?.getBoundingClientRect();
            if (!rect) return;
            const zoom = clamp(view.z * (event.deltaY < 0 ? 1.08 : 0.93), 0.16, 1.8);
            const px = event.clientX - rect.left;
            const py = event.clientY - rect.top;
            setView({
              z: zoom,
              x: px - ((px - view.x) / view.z) * zoom,
              y: py - ((py - view.y) / view.z) * zoom,
            });
          }}
        >
          <div className="canvas-bg" data-canvas="true" />
          <div className="world" style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.z})` }}>
            <svg className="link-layer" width="1" height="1">
              {linkPaths.map((path) =>
                path ? (
                  <path
                    key={path.id}
                    d={path.d}
                    stroke={path.color}
                    className="link"
                    onPointerDown={(event) => {
                      event.stopPropagation();
                      onChange({ ...graph, links: graph.links.filter((link) => link.id !== path.id) });
                    }}
                  />
                ) : null,
              )}
              {tempPath ? <path d={tempPath} className="link temp" /> : null}
            </svg>

            {graph.nodes.map((node) => {
              const def = defs[node.type];
              if (!def) return null;
              const height = nodeHeight(def);
              const rows = nodeRows(def);
              const color = CATEGORY_COLORS[def.category] ?? '#8894a6';
              return (
                <div
                  key={node.id}
                  className={`node ${selected === node.id ? 'selected' : ''}`}
                  style={{ left: node.x, top: node.y, width: LAYOUT.width, height }}
                  onPointerDown={(event) => {
                    event.stopPropagation();
                    setSelected(node.id);
                    if ((event.target as HTMLElement).closest('input,select,textarea,button,[data-socket]')) return;
                    const world = toWorld(event.clientX, event.clientY);
                    dragRef.current = { kind: 'node', id: node.id, dx: world.x - node.x, dy: world.y - node.y };
                  }}
                >
                  <div className="node-head" style={{ borderColor: color }}>
                    <span className="dot" style={{ background: color }} />
                    <span className="node-title" title={node.type}>{def.title}</span>
                    <span className="node-id">#{node.id}</span>
                  </div>

                  <div className="ports" style={{ height: LAYOUT.portTop + rows * LAYOUT.portRow }}>
                    {def.inputs.map((port, index) => {
                      const filled = graph.links.some((link) => link.to === node.id && link.toSlot === index);
                      return (
                        <div key={port.name} className="port-row" style={{ top: LAYOUT.portTop + index * LAYOUT.portRow }}>
                          <span
                            className={`socket in ${filled ? 'filled' : ''}`}
                            data-socket="true"
                            data-node={node.id}
                            data-slot={index}
                            data-kind="in"
                            style={{ borderColor: portColor(port.type) }}
                            title={`${port.name} · ${port.type}`}
                          />
                          <span className="port-label">{port.name}</span>
                        </div>
                      );
                    })}
                    {def.outputs.map((port, index) => (
                      <div key={port.name} className="port-row out" style={{ top: LAYOUT.portTop + index * LAYOUT.portRow }}>
                        <span className="port-label">{port.name}</span>
                        <span
                          className={`socket out ${graph.links.some((link) => link.from === node.id && link.fromSlot === index) ? 'filled' : ''}`}
                          data-socket="true"
                          data-node={node.id}
                          data-slot={index}
                          data-kind="out"
                          style={{ borderColor: portColor(port.type) }}
                          title={`${port.name} · ${port.type}`}
                          onPointerDown={(event) => {
                            event.stopPropagation();
                            event.preventDefault();
                            dragRef.current = { kind: 'link', from: node.id, fromSlot: index };
                            const world = toWorld(event.clientX, event.clientY);
                            setLinking({ from: node.id, fromSlot: index, x: world.x, y: world.y });
                          }}
                        />
                      </div>
                    ))}
                  </div>

                  <div className="widgets" style={{ top: widgetTop(node, def) - node.y }}>
                    {def.widgets.map((widget) => renderWidget(node, widget))}
                  </div>
                </div>
              );
            })}
          </div>

          <div className="canvas-zoom">
            <button className="btn tiny" onClick={() => setView((current) => ({ ...current, z: clamp(current.z * 1.12, 0.16, 1.8) }))}>+</button>
            <span>{Math.round(view.z * 100)}%</span>
            <button className="btn tiny" onClick={() => setView((current) => ({ ...current, z: clamp(current.z * 0.89, 0.16, 1.8) }))}>−</button>
          </div>
        </div>

        <aside className="inspector">
          {hint ? <div className={`hint ${hint.tone}`}>{hint.text}</div> : null}
          <div className="stat-row">
            <div>
              <b>{graph.nodes.length}</b>
              <span>nodes</span>
            </div>
            <div>
              <b>{graph.links.length}</b>
              <span>links</span>
            </div>
          </div>
          {selectedNode && selectedDef ? (
            <div className="inspector-block">
              <div className="inspector-title">{selectedDef.title}</div>
              <code className="code">{selectedNode.type}</code>
              {selectedDef.blurb ? <p className="muted">{selectedDef.blurb}</p> : null}
              <button className="btn danger tiny" onClick={removeSelected}>Delete node</button>
            </div>
          ) : (
            <p className="muted small">Select a node to inspect it. Drag from an output socket to an input socket to connect. Drag a link off the canvas to remove it.</p>
          )}
          <div className="inspector-block">
            <div className="inspector-title">Canvas rules</div>
            <ul className="muted small">
              <li>Frames snap to 24 fps and the H3 17n+5 grid.</li>
              <li>Canvas rounds to multiples of 32 px.</li>
              <li>Sampling and decoding are separate processes on the T4s.</li>
            </ul>
          </div>
        </aside>
      </div>
    </div>
  );
}

export const nodeTypes = Object.keys(NODE_DEFS);
