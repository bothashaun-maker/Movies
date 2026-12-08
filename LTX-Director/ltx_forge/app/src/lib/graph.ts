import { NODE_DEFS, defaultValues } from './nodeDefs';
import type { GLink, GNode, Graph, NodeDef, Port, Widget, Workflow } from '../types';

export const LAYOUT = {
  width: 268,
  header: 30,
  portRow: 20,
  portTop: 10,
  textWidget: 76,
  fieldWidget: 44,
  padBottom: 8,
};

export const DEFAULT_PROMPT =
  'A woman in a green dress dances under warm courtyard string lights. Her dress and curls swirl as the camera gently tracks her. Audio: soft acoustic guitar, footsteps and a light evening breeze.';

export const canvasSize = (megapixels: number, aspect: string) => {
  const [aw, ah] = (aspect || '2:3').split(':').map(Number);
  const ratio = aw && ah ? aw / ah : 2 / 3;
  const width = Math.max(32, Math.round(Math.sqrt((megapixels * 1_000_000 * ratio) / 1) / 32) * 32);
  const height = Math.max(32, Math.round(Math.sqrt(megapixels * 1_000_000 / ratio) / 32) * 32);
  return { width, height };
};

export const frameCount = (seconds: number) => {
  const frames = Math.max(5, Math.round(seconds * 24));
  return frames + ((5 - (frames % 17)) % 17);
};

export const allDefs = (graph: Graph): Record<string, NodeDef> => ({ ...NODE_DEFS, ...(graph.defs ?? {}) });

export const defFor = (graph: Graph, type: string): NodeDef | undefined => allDefs(graph)[type];

export const nodeRows = (def: NodeDef) => Math.max(def.inputs.length, def.outputs.length);

export const widgetHeights = (def: NodeDef) =>
  def.widgets.reduce((sum, widget) => sum + (widget.kind === 'text' ? LAYOUT.textWidget : LAYOUT.fieldWidget), 0);

export const nodeHeight = (def: NodeDef) =>
  LAYOUT.header + LAYOUT.portTop + nodeRows(def) * LAYOUT.portRow + widgetHeights(def) + LAYOUT.padBottom;

export const portPosition = (node: GNode, _def: NodeDef, kind: 'in' | 'out', index: number) => ({
  x: kind === 'in' ? node.x : node.x + LAYOUT.width,
  y: node.y + LAYOUT.header + LAYOUT.portTop + index * LAYOUT.portRow + LAYOUT.portRow / 2,
});

export const widgetTop = (node: GNode, def: NodeDef) =>
  node.y + LAYOUT.header + LAYOUT.portTop + nodeRows(def) * LAYOUT.portRow;

// ------------------------------------------------------------------ serialization

export function serializeGraph(graph: Graph): Workflow {
  const defs = allDefs(graph);
  const workflow: Workflow = {};
  for (const node of graph.nodes) {
    const def = defs[node.type];
    if (!def) continue;
    const inputs: Record<string, unknown> = {};
    for (const widget of def.widgets) {
      const value = node.values[widget.name];
      if (value === undefined) continue;
      if (widget.kind === 'media' && String(value).trim() === '') continue;
      if (widget.kind === 'number' || widget.kind === 'seed') inputs[widget.name] = Number(value) || 0;
      else if (widget.kind === 'toggle') inputs[widget.name] = Boolean(value);
      else inputs[widget.name] = value;
    }
    def.inputs.forEach((port, index) => {
      const link = graph.links.find((candidate) => candidate.to === node.id && candidate.toSlot === index);
      if (link) inputs[port.name] = [link.from, link.fromSlot];
    });
    // Drop empty text inputs so ComfyUI keeps its own defaults for untouched fields.
    for (const [key, value] of Object.entries(inputs)) {
      if (value === '') delete inputs[key];
    }
    // LTX nodes carry an editable class type that only affects exported JSON.
    const override = typeof node.values.class_type === 'string' ? node.values.class_type.trim() : '';
    delete inputs.class_type;
    workflow[node.id] = { class_type: override || node.type, inputs };
  }
  return workflow;
}

export const exportWorkflow = (graph: Graph) => JSON.stringify(serializeGraph(graph), null, 2);

// ------------------------------------------------------------------ templates

type TemplateKind = 'h3' | 'taomate' | 'ltx' | 'blank';

export const LTX_PROMPT =
  'The person speaks straight to camera with natural lip and jaw movement locked to the audio. Soft key light, shallow depth of field, subtle head motion.';

const node = (id: string, type: string, x: number, y: number, values: Record<string, string | number | boolean> = {}): GNode => ({
  id,
  type,
  x,
  y,
  values: { ...defaultValues(NODE_DEFS[type]), ...values },
});

export function buildTemplate(kind: TemplateKind, options: { prompt?: string; megapixels?: number; aspect?: string; seconds?: number; seed?: number } = {}): Graph {
  if (kind === 'blank') return { nodes: [], links: [] };

  if (kind === 'ltx') {
    const nodes: GNode[] = [
      node('1', 'LoadImage', 60, 80, { image: '' }),
      node('2', 'LoadAudio', 60, 340, { audio: '' }),
      node('3', 'LTXAvatarLipSync', 440, 80, {
        prompt: options.prompt ?? LTX_PROMPT,
        class_type: 'LTX25AvatarLipSync',
        resolution: '704p',
        steps: 8,
        fps: 24,
        seed: options.seed ?? 42,
      }),
      node('4', 'SaveVideo', 860, 80, { filename_prefix: 'ltx_avatar/clip', format: 'mp4', 'format.codec': 'h264' }),
    ];
    const tuples: [string, number, string, number][] = [
      ['1', 0, '3', 0],
      ['2', 0, '3', 1],
      ['3', 0, '4', 0],
    ];
    return { nodes, links: tuples.map(([from, fromSlot, to, toSlot], index) => ({ id: `l${index + 1}`, from, fromSlot, to, toSlot })) };
  }

  const megapixels = options.megapixels ?? 0.4;
  const aspect = options.aspect ?? '2:3';
  const { width, height } = canvasSize(megapixels, aspect);
  const length = frameCount(options.seconds ?? 5);
  const prompt = options.prompt ?? DEFAULT_PROMPT;
  const seed = options.seed ?? 42;
  const taomate = kind === 'taomate';
  const family = taomate ? 'fl2va' : 'ref2va';

  const nodes: GNode[] = [
    node('1', 'UNETLoaderH3TensorParallel', 40, 70, { unet_name: `minimax_h3_${family}_pruned_int8_convrot.safetensors` }),
    node('2', 'CLIPLoaderMultiGPU', 40, 300, { clip_name: 'qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors', type: 'minimax', device: 'cuda:1' }),
    node('3', 'VAELoaderMultiGPU', 40, 520, { vae_name: 'minimax_h3_video_vae_fp16.safetensors', device: 'cuda:0' }),
    node('4', 'VAELoaderMultiGPU', 40, 700, { vae_name: 'minimax_h3_audio_vae_fp32.safetensors', device: 'cuda:1' }),
    node('5', 'LoraLoaderModelOnly', 390, 70, {
      lora_name: taomate
        ? 'minimax_h3_taomate_fl2va_3step_ema_comfyui.safetensors'
        : 'minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors',
      strength_model: 1,
    }),
    node('7', 'MiniMaxH3ImageToVideo', 390, 320, { prompt, width, height, length }),
    node('8', 'RandomNoise', 960, 300, { noise_seed: seed }),
    node('9', 'BasicGuider', 1120, 70),
    node('10', 'KSamplerSelect', 960, 500, { sampler_name: taomate ? 'res_multistep' : 'er_sde' }),
    node('12', 'SamplerCustomAdvanced', 1380, 330),
    node('13', 'VAEDecode', 1740, 300),
    node('14', 'VAEDecodeAudio', 1740, 560),
    node('15', 'CreateVideo', 2100, 320, { fps: 24, bit_depth: 8 }),
    node('16', 'H3IsolatedSaveVideo', 2460, 320, { filename_prefix: 'h3_forge/clip' }),
    node('18', 'LoadImage', 390, 900, { image: '' }),
  ];

  if (taomate) nodes.push(node('11', 'ManualSigmas', 960, 700, { sigmas: '1.0, 0.961165, 0.853333, 0.0' }));
  else nodes.push(node('6', 'MiniMaxH3SigmaShift', 720, 70, { shift_video: 6, shift_audio: 3 }), node('11', 'BasicScheduler', 960, 700, { scheduler: 'sgm_uniform', steps: 4, denoise: 1 }));

  const tuples: [string, number, string, number][] = taomate
    ? [
        ['1', 0, '5', 0],
        ['2', 0, '7', 0],
        ['3', 0, '7', 1],
        ['5', 0, '9', 0],
        ['7', 0, '9', 1],
        ['8', 0, '12', 0],
        ['9', 0, '12', 1],
        ['10', 0, '12', 2],
        ['11', 0, '12', 3],
        ['7', 1, '12', 4],
        ['12', 0, '13', 0],
        ['3', 0, '13', 1],
        ['12', 0, '14', 0],
        ['4', 0, '14', 1],
        ['13', 0, '15', 0],
        ['14', 0, '15', 1],
        ['15', 0, '16', 0],
      ]
    : [
        ['1', 0, '5', 0],
        ['5', 0, '6', 0],
        ['2', 0, '7', 0],
        ['3', 0, '7', 1],
        ['6', 0, '9', 0],
        ['7', 0, '9', 1],
        ['6', 0, '11', 0],
        ['8', 0, '12', 0],
        ['9', 0, '12', 1],
        ['10', 0, '12', 2],
        ['11', 0, '12', 3],
        ['7', 1, '12', 4],
        ['12', 0, '13', 0],
        ['3', 0, '13', 1],
        ['12', 0, '14', 0],
        ['4', 0, '14', 1],
        ['13', 0, '15', 0],
        ['14', 0, '15', 1],
        ['15', 0, '16', 0],
      ];

  return { nodes, links: tuples.map(([from, fromSlot, to, toSlot], index) => ({ id: `l${index + 1}`, from, fromSlot, to, toSlot })) };
}

/** Apply a dataset row / dataset defaults onto an existing canvas. */
export function applyParams(
  graph: Graph,
  params: { prompt?: string; seed?: number; width?: number; height?: number; length?: number; image?: string },
) {
  return {
    ...graph,
    nodes: graph.nodes.map((current) => {
      const def = defFor(graph, current.type);
      if (!def) return current;
      const values = { ...current.values };
      if (current.type === 'RandomNoise' && params.seed !== undefined) values.noise_seed = params.seed;
      if (current.type === 'LoadImage' && params.image !== undefined) values.image = params.image;
      if (current.type === 'LTXAvatarLipSync') {
        if (params.prompt !== undefined) values.prompt = params.prompt;
        if (params.seed !== undefined) values.seed = params.seed;
      }
      if (/MiniMaxH3(ImageToVideo|DistilledImageToVideo)$/.test(current.type)) {
        if (params.prompt !== undefined) values.prompt = params.prompt;
        if (params.width !== undefined) values.width = params.width;
        if (params.height !== undefined) values.height = params.height;
        if (params.length !== undefined) values.length = params.length;
      }
      return { ...current, values };
    }),
  };
}

// ------------------------------------------------------------------ import (Comfy UI + API formats)

type LiteNode = {
  id: number | string;
  type: string;
  pos?: [number, number];
  title?: string;
  widgets_values?: unknown[];
  inputs?: { name: string; type: string }[];
  outputs?: { name: string; type: string }[];
};

function synthesizeDef(type: string, inputs: Port[], outputs: Port[], widgets: Widget[]): NodeDef {
  return { type, title: type, category: 'Imported', inputs, outputs, widgets };
}

function inferWidget(name: string, value: unknown, index: number): Widget {
  if (typeof value === 'number') return { name: name || `value_${index}`, label: name || `value ${index}`, kind: 'number' };
  if (typeof value === 'boolean') return { name: name || `value_${index}`, label: name || `value ${index}`, kind: 'toggle' };
  return {
    name: name || `value_${index}`,
    label: name || `value ${index}`,
    kind: typeof value === 'string' && value.length > 40 ? 'text' : 'media',
  };
}

export function importWorkflow(raw: string): Graph {
  let data: Record<string, unknown>;
  try {
    data = JSON.parse(raw) as Record<string, unknown>;
  } catch {
    throw new Error('That file is not valid JSON.');
  }

  if (Array.isArray(data.nodes)) return importLitegraph(data as { nodes: LiteNode[]; links?: unknown[] });
  const entries = Object.entries(data).filter(([, value]) => value && typeof value === 'object' && 'class_type' in (value as object));
  if (!entries.length) throw new Error('No ComfyUI nodes found. Use a workflow .json or an API-format prompt.');
  return importApiFormat(entries as [string, { class_type: string; inputs?: Record<string, unknown> }][]);
}

function importApiFormat(entries: [string, { class_type: string; inputs?: Record<string, unknown> }][]): Graph {
  const defs: Record<string, NodeDef> = {};
  const nodes: GNode[] = [];
  const links: GLink[] = [];
  const known = new Set(entries.map(([, value]) => value.class_type));

  for (const [nodeId, value] of entries) {
    const inputs = value.inputs ?? {};
    let def: NodeDef | undefined = NODE_DEFS[value.class_type];
    const scalarWidgets: Widget[] = [];
    const ports: Port[] = [];
    for (const [name, input] of Object.entries(inputs)) {
      if (Array.isArray(input) && input.length === 2 && known.has(String(input[0]))) ports.push({ name, type: 'LINK' });
      else scalarWidgets.push(inferWidget(name, input, scalarWidgets.length));
    }
    if (!def) {
      def = synthesizeDef(value.class_type, ports, [], scalarWidgets);
      defs[value.class_type] = def;
    }
    const values = defaultValues(def);
    for (const widget of def.widgets) {
      if (inputs[widget.name] !== undefined && !Array.isArray(inputs[widget.name])) values[widget.name] = inputs[widget.name] as string | number | boolean;
    }
    nodes.push({ id: nodeId, type: value.class_type, x: 60, y: 60, values });
    for (const [name, input] of Object.entries(inputs)) {
      if (!Array.isArray(input) || input.length !== 2) continue;
      const sourceId = String(input[0]);
      if (!known.has(sourceId)) continue;
      const sourceDef = NODE_DEFS[entries.find(([key]) => key === sourceId)?.[1].class_type ?? ''] ?? defs[entries.find(([key]) => key === sourceId)?.[1].class_type ?? ''];
      const slot = Number(input[1]) || 0;
      const targetDef = NODE_DEFS[value.class_type] ?? def;
      const targetSlot = Math.max(0, targetDef.inputs.findIndex((port) => port.name === name));
      if (!sourceDef) continue;
      links.push({ id: `l${links.length + 1}`, from: sourceId, fromSlot: slot, to: nodeId, toSlot: targetSlot });
    }
  }

  return autoLayout({ nodes, links, defs });
}

function importLitegraph(data: { nodes: LiteNode[]; links?: unknown[] }): Graph {
  const defs: Record<string, NodeDef> = {};
  const nodes: GNode[] = data.nodes.map((entry) => {
    const type = entry.type;
    let def: NodeDef | undefined = NODE_DEFS[type];
    if (!def) {
      const inputs = (entry.inputs ?? []).map((port) => ({ name: port.name, type: port.type }));
      const widgets = (entry.widgets_values ?? []).map((value, index) => inferWidget('', value, index));
      def = synthesizeDef(type, inputs, (entry.outputs ?? []).map((port) => ({ name: port.name, type: port.type })), widgets);
      defs[type] = def;
    }
    const values = defaultValues(def);
    (entry.widgets_values ?? []).forEach((value, index) => {
      const widget = def!.widgets[index];
      if (!widget) return;
      if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') values[widget.name] = value;
    });
    return {
      id: String(entry.id),
      type,
      x: Array.isArray(entry.pos) ? entry.pos[0] : 60,
      y: Array.isArray(entry.pos) ? entry.pos[1] : 60,
      values,
    };
  });

  const knownIds = new Set(nodes.map((current) => current.id));
  const links: GLink[] = [];
  for (const tuple of data.links ?? []) {
    if (!Array.isArray(tuple) || tuple.length < 5) continue;
    const from = String(tuple[1]);
    const to = String(tuple[3]);
    if (!knownIds.has(from) || !knownIds.has(to)) continue;
    links.push({ id: `l${links.length + 1}`, from, fromSlot: Number(tuple[2]) || 0, to, toSlot: Number(tuple[4]) || 0 });
  }
  return { nodes, links, defs };
}

function autoLayout(graph: Graph): Graph {
  const depth = new Map<string, number>();
  const incoming = new Map<string, string[]>();
  for (const link of graph.links) {
    incoming.set(link.to, [...(incoming.get(link.to) ?? []), link.from]);
  }
  const resolve = (id: string, seen = new Set<string>()): number => {
    if (depth.has(id)) return depth.get(id)!;
    if (seen.has(id)) return 0;
    seen.add(id);
    const parents = incoming.get(id) ?? [];
    const value = parents.length ? Math.max(...parents.map((parent) => resolve(parent, seen) + 1)) : 0;
    depth.set(id, value);
    return value;
  };
  const perColumn = new Map<number, number>();
  const nodes = graph.nodes.map((node) => {
    const column = resolve(node.id);
    const row = perColumn.get(column) ?? 0;
    perColumn.set(column, row + 1);
    return { ...node, x: 70 + column * 320, y: 70 + row * 230 };
  });
  return { ...graph, nodes };
}
