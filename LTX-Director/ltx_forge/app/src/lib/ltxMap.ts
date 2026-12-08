import type { GradioEndpoint, Graph, GradioParam } from '../types';

// The LTX-2.5 notebook is a Gradio app, so the canvas workflow is mapped onto the
// endpoint's named parameters rather than posted to ComfyUI's /prompt.
export const LTX_SAMPLER = 'LTXAvatarLipSync';

export type LtxCanvasValues = {
  image: string;
  audio: string;
  prompt: string;
  steps: number;
  seed: number;
  resolution: string;
  fps: number;
  mode: string;
  classType: string;
};

const text = (value: unknown) => (typeof value === 'string' ? value : value == null ? '' : String(value));
const number = (value: unknown, fallback: number) => (typeof value === 'number' && Number.isFinite(value) ? value : Number(value) || fallback);

export function ltxCanvasValues(graph: Graph): LtxCanvasValues {
  const find = (type: string) => graph.nodes.find((node) => node.type === type);
  const sampler = find(LTX_SAMPLER);
  return {
    image: text(find('LoadImage')?.values.image),
    audio: text(find('LoadAudio')?.values.audio),
    prompt: text(sampler?.values.prompt),
    steps: number(sampler?.values.steps, 8),
    seed: number(sampler?.values.seed, 42),
    resolution: text(sampler?.values.resolution) || '704p',
    fps: number(sampler?.values.fps, 24),
    mode: text(sampler?.values.mode) || 'a2v',
    classType: text(sampler?.values.class_type) || LTX_SAMPLER,
  };
}

const kindOf = (component: string) => component.replace(/^gradio\./i, '').toLowerCase();

export type MapRow = {
  param: string;
  label: string;
  component: string;
  source: string;
  value: unknown;
  fallback: boolean;
};

export type Mapping = {
  origin: string | null;
  endpoint: GradioEndpoint | null;
  values: LtxCanvasValues;
  rows: MapRow[];
  data: unknown[];
  missing: string[];
  warnings: string[];
};

const coerce = (value: unknown, component: string): unknown => {
  const kind = kindOf(component);
  if (/slider|number/.test(kind)) return Number(value) || 0;
  if (/checkbox|toggle/.test(kind)) return Boolean(value);
  return typeof value === 'string' ? value : String(value ?? '');
};

/** Map the canvas nodes onto the selected endpoint's parameters, in endpoint order. */
export function buildMapping(graph: Graph, endpoint: GradioEndpoint | null, origin: string | null): Mapping {
  const values = ltxCanvasValues(graph);
  const rows: MapRow[] = [];
  const missing: string[] = [];
  const warnings: string[] = [];

  if (!endpoint) {
    return { origin, endpoint, values, rows, data: [], missing: ['a discovered Gradio endpoint'], warnings };
  }

  const media = (param: GradioParam, kind: 'image' | 'audio'): MapRow | null => {
    const path = kind === 'image' ? values.image : values.audio;
    if (!path) {
      missing.push(kind === 'image' ? 'reference image (LoadImage)' : 'audio clip (LoadAudio)');
      return { param: param.name, label: param.label || param.name, component: param.component, source: `canvas ${kind}`, value: '', fallback: false };
    }
    return {
      param: param.name,
      label: param.label || param.name,
      component: param.component,
      source: `canvas ${kind} file`,
      value: path,
      fallback: false,
    };
  };

  for (const param of endpoint.params) {
    const kind = kindOf(param.component);
    const label = `${param.name} ${param.label}`.toLowerCase();

    if (/image/.test(kind)) {
      const row = media(param, 'image');
      if (row) rows.push(row);
      continue;
    }
    if (/audio/.test(kind)) {
      const row = media(param, 'audio');
      if (row) rows.push(row);
      continue;
    }
    if (/video/.test(kind)) {
      rows.push({ param: param.name, label: param.label || param.name, component: param.component, source: 'notebook default', value: param.value, fallback: true });
      warnings.push(`“${param.name}” takes a video input and is left at the notebook default.`);
      continue;
    }
    if (/prompt|caption|instruction|description/.test(label) || (/textbox/.test(kind) && /prompt/.test(label))) {
      rows.push({ param: param.name, label: param.label || param.name, component: param.component, source: 'canvas LTX node → prompt', value: values.prompt, fallback: false });
      continue;
    }
    if (/seed/.test(label) && /slider|number/.test(kind)) {
      rows.push({ param: param.name, label: param.label || param.name, component: param.component, source: 'canvas LTX node → seed', value: values.seed, fallback: false });
      continue;
    }
    if (/step/.test(label) && /slider|number/.test(kind)) {
      rows.push({ param: param.name, label: param.label || param.name, component: param.component, source: 'canvas LTX node → steps', value: values.steps, fallback: false });
      continue;
    }
    if (/fps|frame.?rate/.test(label) && /slider|number/.test(kind)) {
      rows.push({ param: param.name, label: param.label || param.name, component: param.component, source: 'canvas LTX node → fps', value: values.fps, fallback: false });
      continue;
    }
    if (/resolution|preset|quality|scale/.test(label) && typeof param.value === 'string') {
      rows.push({ param: param.name, label: param.label || param.name, component: param.component, source: 'canvas LTX node → resolution', value: values.resolution, fallback: false });
      continue;
    }
    if (/mode/.test(label) && /radio|dropdown|textbox/.test(kind)) {
      rows.push({ param: param.name, label: param.label || param.name, component: param.component, source: 'canvas LTX node → mode', value: values.mode, fallback: false });
      continue;
    }
    rows.push({ param: param.name, label: param.label || param.name, component: param.component, source: 'notebook default', value: param.value, fallback: true });
  }

  return {
    origin,
    endpoint,
    values,
    rows,
    data: rows.map((row) => coerce(row.value, row.component)),
    missing,
    warnings,
  };
}
