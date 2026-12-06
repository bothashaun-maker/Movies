// Automatic dataset builder: turns notebooks, Comfy workflows, GitHub trees and lecture
// pages into generation rows (prompt + canvas + sampling params) for the H3 / LTX pipelines.

export type RowDraft = {
  prompt: string;
  seed: number;
  duration: number;
  aspect: string;
  megapixels: number;
  mode: 'text' | 'image' | 'audio';
  family: string;
  preset: string;
  refImage: string;
  audio: string;
  tags: string[];
  sourceUrl: string;
  params: Record<string, unknown>;
};

export type SourceResult = {
  url: string;
  kind: string;
  title: string;
  detail: string;
  rows: RowDraft[];
  warnings: string[];
};

const UA = 'H3Forge/1.0 (+dataset builder; respects robots and rate limits)';

async function get(url: string, init: RequestInit = {}, timeoutMs = 15000): Promise<Response> {
  return fetch(url, {
    ...init,
    headers: { 'User-Agent': UA, Accept: '*/*', ...(init.headers ?? {}) },
    signal: AbortSignal.timeout(timeoutMs),
  });
}

async function text(url: string, init: RequestInit = {}, timeoutMs = 15000) {
  const response = await get(url, init, timeoutMs);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
  return response.text();
}

const stripTags = (html: string) =>
  html
    .replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/\s+/g, ' ')
    .trim();

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));
const hashSeed = (value: string) => {
  let h = 2166136261;
  for (let i = 0; i < value.length; i++) h = Math.imul(h ^ value.charCodeAt(i), 16777619);
  return (h >>> 0) % 2 ** 31;
};

const ASPECTS = ['2:3', '3:2', '1:1', '9:16', '16:9', '4:5'];

export function normalizeAspect(raw: unknown): string {
  const value = String(raw ?? '').replace(/[()[\]]/g, '').replace(/\s+/g, '');
  const match = value.match(/^(\d+)[:,/x](\d+)$/i);
  if (!match) return '2:3';
  const w = Number(match[1]);
  const h = Number(match[2]);
  if (!w || !h) return '2:3';
  const key = `${w}:${h}`;
  return ASPECTS.includes(key) ? key : key;
}

function baseRow(partial: Partial<RowDraft> & { prompt: string; sourceUrl: string }): RowDraft {
  const prompt = partial.prompt.trim();
  return {
    prompt,
    seed: partial.seed ?? hashSeed(prompt + partial.sourceUrl) % 1_000_000,
    duration: clamp(Number(partial.duration ?? 5), 1, 20),
    aspect: normalizeAspect(partial.aspect ?? '2:3'),
    megapixels: clamp(Number(partial.megapixels ?? 0.4), 0.1, 1.5),
    mode: partial.mode ?? 'text',
    family: partial.family ?? 'ref2va',
    preset: partial.preset ?? 'turbo4',
    refImage: partial.refImage ?? '',
    audio: partial.audio ?? '',
    tags: partial.tags ?? [],
    sourceUrl: partial.sourceUrl,
    params: partial.params ?? {},
  };
}

// ---------------------------------------------------------------- notebook parsing

const literal = (raw: string): unknown => {
  const value = raw.trim().replace(/,\s*$/, '');
  if (/^(['"]).*\1$/s.test(value)) {
    try {
      return JSON.parse(value.startsWith("'") ? JSON.stringify(value.slice(1, -1)) : value);
    } catch {
      return value.slice(1, -1);
    }
  }
  if (/^-?\d+(\.\d+)?$/.test(value)) return Number(value);
  if (/^\(?\s*\d+\s*,\s*\d+\s*\)?$/.test(value)) return value;
  if (/^(True|False)$/.test(value)) return value === 'True';
  return undefined;
};

function readAssignments(code: string): Record<string, unknown> {
  const found: Record<string, unknown> = {};
  const assign = /^[ \t]*([A-Z][A-Z0-9_]{2,30})[ \t]*=[ \t]*(.+)$/gm;
  for (const match of code.matchAll(assign)) {
    const parsed = literal(match[2]);
    if (parsed !== undefined) found[match[1]] = parsed;
  }
  const env = /os\.environ\[['"]([A-Z0-9_]+)['"]\][ \t]*=[ \t]*(['"].*?['"])/g;
  for (const match of code.matchAll(env)) found[match[1]] = match[2].slice(1, -1);
  return found;
}

/** Reject code-ish strings so harvested "prompts" stay usable as scene descriptions. */
function looksLikePrompt(value: string): boolean {
  if (value.length < 50 || value.length > 900) return false;
  if (/https?:\/\/|www\./i.test(value)) return false;
  if (/[{}<>]|;;|=>|\(\)|\bdef\b|\bimport\b|\breturn\b/.test(value)) return false;
  if (
    /(int8|convrot|tensor|safetensors|torch|cuda|gpu|vram|quantiz|latent|pip install|kernel|tokeniz|tokens?\b|exception|traceback|subprocess|ffmpeg|float32|loras?\b|checkpoint|device|blocks?\b|phase|msr|vae|sampling|denois)/i.test(
      value,
    )
  )
    return false;
  // Keep only scene-like descriptions, so harvested rows read like prompts.
  if (!/(woman|man|girl|boy|person|character|face|hair|dress|portrait|dance|danc|smil|walk|wearing|camera|scene|light|shot|close-up|closeup|background|street|room|courtyard|sky|dog|cat|city|anime|pixar|photo)/i.test(value))
    return false;
  const words = value.trim().split(/\s+/);
  if (words.length < 8) return false;
  const letters = (value.match(/[a-zA-Z]/g) ?? []).length;
  return letters / value.length > 0.55;
}

function promptFromCode(code: string): string | null {
  const assigned = code.match(/(?:^|\n)[ \t]*(?:PROMPT|NEGATIVE_PROMPT|CAPTION)[ \t]*=[ \t]*([\s\S]{0,1200}?)(?:\n[A-Z][A-Z0-9_]{2,30}[ \t]*=|\n\n|$)/);
  if (assigned) {
    const parts = [...assigned[1].matchAll(/(['"])((?:\\.|(?!\1)[^\\])*)\1/g)].map((m) => m[2]);
    if (parts.length) return parts.join('').replace(/\\n/g, ' ').trim();
  }
  const docstring = code.match(/"""([^"]{80,1200})"""/);
  return docstring && /prompt|scene|video/i.test(docstring[1]) ? docstring[1].trim() : null;
}

function rowsFromParams(params: Record<string, unknown>, prompt: string, sourceUrl: string, tags: string[]): RowDraft {
  const mode = String(params.MODE ?? 'text').toLowerCase();
  const preset = String(params.SAMPLING_PRESET ?? (params.LTX25_MODE ? 'distilled-8step' : 'turbo4'));
  const family = String(params.MODEL_FAMILY ?? (params.LTX25_MODE ? 'ltx-2.5-22b' : 'ref2va'));
  const lowered: 'text' | 'image' | 'audio' =
    mode === 'image' ? 'image' : params.LTX25_MODE || params.AUDIO_PATH || params.AUDIO ? 'audio' : 'text';
  const duration = Number(params.DURATION ?? params.CLIP_SECONDS ?? 5);
  return baseRow({
    prompt: prompt || '',
    seed: Number(params.SEED ?? NaN) || undefined,
    duration: Number.isFinite(duration) && duration > 0 ? duration : 5,
    aspect: normalizeAspect(params.ASPECT ?? params.RESOLUTION ?? '2:3'),
    megapixels: Number(params.MEGAPIXELS ?? 0.4),
    mode: lowered,
    family,
    preset,
    refImage: String(params.IMAGE_PATH ?? params.REF_IMAGE ?? ''),
    audio: String(params.AUDIO_PATH ?? params.AUDIO ?? ''),
    tags,
    sourceUrl,
    params,
  });
}

export function parseNotebook(raw: string, sourceUrl: string): SourceResult {
  const notebook = JSON.parse(raw) as { cells?: { cell_type: string; source: string[] | string; metadata?: unknown }[] };
  const cells = notebook.cells ?? [];
  const code = cells
    .filter((cell) => cell.cell_type === 'code')
    .map((cell) => (Array.isArray(cell.source) ? cell.source.join('') : cell.source))
    .join('\n\n');
  const markdown = cells
    .filter((cell) => cell.cell_type === 'markdown')
    .map((cell) => stripTags(Array.isArray(cell.source) ? cell.source.join('') : cell.source))
    .join('\n');
  const params = readAssignments(code);
  const warnings: string[] = [];
  const rows: RowDraft[] = [];

  const prompts = new Set<string>();
  const direct = promptFromCode(code);
  if (direct) prompts.add(direct);
  const samples = code.match(/['"]([A-Z][^'"]{40,700})['"]/g) ?? [];
  for (const sample of samples) {
    const value = sample.slice(1, -1).trim();
    if (looksLikePrompt(value)) prompts.add(value);
    if (prompts.size >= 6) break;
  }

  const tags = ['notebook', ...Object.keys(params).filter((key) => /MODE|FAMILY|PRESET|MODEL/.test(key)).slice(0, 4)];
  for (const prompt of prompts) rows.push(rowsFromParams(params, prompt, sourceUrl, tags));
  if (!rows.length) {
    rows.push(rowsFromParams(params, '', sourceUrl, ['notebook', 'config-only']));
    warnings.push('No prompt literal in the notebook; imported its sampling parameters only.');
  }

  const title = markdown.match(/(?:^|\n)#{1,3}\s*([^\n]{4,120})/)?.[1]?.trim() ?? 'Notebook';
  const engines = [
    /Wan2GP/i.test(code) ? 'Wan2GP engine' : null,
    /ComfyUI/i.test(code) ? 'ComfyUI' : null,
    /cloudflared|trycloudflare/i.test(code) ? 'cloudflared access' : null,
    /LTX/i.test(code) ? 'LTX' : null,
    /MiniMax|H3/i.test(code) ? 'MiniMax H3' : null,
  ].filter(Boolean);
  return {
    url: sourceUrl,
    kind: 'notebook',
    title,
    detail: [...new Set(engines)].join(' · ') || 'Notebook',
    rows,
    warnings,
  };
}

// ---------------------------------------------------------------- Comfy workflow parsing

type LiteNode = {
  id: number;
  type: string;
  title?: string;
  widgets_values?: unknown[];
};

/** settings.py-style modules: PROMPT / SEED / DURATION / MEGAPIXELS / ASPECT assignments. */
export function parsePythonSource(raw: string, sourceUrl: string): SourceResult {
  const params = readAssignments(raw);
  const prompt = promptFromCode(raw);
  const name = sourceUrl.split('/').pop() ?? 'module.py';
  const warnings: string[] = [];
  if (!prompt) warnings.push('No PROMPT assignment found; imported the sampling parameters only.');
  const keys = Object.keys(params).slice(0, 8);
  const interesting = keys.filter((key) => /PROMPT|SEED|DURATION|MEGAPIXEL|ASPECT|MODE|FAMILY|PRESET|VIDEO_VAE|SAMPLING/.test(key));
  if (!prompt && !interesting.length) {
    return { url: sourceUrl, kind: 'python', title: name, detail: 'no generation settings', rows: [], warnings: ['No prompt or generation settings in this module.'] };
  }
  return {
    url: sourceUrl,
    kind: 'python',
    title: name,
    detail: keys.length ? keys.join(' · ') : 'Python module',
    rows: [rowsFromParams(params, prompt ?? '', sourceUrl, ['python', ...keys.filter((key) => /MODE|FAMILY|PRESET/.test(key))])],
    warnings,
  };
}

export function parseWorkflow(raw: string, sourceUrl: string): SourceResult {
  const data = JSON.parse(raw) as Record<string, unknown>;
  const warnings: string[] = [];
  const params: Record<string, unknown> = {};
  let prompt = '';

  const nodes: LiteNode[] = Array.isArray(data.nodes)
    ? (data.nodes as LiteNode[])
    : Object.entries(data)
        .filter(([, value]) => value && typeof value === 'object' && 'class_type' in (value as object))
        .map(([key, value]) => {
          const node = value as { class_type: string; inputs?: Record<string, unknown> };
          return { id: Number(key), type: node.class_type, widgets_values: Object.values(node.inputs ?? {}) };
        });

  for (const node of nodes) {
    const values = node.widgets_values ?? [];
    for (const value of values) {
      if (typeof value === 'string' && value.length > prompt.length && /[a-z]{4,}\s+[a-z]{4,}/i.test(value)) {
        if (!/\.(safetensors|mp4|png|json)$/i.test(value)) prompt = value;
      }
      if (typeof value === 'number' && node.type === 'RandomNoise') params.SEED = value;
    }
    if (node.type === 'MiniMaxH3ImageToVideo' || node.type === 'MiniMaxH3DistilledImageToVideo') {
      const numbers = values.filter((value) => typeof value === 'number') as number[];
      if (numbers.length >= 2) {
        params.WIDTH = numbers[0];
        params.HEIGHT = numbers[1];
        if (numbers[2]) params.LENGTH = numbers[2];
      }
    }
    if (node.type === 'LoraLoaderModelOnly' && values[0]) params.LORA = values[0];
    if (node.type === 'BasicScheduler') params.STEPS = values[1];
    if (node.type === 'UNETLoaderH3TensorParallel' && values[0]) params.UNET = values[0];
  }

  if (params.WIDTH && params.HEIGHT) {
    const w = Number(params.WIDTH);
    const h = Number(params.HEIGHT);
    params.MEGAPIXELS = Number(((w * h) / 1_000_000).toFixed(3));
    params.ASPECT = `${Math.round((w / h) * 100)}:100`;
    params.DURATION = params.LENGTH ? Number(params.LENGTH) / 24 : 5;
  }
  if (!prompt) warnings.push('Workflow carries no prompt text; it was imported as a configuration row.');

  const row = rowsFromParams(params, prompt || 'Imported Comfy workflow', sourceUrl, ['workflow']);
  if (params.ASPECT && !ASPECTS.includes(String(params.ASPECT))) row.aspect = normalizeAspect(params.ASPECT);

  return {
    url: sourceUrl,
    kind: 'workflow',
    title: String(data.extra && typeof data.extra === 'object' ? (data.extra as { h3_title?: string }).h3_title ?? 'Comfy workflow' : 'Comfy workflow'),
    detail: `${nodes.length} nodes · ${new Set(nodes.map((node) => node.type)).size} types`,
    rows: [row],
    warnings,
  };
}

// ---------------------------------------------------------------- GitHub + web sources

const githubParts = (url: URL) => {
  const [owner, repo, ...rest] = url.pathname.replace(/^\//, '').split('/');
  const marker = rest.indexOf('blob') >= 0 ? 'blob' : rest.indexOf('tree') >= 0 ? 'tree' : null;
  if (!owner || !repo || !marker) return null;
  const at = rest.indexOf(marker);
  const ref = rest[at + 1];
  const path = rest.slice(at + 2).join('/');
  return { owner, repo: repo.replace(/\.git$/, ''), ref, path, marker };
};

const githubHeaders = (token?: string): Record<string, string> => ({
  Accept: 'application/vnd.github+json',
  'X-GitHub-Api-Version': '2022-11-28',
  ...(token ? { Authorization: `Bearer ${token}` } : {}),
});

async function parseGitHub(url: URL, token?: string): Promise<SourceResult> {
  const parts = githubParts(url);
  if (!parts) throw new Error('Unsupported GitHub URL');
  const { owner, repo, ref, path, marker } = parts;
  const rows: RowDraft[] = [];
  const warnings: string[] = [];

  // A tree URL points at a directory; only blob URLs address a single file.
  if (path && marker === 'blob') {
    const rawUrl = `https://raw.githubusercontent.com/${owner}/${repo}/${ref}/${path}`;
    if (/\.ipynb$/i.test(path)) {
      const result = parseNotebook(await text(rawUrl), rawUrl);
      return { ...result, url: url.href, kind: 'notebook', title: `${owner}/${repo}/${path.split('/').pop()}`, detail: result.detail };
    }
    if (/\.json$/i.test(path)) {
      const result = parseWorkflow(await text(rawUrl), rawUrl);
      return { ...result, url: url.href, title: `${owner}/${repo}/${path.split('/').pop()}`, detail: result.detail };
    }
    if (/\.py$/i.test(path)) {
      const result = parsePythonSource(await text(rawUrl), rawUrl);
      return { ...result, url: url.href, title: `${owner}/${repo}/${path.split('/').pop()}`, detail: result.detail };
    }
    throw new Error('Only .ipynb, .py and Comfy .json files are ingested from a file URL');
  }

  // Tree URLs carry a directory; list exactly that directory, not the repo root.
  const listingPath = path ? `/${path.replace(/^\/+/, '')}` : '';
  const listing = await get(
    `https://api.github.com/repos/${owner}/${repo}/contents${listingPath}${ref ? `?ref=${encodeURIComponent(ref)}` : ''}`,
    { headers: githubHeaders(token) },
  );
  if (!listing.ok) throw new Error(`GitHub listing failed (${listing.status}). Private repos need GITHUB_TOKEN.`);
  const files = (await listing.json()) as { name: string; path: string; type: string; download_url: string | null }[];
  const targets = files
    .filter((file) => file.type === 'file' && /\.(ipynb|py|json)$/i.test(file.name))
    .filter((file) => !/package(-lock)?\.json$|tsconfig|schema|__init__\.py|setup\.py/i.test(file.name))
    .sort((a, b) => {
      // Settings/pipeline modules first: they carry the prompts and canvas defaults.
      const weight = (name: string) => (/settings|config|params|pipeline|prompt|workflow|dataset/i.test(name) ? 3 : 0) + (/\.ipynb$/i.test(name) ? 1 : 0);
      return weight(b.name) - weight(a.name);
    })
    .slice(0, 8);

  for (const file of targets) {
    try {
      const raw = await text(file.download_url ?? `https://raw.githubusercontent.com/${owner}/${repo}/${ref}/${file.path}`);
      const sourceUrl = file.download_url ?? url.href;
      const parsed = /\.ipynb$/i.test(file.name)
        ? parseNotebook(raw, sourceUrl)
        : /\.py$/i.test(file.name)
          ? parsePythonSource(raw, sourceUrl)
          : parseWorkflow(raw, sourceUrl);
      rows.push(...parsed.rows);
      warnings.push(...parsed.warnings.map((warning) => `${file.name}: ${warning}`));
    } catch (error) {
      warnings.push(`${file.name}: ${(error as Error).message}`);
    }
  }
  if (!rows.length) throw new Error('No notebooks, Python settings modules or Comfy workflows found there');
  return {
    url: url.href,
    kind: 'github',
    title: `${owner}/${repo}`,
    detail: `${targets.length} files · ${rows.length} rows`,
    rows,
    warnings,
  };
}

async function parseYouTube(url: URL): Promise<SourceResult> {
  const oembed = await get(`https://www.youtube.com/oembed?url=${encodeURIComponent(url.href)}&format=json`);
  const meta = oembed.ok ? ((await oembed.json()) as { title?: string; author_name?: string }) : {};
  let description = '';
  try {
    const page = await text(`https://www.youtube.com/watch?v=${url.searchParams.get('v') ?? url.pathname.split('/').pop()}`);
    const match = page.match(/"shortDescription":"((?:[^"\\]|\\.)*)"/);
    if (match) description = JSON.parse(`"${match[1]}"`);
  } catch {
    /* description is optional */
  }
  const lines = description
    .split(/\n+/)
    .map((line) => line.replace(/https?:\/\/\S+/g, '').replace(/[►•→]/g, '').replace(/^[\s\-*\d.]+/, '').trim())
    .filter((line) => line.length >= 55 && line.split(/\s+/).length >= 8)
    .filter((line) => !/^(subscribe|follow|join|watch|download|credits?|links?|chapters?)\b/i.test(line))
    .slice(0, 6);
  const title = meta.title ?? 'YouTube video';
  const prompts = lines.length ? lines : [title];
  const ltx = /ltx/i.test(`${title} ${description}`);
  const rows = prompts.map((prompt) =>
    baseRow({
      prompt,
      sourceUrl: url.href,
      family: ltx ? 'ltx-2.5-22b' : 'ref2va',
      preset: ltx ? 'distilled-8step' : 'turbo4',
      mode: ltx ? 'audio' : 'text',
      tags: ['youtube', ...(meta.author_name ? [meta.author_name] : [])],
      params: { title, author: meta.author_name ?? null },
    }),
  );
  return {
    url: url.href,
    kind: 'youtube',
    title,
    detail: `${meta.author_name ?? 'unknown channel'} · ${rows.length} prompts`,
    rows,
    warnings: description ? [] : ['No description available; only the title was captured.'],
  };
}

/** Shared HTML extraction, used by the single-page reader and the spider. */
export function rowsFromHtml(html: string, url: URL | string): { title: string; paragraphs: string[] } {
  const host = typeof url === 'string' ? new URL(url).hostname : url.hostname;
  const title = (html.match(/<title[^>]*>([^<]{3,160})<\/title>/i) ?? [])[1]?.trim() ?? host;
  const paragraphs = [...html.matchAll(/<p[^>]*>([\s\S]{60,700}?)<\/p>/gi)]
    .map((match) => stripTags(match[1]))
    .filter((line) => line.split(' ').length >= 8)
    .slice(0, 6);
  return { title, paragraphs };
}

async function parseWeb(url: URL): Promise<SourceResult> {
  const html = await text(url.href);
  const { title, paragraphs } = rowsFromHtml(html, url);
  const prompts = paragraphs.length ? paragraphs : [title];
  return {
    url: url.href,
    kind: url.hostname.includes('colab') ? 'colab' : 'page',
    title,
    detail: `${prompts.length} prompts`,
    rows: prompts.map((prompt) => baseRow({ prompt, sourceUrl: url.href, tags: ['web', url.hostname] })),
    warnings: paragraphs.length ? [] : ['Page text was too thin; the title was used as the seed prompt.'],
  };
}

export async function ingest(url: string, token?: string): Promise<SourceResult> {
  const parsed = new URL(url);
  if (!/^https?:$/.test(parsed.protocol)) throw new Error('Only http(s) sources are supported');
  if (/youtube\.com|youtu\.be/.test(parsed.hostname)) return parseYouTube(parsed);
  if (/github\.com/.test(parsed.hostname)) return parseGitHub(parsed, token);
  if (/\.ipynb$/i.test(parsed.pathname)) return parseNotebook(await text(parsed.href), parsed.href);
  if (/\.py$/i.test(parsed.pathname)) return parsePythonSource(await text(parsed.href), parsed.href);
  if (/\.json$/i.test(parsed.pathname)) return parseWorkflow(await text(parsed.href), parsed.href);
  if (/colab\.research\.google\.com/.test(parsed.hostname)) {
    const match = parsed.pathname.match(/\/github\/([^/]+)\/([^/]+)\/blob\/([^/]+)\/(.+)/);
    if (match) return parseGitHub(new URL(`https://github.com/${match[1]}/${match[2]}/blob/${match[3]}/${match[4]}`), token);
  }
  return parseWeb(parsed);
}

// ---------------------------------------------------------------- expansion + dedupe

export type ExpandOptions = { seeds: number; aspects: string[]; durations: number[] };

export function expandRows(rows: RowDraft[], options: ExpandOptions, limit = 400): RowDraft[] {
  const seeds = clamp(Math.round(options.seeds || 1), 1, 12);
  const aspects = options.aspects.length ? options.aspects.slice(0, 4) : [''];
  const durations = options.durations.length ? options.durations.slice(0, 4) : [0];
  const out: RowDraft[] = [];
  for (const row of rows) {
    for (const aspect of aspects) {
      for (const duration of durations) {
        for (let index = 0; index < seeds; index++) {
          if (out.length >= limit) return dedupe(out);
          out.push({
            ...row,
            aspect: aspect || row.aspect,
            duration: duration || row.duration,
            seed: (row.seed + index * 7919) % 2 ** 31,
            tags: [...new Set([...row.tags, index ? 'variant' : 'base'])],
          });
        }
      }
    }
  }
  return dedupe(out);
}

export function dedupe(rows: RowDraft[]): RowDraft[] {
  const seen = new Set<string>();
  const out: RowDraft[] = [];
  for (const row of rows) {
    const key = `${row.prompt}|${row.seed}|${row.aspect}|${row.duration}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(row);
  }
  return out;
}

export const KNOWN_ASPECTS = ASPECTS;
