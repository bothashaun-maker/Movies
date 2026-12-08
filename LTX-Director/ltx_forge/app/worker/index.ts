// H3 Forge Worker: static assets + dataset API + ComfyUI proxy/validator on Cloudflare.
import { CRAWL_LIMITS, crawlSite, type CrawlOptions } from './crawl';
import { discover, fileUrl, poll as gradioPoll, run as gradioRun, upload as gradioUpload } from './gradio';
import { ensureSchema, getSetting, id, now, setSetting } from './db';
import { KNOWN_ASPECTS, expandRows, ingest, type ExpandOptions, type RowDraft } from './ingest';

export interface Env {
  DB: D1Database;
  ASSETS: Fetcher;
  COMFY_URL?: string;
  GITHUB_TOKEN?: string;
}

type Json = Record<string, unknown>;

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data), {
    status,
    headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' },
  });

const fail = (message: string, status = 400) => json({ error: message }, status);

// ------------------------------------------------------------------ ComfyUI access

const PRIVATE_HOST = /^(localhost|127\.|0\.0\.0\.0|10\.|192\.168\.|169\.254\.|172\.(1[6-9]|2\d|3[01])\.|\[?::1\]?$|.*\.local$)/i;

/** The tunnel is public; private/metadata targets are only allowed while developing on loopback. */
function allowedTarget(raw: string, requestUrl: URL): URL | null {
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    return null;
  }
  if (!/^https?:$/.test(url.protocol)) return null;
  const developing = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(requestUrl.hostname);
  if (PRIVATE_HOST.test(url.hostname) && !developing) return null;
  if (/metadata\.google\.internal|169\.254\.169\.254/.test(url.host)) return null;
  return url;
}

async function comfyBase(env: Env, requestUrl: URL): Promise<URL | null> {
  const stored = await getSetting(env.DB, 'comfy_url');
  const raw = (stored ?? env.COMFY_URL ?? '').trim().replace(/\/+$/, '');
  if (!raw) return null;
  return allowedTarget(raw, requestUrl);
}

const CATALOG_TTL = 5 * 60 * 1000;
const catalogCache = new Map<string, { at: number; data: Record<string, ComfyNodeInfo> }>();

type ComfyNodeInfo = { input?: { required?: Record<string, unknown[]>; optional?: Record<string, unknown[]> } };
type WorkflowNode = { class_type: string; inputs: Record<string, unknown> };
type Workflow = Record<string, WorkflowNode>;

async function fetchCatalog(base: URL): Promise<Record<string, ComfyNodeInfo>> {
  const key = base.origin;
  const cached = catalogCache.get(key);
  if (cached && Date.now() - cached.at < CATALOG_TTL) return cached.data;
  const response = await fetch(new URL('/object_info', base), { signal: AbortSignal.timeout(20000) });
  if (!response.ok) throw new Error(`ComfyUI /object_info returned ${response.status}`);
  const data = (await response.json()) as Record<string, ComfyNodeInfo>;
  catalogCache.set(key, { at: Date.now(), data });
  return data;
}

function choicesFor(spec: unknown[]): unknown[] | null {
  const [first, second] = spec;
  if (Array.isArray(first)) return first;
  if (second && typeof second === 'object' && 'options' in (second as Json)) {
    const options = (second as { options: unknown[] }).options;
    return options.map((option) => (option && typeof option === 'object' ? (option as Json).key : option));
  }
  return null;
}

/** Port of h3_runtime.check_node_catalog: every class_type and enum choice must exist. */
function validateWorkflow(workflow: Workflow, catalog: Record<string, ComfyNodeInfo>) {
  const errors: string[] = [];
  const warnings: string[] = [];
  const entries = Object.entries(workflow);
  if (!entries.length) errors.push('The graph is empty.');
  for (const [nodeId, node] of entries) {
    const info = catalog[node.class_type];
    if (!info) {
      errors.push(`Required node did not load: ${node.class_type} (node ${nodeId})`);
      continue;
    }
    const specs = { ...(info.input?.required ?? {}), ...(info.input?.optional ?? {}) };
    for (const [name, value] of Object.entries(node.inputs ?? {})) {
      if (Array.isArray(value) && value.length === 2 && typeof value[0] === 'string') {
        if (!workflow[value[0]]) errors.push(`Dangling link on ${node.class_type}.${name} → node ${value[0]}`);
        continue;
      }
      if (Array.isArray(value) && value.length === 2) {
        if (!workflow[String(value[0])]) errors.push(`Dangling link on ${node.class_type}.${name} → node ${value[0]}`);
        continue;
      }
      const spec = specs[name];
      if (!spec) {
        warnings.push(`Unused input ${node.class_type}.${name}`);
        continue;
      }
      const choices = choicesFor(spec as unknown[]);
      if (choices && !choices.includes(value) && typeof value !== 'number') {
        errors.push(`Unavailable ${node.class_type}.${name}: ${String(value)}`);
      }
    }
    const required = Object.keys(info.input?.required ?? {});
    for (const name of required) {
      if (!(name in (node.inputs ?? {}))) warnings.push(`Missing required input ${node.class_type}.${name}`);
    }
  }
  return { ok: errors.length === 0, errors, warnings, nodeCount: entries.length };
}

async function comfyJson<T>(base: URL, path: string, init?: RequestInit, timeout = 20000): Promise<T> {
  const response = await fetch(new URL(path, base), { ...init, signal: AbortSignal.timeout(timeout) });
  const body = await response.text();
  if (!response.ok) throw new Error(`ComfyUI ${path} → ${response.status}: ${body.slice(0, 600)}`);
  return (body ? JSON.parse(body) : {}) as T;
}

// ------------------------------------------------------------------ rows

type RowRecord = {
  id: string;
  dataset_id: string;
  prompt: string;
  seed: number | null;
  duration: number | null;
  aspect: string | null;
  megapixels: number | null;
  mode: string | null;
  family: string | null;
  preset: string | null;
  ref_image: string | null;
  audio: string | null;
  params: string | null;
  tags: string | null;
  source_url: string | null;
  created_at: string;
};

const rowOut = (row: RowRecord) => ({
  id: row.id,
  datasetId: row.dataset_id,
  prompt: row.prompt,
  seed: row.seed,
  duration: row.duration,
  aspect: row.aspect,
  megapixels: row.megapixels,
  mode: row.mode,
  family: row.family,
  preset: row.preset,
  refImage: row.ref_image,
  audio: row.audio,
  params: safeParse(row.params, {}),
  tags: safeParse(row.tags, [] as string[]),
  sourceUrl: row.source_url,
  createdAt: row.created_at,
});

function safeParse<T>(value: string | null, fallback: T): T {
  if (!value) return fallback;
  try {
    return JSON.parse(value) as T;
  } catch {
    return fallback;
  }
}

async function insertRows(db: D1Database, datasetId: string, rows: RowDraft[]) {
  const statement = db.prepare(
    `INSERT INTO rows (id, dataset_id, prompt, seed, duration, aspect, megapixels, mode, family, preset,
       ref_image, audio, params, tags, source_url, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  );
  const timestamp = now();
  const chunks: D1PreparedStatement[][] = [];
  for (const row of rows) {
    chunks.push([
      statement.bind(
        id('row'),
        datasetId,
        row.prompt,
        row.seed,
        row.duration,
        row.aspect,
        row.megapixels,
        row.mode,
        row.family,
        row.preset,
        row.refImage,
        row.audio,
        JSON.stringify(row.params ?? {}),
        JSON.stringify(row.tags ?? []),
        row.sourceUrl,
        timestamp,
      ),
    ]);
  }
  for (let index = 0; index < chunks.length; index += 50) {
    await db.batch(chunks.slice(index, index + 50).map((chunk) => chunk[0]));
  }
  return rows.length;
}

// ------------------------------------------------------------------ routes

async function handle(request: Request, env: Env, url: URL): Promise<Response> {
  await ensureSchema(env.DB);
  const path = url.pathname.replace(/\/+$/, '') || '/api';
  const method = request.method;
  const body = async (): Promise<Json> => {
    try {
      return (await request.json()) as Json;
    } catch {
      return {};
    }
  };

  // ---- health + settings
  if (path === '/api/health') {
    const base = await comfyBase(env, url);
    const counts = await env.DB.prepare(
      'SELECT (SELECT COUNT(*) FROM datasets) AS datasets, (SELECT COUNT(*) FROM rows) AS rows, (SELECT COUNT(*) FROM jobs) AS jobs',
    ).first<{ datasets: number; rows: number; jobs: number }>();
    return json({ ok: true, comfyUrl: base?.origin ?? null, counts: counts ?? { datasets: 0, rows: 0, jobs: 0 } });
  }

  // Notebook-side tunnel registration (the cloudflared cell posts its trycloudflare URL here).
  if (path === '/api/tunnel') {
    if (method === 'POST') {
      const data = await body();
      const raw = String(data.url ?? '').trim();
      const target = allowedTarget(raw, url);
      if (!target) return fail('That tunnel URL is not allowed (public https trycloudflare link expected).');
      await setSetting(env.DB, 'comfy_url', target.origin);
      return json({ ok: true, comfyUrl: target.origin, registeredAt: now() });
    }
    return json({ comfyUrl: (await getSetting(env.DB, 'comfy_url')) ?? null });
  }

  if (path === '/api/settings') {
    if (method === 'GET') return json({ comfyUrl: (await getSetting(env.DB, 'comfy_url')) ?? '' });
    if (method === 'PUT') {
      const data = await body();
      const raw = String(data.comfyUrl ?? '').trim();
      if (!raw) {
        await setSetting(env.DB, 'comfy_url', '');
        return json({ ok: true, comfyUrl: '' });
      }
      const target = allowedTarget(raw.replace(/\/+$/, ''), url);
      if (!target) return fail('That URL is not allowed (http(s) only; private hosts are blocked outside loopback).');
      await setSetting(env.DB, 'comfy_url', target.origin);
      return json({ ok: true, comfyUrl: target.origin });
    }
  }

  if (path === '/api/comfy/test') {
    const base = await comfyBase(env, url);
    if (!base) return fail('No ComfyUI tunnel configured. Paste the trycloudflare URL from the notebook.', 409);
    try {
      const stats = await comfyJson<{ system?: { os?: string; devices?: { name: string; vram_total: number; vram_free: number }[] } }>(
        base,
        '/system_stats',
      );
      const catalog = await fetchCatalog(base);
      return json({
        ok: true,
        origin: base.origin,
        system: stats.system ?? null,
        devices: stats.system?.devices ?? [],
        nodeTypes: Object.keys(catalog).length,
        hasH3: ['UNETLoaderH3TensorParallel', 'H3IsolatedSaveVideo'].every((name) => name in catalog),
      });
    } catch (error) {
      return json({ ok: false, error: describe(error) }, 502);
    }
  }

  if (path === '/api/comfy/validate' && method === 'POST') {
    const base = await comfyBase(env, url);
    if (!base) return fail('No ComfyUI tunnel configured.', 409);
    const data = await body();
    try {
      const catalog = await fetchCatalog(base);
      const result = validateWorkflow((data.workflow ?? {}) as Workflow, catalog);
      return json({ ...result, nodeTypes: Object.keys(catalog).length });
    } catch (error) {
      return json({ ok: false, errors: [describe(error)], warnings: [] }, 502);
    }
  }

  if (path === '/api/comfy/queue' && method === 'POST') {
    const base = await comfyBase(env, url);
    if (!base) return fail('No ComfyUI tunnel configured.', 409);
    const data = await body();
    const workflow = (data.workflow ?? {}) as Workflow;
    const label = String(data.label ?? 'Untitled run').slice(0, 160);
    try {
      const catalog = await fetchCatalog(base);
      const validation = validateWorkflow(workflow, catalog);
      if (!validation.ok) return json({ ok: false, validation }, 422);
      const queued = await comfyJson<{ prompt_id?: string; number?: number; node_errors?: unknown }>(base, '/prompt', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ prompt: workflow, client_id: crypto.randomUUID().replace(/-/g, '') }),
      });
      if (!queued.prompt_id || queued.node_errors) {
        return json({ ok: false, error: 'Workflow validation failed', detail: queued }, 422);
      }
      const jobId = id('job');
      const timestamp = now();
      await env.DB.prepare(
        `INSERT INTO jobs (id, dataset_id, row_id, label, prompt_id, status, workflow, outputs, error, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, 'queued', ?, '[]', NULL, ?, ?)`,
      )
        .bind(
          jobId,
          (data.datasetId as string) || null,
          (data.rowId as string) || null,
          label,
          queued.prompt_id,
          JSON.stringify(workflow),
          timestamp,
          timestamp,
        )
        .run();
      return json({ ok: true, jobId, promptId: queued.prompt_id, number: queued.number ?? null, validation });
    } catch (error) {
      return json({ ok: false, error: describe(error) }, 502);
    }
  }

  if (path === '/api/comfy/job' && method === 'GET') {
    const jobId = url.searchParams.get('id') ?? '';
    const row = await env.DB.prepare('SELECT * FROM jobs WHERE id = ?').bind(jobId).first<{
      id: string;
      prompt_id: string | null;
      status: string;
      updated_at: string;
    }>();
    if (!row) return fail('Job not found', 404);
    if (!row.prompt_id || row.status === 'done' || row.status === 'error') return json({ ok: true, job: row });
    const base = await comfyBase(env, url);
    if (!base) return json({ ok: true, job: row, note: 'ComfyUI tunnel is no longer configured.' });
    try {
      const history = await comfyJson<Record<string, ComfyHistoryEntry>>(base, `/history/${row.prompt_id}`);
      const entry = history[row.prompt_id];
      if (!entry) return json({ ok: true, job: row, status: 'running' });
      const status = entry.status ?? {};
      const failures = (status.messages ?? []).filter(([kind]) => kind === 'execution_error' || kind === 'execution_interrupted');
      if (failures.length || status.status_str === 'error') {
        const detail = failures
          .map(([, payload]) => `${payload.node_type ?? 'node'} (${payload.node_id ?? '?'}): ${payload.exception_type ?? 'error'} ${payload.exception_message ?? ''}`)
          .join('\n');
        await env.DB.prepare(`UPDATE jobs SET status = 'error', error = ?, updated_at = ? WHERE id = ?`)
          .bind(detail || JSON.stringify(status), now(), jobId)
          .run();
        return json({ ok: true, status: 'error', error: detail });
      }
      if (status.completed) {
        const outputs = extractOutputs(entry);
        await env.DB.prepare(`UPDATE jobs SET status = 'done', outputs = ?, updated_at = ? WHERE id = ?`)
          .bind(JSON.stringify(outputs), now(), jobId)
          .run();
        return json({ ok: true, status: 'done', outputs });
      }
      return json({ ok: true, status: 'running' });
    } catch (error) {
      return json({ ok: true, job: row, status: 'poll-failed', note: describe(error) });
    }
  }

  if (path === '/api/comfy/view') {
    const base = await comfyBase(env, url);
    if (!base) return fail('No ComfyUI tunnel configured.', 409);
    const target = new URL('/view', base);
    for (const key of ['filename', 'subfolder', 'type']) {
      const value = url.searchParams.get(key);
      if (value) target.searchParams.set(key, value);
    }
    try {
      const response = await fetch(target, { signal: AbortSignal.timeout(60000) });
      if (!response.ok) return fail(`ComfyUI /view returned ${response.status}`, 502);
      return new Response(response.body, {
        headers: {
          'content-type': response.headers.get('content-type') ?? 'application/octet-stream',
          'cache-control': 'private, max-age=600',
        },
      });
    } catch (error) {
      return fail(describe(error), 502);
    }
  }

  if (path === '/api/jobs' && method === 'GET') {
    const limit = Math.min(Number(url.searchParams.get('limit') ?? 30), 100);
    const { results } = await env.DB.prepare(
      'SELECT id, dataset_id, row_id, label, prompt_id, status, outputs, error, created_at, updated_at FROM jobs ORDER BY created_at DESC LIMIT ?',
    )
      .bind(limit)
      .all();
    return json({ jobs: results ?? [] });
  }

  // ---- datasets
  if (path === '/api/datasets') {
    if (method === 'GET') {
      const { results } = await env.DB.prepare(
        `SELECT d.id, d.name, d.notes, d.created_at,
           (SELECT COUNT(*) FROM rows r WHERE r.dataset_id = d.id) AS row_count
         FROM datasets d ORDER BY d.created_at DESC`,
      ).all();
      return json({ datasets: results ?? [] });
    }
    if (method === 'POST') {
      const data = await body();
      const name = String(data.name ?? '').trim() || `Dataset ${new Date().toISOString().slice(0, 16).replace('T', ' ')}`;
      const datasetId = id('ds');
      await env.DB.prepare('INSERT INTO datasets (id, name, notes, workflow, created_at) VALUES (?, ?, ?, ?, ?)')
        .bind(datasetId, name, String(data.notes ?? ''), data.workflow ? JSON.stringify(data.workflow) : null, now())
        .run();
      return json({ ok: true, id: datasetId, name });
    }
  }

  const datasetMatch = path.match(/^\/api\/datasets\/([^/]+)(\/[a-z]+)?$/);
  if (datasetMatch) {
    const datasetId = datasetMatch[1];
    const action = datasetMatch[2] ?? '';
    const dataset = await env.DB.prepare('SELECT * FROM datasets WHERE id = ?').bind(datasetId).first<{
      id: string;
      name: string;
      notes: string | null;
      workflow: string | null;
    }>();
    if (!dataset) return fail('Dataset not found', 404);

    if (!action) {
      if (method === 'DELETE') {
        await env.DB.batch([
          env.DB.prepare('DELETE FROM rows WHERE dataset_id = ?').bind(datasetId),
          env.DB.prepare('DELETE FROM sources WHERE dataset_id = ?').bind(datasetId),
          env.DB.prepare('DELETE FROM datasets WHERE id = ?').bind(datasetId),
        ]);
        return json({ ok: true });
      }
      if (method === 'PATCH') {
        const data = await body();
        await env.DB.prepare('UPDATE datasets SET name = COALESCE(?, name), notes = COALESCE(?, notes) WHERE id = ?')
          .bind(data.name ?? null, data.notes ?? null, datasetId)
          .run();
        return json({ ok: true });
      }
    }

    if (action === '/rows') {
      if (method === 'GET') {
        const { results } = await env.DB.prepare('SELECT * FROM rows WHERE dataset_id = ? ORDER BY created_at, rowid')
          .bind(datasetId)
          .all<RowRecord>();
        return json({ rows: (results ?? []).map(rowOut) });
      }
      if (method === 'POST') {
        const data = await body();
        if (Array.isArray(data.rows)) {
          const count = await insertRows(env.DB, datasetId, data.rows as RowDraft[]);
          return json({ ok: true, inserted: count });
        }
        const row = data.row as RowDraft;
        if (!row || typeof row.prompt !== 'string') return fail('row.prompt is required');
        await insertRows(env.DB, datasetId, [row]);
        return json({ ok: true, inserted: 1 });
      }
      if (method === 'DELETE') {
        await env.DB.prepare('DELETE FROM rows WHERE dataset_id = ?').bind(datasetId).run();
        return json({ ok: true });
      }
    }

    if (action === '/build' && method === 'POST') {
      const data = await body();
      const urls = (Array.isArray(data.urls) ? data.urls : [])
        .map((value) => String(value).trim())
        .filter(Boolean)
        .slice(0, 10);
      if (!urls.length) return fail('Add at least one source URL');
      const options: ExpandOptions = {
        seeds: Number((data.expand as Json)?.seeds ?? 1),
        aspects: ((data.expand as Json)?.aspects as string[] | undefined) ?? [],
        durations: ((data.expand as Json)?.durations as number[] | undefined) ?? [],
      };
      const collected: RowDraft[] = [];
      const sources: Json[] = [];
      const crawlConfig = (data.crawl ?? null) as null | {
        enabled?: boolean;
        depth?: number;
        maxPages?: number;
        sameHost?: boolean;
        respectRobots?: boolean;
        useSitemap?: boolean;
      };

      if (crawlConfig?.enabled) {
        const crawlOptions: CrawlOptions = {
          depth: Math.min(Math.max(Number(crawlConfig.depth ?? 1), 0), CRAWL_LIMITS.maxDepth),
          maxPages: Math.min(Math.max(Number(crawlConfig.maxPages ?? 12), 1), CRAWL_LIMITS.maxPages),
          sameHost: crawlConfig.sameHost !== false,
          respectRobots: crawlConfig.respectRobots !== false,
          useSitemap: crawlConfig.useSitemap === true,
        };
        try {
          const report = await crawlSite(urls, crawlOptions);
          collected.push(...report.rows);
          sources.push({
            url: urls.join(' + '),
            kind: 'spider',
            title: `Spider crawl · ${report.pages.length} pages`,
            detail: `${report.stats.fetched} fetched · ${report.stats.blocked} robots-blocked · ${report.rows.length} rows`,
            rows: report.rows.length,
            warnings: report.warnings,
            pages: report.pages.slice(0, 60),
          });
        } catch (error) {
          sources.push({ url: urls.join(' + '), kind: 'error', title: 'Spider crawl failed', detail: describe(error), rows: 0, warnings: [] });
        }
      } else {
        for (const sourceUrl of urls) {
          try {
            const result = await ingest(sourceUrl, env.GITHUB_TOKEN);
            collected.push(...result.rows);
            sources.push({
              url: sourceUrl,
              kind: result.kind,
              title: result.title,
              detail: result.detail,
              rows: result.rows.length,
              warnings: result.warnings,
            });
          } catch (error) {
            sources.push({ url: sourceUrl, kind: 'error', title: 'Failed to ingest', detail: describe(error), rows: 0, warnings: [] });
          }
        }
      }
      // Dataset rows need a prompt; parameter-only harvests stay in the source report.
      const rows = expandRows(collected, options)
        .filter((row) => row.prompt.trim().length > 0)
        .slice(0, 500);
      if (!rows.length) {
        return json(
          { ok: false, inserted: 0, sources, error: 'No prompt-like text found. Point the builder at a notebook, workflow or page that contains prompts.' },
          422,
        );
      }
      await env.DB.prepare('DELETE FROM rows WHERE dataset_id = ? AND prompt = ?').bind(datasetId, '').run();
      const inserted = await insertRows(env.DB, datasetId, rows);
      for (const source of sources) {
        await env.DB.prepare(
          'INSERT INTO sources (id, dataset_id, url, kind, title, detail, row_count, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
        )
          .bind(id('src'), datasetId, String(source.url), String(source.kind), String(source.title), String(source.detail), Number(source.rows), now())
          .run();
      }
      return json({ ok: true, inserted, sources, total: rows.length });
    }

    if (action === '/expand' && method === 'POST') {
      const data = await body();
      const { results } = await env.DB.prepare('SELECT * FROM rows WHERE dataset_id = ?').bind(datasetId).all<RowRecord>();
      const existing = (results ?? []).map(rowOut);
      const drafts: RowDraft[] = existing.map((row) => ({
        prompt: row.prompt,
        seed: row.seed ?? 0,
        duration: row.duration ?? 5,
        aspect: row.aspect ?? '2:3',
        megapixels: row.megapixels ?? 0.4,
        mode: (row.mode as RowDraft['mode']) ?? 'text',
        family: row.family ?? 'ref2va',
        preset: row.preset ?? 'turbo4',
        refImage: row.refImage ?? '',
        audio: row.audio ?? '',
        tags: row.tags ?? [],
        sourceUrl: row.sourceUrl ?? '',
        params: row.params ?? {},
      }));
      const options: ExpandOptions = {
        seeds: Number((data.expand as Json)?.seeds ?? 2),
        aspects: ((data.expand as Json)?.aspects as string[] | undefined) ?? [],
        durations: ((data.expand as Json)?.durations as number[] | undefined) ?? [],
      };
      const expanded = expandRows(drafts, options, 600);
      const fresh = expanded.filter((row) => !existing.some((old) => `${old.prompt}|${old.seed}|${old.aspect}|${old.duration}` === `${row.prompt}|${row.seed}|${row.aspect}|${row.duration}`));
      const inserted = await insertRows(env.DB, datasetId, fresh);
      return json({ ok: true, inserted });
    }

    if (action === '/workflow' && method === 'PUT') {
      const data = await body();
      await env.DB.prepare('UPDATE datasets SET workflow = ? WHERE id = ?')
        .bind(data.workflow ? JSON.stringify(data.workflow) : null, datasetId)
        .run();
      return json({ ok: true });
    }

    if (action === '/export') {
      const format = url.searchParams.get('format') ?? 'jsonl';
      const { results } = await env.DB.prepare('SELECT * FROM rows WHERE dataset_id = ? ORDER BY created_at, rowid')
        .bind(datasetId)
        .all<RowRecord>();
      const rows = (results ?? []).map(rowOut);
      if (format === 'manifest') {
        const manifest = {
          dataset: { id: dataset.id, name: dataset.name, notes: dataset.notes, workflow: safeParse(dataset.workflow, null) },
          generatedAt: now(),
          counts: { rows: rows.length, aspects: [...new Set(rows.map((row) => row.aspect))] },
          rows,
        };
        return new Response(JSON.stringify(manifest, null, 2), {
          headers: {
            'content-type': 'application/json',
            'content-disposition': `attachment; filename="${slug(dataset.name)}-manifest.json"`,
          },
        });
      }
      const lines = rows.map((row) =>
        JSON.stringify({
          prompt: row.prompt,
          seed: row.seed,
          duration: row.duration,
          aspect: row.aspect,
          megapixels: row.megapixels,
          mode: row.mode,
          family: row.family,
          preset: row.preset,
          ref_image: row.refImage,
          audio: row.audio,
          tags: row.tags,
          source_url: row.sourceUrl,
        }),
      );
      return new Response(lines.join('\n'), {
        headers: {
          'content-type': 'application/x-ndjson',
          'content-disposition': `attachment; filename="${slug(dataset.name)}.jsonl"`,
        },
      });
    }
  }

  const rowMatch = path.match(/^\/api\/rows\/([^/]+)$/);
  if (rowMatch) {
    if (method === 'DELETE') {
      await env.DB.prepare('DELETE FROM rows WHERE id = ?').bind(rowMatch[1]).run();
      return json({ ok: true });
    }
    if (method === 'PATCH') {
      const data = await body();
      await env.DB.prepare(
        'UPDATE rows SET prompt = COALESCE(?, prompt), seed = COALESCE(?, seed), duration = COALESCE(?, duration), aspect = COALESCE(?, aspect) WHERE id = ?',
      )
        .bind(data.prompt ?? null, data.seed ?? null, data.duration ?? null, data.aspect ?? null, rowMatch[1])
        .run();
      return json({ ok: true });
    }
  }

  // ---- Gradio runner (LTX-2.5 lip-sync notebook: image + audio -> video)
  if (path === '/api/gradio/info' && method === 'GET') {
    const base = await comfyBase(env, url);
    if (!base) return fail('No backend URL configured. Paste the notebook\u2019s trycloudflare link in Settings.', 409);
    try {
      const result = await discover(base);
      return json({ ok: true, origin: base.origin, infoPath: result.path, endpoints: result.endpoints.slice(0, 40) });
    } catch (error) {
      return json({ ok: false, error: describe(error) }, 502);
    }
  }

  if (path === '/api/gradio/run' && method === 'POST') {
    const base = await comfyBase(env, url);
    if (!base) return fail('No backend URL configured.', 409);
    const data = await body();
    const endpoint = String(data.endpoint ?? '');
    const args = Array.isArray(data.data) ? data.data : null;
    if (!endpoint || !args) return fail('endpoint and data[] are required');
    try {
      const eventId = await gradioRun(base, endpoint, args);
      const runId = id('gr');
      const timestamp = now();
      await env.DB.prepare(
        `INSERT INTO gradio_runs (id, label, backend, endpoint, args, event_id, status, progress, outputs, error, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, 'running', NULL, '[]', NULL, ?, ?)`,
      )
        .bind(runId, String(data.label ?? endpoint), base.origin, endpoint, JSON.stringify(args), eventId, timestamp, timestamp)
        .run();
      return json({ ok: true, runId, eventId });
    } catch (error) {
      return json({ ok: false, error: describe(error) }, 502);
    }
  }

  if (path === '/api/gradio/run' && method === 'GET') {
    const runId = url.searchParams.get('id') ?? '';
    const row = await env.DB.prepare('SELECT * FROM gradio_runs WHERE id = ?').bind(runId).first<{
      id: string;
      endpoint: string;
      event_id: string;
      status: string;
      label: string;
    }>();
    if (!row) return fail('Run not found', 404);
    if (row.status === 'done' || row.status === 'error') {
      const full = await env.DB.prepare('SELECT * FROM gradio_runs WHERE id = ?').bind(runId).first<Record<string, unknown>>();
      return json({ ok: true, run: full });
    }
    const base = await comfyBase(env, url);
    if (!base) return json({ ok: true, run: row, note: 'Backend URL is no longer configured.' });
    try {
      const result = await gradioPoll(base, row.endpoint, row.event_id);
      if (result.status === 'running') {
        await env.DB.prepare('UPDATE gradio_runs SET progress = ?, updated_at = ? WHERE id = ?')
          .bind(JSON.stringify(result.progress ?? null), now(), runId)
          .run();
        return json({ ok: true, status: 'running', progress: result.progress ?? null, runId });
      }
      if (result.status === 'error') {
        await env.DB.prepare("UPDATE gradio_runs SET status = 'error', error = ?, updated_at = ? WHERE id = ?")
          .bind(result.error ?? 'Gradio reported a failed run', now(), runId)
          .run();
        return json({ ok: true, status: 'error', error: result.error });
      }
      const outputs = normalizeOutputs(result.outputs ?? []).map((file) => ({ ...file, url: `/api/gradio/file?path=${encodeURIComponent(file.path)}` }));
      await env.DB.prepare("UPDATE gradio_runs SET status = 'done', outputs = ?, updated_at = ? WHERE id = ?")
        .bind(JSON.stringify(outputs), now(), runId)
        .run();
      return json({ ok: true, status: 'done', outputs });
    } catch (error) {
      return json({ ok: true, status: 'running', note: describe(error) }, 200);
    }
  }

  if (path === '/api/gradio/upload' && method === 'POST') {
    const base = await comfyBase(env, url);
    if (!base) return fail('No backend URL configured.', 409);
    try {
      const form = await request.formData();
      const entry: unknown = form.get('file');
      if (!entry || typeof entry === 'string') return fail('Attach a file field named “file”.');
      const uploaded = await gradioUpload(base, entry as File);
      return json({ ok: true, path: uploaded, name: (entry as { name?: string }).name ?? 'upload' });
    } catch (error) {
      return json({ ok: false, error: describe(error) }, 502);
    }
  }

  if (path === '/api/gradio/file' && method === 'GET') {
    const base = await comfyBase(env, url);
    if (!base) return fail('No backend URL configured.', 409);
    const target = url.searchParams.get('path') ?? '';
    if (!target) return fail('path is required');
    try {
      const response = await fetch(fileUrl(base, target), { signal: AbortSignal.timeout(120000) });
      if (!response.ok) return fail(`File fetch returned ${response.status}`, 502);
      return new Response(response.body, {
        headers: {
          'content-type': response.headers.get('content-type') ?? 'application/octet-stream',
          'cache-control': 'private, max-age=600',
        },
      });
    } catch (error) {
      return fail(describe(error), 502);
    }
  }

  if (path === '/api/gradio/runs' && method === 'GET') {
    const { results } = await env.DB.prepare('SELECT * FROM gradio_runs ORDER BY created_at DESC LIMIT 30').all();
    return json({ runs: results ?? [] });
  }

  // Spider preview: crawl without writing anything, so the user can inspect pages first.
  if (path === '/api/crawl' && method === 'POST') {
    const data = await body();
    const seeds = (Array.isArray(data.seeds) ? data.seeds : []).map((value) => String(value).trim()).filter(Boolean).slice(0, CRAWL_LIMITS.maxSeeds);
    if (!seeds.length) return fail('Add at least one seed URL');
    try {
      const report = await crawlSite(seeds, {
        depth: Math.min(Math.max(Number(data.depth ?? 1), 0), CRAWL_LIMITS.maxDepth),
        maxPages: Math.min(Math.max(Number(data.maxPages ?? 12), 1), CRAWL_LIMITS.maxPages),
        sameHost: data.sameHost !== false,
        respectRobots: data.respectRobots !== false,
        useSitemap: data.useSitemap === true,
      });
      return json({
        ok: true,
        stats: report.stats,
        warnings: report.warnings,
        pages: report.pages,
        rows: report.rows.slice(0, 40),
        totalRows: report.rows.length,
      });
    } catch (error) {
      return json({ ok: false, error: describe(error) }, 502);
    }
  }

  if (path === '/api/meta') {
    return json({
      aspects: KNOWN_ASPECTS,
      crawl: CRAWL_LIMITS,
      presets: ['turbo4', 'taomate3', 'distilled-8step'],
      families: ['ref2va', 'fl2va', 'ltx-2.5-22b'],
      modes: ['text', 'image', 'audio'],
    });
  }

  return fail('Not found', 404);
}

/** Flatten Gradio outputs (strings, {path}, {video|image|audio:{path}}) into file refs. */
function normalizeOutputs(values: unknown[]): { kind: 'video' | 'image' | 'audio' | 'file'; path: string; label: string }[] {
  const out: { kind: 'video' | 'image' | 'audio' | 'file'; path: string; label: string }[] = [];
  const push = (value: unknown, label: string) => {
    if (typeof value === 'string' && value.trim()) {
      const kind = /\.(mp4|webm|mov|gif)$/i.test(value) ? 'video' : /\.(png|jpe?g|webp)$/i.test(value) ? 'image' : /\.(wav|mp3|flac|ogg)$/i.test(value) ? 'audio' : 'file';
      out.push({ kind, path: value, label });
      return;
    }
    if (!value || typeof value !== 'object') return;
    const record = value as Record<string, unknown>;
    for (const key of ['video', 'image', 'audio']) {
      if (record[key]) push(record[key], key);
    }
    const path = record.path ?? record.url ?? record.name;
    if (typeof path === 'string' && path && !out.some((entry) => entry.path === path)) {
      const kind = /\.(mp4|webm|mov)$/i.test(path) ? 'video' : /\.(png|jpe?g|webp)$/i.test(path) ? 'image' : /\.(wav|mp3|flac|ogg)$/i.test(path) ? 'audio' : 'file';
      out.push({ kind, path, label });
    }
  };
  for (const [index, value] of values.entries()) push(value, `output ${index + 1}`);
  return out;
}

function slug(value: string) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 48) || 'dataset';
}

function describe(error: unknown): string {
  if (error instanceof Error) {
    if (error.name === 'TimeoutError') return 'Request timed out';
    return error.message;
  }
  return String(error);
}

type ComfyHistoryEntry = {
  status?: {
    completed?: boolean;
    status_str?: string;
    messages?: [string, { node_type?: string; node_id?: string; exception_type?: string; exception_message?: string }][];
  };
  outputs?: Record<string, Record<string, unknown>>;
};

function extractOutputs(entry: ComfyHistoryEntry) {
  const outputs: { filename: string; subfolder: string; type: string; kind: 'video' | 'image' | 'audio' }[] = [];
  for (const nodeOutput of Object.values(entry.outputs ?? {})) {
    for (const value of Object.values(nodeOutput)) {
      if (!Array.isArray(value)) continue;
      for (const item of value) {
        if (!item || typeof item !== 'object') continue;
        const file = item as { filename?: string; subfolder?: string; type?: string };
        if (!file.filename) continue;
        if ((file.type ?? 'output') !== 'output') continue;
        const kind = /\.(mp4|webm|mov)$/i.test(file.filename) ? 'video' : /\.(wav|mp3|flac)$/i.test(file.filename) ? 'audio' : 'image';
        outputs.push({ filename: file.filename, subfolder: file.subfolder ?? '', type: file.type ?? 'output', kind });
      }
    }
  }
  return outputs;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname.startsWith('/api')) {
      try {
        return await handle(request, env, url);
      } catch (error) {
        console.error('api failure', error);
        return json({ error: describe(error) }, 500);
      }
    }
    return env.ASSETS.fetch(request);
  },
};
