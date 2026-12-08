// Gradio runner: the LTX-2.5 notebook serves a Gradio app behind cloudflared.
// Endpoints are discovered from /info, so no fn_index or signature is hard-coded.

export type GradioParam = {
  name: string;
  label: string;
  component: string;
  value: unknown;
};

export type GradioEndpoint = {
  apiName: string;
  params: GradioParam[];
  returns: { component: string; label: string }[];
  score: number;
};

type RawInfo = {
  named_endpoints?: Record<
    string,
    {
      parameters?: { parameter_name?: string; label?: string; component?: string; parameter_default?: unknown }[];
      returns?: { component?: string; label?: string }[];
    }
  >;
};

const UA = 'H3Forge/1.0 (+gradio runner)';

const kindOf = (component: string) => component.replace(/^gradio\./i, '').toLowerCase();

/** Endpoints that take an image and audio and return video/media score highest. */
function scoreEndpoint(apiName: string, params: GradioParam[]): number {
  let score = 0;
  const kinds = params.map((param) => kindOf(param.component));
  const text = `${apiName} ${params.map((param) => `${param.name} ${param.label}`).join(' ')}`.toLowerCase();
  if (kinds.some((kind) => /image/.test(kind))) score += 3;
  if (kinds.some((kind) => /audio/.test(kind))) score += 3;
  if (kinds.some((kind) => /video/.test(kind))) score += 3;
  if (/prompt/.test(text)) score += 2;
  if (/ltx|avatar|lipsync|lip-sync|talk|sing|inference|generate/.test(text)) score += 2;
  if (/upload|login|settings|load_model|unload/.test(apiName)) score -= 4;
  score -= Math.min(params.length, 24) * 0.05;
  return score;
}

export async function discover(base: URL): Promise<{ path: string; endpoints: GradioEndpoint[] }> {
  for (const path of ['/info', '/gradio_api/info']) {
    try {
      const response = await fetch(new URL(path, base), {
        headers: { 'User-Agent': UA, Accept: 'application/json' },
        signal: AbortSignal.timeout(15000),
      });
      if (!response.ok) continue;
      const data = (await response.json()) as RawInfo;
      const named = data.named_endpoints ?? {};
      const endpoints = Object.entries(named).map(([apiName, entry]) => {
        const params: GradioParam[] = (entry.parameters ?? []).map((param, index) => ({
          name: param.parameter_name ?? `arg_${index}`,
          label: param.label ?? param.parameter_name ?? `arg ${index}`,
          component: param.component ?? 'textbox',
          value: param.parameter_default ?? null,
        }));
        return {
          apiName,
          params,
          returns: (entry.returns ?? []).map((item) => ({ component: item.component ?? 'textbox', label: item.label ?? '' })),
          score: scoreEndpoint(apiName, params),
        };
      });
      if (!endpoints.length) throw new Error('The app exposes no named API endpoints (older Gradio, or the app is not fully loaded).');
      endpoints.sort((a, b) => b.score - a.score);
      return { path, endpoints };
    } catch (error) {
      if (error instanceof Error && /named API endpoints/.test(error.message)) throw error;
      // Try the next path; a missing /info is normal for a bare proxy.
    }
  }
  throw new Error('No Gradio API found at that URL. Use the trycloudflare link from the notebook while its UI cell is running.');
}

export async function run(base: URL, apiName: string, data: unknown[]): Promise<string> {
  const response = await fetch(new URL(`/call/${encodeURIComponent(apiName)}`, base), {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'User-Agent': UA },
    body: JSON.stringify({ data }),
    signal: AbortSignal.timeout(30000),
  });
  if (!response.ok) throw new Error(`Gradio /call ${apiName} → ${response.status}: ${(await response.text()).slice(0, 400)}`);
  const payload = (await response.json()) as { event_id?: string };
  if (!payload.event_id) throw new Error('Gradio accepted the call but returned no event id.');
  return payload.event_id;
}

export type PollResult = {
  status: 'running' | 'done' | 'error';
  progress?: { index: number; length: number; unit?: string; title?: string } | null;
  outputs?: unknown[];
  error?: string;
};

function parseEvent(line: string): { msg?: string; output?: { data?: unknown[] }; success?: boolean } | null {
  const trimmed = line.replace(/^data:\s*/, '').trim();
  if (!trimmed.startsWith('{')) return null;
  try {
    return JSON.parse(trimmed) as { msg?: string; output?: { data?: unknown[] }; success?: boolean };
  } catch {
    return null;
  }
}

/** Reads the SSE stream for a few seconds and reports whatever arrived (progress or the result). */
export async function poll(base: URL, apiName: string, eventId: string, waitMs = 8000): Promise<PollResult> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), waitMs);
  let text = '';
  try {
    const response = await fetch(new URL(`/call/${encodeURIComponent(apiName)}/${encodeURIComponent(eventId)}`, base), {
      headers: { Accept: 'text/event-stream', 'User-Agent': UA },
      signal: controller.signal,
    });
    if (response.status === 404) return { status: 'error', error: 'Gradio no longer knows this event (app restarted?).' };
    if (!response.body) {
      text = await response.text();
    } else {
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      while (text.length < 400_000) {
        const { done, value } = await reader.read();
        if (done) break;
        text += decoder.decode(value, { stream: true });
        if (/process_completed|"msg":\s*"close"/.test(text)) break;
      }
      await reader.cancel().catch(() => undefined);
    }
  } catch {
    // AbortError after waitMs: keep what was read so far.
  } finally {
    clearTimeout(timer);
  }

  let result: PollResult = { status: 'running', progress: null };
  for (const line of text.split(/\r?\n/)) {
    const event = parseEvent(line);
    if (!event) continue;
    if (event.msg === 'process_completed') {
      result = { status: event.success === false ? 'error' : 'done', outputs: event.output?.data ?? [] };
    } else if (event.msg === 'process_generating' && event.output?.data) {
      const first = event.output.data[0] as { index?: number; length?: number; unit?: string; title?: string } | undefined;
      if (first && typeof first === 'object' && 'index' in first) {
        result = { status: 'running', progress: { index: Number(first.index) || 0, length: Number(first.length) || 0, unit: first.unit, title: first.title } };
      }
    } else if (event.msg === 'close') {
      result = { status: 'done', outputs: event.output?.data ?? [] };
    }
  }
  return result;
}

export async function upload(base: URL, file: File): Promise<string> {
  const form = new FormData();
  form.append('files', file, file.name);
  const response = await fetch(new URL('/upload', base), {
    method: 'POST',
    headers: { 'User-Agent': UA },
    body: form,
    signal: AbortSignal.timeout(120000),
  });
  if (!response.ok) throw new Error(`Gradio /upload → ${response.status}: ${(await response.text()).slice(0, 300)}`);
  const paths = (await response.json()) as string[];
  if (!paths?.length) throw new Error('Gradio upload returned no path.');
  return paths[0];
}

export const fileUrl = (base: URL, path: string) =>
  new URL(`/file=${path.replace(/^\/+/, '')}`, base).href;
