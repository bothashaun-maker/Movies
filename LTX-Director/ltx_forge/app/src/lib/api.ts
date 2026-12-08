import type { BuildSource, CrawlPreview, Dataset, GradioEndpoint, GradioRun, Graph, Job, Row, Workflow } from '../types';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { 'content-type': 'application/json', ...(init?.headers ?? {}) },
  });
  const text = await response.text();
  let data: unknown = {};
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { error: text.slice(0, 300) };
    }
  }
  if (!response.ok) {
    const message = (data as { error?: string }).error ?? `Request failed (${response.status})`;
    throw new Error(message);
  }
  return data as T;
}

export const api = {
  health: () =>
    request<{ ok: boolean; comfyUrl: string | null; counts: { datasets: number; rows: number; jobs: number } }>('/api/health'),

  settings: {
    get: () => request<{ comfyUrl: string }>('/api/settings'),
    save: (comfyUrl: string) =>
      request<{ ok: boolean; comfyUrl: string }>('/api/settings', { method: 'PUT', body: JSON.stringify({ comfyUrl }) }),
  },

  comfy: {
    test: () =>
      request<{
        ok: boolean;
        origin: string;
        nodeTypes: number;
        hasH3: boolean;
        devices: { name: string; vram_total: number; vram_free: number }[];
        system: { os?: string } | null;
      }>('/api/comfy/test', { method: 'POST', body: '{}' }),
    validate: (workflow: Workflow) =>
      request<{ ok: boolean; errors: string[]; warnings: string[]; nodeCount: number; nodeTypes: number }>('/api/comfy/validate', {
        method: 'POST',
        body: JSON.stringify({ workflow }),
      }),
    queue: (workflow: Workflow, label: string, datasetId?: string, rowId?: string) =>
      request<{ ok: boolean; jobId: string; promptId: string; number: number | null }>('/api/comfy/queue', {
        method: 'POST',
        body: JSON.stringify({ workflow, label, datasetId, rowId }),
      }),
    job: (jobId: string) => request<{ ok: boolean; job?: { status: string }; status?: string; outputs?: unknown[]; error?: string; note?: string }>(`/api/comfy/job?id=${encodeURIComponent(jobId)}`),
    viewUrl: (filename: string, subfolder = '', type = 'output') =>
      `/api/comfy/view?filename=${encodeURIComponent(filename)}&subfolder=${encodeURIComponent(subfolder)}&type=${type}`,
  },

  datasets: {
    list: () => request<{ datasets: Dataset[] }>('/api/datasets'),
    create: (name: string) => request<{ ok: boolean; id: string; name: string }>('/api/datasets', { method: 'POST', body: JSON.stringify({ name }) }),
    remove: (id: string) => request<{ ok: boolean }>(`/api/datasets/${id}`, { method: 'DELETE' }),
    rows: (id: string) => request<{ rows: Row[] }>(`/api/datasets/${id}/rows`),
    build: (id: string, payload: { urls: string[]; expand: { seeds: number; aspects: string[]; durations: number[] }; crawl?: Record<string, unknown> }) =>
      request<{ ok: boolean; inserted: number; sources: BuildSource[]; total: number }>(`/api/datasets/${id}/build`, {
        method: 'POST',
        body: JSON.stringify(payload),
      }),
    expand: (id: string, expand: { seeds: number; aspects: string[]; durations: number[] }) =>
      request<{ ok: boolean; inserted: number }>(`/api/datasets/${id}/expand`, { method: 'POST', body: JSON.stringify({ expand }) }),
    clear: (id: string) => request<{ ok: boolean }>(`/api/datasets/${id}/rows`, { method: 'DELETE' }),
    saveWorkflow: (id: string, graph: Graph | null) =>
      request<{ ok: boolean }>(`/api/datasets/${id}/workflow`, { method: 'PUT', body: JSON.stringify({ workflow: graph }) }),
  },

  rows: {
    remove: (id: string) => request<{ ok: boolean }>(`/api/rows/${id}`, { method: 'DELETE' }),
  },

  gradio: {
    info: () => request<{ ok: boolean; origin: string; endpoints: GradioEndpoint[] }>('/api/gradio/info'),
    run: (endpoint: string, data: unknown[], label: string) =>
      request<{ ok: boolean; runId: string; eventId: string }>('/api/gradio/run', {
        method: 'POST',
        body: JSON.stringify({ endpoint, data, label }),
      }),
    poll: (id: string) =>
      request<{
        ok: boolean;
        status?: string;
        progress?: { index: number; length: number; unit?: string; title?: string } | null;
        outputs?: { kind: string; path: string; label: string; url: string }[];
        error?: string;
        note?: string;
        run?: GradioRun;
      }>(`/api/gradio/run?id=${encodeURIComponent(id)}`),
    upload: async (file: File) => {
      const form = new FormData();
      form.append('file', file, file.name);
      const response = await fetch('/api/gradio/upload', { method: 'POST', body: form });
      const payload = (await response.json()) as { ok?: boolean; path?: string; error?: string };
      if (!response.ok || !payload.path) throw new Error(payload.error ?? `Upload failed (${response.status})`);
      return payload.path;
    },
    runs: () => request<{ runs: GradioRun[] }>('/api/gradio/runs'),
  },

  crawl: (payload: { seeds: string[]; depth: number; maxPages: number; sameHost: boolean; respectRobots: boolean; useSitemap: boolean }) =>
    request<CrawlPreview>('/api/crawl', { method: 'POST', body: JSON.stringify(payload) }),

  jobs: {
    list: () => request<{ jobs: Job[] }>('/api/jobs?limit=40'),
  },
};
