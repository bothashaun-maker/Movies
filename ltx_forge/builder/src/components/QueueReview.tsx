import { useCallback, useEffect, useMemo, useState } from 'react';
import { api } from '../lib/api';
import { LTX_SAMPLER, buildMapping } from '../lib/ltxMap';
import type { GradioEndpoint, Graph } from '../types';

type Props = {
  graph: Graph;
  onChange: (graph: Graph) => void;
  backendUrl: string | null;
  onClose: () => void;
  onOpenSettings: () => void;
  notify: (tone: 'ok' | 'warn' | 'err', text: string) => void;
};

type Status = 'idle' | 'queued' | 'running' | 'done' | 'error';

const short = (value: unknown) => {
  const text = typeof value === 'string' ? value : JSON.stringify(value);
  return text && text.length > 56 ? `${text.slice(0, 53)}…` : text || '—';
};

export function QueueReview({ graph, onChange, backendUrl, onClose, onOpenSettings, notify }: Props) {
  const [endpoints, setEndpoints] = useState<GradioEndpoint[]>([]);
  const [endpointName, setEndpointName] = useState('');
  const [origin, setOrigin] = useState<string | null>(null);
  const [discovering, setDiscovering] = useState(false);
  const [discoveryError, setDiscoveryError] = useState<string | null>(null);
  const [uploading, setUploading] = useState<string | null>(null);
  const [status, setStatus] = useState<Status>('idle');
  const [runId, setRunId] = useState<string | null>(null);
  const [progress, setProgress] = useState<{ index: number; length: number; unit?: string; title?: string } | null>(null);
  const [outputs, setOutputs] = useState<{ kind: string; url: string; label: string }[]>([]);
  const [runError, setRunError] = useState<string | null>(null);

  const endpoint = useMemo(() => endpoints.find((entry) => entry.apiName === endpointName) ?? null, [endpoints, endpointName]);
  const mapping = useMemo(() => buildMapping(graph, endpoint, origin), [graph, endpoint, origin]);

  const loadEndpoints = useCallback(async () => {
    if (!backendUrl) return;
    setDiscovering(true);
    setDiscoveryError(null);
    try {
      const result = await api.gradio.info();
      setEndpoints(result.endpoints);
      setOrigin(result.origin);
      setEndpointName((current) => (result.endpoints.some((entry) => entry.apiName === current) ? current : result.endpoints[0]?.apiName ?? ''));
    } catch (error) {
      setEndpoints([]);
      setDiscoveryError((error as Error).message);
    } finally {
      setDiscovering(false);
    }
  }, [backendUrl]);

  useEffect(() => {
    void loadEndpoints();
  }, [loadEndpoints]);

  useEffect(() => {
    if (!runId || (status !== 'queued' && status !== 'running')) return;
    let cancelled = false;
    const timer = window.setInterval(async () => {
      try {
        const result = await api.gradio.poll(runId);
        if (cancelled) return;
        if (result.status === 'running') {
          setStatus('running');
          if (result.progress) setProgress(result.progress);
        } else if (result.status === 'done') {
          setStatus('done');
          setOutputs(result.outputs ?? []);
          setProgress(null);
          window.clearInterval(timer);
        } else if (result.status === 'error') {
          setStatus('error');
          setRunError(result.error ?? 'Gradio reported a failed run.');
          window.clearInterval(timer);
        }
      } catch (error) {
        setRunError((error as Error).message);
      }
    }, 3500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [runId, status]);

  const setNodeValue = (type: string, name: string, value: string) => {
    onChange({
      ...graph,
      nodes: graph.nodes.map((node) => (node.type === type ? { ...node, values: { ...node.values, [name]: value } } : node)),
    });
  };

  const upload = async (kind: 'image' | 'audio', file: File) => {
    setUploading(kind);
    try {
      const path = await api.gradio.upload(file);
      setNodeValue(kind === 'image' ? 'LoadImage' : 'LoadAudio', kind, path);
      notify('ok', `Uploaded ${file.name} to the notebook (${path}).`);
    } catch (error) {
      notify('err', (error as Error).message);
    } finally {
      setUploading(null);
    }
  };

  const queue = async () => {
    if (!endpoint) return notify('warn', 'No Gradio endpoint selected.');
    if (mapping.missing.length) return notify('warn', `Missing ${mapping.missing.join(' and ')}.`);
    setStatus('queued');
    setOutputs([]);
    setRunError(null);
    setProgress(null);
    try {
      const result = await api.gradio.run(endpoint.apiName, mapping.data, `LTX avatar · canvas · ${new Date().toLocaleTimeString()}`);
      setRunId(result.runId);
      setStatus('running');
      notify('ok', `Queued on ${endpoint.apiName} · ${mapping.data.length} parameters.`);
    } catch (error) {
      setStatus('error');
      setRunError((error as Error).message);
      notify('err', (error as Error).message);
    }
  };

  const progressPct = progress && progress.length ? Math.min(100, Math.round(((progress.index + 1) / progress.length) * 100)) : null;
  const values = mapping.values;
  const busy = status === 'queued' || status === 'running';

  return (
    <div className="review-backdrop" role="dialog" aria-label="LTX queue review">
      <div className="review">
        <header className="review-head">
          <div>
            <h3>Queue LTX lip-sync from the canvas</h3>
            <p className="muted small">
              Nothing is sent until you press Queue render. This canvas posts to the notebook&apos;s Gradio endpoint through the Cloudflare tunnel —
              not to ComfyUI&apos;s <code>/prompt</code>.
            </p>
          </div>
          <button className="btn ghost tiny" onClick={onClose}>Close</button>
        </header>

        {!backendUrl ? (
          <div className="hint warn">
            No tunnel URL yet. <button className="link-btn" onClick={onOpenSettings}>Open settings</button> and paste the notebook&apos;s
            trycloudflare link.
          </div>
        ) : null}
        {discoveryError ? <div className="hint err">{discoveryError}</div> : null}

        <div className="review-endpoint">
          <label className="field grow">
            <span>Endpoint {discovering ? '· discovering…' : `· ${endpoints.length} discovered`}</span>
            <select
              className="select wide"
              value={endpointName}
              onChange={(event) => setEndpointName(event.target.value)}
              disabled={!endpoints.length}
            >
              {!endpoints.length ? <option value="">— no endpoint —</option> : null}
              {endpoints.map((entry) => (
                <option key={entry.apiName} value={entry.apiName}>
                  {entry.apiName} · {entry.params.length} params
                </option>
              ))}
            </select>
          </label>
          <button className="btn ghost" onClick={() => void loadEndpoints()} disabled={discovering || !backendUrl}>
            Rediscover
          </button>
        </div>

        {endpoint && origin ? (
          <div className="review-http">
            <div>
              <span className="muted small">POST</span> <code>{origin}/call/{endpoint.apiName}</code> <span className="muted small">body</span>{' '}
              <code>{JSON.stringify({ data: mapping.data }).slice(0, 240)}</code>
            </div>
            <div>
              <span className="muted small">GET</span> <code>{origin}/call/{endpoint.apiName}/{runId ? 'event_id' : '{event_id}'}</code>{' '}
              <span className="muted small">(SSE progress + result)</span>
            </div>
          </div>
        ) : null}

        <table className="map-table">
          <thead>
            <tr>
              <th>Gradio parameter</th>
              <th>Canvas source</th>
              <th>Value sent</th>
            </tr>
          </thead>
          <tbody>
            {mapping.rows.map((row) => (
              <tr key={row.param} className={row.fallback ? 'fallback' : ''}>
                <td>
                  <b>{row.param}</b>
                  <div className="muted small">{row.label} · {row.component.replace(/^gradio\./i, '')}</div>
                </td>
                <td className="muted small">{row.source}</td>
                <td><code>{short(row.value)}</code></td>
              </tr>
            ))}
            {!mapping.rows.length ? (
              <tr>
                <td colSpan={3} className="muted small">Discover an endpoint to see the parameter mapping.</td>
              </tr>
            ) : null}
          </tbody>
        </table>

        <div className="review-media">
          <label className="field grow">
            <span>Reference image · canvas LoadImage {values.image ? '' : '— empty'}</span>
            <div className="upload-row">
              <input
                className="input"
                value={values.image}
                placeholder="path in the notebook, or upload"
                onChange={(event) => setNodeValue('LoadImage', 'image', event.target.value)}
                spellCheck={false}
              />
              <label className="btn ghost tiny file">
                {uploading === 'image' ? '…' : 'Upload'}
                <input
                  type="file"
                  accept="image/*"
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    if (file) void upload('image', file);
                    event.target.value = '';
                  }}
                />
              </label>
            </div>
          </label>
          <label className="field grow">
            <span>Audio clip · canvas LoadAudio {values.audio ? '' : '— empty'}</span>
            <div className="upload-row">
              <input
                className="input"
                value={values.audio}
                placeholder="path in the notebook, or upload"
                onChange={(event) => setNodeValue('LoadAudio', 'audio', event.target.value)}
                spellCheck={false}
              />
              <label className="btn ghost tiny file">
                {uploading === 'audio' ? '…' : 'Upload'}
                <input
                  type="file"
                  accept="audio/*"
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    if (file) void upload('audio', file);
                    event.target.value = '';
                  }}
                />
              </label>
            </div>
          </label>
        </div>

        {mapping.missing.length ? (
          <div className="hint warn">Still needed: {mapping.missing.join(' · ')}</div>
        ) : null}
        {mapping.warnings.length ? <div className="hint warn">{mapping.warnings.join(' ')}</div> : null}

        <p className="muted small">
          The canvas sampler node&apos;s editable class type (<code>{values.classType}</code>) only appears in exported workflow JSON. The tunnel
          queue above targets <code>{LTX_SAMPLER}</code>&apos;s Gradio parameters, so no Comfy class name has to be guessed.
        </p>

        <footer className="review-foot">
          <span className={`pill ${status}`}>{status}</span>
          <button className="btn primary" onClick={() => void queue()} disabled={busy || !endpoint || Boolean(mapping.missing.length)}>
            {busy ? 'Rendering…' : 'Queue render'}
          </button>
        </footer>

        {runError ? <pre className="error-text">{runError}</pre> : null}
        {progressPct !== null ? (
          <div className="progress">
            <div className="bar" style={{ width: `${progressPct}%` }} />
            <span>
              {progress?.title ? `${progress.title} · ` : ''}
              {progressPct}% {progress?.unit ? `· ${progress.unit}` : ''}
            </span>
          </div>
        ) : null}
        <div className="result-grid">
          {outputs.map((file) =>
            file.kind === 'video' ? (
              <video key={file.url} controls src={file.url} />
            ) : file.kind === 'image' ? (
              <img key={file.url} alt={file.label} src={file.url} />
            ) : file.kind === 'audio' ? (
              <audio key={file.url} controls src={file.url} />
            ) : (
              <a key={file.url} className="btn ghost tiny" href={file.url} target="_blank" rel="noreferrer">{file.label}</a>
            ),
          )}
        </div>
      </div>
    </div>
  );
}
