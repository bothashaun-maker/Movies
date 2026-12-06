import { useCallback, useEffect, useMemo, useState } from 'react';
import { api } from '../lib/api';
import type { GradioEndpoint, GradioRun } from '../types';

type Props = {
  backendUrl: string | null;
  onOpenSettings: () => void;
  notify: (tone: 'ok' | 'warn' | 'err', text: string) => void;
};

type Value = string | number | boolean;

const kindOf = (component: string) => component.replace(/^gradio\./i, '').toLowerCase();
const isMedia = (component: string) => /image|video|audio|file/.test(kindOf(component));
const isNumber = (component: string) => /slider|number/.test(kindOf(component));
const isBool = (component: string) => /checkbox|toggle/.test(kindOf(component));
const isLongText = (label: string, component: string) =>
  /textbox/.test(kindOf(component)) && /prompt|caption|text|desc|negative/i.test(label);

const coerce = (value: Value, component: string): unknown => {
  if (isNumber(component)) return Number(value) || 0;
  if (isBool(component)) return Boolean(value);
  return typeof value === 'string' ? value : String(value ?? '');
};

export function LtxView({ backendUrl, onOpenSettings, notify }: Props) {
  const [endpoints, setEndpoints] = useState<GradioEndpoint[]>([]);
  const [endpointName, setEndpointName] = useState('');
  const [values, setValues] = useState<Record<string, Value>>({});
  const [discovering, setDiscovering] = useState(false);
  const [discoveryError, setDiscoveryError] = useState<string | null>(null);
  const [uploading, setUploading] = useState<string | null>(null);
  const [runId, setRunId] = useState<string | null>(null);
  const [status, setStatus] = useState<'idle' | 'queued' | 'running' | 'done' | 'error'>('idle');
  const [progress, setProgress] = useState<{ index: number; length: number; unit?: string; title?: string } | null>(null);
  const [outputs, setOutputs] = useState<{ kind: string; url: string; label: string }[]>([]);
  const [runError, setRunError] = useState<string | null>(null);
  const [recent, setRecent] = useState<GradioRun[]>([]);

  const endpoint = useMemo(() => endpoints.find((entry) => entry.apiName === endpointName) ?? null, [endpoints, endpointName]);

  const selectEndpoint = useCallback((entry: GradioEndpoint | null) => {
    setEndpointName(entry?.apiName ?? '');
    const next: Record<string, Value> = {};
    for (const param of entry?.params ?? []) {
      const fallback = isNumber(param.component) ? 0 : isBool(param.component) ? false : '';
      const value = param.value;
      next[param.name] =
        typeof value === 'number' || typeof value === 'boolean' || typeof value === 'string' ? value : fallback;
    }
    setValues(next);
  }, []);

  const discoverEndpoints = useCallback(async () => {
    setDiscovering(true);
    setDiscoveryError(null);
    try {
      const result = await api.gradio.info();
      setEndpoints(result.endpoints);
      selectEndpoint(result.endpoints[0] ?? null);
      notify('ok', `Found ${result.endpoints.length} Gradio endpoint(s) at ${result.origin}.`);
    } catch (error) {
      setEndpoints([]);
      setDiscoveryError((error as Error).message);
      notify('err', (error as Error).message);
    } finally {
      setDiscovering(false);
    }
  }, [notify, selectEndpoint]);

  useEffect(() => {
    if (backendUrl) void discoverEndpoints();
  }, [backendUrl, discoverEndpoints]);

  const loadRecent = useCallback(async () => {
    try {
      const data = await api.gradio.runs();
      setRecent(data.runs);
    } catch {
      /* history is optional */
    }
  }, []);

  useEffect(() => {
    void loadRecent();
  }, [loadRecent]);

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
          void loadRecent();
        } else if (result.status === 'error') {
          setStatus('error');
          setRunError(result.error ?? 'Gradio reported a failed run.');
          window.clearInterval(timer);
          void loadRecent();
        }
      } catch (error) {
        setRunError((error as Error).message);
      }
    }, 3500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [runId, status, loadRecent]);

  const upload = async (paramName: string, file: File) => {
    setUploading(paramName);
    try {
      const path = await api.gradio.upload(file);
      setValues((current) => ({ ...current, [paramName]: path }));
      notify('ok', `Uploaded ${file.name} to the notebook.`);
    } catch (error) {
      notify('err', (error as Error).message);
    } finally {
      setUploading(null);
    }
  };

  const queue = async () => {
    if (!endpoint) return notify('warn', 'Discover and select a Gradio endpoint first.');
    setStatus('queued');
    setOutputs([]);
    setRunError(null);
    setProgress(null);
    try {
      const data = endpoint.params.map((param) => coerce(values[param.name], param.component));
      const result = await api.gradio.run(endpoint.apiName, data, `LTX avatar · ${endpoint.apiName}`);
      setRunId(result.runId);
      setStatus('running');
      notify('ok', `Queued on ${endpoint.apiName}. Lip-sync renders take a few minutes on the T4s.`);
    } catch (error) {
      setStatus('error');
      setRunError((error as Error).message);
      notify('err', (error as Error).message);
    }
  };

  const progressPct = progress && progress.length ? Math.min(100, Math.round(((progress.index + 1) / progress.length) * 100)) : null;

  return (
    <div className="ltx-view">
      <div className="ltx-head">
        <div>
          <h2>LTX-2.5 22B avatar · image + audio → lip-sync video</h2>
          <p className="muted small">
            Runs against the notebook&apos;s Gradio API through its Cloudflare tunnel. Endpoints, file uploads and outputs are discovered at runtime.
          </p>
        </div>
        <div className="group">
          <button className="btn ghost" onClick={() => void discoverEndpoints()} disabled={discovering || !backendUrl}>
            {discovering ? 'Discovering…' : 'Discover endpoints'}
          </button>
          <button className="btn ghost" onClick={onOpenSettings}>Backend URL</button>
        </div>
      </div>

      {!backendUrl ? (
        <div className="hint warn">
          Start the LTX-2.5 notebook (Step 2 keeps running) and paste its <code>trycloudflare.com</code> link in Backend URL.
        </div>
      ) : null}
      {discoveryError ? <div className="hint err">{discoveryError}</div> : null}

      <div className="ltx-grid">
        <section className="panel">
          <div className="panel-head">
            <span>Endpoint</span>
            <span className="muted small">{endpoints.length} discovered</span>
          </div>
          <select
            className="select wide"
            value={endpointName}
            onChange={(event) => selectEndpoint(endpoints.find((entry) => entry.apiName === event.target.value) ?? null)}
          >
            {!endpoints.length ? <option value="">— discover endpoints first —</option> : null}
            {endpoints.map((entry) => (
              <option key={entry.apiName} value={entry.apiName}>
                {entry.apiName} · {entry.params.length} params {entry.score > 5 ? '· likely pipeline' : ''}
              </option>
            ))}
          </select>

          <div className="param-list">
            {endpoint?.params.map((param) => {
              const value = values[param.name];
              const component = param.component;
              return (
                <label key={param.name} className={`param ${isLongText(param.label, component) ? 'wide-param' : ''}`}>
                  <span>
                    {param.label || param.name}
                    <em>{kindOf(component)}</em>
                  </span>
                  {isMedia(component) ? (
                    <div className="upload-row">
                      <input
                        className="input"
                        placeholder="path in the notebook, or upload"
                        value={String(value ?? '')}
                        onChange={(event) => setValues((current) => ({ ...current, [param.name]: event.target.value }))}
                      />
                      <label className="btn ghost tiny file">
                        {uploading === param.name ? '…' : 'Upload'}
                        <input
                          type="file"
                          accept={/audio/.test(kindOf(component)) ? 'audio/*' : 'image/*,video/*'}
                          onChange={(event) => {
                            const file = event.target.files?.[0];
                            if (file) void upload(param.name, file);
                            event.target.value = '';
                          }}
                        />
                      </label>
                    </div>
                  ) : isNumber(component) ? (
                    <input
                      className="input"
                      type="number"
                      value={Number(value) || 0}
                      onChange={(event) => setValues((current) => ({ ...current, [param.name]: Number(event.target.value) }))}
                    />
                  ) : isBool(component) ? (
                    <input
                      type="checkbox"
                      checked={Boolean(value)}
                      onChange={(event) => setValues((current) => ({ ...current, [param.name]: event.target.checked }))}
                    />
                  ) : isLongText(param.label, component) ? (
                    <textarea
                      className="textarea"
                      rows={3}
                      value={String(value ?? '')}
                      onChange={(event) => setValues((current) => ({ ...current, [param.name]: event.target.value }))}
                    />
                  ) : (
                    <input
                      className="input"
                      value={String(value ?? '')}
                      onChange={(event) => setValues((current) => ({ ...current, [param.name]: event.target.value }))}
                    />
                  )}
                </label>
              );
            })}
          </div>

          <div className="actions">
            <button className="btn primary" onClick={queue} disabled={!endpoint || status === 'queued' || status === 'running'}>
              {status === 'queued' || status === 'running' ? 'Rendering…' : 'Queue lip-sync'}
            </button>
            <span className="muted small">8-step distilled · 24 fps · reference frame + audio</span>
          </div>
        </section>

        <section className="panel">
          <div className="panel-head">
            <span>Run</span>
            <span className={`pill ${status}`}>{status}</span>
          </div>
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
          {status === 'idle' ? (
            <p className="muted small">
              Pick the pipeline endpoint, upload a reference image and an audio clip, then queue. The worker follows the Gradio event stream and
              keeps the MP4 here.
            </p>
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
                <a key={file.url} className="btn ghost tiny" href={file.url} target="_blank" rel="noreferrer">
                  {file.label}
                </a>
              ),
            )}
          </div>

          <div className="panel-head spaced">
            <span>Recent runs</span>
            <button className="btn ghost tiny" onClick={() => void loadRecent()}>Refresh</button>
          </div>
          <ul className="run-list">
            {recent.slice(0, 6).map((run) => (
              <li key={run.id}>
                <span className={`pill ${run.status}`}>{run.status}</span>
                <span className="mono small">{new Date(run.created_at).toLocaleTimeString()}</span>
                <span className="muted small">{run.endpoint}</span>
              </li>
            ))}
            {!recent.length ? <li className="muted small">No LTX runs yet.</li> : null}
          </ul>
        </section>
      </div>
    </div>
  );
}
