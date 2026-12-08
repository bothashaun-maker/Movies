import { useCallback, useEffect, useState } from 'react';
import { Canvas } from './components/Canvas';
import { DatasetView } from './components/DatasetView';
import { LtxView } from './components/LtxView';
import { QueueReview } from './components/QueueReview';
import { RunsView } from './components/RunsView';
import { api } from './lib/api';
import { applyParams, buildTemplate, canvasSize, exportWorkflow, frameCount, importWorkflow, serializeGraph } from './lib/graph';
import type { Graph, Row } from './types';

type Tab = 'ltx' | 'canvas' | 'dataset' | 'runs';
type Tone = 'ok' | 'warn' | 'err';
type Health = { comfyUrl: string | null; counts: { datasets: number; rows: number; jobs: number } };

export default function App() {
  const [tab, setTab] = useState<Tab>('ltx');
  const [template, setTemplate] = useState('h3');
  const [graph, setGraph] = useState<Graph>(() => buildTemplate('h3'));
  const [datasetId, setDatasetId] = useState<string | null>(null);
  const [hint, setHint] = useState<{ tone: Tone; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [comfyUrl, setComfyUrl] = useState('');
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [testing, setTesting] = useState(false);
  const [deviceNote, setDeviceNote] = useState<string | null>(null);
  const [review, setReview] = useState(false);

  const notify = useCallback((tone: Tone, text: string) => setHint({ tone, text }), []);

  const refreshHealth = useCallback(async () => {
    try {
      const data = await api.health();
      setHealth({ comfyUrl: data.comfyUrl, counts: data.counts });
    } catch {
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    void (async () => {
      await refreshHealth();
      try {
        const settings = await api.settings.get();
        setComfyUrl(settings.comfyUrl);
      } catch {
        /* settings are optional until a tunnel exists */
      }
    })();
  }, [refreshHealth]);

  const changeTemplate = (kind: string) => {
    const next = kind as 'h3' | 'taomate' | 'ltx' | 'blank';
    setTemplate(kind);
    setGraph(buildTemplate(next));
    setHint(null);
  };

  const handleImport = async (file: File) => {
    try {
      const text = await file.text();
      const imported = importWorkflow(text);
      setGraph(imported);
      setTemplate('imported');
      notify('ok', `Imported ${imported.nodes.length} nodes and ${imported.links.length} links from ${file.name}.`);
    } catch (error) {
      notify('err', (error as Error).message);
    }
  };

  const handleExport = () => {
    const blob = new Blob([exportWorkflow(graph)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `h3-forge-${template}.json`;
    anchor.click();
    URL.revokeObjectURL(url);
    notify('ok', 'Exported the API-format workflow.');
  };

  const handleValidate = async () => {
    if (template === 'ltx') {
      setReview(true);
      notify('warn', 'LTX runs on the notebook, not ComfyUI — review the Gradio endpoint and parameter mapping before queueing.');
      return;
    }
    setBusy(true);
    setHint({ tone: 'warn', text: 'Checking every class_type and enum against /object_info…' });
    try {
      const result = await api.comfy.validate(serializeGraph(graph));
      if (result.ok) {
        notify('ok', `Validated ${result.nodeCount} nodes against ${result.nodeTypes} loaded node types.${result.warnings.length ? ` ${result.warnings.length} warning(s).` : ''}`);
      } else {
        notify('err', `${result.errors.length} problem(s): ${result.errors.slice(0, 3).join(' · ')}`);
      }
    } catch (error) {
      notify('err', (error as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleQueue = async () => {
    if (template === 'ltx') {
      setReview(true);
      return;
    }
    if (!health?.comfyUrl) {
      setSettingsOpen(true);
      notify('warn', 'Connect the ComfyUI tunnel first — paste the trycloudflare link from the notebook.');
      return;
    }
    setBusy(true);
    setHint({ tone: 'warn', text: 'Validating and queuing on the GPU…' });
    try {
      const label = `${template === 'taomate' ? 'H3 TaoMate' : template === 'h3' ? 'H3 dual T4' : template} · ${new Date().toLocaleTimeString()}`;
      const result = await api.comfy.queue(serializeGraph(graph), label, datasetId ?? undefined);
      notify('ok', `Queued as ${result.promptId.slice(0, 8)}${result.number !== null ? ` (#${result.number})` : ''}. Track it in Runs.`);
      await refreshHealth();
      setTab('runs');
    } catch (error) {
      notify('err', (error as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const sendToCanvas = (row: Row) => {
    const { width, height } = canvasSize(row.megapixels ?? 0.4, row.aspect ?? '2:3');
    const length = frameCount(row.duration ?? 5);
    setGraph((current) =>
      applyParams(current, {
        prompt: row.prompt || undefined,
        seed: row.seed ?? undefined,
        width,
        height,
        length,
        image: row.refImage || undefined,
      }),
    );
    setTab('canvas');
    notify('ok', `Row loaded · ${width}×${height} · ${length} frames @ 24 fps.`);
  };

  const saveAndTest = async () => {
    setTesting(true);
    try {
      await api.settings.save(comfyUrl.trim());
      const result = await api.comfy.test();
      setDeviceNote(
        `${result.nodeTypes} node types${result.hasH3 ? ' · H3 nodes present' : ' · H3 nodes missing'}${
          result.devices.length ? ` · ${result.devices.map((device) => device.name).join(' + ')}` : ''
        }`,
      );
      notify(result.hasH3 ? 'ok' : 'warn', result.hasH3 ? 'Tunnel is live and the H3 stack is loaded.' : 'Tunnel answers, but the H3 custom nodes are not loaded.');
      await refreshHealth();
      setSettingsOpen(false);
    } catch (error) {
      setDeviceNote(null);
      notify('err', (error as Error).message);
    } finally {
      setTesting(false);
    }
  };

  return (
    <div className="layout">
      <header className="appbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <div>
            <b>H3 Forge</b>
            <span>Comfy canvas · auto dataset · Cloudflare</span>
          </div>
        </div>

        <nav className="tabs">
          {(
            [
              ['ltx', 'LTX avatar'],
              ['canvas', 'Comfy canvas'],
              ['dataset', 'Dataset builder'],
              ['runs', 'H3 runs'],
            ] as [Tab, string][]
          ).map(([value, label]) => (
            <button key={value} className={`tab ${tab === value ? 'active' : ''}`} onClick={() => setTab(value)}>
              {label}
            </button>
          ))}
        </nav>

        <div className="appbar-right">
          {health ? (
            <span className="muted small">
              {health.counts.rows} rows · {health.counts.jobs} runs
            </span>
          ) : null}
          <button className={`conn ${health?.comfyUrl ? 'live' : 'idle'}`} onClick={() => setSettingsOpen((open) => !open)}>
            <span className="led" />
            {health?.comfyUrl ? 'Tunnel connected' : 'Connect ComfyUI'}
          </button>
        </div>
      </header>

      {settingsOpen ? (
        <div className="settings-bar">
          <div className="settings-inner">
            <label className="field grow">
              <span>ComfyUI / Gradio tunnel — the Cloudflare link printed by the notebook</span>
              <input
                className="input"
                placeholder="https://random-words.trycloudflare.com"
                value={comfyUrl}
                onChange={(event) => setComfyUrl(event.target.value)}
                spellCheck={false}
              />
            </label>
            <button className="btn primary" onClick={saveAndTest} disabled={testing}>
              {testing ? 'Testing…' : 'Save & test'}
            </button>
            <button className="btn ghost" onClick={() => setSettingsOpen(false)}>Close</button>
          </div>
          <p className="muted small">
            The Worker proxies /prompt, /history, /object_info, /view and the Gradio API to this origin, so the canvas works from any device.
            {deviceNote ? ` ${deviceNote}` : ''}
          </p>
          <details className="tunnel-cell">
            <summary>Notebook cell — start ComfyUI + cloudflared and register the tunnel automatically</summary>
            <p className="muted small">
              Paste into the Kaggle notebook after the stack is installed. It reuses your pinned <code>cloudflared</code> binary and posts the
              trycloudflare URL here, so this app never needs a copied link.
            </p>
            <pre className="code-block">
{`import json, re, subprocess, time, urllib.request
from pathlib import Path

ROOT = Path('/kaggle/working/minimax_h3_dual_t4')
APP = '${typeof window !== 'undefined' ? window.location.origin : ''}'
TUNNEL = ROOT / 'cloudflared'
LOG = ROOT / 'cloudflared.log'

# The LTX-2.5 notebook serves Gradio on 7860 (your h3_complete Comfy stack uses 8188).
proc = subprocess.Popen([str(TUNNEL), 'tunnel', '--no-autoupdate', '--protocol', 'http2',
                         '--url', 'http://127.0.0.1:7860'],
                        stdout=LOG.open('w'), stderr=subprocess.STDOUT)
url = None
for _ in range(90):
    match = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com', LOG.read_text(errors='replace'))
    if match:
        url = match.group(0)
        break
    time.sleep(1)
assert url, 'cloudflared printed no trycloudflare URL'

request = urllib.request.Request(APP.rstrip('/') + '/api/tunnel',
    data=json.dumps({'url': url}).encode(), headers={'content-type': 'application/json'})
print(urllib.request.urlopen(request, timeout=30).read().decode())
print('Open', APP + '/?h3_workflow=full-v1', 'or just refresh H3 Forge.')`}
            </pre>
          </details>
        </div>
      ) : null}

      <main className="content">
        {tab === 'ltx' ? (
          <LtxView backendUrl={health?.comfyUrl ?? null} onOpenSettings={() => setSettingsOpen(true)} notify={notify} />
        ) : null}
        {tab === 'canvas' ? (
          <Canvas
            graph={graph}
            onChange={setGraph}
            template={template}
            onTemplate={changeTemplate}
            onImport={handleImport}
            onExport={handleExport}
            onValidate={handleValidate}
            onQueue={handleQueue}
            busy={busy}
            hint={hint}
          />
        ) : null}
        {tab === 'dataset' ? (
          <DatasetView datasetId={datasetId} onSelectDataset={setDatasetId} onSendToCanvas={sendToCanvas} notify={notify} />
        ) : null}
        {tab === 'runs' ? <RunsView comfyUrl={health?.comfyUrl ?? null} onOpenCanvas={() => setTab('canvas')} /> : null}
      </main>

      {review && tab === 'canvas' && template === 'ltx' ? (
        <QueueReview
          graph={graph}
          onChange={setGraph}
          backendUrl={health?.comfyUrl ?? null}
          onClose={() => setReview(false)}
          onOpenSettings={() => setSettingsOpen(true)}
          notify={notify}
        />
      ) : null}
    </div>
  );
}
