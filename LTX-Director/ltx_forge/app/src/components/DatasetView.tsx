import { useCallback, useEffect, useMemo, useState } from 'react';
import { api } from '../lib/api';
import type { BuildSource, CrawlPreview, Dataset, Row } from '../types';

type Props = {
  datasetId: string | null;
  onSelectDataset: (id: string | null) => void;
  onSendToCanvas: (row: Row) => void;
  notify: (tone: 'ok' | 'warn' | 'err', text: string) => void;
};

const DEFAULT_SEEDS = [
  'https://github.com/TeamAIQ/Colab-notebooks/blob/main/kaggle_notebooks/ltx-2-5-22b-distilled-lip-sync-avatar-audio.ipynb',
  'https://github.com/bothashaun-maker/Movies/tree/main/notebooks/h3_complete',
  'https://youtu.be/JlgTXmgxXg0',
].join('\n');

const ASPECT_CHOICES = ['2:3', '9:16', '1:1', '3:2', '16:9'];
const DURATION_CHOICES = [3, 5, 8];

export function DatasetView({ datasetId, onSelectDataset, onSendToCanvas, notify }: Props) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [newName, setNewName] = useState('');
  const [rows, setRows] = useState<Row[]>([]);
  const [filter, setFilter] = useState('');

  const [seeds, setSeeds] = useState(DEFAULT_SEEDS);
  const [expandSeeds, setExpandSeeds] = useState(2);
  const [aspects, setAspects] = useState<string[]>(['2:3']);
  const [durations, setDurations] = useState<number[]>([5]);

  const [crawlEnabled, setCrawlEnabled] = useState(true);
  const [depth, setDepth] = useState(1);
  const [maxPages, setMaxPages] = useState(12);
  const [sameHost, setSameHost] = useState(true);
  const [respectRobots, setRespectRobots] = useState(true);
  const [useSitemap, setUseSitemap] = useState(false);

  const [building, setBuilding] = useState(false);
  const [crawling, setCrawling] = useState(false);
  const [report, setReport] = useState<{ sources: BuildSource[]; inserted: number } | null>(null);
  const [preview, setPreview] = useState<CrawlPreview | null>(null);
  const [openPages, setOpenPages] = useState<number | null>(null);

  const urls = useMemo(
    () =>
      seeds
        .split(/\s*\n\s*/)
        .map((line) => line.trim())
        .filter(Boolean),
    [seeds],
  );

  const loadDatasets = useCallback(async () => {
    try {
      const data = await api.datasets.list();
      setDatasets(data.datasets);
      if (!datasetId && data.datasets.length) onSelectDataset(data.datasets[0].id);
      return data.datasets;
    } catch (error) {
      notify('err', (error as Error).message);
      return [];
    }
  }, [datasetId, notify, onSelectDataset]);

  const loadRows = useCallback(
    async (id: string) => {
      try {
        const data = await api.datasets.rows(id);
        setRows(data.rows);
      } catch (error) {
        notify('err', (error as Error).message);
      }
    },
    [notify],
  );

  useEffect(() => {
    void (async () => {
      const list = await loadDatasets();
      if (!list.length) {
        try {
          const created = await api.datasets.create('H3 · LTX pipeline dataset');
          await loadDatasets();
          onSelectDataset(created.id);
        } catch (error) {
          notify('err', (error as Error).message);
        }
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (datasetId) void loadRows(datasetId);
  }, [datasetId, loadRows]);

  const current = datasets.find((dataset) => dataset.id === datasetId) ?? null;

  const createDataset = async () => {
    try {
      const created = await api.datasets.create(newName.trim() || 'New dataset');
      setNewName('');
      await loadDatasets();
      onSelectDataset(created.id);
      notify('ok', `Created “${created.name}”.`);
    } catch (error) {
      notify('err', (error as Error).message);
    }
  };

  const build = async () => {
    if (!datasetId) return notify('warn', 'Create or select a dataset first.');
    if (!urls.length) return notify('warn', 'Add at least one source URL.');
    setBuilding(true);
    setReport(null);
    setPreview(null);
    try {
      const result = await api.datasets.build(datasetId, {
        urls,
        expand: { seeds: expandSeeds, aspects, durations },
        crawl: crawlEnabled
          ? { enabled: true, depth, maxPages, sameHost, respectRobots, useSitemap }
          : { enabled: false },
      });
      setReport({ sources: result.sources, inserted: result.inserted });
      notify('ok', `Built ${result.inserted} rows from ${result.sources.length} source(s).`);
      await loadRows(datasetId);
      await loadDatasets();
    } catch (error) {
      notify('err', (error as Error).message);
    } finally {
      setBuilding(false);
    }
  };

  const previewCrawl = async () => {
    if (!urls.length) return notify('warn', 'Add a seed URL first.');
    setCrawling(true);
    setPreview(null);
    try {
      const result = await api.crawl({ seeds: urls, depth, maxPages, sameHost, respectRobots, useSitemap });
      setPreview(result);
      notify(result.rows.length ? 'ok' : 'warn', `Spider reached ${result.stats.fetched} page(s) and found ${result.totalRows} row(s).`);
    } catch (error) {
      notify('err', (error as Error).message);
    } finally {
      setCrawling(false);
    }
  };

  const expand = async () => {
    if (!datasetId) return;
    try {
      const result = await api.datasets.expand(datasetId, { seeds: expandSeeds, aspects, durations });
      notify('ok', `Added ${result.inserted} variant rows.`);
      await loadRows(datasetId);
      await loadDatasets();
    } catch (error) {
      notify('err', (error as Error).message);
    }
  };

  const clearRows = async () => {
    if (!datasetId || !rows.length) return;
    if (!window.confirm(`Delete all ${rows.length} rows in this dataset?`)) return;
    try {
      await api.datasets.clear(datasetId);
      await loadRows(datasetId);
      await loadDatasets();
    } catch (error) {
      notify('err', (error as Error).message);
    }
  };

  const removeRow = async (id: string) => {
    try {
      await api.rows.remove(id);
      setRows((currentRows) => currentRows.filter((row) => row.id !== id));
      await loadDatasets();
    } catch (error) {
      notify('err', (error as Error).message);
    }
  };

  const toggleAspect = (aspect: string) =>
    setAspects((currentAspects) =>
      currentAspects.includes(aspect) ? currentAspects.filter((value) => value !== aspect) : [...currentAspects, aspect],
    );

  const toggleDuration = (duration: number) =>
    setDurations((currentDurations) =>
      currentDurations.includes(duration) ? currentDurations.filter((value) => value !== duration) : [...currentDurations, duration],
    );

  const visible = rows.filter((row) => {
    if (!filter) return true;
    const needle = filter.toLowerCase();
    return row.prompt.toLowerCase().includes(needle) || (row.sourceUrl ?? '').toLowerCase().includes(needle) || row.tags.join(' ').includes(needle);
  });

  return (
    <div className="dataset-view">
      <aside className="dataset-side">
        <div className="panel-head">Datasets</div>
        <div className="dataset-list">
          {datasets.map((dataset) => (
            <button
              key={dataset.id}
              className={`dataset-item ${dataset.id === datasetId ? 'active' : ''}`}
              onClick={() => onSelectDataset(dataset.id)}
            >
              <span className="name">{dataset.name}</span>
              <span className="count">{dataset.row_count}</span>
            </button>
          ))}
          {!datasets.length ? <p className="muted small">No datasets yet.</p> : null}
        </div>
        <div className="dataset-create">
          <input
            className="input"
            placeholder="New dataset name"
            value={newName}
            onChange={(event) => setNewName(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter') void createDataset();
            }}
          />
          <button className="btn ghost" onClick={createDataset}>Create</button>
        </div>
      </aside>

      <div className="dataset-main">
        <section className="panel">
          <div className="panel-head">
            <span>Automatic builder</span>
            <span className="muted small">notebooks · Comfy workflows · GitHub · YouTube · spider</span>
          </div>
          <label className="field">
            <span>Sources — one URL per line, or a whole site to crawl</span>
            <textarea
              className="textarea"
              rows={4}
              value={seeds}
              spellCheck={false}
              onChange={(event) => setSeeds(event.target.value)}
            />
          </label>

          <div className="controls">
            <div className="control">
              <span className="control-label">Seeds per prompt</span>
              <input
                className="input narrow"
                type="number"
                min={1}
                max={12}
                value={expandSeeds}
                onChange={(event) => setExpandSeeds(Math.max(1, Math.min(12, Number(event.target.value) || 1)))}
              />
            </div>
            <div className="control">
              <span className="control-label">Aspects</span>
              <div className="chips">
                {ASPECT_CHOICES.map((aspect) => (
                  <button key={aspect} className={`chip ${aspects.includes(aspect) ? 'active' : ''}`} onClick={() => toggleAspect(aspect)}>
                    {aspect}
                  </button>
                ))}
              </div>
            </div>
            <div className="control">
              <span className="control-label">Seconds</span>
              <div className="chips">
                {DURATION_CHOICES.map((duration) => (
                  <button
                    key={duration}
                    className={`chip ${durations.includes(duration) ? 'active' : ''}`}
                    onClick={() => toggleDuration(duration)}
                  >
                    {duration}s
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="spider">
            <label className="switch">
              <input type="checkbox" checked={crawlEnabled} onChange={(event) => setCrawlEnabled(event.target.checked)} />
              <span>Spider crawl</span>
            </label>
            <div className={`spider-controls ${crawlEnabled ? '' : 'off'}`}>
              <label>
                Depth
                <input
                  className="input narrow"
                  type="number"
                  min={0}
                  max={3}
                  value={depth}
                  onChange={(event) => setDepth(Math.max(0, Math.min(3, Number(event.target.value) || 0)))}
                />
              </label>
              <label>
                Pages
                <input
                  className="input narrow"
                  type="number"
                  min={1}
                  max={40}
                  value={maxPages}
                  onChange={(event) => setMaxPages(Math.max(1, Math.min(40, Number(event.target.value) || 1)))}
                />
              </label>
              <label className="check">
                <input type="checkbox" checked={sameHost} onChange={(event) => setSameHost(event.target.checked)} />
                Same host
              </label>
              <label className="check">
                <input type="checkbox" checked={respectRobots} onChange={(event) => setRespectRobots(event.target.checked)} />
                robots.txt
              </label>
              <label className="check">
                <input type="checkbox" checked={useSitemap} onChange={(event) => setUseSitemap(event.target.checked)} />
                Seed from sitemap
              </label>
            </div>
          </div>

          <div className="actions">
            <button className="btn primary" onClick={build} disabled={building}>
              {building ? 'Building…' : 'Build dataset'}
            </button>
            <button className="btn ghost" onClick={previewCrawl} disabled={crawling || !crawlEnabled}>
              {crawling ? 'Crawling…' : 'Preview crawl'}
            </button>
            <button className="btn ghost" onClick={expand} disabled={!rows.length}>
              Expand variants
            </button>
            <div className="spacer" />
            <a className="btn ghost" href={datasetId ? `/api/datasets/${datasetId}/export?format=jsonl` : '#'} aria-disabled={!rows.length}>
              Export JSONL
            </a>
            <a className="btn ghost" href={datasetId ? `/api/datasets/${datasetId}/export?format=manifest` : '#'} aria-disabled={!rows.length}>
              Export manifest
            </a>
            <button className="btn danger ghost" onClick={clearRows} disabled={!rows.length}>Clear</button>
          </div>

          {report ? (
            <div className="report">
              {report.sources.map((source, index) => (
                <div key={`${source.url}-${index}`} className="report-row">
                  <div className="report-main">
                    <span className={`kind ${source.kind}`}>{source.kind}</span>
                    <span className="report-title">{source.title}</span>
                    <span className="muted small">{source.detail}</span>
                    <span className="report-count">{source.rows} rows</span>
                  </div>
                  {source.warnings?.length ? <ul className="warn-list">{source.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul> : null}
                  {source.pages?.length ? (
                    <button className="btn tiny ghost" onClick={() => setOpenPages(openPages === index ? null : index)}>
                      {openPages === index ? 'Hide pages' : `Show ${source.pages.length} pages`}
                    </button>
                  ) : null}
                  {openPages === index && source.pages ? (
                    <table className="pages">
                      <thead>
                        <tr>
                          <th>d</th>
                          <th>kind</th>
                          <th>url</th>
                          <th>rows</th>
                        </tr>
                      </thead>
                      <tbody>
                        {source.pages.map((page) => (
                          <tr key={page.url} className={page.kind === 'error' || page.kind === 'blocked' ? 'bad' : ''}>
                            <td>{page.depth}</td>
                            <td>{page.kind}</td>
                            <td className="url" title={page.error ?? page.title}>{page.url}</td>
                            <td>{page.rows}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : null}
                </div>
              ))}
            </div>
          ) : null}

          {preview ? (
            <div className="preview">
              <div className="preview-head">
                <b>Spider preview</b>
                <span className="muted small">
                  {preview.stats.fetched} fetched · {preview.stats.blocked} robots-blocked · {preview.totalRows} rows · depth {preview.stats.maxDepthReached}
                </span>
              </div>
              <table className="pages">
                <thead>
                  <tr>
                    <th>d</th>
                    <th>status</th>
                    <th>kind</th>
                    <th>page</th>
                    <th>rows</th>
                    <th>links</th>
                  </tr>
                </thead>
                <tbody>
                  {preview.pages.map((page) => (
                    <tr key={page.url} className={page.error ? 'bad' : ''}>
                      <td>{page.depth}</td>
                      <td>{page.status || '—'}</td>
                      <td>{page.kind}</td>
                      <td className="url" title={page.error ?? page.title}>{page.url}</td>
                      <td>{page.rows}</td>
                      <td>{page.links}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {preview.warnings.length ? <ul className="warn-list">{preview.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul> : null}
            </div>
          ) : null}
        </section>

        <section className="panel grow">
          <div className="panel-head">
            <span>
              Rows <span className="muted small">{current ? current.name : 'no dataset'}</span>
            </span>
            <div className="head-tools">
              <input className="input" placeholder="Filter rows" value={filter} onChange={(event) => setFilter(event.target.value)} />
              <span className="muted small">{visible.length} / {rows.length}</span>
            </div>
          </div>
          <div className="table-wrap">
            <table className="rows">
              <thead>
                <tr>
                  <th>Prompt</th>
                  <th>Seed</th>
                  <th>Canvas</th>
                  <th>Len</th>
                  <th>Mode</th>
                  <th>Source</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {visible.map((row) => (
                  <tr key={row.id}>
                    <td className="prompt" title={row.prompt}>{row.prompt || <span className="muted">config only</span>}</td>
                    <td className="mono">{row.seed}</td>
                    <td className="mono">{row.aspect}</td>
                    <td className="mono">{row.duration}s</td>
                    <td><span className={`kind ${row.mode}`}>{row.mode}</span></td>
                    <td className="url" title={row.sourceUrl ?? ''}>{(row.sourceUrl ?? '').replace(/^https?:\/\//, '').slice(0, 46)}</td>
                    <td className="row-actions">
                      <button className="btn tiny ghost" onClick={() => onSendToCanvas(row)} title="Load into the canvas">→ Canvas</button>
                      <button className="btn tiny ghost" onClick={() => removeRow(row.id)}>✕</button>
                    </td>
                  </tr>
                ))}
                {!visible.length ? (
                  <tr>
                    <td colSpan={7} className="empty">
                      No rows yet. Build from the sources above — the builder reads notebook parameters, Comfy workflows and page text.
                    </td>
                  </tr>
                ) : null}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
}
