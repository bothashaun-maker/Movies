import { useCallback, useEffect, useState } from 'react';
import { api } from '../lib/api';
import type { Job, OutputFile } from '../types';

type Props = {
  comfyUrl: string | null;
  onOpenCanvas: () => void;
};

const terminal = new Set(['done', 'error']);

export function RunsView({ comfyUrl, onOpenCanvas }: Props) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const data = await api.jobs.list();
      setJobs(data.jobs);
      setError(null);
      const active = data.jobs.filter((job) => !terminal.has(job.status));
      await Promise.all(
        active.map(async (job) => {
          try {
            await api.comfy.job(job.id);
          } catch {
            /* the job simply stays queued */
          }
        }),
      );
    } catch (cause) {
      setError((cause as Error).message);
    }
  }, []);

  useEffect(() => {
    void load();
    const timer = window.setInterval(() => void load(), 5000);
    return () => window.clearInterval(timer);
  }, [load]);

  const outputs = (job: Job): OutputFile[] => {
    try {
      return JSON.parse(job.outputs || '[]') as OutputFile[];
    } catch {
      return [];
    }
  };

  return (
    <div className="runs-view">
      <div className="runs-head">
        <div>
          <h2>Runs</h2>
          <p className="muted small">
            Queued against {comfyUrl ?? 'no tunnel yet'} · {jobs.length} job(s)
          </p>
        </div>
        <div className="group">
          <button className="btn ghost" onClick={() => void load()}>Refresh</button>
          <button className="btn primary" onClick={onOpenCanvas}>Open canvas</button>
        </div>
      </div>

      {!comfyUrl ? (
        <div className="hint warn">
          Start the H3 notebook (or LTX-2.5) and paste its <code>trycloudflare.com</code> link in Settings so the canvas can queue renders.
        </div>
      ) : null}
      {error ? <div className="hint err">{error}</div> : null}

      <div className="job-list">
        {jobs.map((job) => (
          <article key={job.id} className={`job ${job.status}`}>
            <header>
              <span className={`pill ${job.status}`}>{job.status}</span>
              <span className="job-label">{job.label}</span>
              <span className="mono small muted">{new Date(job.created_at).toLocaleTimeString()}</span>
            </header>
            {job.prompt_id ? <div className="mono small muted">prompt {job.prompt_id}</div> : null}
            {job.error ? <pre className="error-text">{job.error}</pre> : null}
            {outputs(job).length ? (
              <div className="outputs">
                {outputs(job).map((file) =>
                  file.kind === 'video' ? (
                    <video key={file.filename} controls src={api.comfy.viewUrl(file.filename, file.subfolder, file.type)} />
                  ) : file.kind === 'image' ? (
                    <img key={file.filename} alt={file.filename} src={api.comfy.viewUrl(file.filename, file.subfolder, file.type)} />
                  ) : (
                    <audio key={file.filename} controls src={api.comfy.viewUrl(file.filename, file.subfolder, file.type)} />
                  ),
                )}
              </div>
            ) : null}
          </article>
        ))}
        {!jobs.length ? (
          <div className="empty-state">
            <b>No renders queued yet.</b>
            <p className="muted small">Queue a prompt from the canvas; progress and MP4s appear here.</p>
          </div>
        ) : null}
      </div>
    </div>
  );
}
