// D1 schema + small helpers. The schema is created in controlled server-side code on first use.
let ready: Promise<void> | null = null;

const STATEMENTS = [
  `CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)`,
  `CREATE TABLE IF NOT EXISTS datasets (
     id TEXT PRIMARY KEY, name TEXT NOT NULL, notes TEXT, workflow TEXT, created_at TEXT NOT NULL)`,
  `CREATE TABLE IF NOT EXISTS rows (
     id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, prompt TEXT NOT NULL DEFAULT '',
     seed INTEGER, duration REAL, aspect TEXT, megapixels REAL,
     mode TEXT, family TEXT, preset TEXT, ref_image TEXT, audio TEXT,
     params TEXT, tags TEXT, source_url TEXT, created_at TEXT NOT NULL)`,
  `CREATE INDEX IF NOT EXISTS rows_by_dataset ON rows (dataset_id, created_at)`,
  `CREATE TABLE IF NOT EXISTS jobs (
     id TEXT PRIMARY KEY, dataset_id TEXT, row_id TEXT, label TEXT, prompt_id TEXT,
     status TEXT NOT NULL, workflow TEXT, outputs TEXT, error TEXT,
     created_at TEXT NOT NULL, updated_at TEXT NOT NULL)`,
  `CREATE INDEX IF NOT EXISTS jobs_by_created ON jobs (created_at DESC)`,
  `CREATE TABLE IF NOT EXISTS sources (
     id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, url TEXT NOT NULL, kind TEXT, title TEXT,
     detail TEXT, row_count INTEGER, created_at TEXT NOT NULL)`,
  `CREATE TABLE IF NOT EXISTS gradio_runs (
     id TEXT PRIMARY KEY, label TEXT, backend TEXT, endpoint TEXT, args TEXT, event_id TEXT,
     status TEXT NOT NULL, progress TEXT, outputs TEXT, error TEXT,
     created_at TEXT NOT NULL, updated_at TEXT NOT NULL)`,
];

export function ensureSchema(db: D1Database): Promise<void> {
  if (!ready) {
    ready = db
      .batch(STATEMENTS.map((sql) => db.prepare(sql)))
      .then(() => undefined)
      .catch((error) => {
        ready = null;
        throw error;
      });
  }
  return ready;
}

export const now = () => new Date().toISOString();
export const id = (prefix: string) =>
  `${prefix}_${crypto.randomUUID().replace(/-/g, '').slice(0, 18)}`;

export async function getSetting(db: D1Database, key: string): Promise<string | null> {
  const row = await db.prepare('SELECT value FROM settings WHERE key = ?').bind(key).first<{ value: string }>();
  return row?.value ?? null;
}

export async function setSetting(db: D1Database, key: string, value: string): Promise<void> {
  await db
    .prepare('INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value')
    .bind(key, value)
    .run();
}
