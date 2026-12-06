// Recursive spider for the automatic dataset builder: BFS over links, robots.txt aware,
// depth/page capped, same-host by default, sitemap seeded. Never leaves the allowlist.
import { parseNotebook, parsePythonSource, parseWorkflow, rowsFromHtml, type RowDraft } from './ingest';

export type CrawlOptions = {
  depth: number;
  maxPages: number;
  sameHost: boolean;
  respectRobots: boolean;
  useSitemap: boolean;
};

export type CrawlPage = {
  url: string;
  depth: number;
  status: number;
  kind: string;
  title: string;
  rows: number;
  links: number;
  error?: string;
};

export type CrawlReport = {
  pages: CrawlPage[];
  rows: RowDraft[];
  stats: { requested: number; fetched: number; skipped: number; blocked: number; maxDepthReached: number };
  warnings: string[];
};

const UA = 'H3Forge-Spider/1.0 (+dataset builder; robots.txt respected)';
const SKIP_EXT =
  /\.(png|jpe?g|gif|svg|webp|ico|bmp|css|js|mjs|map|woff2?|ttf|eot|zip|gz|tgz|bz2|7z|rar|mp4|webm|mov|avi|mp3|wav|flac|ogg|pdf|exe|dmg|iso|whl|safetensors|ckpt|bin|pt|onnx)$/i;
const SKIP_PATH = /^\/(login|signin|signup|logout|cart|checkout|account|admin|wp-admin|search|tags?|category|feed|rss|print)(\/|$)/i;
const PRIORITY = /(notebook|colab|kaggle|dataset|workflow|comfy|prompt|pipeline|avatar|lipsync|lip-sync|tutorial|example|guide|docs?)/i;
const TRACKING = ['utm_source', 'utm_medium', 'utm_campaign', 'utm_term', 'utm_content', 'fbclid', 'gclid', 'ref', 'src'];

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

const seedFor = (value: string) => {
  let h = 2166136261;
  for (let i = 0; i < value.length; i++) h = Math.imul(h ^ value.charCodeAt(i), 16777619);
  return (h >>> 0) % 1_000_000;
};

function normalize(input: string | URL): URL | null {
  try {
    const url = input instanceof URL ? new URL(input.href) : new URL(input);
    if (!/^https?:$/.test(url.protocol)) return null;
    url.hash = '';
    for (const key of TRACKING) url.searchParams.delete(key);
    return url;
  } catch {
    return null;
  }
}

const robotsCache = new Map<string, string[]>();

async function disallowRules(origin: string): Promise<string[]> {
  const cached = robotsCache.get(origin);
  if (cached) return cached;
  const rules: string[] = [];
  try {
    const response = await fetch(new URL('/robots.txt', origin), {
      headers: { 'User-Agent': UA },
      signal: AbortSignal.timeout(6000),
    });
    if (response.ok) {
      const text = await response.text();
      let applies = false;
      for (const rawLine of text.split(/\r?\n/)) {
        const line = rawLine.replace(/#.*$/, '').trim();
        if (/^user-agent:/i.test(line)) applies = line.split(':')[1].trim() === '*';
        else if (applies && /^disallow:/i.test(line)) {
          const path = line.split(':').slice(1).join(':').trim();
          if (path) rules.push(path);
        }
      }
    }
  } catch {
    /* no robots.txt is a permissive crawl */
  }
  robotsCache.set(origin, rules);
  return rules;
}

const robotsAllows = (rules: string[], url: URL) => !rules.some((rule) => rule !== '/' && url.pathname.startsWith(rule.replace(/\*$/, '')));

function linksFrom(html: string, base: URL): URL[] {
  const found: URL[] = [];
  const anchor = /<a\b[^>]*href\s*=\s*("([^"]*)"|'([^']*)')/gi;
  for (const match of html.matchAll(anchor)) {
    const href = (match[2] ?? match[3] ?? '').trim();
    if (!href || /^(mailto:|tel:|javascript:|data:|#)/i.test(href)) continue;
    const url = normalize(new URL(href, base));
    if (!url) continue;
    if (SKIP_EXT.test(url.pathname) || SKIP_PATH.test(url.pathname)) continue;
    found.push(url);
  }
  return found;
}

async function sitemapLinks(origin: string, limit: number): Promise<URL[]> {
  const urls: URL[] = [];
  try {
    const response = await fetch(new URL('/sitemap.xml', origin), {
      headers: { 'User-Agent': UA },
      signal: AbortSignal.timeout(6000),
    });
    if (!response.ok) return urls;
    const xml = await response.text();
    for (const match of xml.matchAll(/<loc>\s*([^<\s]+)\s*<\/loc>/gi)) {
      const url = normalize(match[1]);
      if (!url) continue;
      if (/sitemap/i.test(url.pathname)) continue;
      urls.push(url);
      if (urls.length >= limit) break;
    }
  } catch {
    /* sitemap is optional */
  }
  return urls;
}

function scoreHref(url: URL): number {
  let score = 0;
  if (PRIORITY.test(url.pathname)) score += 3;
  if (/\.(ipynb|json)$/i.test(url.pathname)) score += 5;
  if (url.pathname.split('/').filter(Boolean).length <= 3) score += 1;
  if (url.search) score -= 1;
  return score;
}

/** Fetch one page and turn it into dataset row drafts. */
async function fetchPage(url: URL): Promise<{ page: CrawlPage; rows: RowDraft[]; links: URL[] }> {
  const base: CrawlPage = { url: url.href, depth: 0, status: 0, kind: 'page', title: '', rows: 0, links: 0 };
  const response = await fetch(url, { headers: { 'User-Agent': UA, Accept: 'text/html,application/json,*/*' }, signal: AbortSignal.timeout(15000) });
  base.status = response.status;
  if (!response.ok) return { page: { ...base, error: `HTTP ${response.status}` }, rows: [], links: [] };

  const type = response.headers.get('content-type') ?? '';
  const isJson = /json/i.test(type) || /\.json$/i.test(url.pathname);
  const isPython = /\.py$/i.test(url.pathname);
  const isHtml = /html/i.test(type) || (!type && !isJson && !isPython);
  if (!isJson && !isHtml && !isPython) return { page: { ...base, kind: 'asset', error: 'not text' }, rows: [], links: [] };

  const body = await response.text();
  if (body.length > 4_000_000) return { page: { ...base, kind: 'huge', error: 'over 4 MB' }, rows: [], links: [] };

  if (/\.ipynb$/i.test(url.pathname) || body.trimStart().startsWith('{"cells"')) {
    const parsed = parseNotebook(body, url.href);
    return { page: { ...base, kind: 'notebook', title: parsed.title, rows: parsed.rows.length }, rows: parsed.rows, links: [] };
  }
  if (isPython) {
    const parsed = parsePythonSource(body, url.href);
    return { page: { ...base, kind: 'python', title: parsed.title, rows: parsed.rows.length }, rows: parsed.rows, links: [] };
  }
  if (isJson) {
    try {
      const parsed = parseWorkflow(body, url.href);
      return { page: { ...base, kind: 'workflow', title: parsed.title, rows: parsed.rows.length }, rows: parsed.rows, links: [] };
    } catch {
      return { page: { ...base, kind: 'json' }, rows: [], links: [] };
    }
  }

  const html = body;
  const { title, paragraphs } = rowsFromHtml(html, url);
  const rows = paragraphs.slice(0, 3).map((prompt) => ({
    prompt,
    seed: seedFor(prompt + url.href),
    duration: 5,
    aspect: '2:3',
    megapixels: 0.4,
    mode: 'text' as const,
    family: 'ref2va',
    preset: 'turbo4',
    refImage: '',
    audio: '',
    tags: ['crawl', url.hostname],
    sourceUrl: url.href,
    params: { title, depth: base.depth },
  }));
  const links = linksFrom(html, url);
  return { page: { ...base, kind: 'page', title, rows: rows.length, links: links.length }, rows, links };
}

export async function crawlSite(seeds: string[], options: CrawlOptions): Promise<CrawlReport> {
  const maxPages = clamp(Math.round(options.maxPages || 12), 1, 40);
  const maxDepth = clamp(Math.round(options.depth ?? 1), 0, 3);
  const warnings: string[] = [];
  const pages: CrawlPage[] = [];
  const rows: RowDraft[] = [];
  const seen = new Set<string>();
  const queue: { url: URL; depth: number }[] = [];
  const hosts = new Set<string>();

  for (const seed of seeds.slice(0, 5)) {
    const url = normalize(seed);
    if (!url) {
      warnings.push(`Skipped unsupported seed: ${seed}`);
      continue;
    }
    hosts.add(url.hostname.toLowerCase());
    if (!seen.has(url.href)) {
      seen.add(url.href);
      queue.push({ url, depth: 0 });
    }
    if (options.useSitemap && maxDepth > 0) {
      for (const extra of await sitemapLinks(url.origin, Math.min(10, maxPages))) {
        if (!seen.has(extra.href)) {
          seen.add(extra.href);
          queue.push({ url: extra, depth: 1 });
        }
      }
    }
  }

  if (!queue.length) throw new Error('No valid http(s) seeds to crawl');

  const perHost = new Map<string, string[]>();
  let blocked = 0;
  let skipped = 0;
  let requested = 0;
  let deepest = 0;

  const allow = (url: URL) => {
    if (options.sameHost && !hosts.has(url.hostname.toLowerCase())) return false;
    if (SKIP_EXT.test(url.pathname) || SKIP_PATH.test(url.pathname)) return false;
    return true;
  };

  while (queue.length && pages.length < maxPages) {
    // Depth-first ordering on priority so relevant pages land before generic ones.
    queue.sort((a, b) => (a.depth - b.depth) || (scoreHref(b.url) - scoreHref(a.url)));
    const batch = queue.splice(0, Math.min(3, maxPages - pages.length));

    const results = await Promise.all(
      batch.map(async ({ url, depth }) => {
        requested += 1;
        if (options.respectRobots) {
          const rules = perHost.get(url.origin) ?? (await disallowRules(url.origin));
          perHost.set(url.origin, rules);
          if (!robotsAllows(rules, url)) return { url, depth, blocked: true } as const;
        }
        try {
          const result = await fetchPage(url);
          return { url, depth, ...result } as const;
        } catch (error) {
          return { url, depth, error: error instanceof Error ? error.message : String(error) } as const;
        }
      }),
    );

    for (const result of results) {
      if ('blocked' in result) {
        blocked += 1;
        pages.push({ url: result.url.href, depth: result.depth, status: 0, kind: 'blocked', title: 'Blocked by robots.txt', rows: 0, links: 0 });
        continue;
      }
      if ('error' in result) {
        skipped += 1;
        pages.push({ url: result.url.href, depth: result.depth, status: 0, kind: 'error', title: '', rows: 0, links: 0, error: result.error });
        continue;
      }
      const { page, rows: pageRows, links } = result;
      pages.push({ ...page, depth: result.depth });
      rows.push(...pageRows.map((row) => ({ ...row, params: { ...row.params, depth: result.depth } })));
      deepest = Math.max(deepest, result.depth);

      if (result.depth >= maxDepth) continue;
      const candidates = links
        .filter(allow)
        .filter((url) => !seen.has(url.href))
        .sort((a, b) => scoreHref(b) - scoreHref(a))
        .slice(0, Math.max(0, maxPages * 2 - seen.size));
      for (const url of candidates) {
        if (seen.size >= maxPages * 6) break;
        seen.add(url.href);
        queue.push({ url, depth: result.depth + 1 });
      }
    }
  }

  if (pages.length >= maxPages) warnings.push(`Stopped at the ${maxPages}-page cap.`);
  if (blocked) warnings.push(`${blocked} page(s) skipped by robots.txt.`);
  const failed = pages.filter((page) => page.kind === 'error').length;
  if (failed) warnings.push(`${failed} page(s) failed to load.`);
  if (!rows.length) warnings.push('Crawl finished without prompt-like text.');

  return {
    pages,
    rows,
    stats: { requested, fetched: pages.length, skipped, blocked, maxDepthReached: deepest },
    warnings: warnings.slice(0, 12),
  };
}

export const CRAWL_LIMITS = { maxPages: 40, maxDepth: 3, maxSeeds: 5 };
