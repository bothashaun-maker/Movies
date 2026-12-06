export type Port = { name: string; type: string };
export type WidgetKind = 'text' | 'number' | 'select' | 'toggle' | 'seed' | 'media';

export type Widget = {
  name: string;
  label: string;
  kind: WidgetKind;
  options?: string[];
  min?: number;
  max?: number;
  step?: number;
};

export type NodeDef = {
  type: string;
  title: string;
  category: string;
  inputs: Port[];
  outputs: Port[];
  widgets: Widget[];
  blurb?: string;
};

export type GNode = {
  id: string;
  type: string;
  x: number;
  y: number;
  values: Record<string, string | number | boolean>;
};

export type GLink = { id: string; from: string; fromSlot: number; to: string; toSlot: number };

export type Graph = {
  nodes: GNode[];
  links: GLink[];
  defs?: Record<string, NodeDef>;
};

export type WorkflowNode = { class_type: string; inputs: Record<string, unknown> };
export type Workflow = Record<string, WorkflowNode>;

export type Row = {
  id: string;
  datasetId: string;
  prompt: string;
  seed: number | null;
  duration: number | null;
  aspect: string | null;
  megapixels: number | null;
  mode: string | null;
  family: string | null;
  preset: string | null;
  refImage: string | null;
  audio: string | null;
  params: Record<string, unknown>;
  tags: string[];
  sourceUrl: string | null;
  createdAt: string;
};

export type Dataset = { id: string; name: string; notes: string | null; created_at: string; row_count: number };

export type Job = {
  id: string;
  dataset_id: string | null;
  row_id: string | null;
  label: string;
  prompt_id: string | null;
  status: string;
  outputs: string;
  error: string | null;
  created_at: string;
  updated_at: string;
};

export type OutputFile = { filename: string; subfolder: string; type: string; kind: 'video' | 'image' | 'audio' };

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

export type BuildSource = {
  url: string;
  kind: string;
  title: string;
  detail: string;
  rows: number;
  warnings: string[];
  pages?: CrawlPage[];
};

export type GradioParam = { name: string; label: string; component: string; value: unknown };

export type GradioEndpoint = {
  apiName: string;
  params: GradioParam[];
  returns: { component: string; label: string }[];
  score: number;
};

export type GradioRun = {
  id: string;
  label: string;
  backend: string | null;
  endpoint: string | null;
  status: string;
  progress: string | null;
  outputs: string | null;
  error: string | null;
  created_at: string;
};

export type CrawlPreview = {
  ok: boolean;
  stats: { requested: number; fetched: number; skipped: number; blocked: number; maxDepthReached: number };
  warnings: string[];
  pages: CrawlPage[];
  rows: { prompt: string; sourceUrl: string }[];
  totalRows: number;
};
