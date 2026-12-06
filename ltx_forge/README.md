# LTX Forge

LTX-2.5 22B lip-sync avatars (image + audio → video) driven from a Comfy-style canvas, hosted on Cloudflare.

Built as a working example of the `notebooks/h3_complete` pattern in this repo: modular stages, pinned + checksummed
weights, a real workflow, a `cloudflared` tunnel, verified MP4 output.

```
ltx_forge/
  builder/   React 19 + Vite 7 front end and a Cloudflare Worker (plain fetch router + D1)
  runner/    ltx_avatar_kaggle.ipynb — Kaggle notebook: provision, engine, tunnel registration
```

Live: https://h3-forge-9vorb6.freebuff.site

## Ports (do not mix them up)

| Process | Port | Protocol |
| --- | --- | --- |
| LTX-2.5 notebook (Wan2GP + Gradio) | **7860** | Gradio `/info`, `/call`, `/upload`, `/file=` |
| h3_complete ComfyUI stack | 8188 | ComfyUI `/prompt`, `/history`, `/object_info`, `/view` |

The tunnel cell in the app's settings points `cloudflared` at `http://127.0.0.1:7860` and POSTs the resulting
trycloudflare URL to `/api/tunnel`, so no URL is copied by hand.

## Builder

```bash
cd builder
bun install
bun run typecheck
bun run build          # tsc + vite build -> dist/
bunx wrangler dev --port 8787 --local
```

Deploy target is a Cloudflare Worker with static assets and a D1 database (`DB`). `sites.manifest.json` describes the
upload (entrypoint `build/worker/index.js`, assets `./dist`, SPA fallback).

Routes:

- `GET /api/health`, `GET|PUT /api/settings` — backend URL + row/job counts
- `POST /api/tunnel` — notebook registers its trycloudflare URL
- `POST /api/comfy/test|validate|queue`, `GET /api/comfy/job|view` — ComfyUI proxy with a node-catalog validator
- `GET /api/gradio/info|runs`, `POST /api/gradio/run|upload`, `GET /api/gradio/run|file` — Gradio runner (LTX)
- `POST /api/datasets/:id/build|expand`, `GET /api/datasets/:id/export` — automatic dataset builder (JSONL + manifest)
- `POST /api/crawl` — recursive spider (robots.txt, depth ≤ 3, 40 pages, same host, sitemap seeding)

## Canvas workflow → Gradio mapping

The LTX tab of the canvas is the template `LTX-2.5 · lip-sync (tunnel)`:

`LoadImage` ─┐
`LoadAudio` ─┴→ `LTXAvatarLipSync` → `SaveVideo`

Because the notebook is a Gradio app, **Queue** does not post to ComfyUI. It opens a review dialog that shows, before
anything is sent:

- the discovered endpoint (`POST {origin}/call/{api_name}`, SSE at `GET {origin}/call/{api_name}/{event_id}`)
- a parameter table: Gradio parameter → canvas source → value sent, with notebook defaults marked
- upload controls for the reference image and audio clip (paths are written back into `LoadImage` / `LoadAudio`)

Mapping rules: image component → `LoadImage.image`; audio component → `LoadAudio.audio`; prompt/caption textbox →
`LTXAvatarLipSync.prompt`; seed / steps / fps / resolution / mode fields → the matching node widgets; every other
parameter keeps the notebook's own default. The sampler node's `class_type` is editable but only affects exported
workflow JSON — no Comfy class name is guessed at queue time.

## Dataset builder

Parses notebooks (`.ipynb`), settings modules (`.py`), Comfy API/UI workflows (`.json`), YouTube descriptions and
GitHub directories into generation rows, then expands seeds/aspects/durations and dedupes. Export is JSONL plus a
manifest. A spider can crawl a docs site first (robots.txt, depth and page caps, sitemap seeding).

## Runner

`runner/ltx_avatar_kaggle.ipynb` on Kaggle (2× T4):

1. Settings — `LTX25_MODE=a2v`, model dir `/kaggle/tmp/ltx25_models`, 384p / 480p / 704p, 4 or 8 steps.
2. Provisioning — Wan2GP pinned `f02a38275fa43057ea75814e8ef4368e5530dcf2`, `gradio==5.29.0`, ~40 GB of int8 weights.
3. Engine — Wan2GP Gradio app on `:7860`.
4. Tunnel — pinned `cloudflared` 2026.10.3 (sha256 `053b80b0a23031a038fdbf3c073f59f82b8f1f152aa67971d7383ffafc0dbab0`) on
   `:7860`, registers the trycloudflare URL at `/api/tunnel`.

Renders were not executed in CI — the notebook needs a live Kaggle T4 session.

## Notebooks

All LTX notebooks used by this stack. Upload any of them to Kaggle → *File → Import notebook*.

| Notebook | What it does |
| --- | --- |
| `runner/ltx_avatar_kaggle.ipynb` | **This project's runner** — LTX-2.5 22B lip-sync avatar, Gradio engine on `:7860`, registers its URL at `POST /api/tunnel` for the canvas. |
| `notebooks/ltx-2-5-22b-distilled-lip-sync-avatar-audio.ipynb` | Upstream AIQuest LTX-2.5 22B distilled lip-sync avatar + audio (engine this runner is based on). |
| `notebooks/ltx-2-5-22b-distilled-video-generator.ipynb` | Upstream AIQuest LTX-2.5 22B distilled video generator. |
| `notebooks/ltx-2-3-a2v-q4-kaggle.ipynb` | LTX-2.3 A2V Q4 (audio-to-video, older engine). |
| `notebooks/ltx-2-3-22b-kaggle-p100-by-aiquest.ipynb` | LTX-2.3 22B, P100 profile. |
| `notebooks/ltx-2-3-22b-distilled-1-1-q4-t2v-kaggle.ipynb` | LTX-2.3 Q4 distilled text-to-video. |
| `notebooks/ltx-2-3-22b-msr-ref-distilled-1-1-kaggle.ipynb` | LTX-2.3 MSR-REF distilled. |

The `notebooks/` files are copied verbatim from [`TeamAIQ/Colab-notebooks`](https://github.com/TeamAIQ/Colab-notebooks) (`kaggle_notebooks/`); upstream credit to AIQuest.
