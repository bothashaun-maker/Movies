# LTX Forge

LTX-2.5 22B **lip-sync avatars**: one reference image + one audio clip -> a talking / singing video, driven from a
Comfy-style canvas, with a `cloudflared` tunnel. Built on the `notebooks/h3_complete` pattern: modular stages, pinned
engine, checksummed binaries, pre-packed weights, live MP4 output.

```
ltx_forge/
  builder/  LTX25_LipSync_Build_Kaggle_Dataset.ipynb   packs the ~41 GB lip-sync weights -> private Kaggle dataset
  runner/   LTX25_LipSync_Runner_Kaggle.ipynb           Wan2GP engine on :7860 behind cloudflared, 2x T4
  app/      web canvas: React 19 + Vite 7 front end, Cloudflare Worker (fetch router + D1)
```

Live canvas: https://h3-forge-9vorb6.freebuff.site

## 1. Builder — pack the weights once

`builder/LTX25_LipSync_Build_Kaggle_Dataset.ipynb` · Accelerator **None**, Internet **ON**.

1. Cell 1 pulls, in parallel, everything the lip-sync engine loads from ungated public repos into
   `/kaggle/temp/ltx25-lipsync-assets` and writes `assets.json`:

   | Stage | File | GB |
   | --- | --- | --- |
   | DiT | `ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors` | 19.48 |
   | Text encoder | `gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors` + tokenizer | 12.92 |
   | Projection | `ltx-2.5-22b_text_embedding_projection_bf16` | 2.31 |
   | Connectors | video / audio `embeddings_connector_int8_convrot` | 2.03 |
   | VAEs + vocoder | `video_vae_bf16`, `audio_vae_bf16`, `vocoder_bf16` | 1.82 |
   | Upscaler | `ltx-2.5-spatial-upscaler-x2-1.0_bf16` (loader requirement) | 1.00 |
   | Tunnel | `cloudflared` 2026.10.3, sha256 `053b80b0…dab0` | — |

   Source: `DeepBeepMeep/LTX-2`. Nothing passes through your PC, no HF token needed.
2. Cell 2 publishes it **privately** with `kagglehub.dataset_upload` as `<KAGGLE_USERNAME>/ltx25-lipsync-assets`.
   Above `SHARD_GB` (19 GB) it splits into `-part2`, `-part3` … with hardlinks and uploads one dataset per shard;
   attach **all** of them in the runner. Re-running uploads a new version.

Publishing auth: Add-ons > Secrets > `KAGGLE_USERNAME` + `KAGGLE_KEY`, attached to the notebook.

## 2. Runner — engine + tunnel

`runner/LTX25_LipSync_Runner_Kaggle.ipynb` · Accelerator **GPU T4 x2**, Internet **ON**.

1. **Add Input > Your Datasets >** `ltx25-lipsync-assets` (plus any `-partN`).
2. **Step 1** settings: `LTX25_MODE=a2v`, seed, duration, prompt, optional reference image / audio paths.
3. **Step 2** provision: Wan2GP pinned `f02a38275fa43057ea75814e8ef4368e5530dcf2`, `comfy-kitchen==0.2.35`,
   `optimum-quanto==0.2.7`, `gradio==5.29.0`. Weights already in `/kaggle/input` are **symlinked** into
   `/kaggle/tmp/ltx25_models`; only missing files are downloaded.
4. **Step 3** launch: loads the model once, serves the Gradio UI on `:7860`. Both T4s compute every step together
   (tensor parallel, INT8 ConvRot GEMMs), Gemma-4 pinned in RAM.
5. **Step 4** tunnel: `cloudflared` on `:7860` (sha256 verified), prints the `*.trycloudflare.com` link and POSTs it to
   `POST /api/tunnel` so the canvas can queue without a copied URL.
6. Last cell: zips `/kaggle/working/outputs` into `clips.zip` for the Output panel.

T4 guidance: 384-480p, up to ~10 s, 8 steps is the sweet spot; extra lip-sync guidance above 1 pulls harder on the
mouth at ~2x time per step.

## 3. Canvas app

```bash
cd app
bun install && bun run typecheck && bun run build
bunx wrangler dev --port 8787 --local
```

Cloudflare Worker + static assets + D1 (`DB`); `sites.manifest.json` points at `build/worker/index.js` and `dist/`.

Routes:

- `GET /api/health`, `GET|PUT /api/settings` — tunnel URL + row/job counts
- `POST /api/tunnel` — runner registers its trycloudflare URL
- `POST /api/gradio/info|run|upload`, `GET /api/gradio/run|file|runs` — Gradio proxy (`/info`, `/call`, SSE poll)
- `POST /api/comfy/test|validate|queue`, `GET /api/comfy/job|view` — ComfyUI proxy + node-catalog validator
- `POST /api/datasets/:id/build|expand`, `GET /api/datasets/:id/export` — dataset builder (JSONL + manifest)
- `POST /api/crawl` — recursive spider (robots.txt, depth <= 3, 40 pages, sitemap seeding)

The canvas `LTX-2.5 · lip-sync (tunnel)` template is `LoadImage` + `LoadAudio` -> `LTXAvatarLipSync` -> `SaveVideo`.
Queue opens a review dialog first: discovered `POST /call/{api}` + SSE endpoint, the parameter mapping table
(Gradio param -> canvas source -> value), and uploads for the image and audio.

### Ports — do not mix them up

| Process | Port | Protocol |
| --- | --- | --- |
| LTX-2.5 lip-sync runner (this repo) | **7860** | Gradio `/info`, `/call`, `/upload`, `/file=` |
| h3_complete ComfyUI stack | 8188 | ComfyUI `/prompt`, `/history`, `/object_info`, `/view` |

## Status

The builder and runner have not been executed against a live Kaggle session here: no T4 run, no dataset published,
no render produced. Everything above is the pinned configuration plus the checksum-verified binaries, reviewed but
unrun.
