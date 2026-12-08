import type { NodeDef } from '../types';

export const CATEGORY_COLORS: Record<string, string> = {
  Loaders: '#6d8cff',
  Conditioning: '#b06dff',
  Sampling: '#f0a35e',
  Decode: '#4fd1a5',
  Output: '#ff6d9d',
  Audio: '#68d3ff',
  LTX: '#ff9f5a',
};

const VIDEO_VAES = [
  'minimax_h3_video_vae_fp16.safetensors',
  'minimax_h3_video_vae_int8_convrot.safetensors',
];
const AUDIO_VAE = 'minimax_h3_audio_vae_fp32.safetensors';
const TURBO_LORAS = [
  'minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors',
  'minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors',
  'minimax_h3_taomate_fl2va_3step_ema_comfyui.safetensors',
];

const list: NodeDef[] = [
  {
    type: 'UNETLoaderH3TensorParallel',
    title: 'H3 diffusion · TP T4 ×2',
    category: 'Loaders',
    inputs: [],
    outputs: [{ name: 'MODEL', type: 'MODEL' }],
    widgets: [
      {
        name: 'unet_name',
        label: 'Diffusion model',
        kind: 'select',
        options: [
          'minimax_h3_ref2va_pruned_int8_convrot.safetensors',
          'minimax_h3_fl2va_pruned_int8_convrot.safetensors',
        ],
      },
    ],
    blurb: '22B distilled checkpoint in INT8 ConvRot, split across both T4s.',
  },
  {
    type: 'CLIPLoaderMultiGPU',
    title: 'Qwen3-VL 32B encoder',
    category: 'Loaders',
    inputs: [],
    outputs: [{ name: 'CLIP', type: 'CLIP' }],
    widgets: [
      { name: 'clip_name', label: 'Text encoder', kind: 'select', options: ['qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'] },
      { name: 'type', label: 'Type', kind: 'select', options: ['minimax'] },
      { name: 'device', label: 'Device', kind: 'select', options: ['cuda:1', 'cuda:0'] },
    ],
  },
  {
    type: 'VAELoaderMultiGPU',
    title: 'VAE loader',
    category: 'Loaders',
    inputs: [],
    outputs: [{ name: 'VAE', type: 'VAE' }],
    widgets: [
      { name: 'vae_name', label: 'VAE', kind: 'select', options: [...VIDEO_VAES, AUDIO_VAE] },
      { name: 'device', label: 'Device', kind: 'select', options: ['cuda:0', 'cuda:1'] },
    ],
  },
  {
    type: 'LoraLoaderModelOnly',
    title: 'Turbo LoRA · 4 steps',
    category: 'Loaders',
    inputs: [{ name: 'model', type: 'MODEL' }],
    outputs: [{ name: 'MODEL', type: 'MODEL' }],
    widgets: [
      { name: 'lora_name', label: 'LoRA', kind: 'select', options: TURBO_LORAS },
      { name: 'strength_model', label: 'Strength', kind: 'number', step: 0.05, min: 0, max: 4 },
    ],
  },
  {
    type: 'MiniMaxH3SigmaShift',
    title: 'Sigma shift',
    category: 'Sampling',
    inputs: [{ name: 'model', type: 'MODEL' }],
    outputs: [{ name: 'MODEL', type: 'MODEL' }],
    widgets: [
      { name: 'shift_video', label: 'Video shift', kind: 'number', step: 0.5, min: 0, max: 20 },
      { name: 'shift_audio', label: 'Audio shift', kind: 'number', step: 0.5, min: 0, max: 20 },
    ],
  },
  {
    type: 'MiniMaxH3ImageToVideo',
    title: 'Prompt / canvas / frames',
    category: 'Conditioning',
    inputs: [
      { name: 'clip', type: 'CLIP' },
      { name: 'vae', type: 'VAE' },
      { name: 'first_frame', type: 'IMAGE' },
    ],
    outputs: [
      { name: 'conditioning', type: 'CONDITIONING' },
      { name: 'latent', type: 'LATENT' },
    ],
    widgets: [
      { name: 'prompt', label: 'Prompt', kind: 'text' },
      { name: 'width', label: 'Width', kind: 'number', step: 32, min: 32, max: 1920 },
      { name: 'height', label: 'Height', kind: 'number', step: 32, min: 32, max: 1920 },
      { name: 'length', label: 'Frames', kind: 'number', step: 17, min: 5, max: 360 },
    ],
    blurb: 'Joint video+audio conditioning. Frames snap to the H3 17n+5 grid at 24 fps.',
  },
  {
    type: 'MiniMaxH3DistilledImageToVideo',
    title: 'Distilled cond. + bridge',
    category: 'Conditioning',
    inputs: [
      { name: 'clip', type: 'CLIP' },
      { name: 'vae', type: 'VAE' },
      { name: 'first_frame', type: 'IMAGE' },
    ],
    outputs: [
      { name: 'conditioning', type: 'CONDITIONING' },
      { name: 'latent', type: 'LATENT' },
    ],
    widgets: [
      { name: 'prompt', label: 'Prompt', kind: 'text' },
      { name: 'distilled_adapter', label: 'Bridge', kind: 'select', options: ['MiniMaxH3_SemanticBridge_v1.safetensors'] },
      { name: 'alpha', label: 'Alpha', kind: 'number', step: 0.01, min: 0, max: 1 },
      { name: 'magnitude_match', label: 'Match', kind: 'select', options: ['per_token', 'none'] },
      { name: 'width', label: 'Width', kind: 'number', step: 32, min: 32, max: 1920 },
      { name: 'height', label: 'Height', kind: 'number', step: 32, min: 32, max: 1920 },
      { name: 'length', label: 'Frames', kind: 'number', step: 17, min: 5, max: 360 },
    ],
  },
  {
    type: 'LoadImage',
    title: 'Load image',
    category: 'Conditioning',
    inputs: [],
    outputs: [
      { name: 'IMAGE', type: 'IMAGE' },
      { name: 'MASK', type: 'MASK' },
    ],
    widgets: [{ name: 'image', label: 'Image in ComfyUI/input', kind: 'media' }],
    blurb: 'Reference frame for lip-sync avatars — upload it to the same ComfyUI instance.',
  },
  {
    type: 'LoadAudio',
    title: 'Load audio',
    category: 'Audio',
    inputs: [],
    outputs: [{ name: 'AUDIO', type: 'AUDIO' }],
    widgets: [{ name: 'audio', label: 'Audio in ComfyUI/input', kind: 'media' }],
  },
  {
    type: 'RandomNoise',
    title: 'Random noise',
    category: 'Sampling',
    inputs: [],
    outputs: [{ name: 'NOISE', type: 'NOISE' }],
    widgets: [{ name: 'noise_seed', label: 'Seed', kind: 'seed' }],
  },
  {
    type: 'BasicGuider',
    title: 'Guider',
    category: 'Sampling',
    inputs: [
      { name: 'model', type: 'MODEL' },
      { name: 'conditioning', type: 'CONDITIONING' },
    ],
    outputs: [{ name: 'GUIDER', type: 'GUIDER' }],
    widgets: [],
  },
  {
    type: 'KSamplerSelect',
    title: 'Sampler',
    category: 'Sampling',
    inputs: [],
    outputs: [{ name: 'SAMPLER', type: 'SAMPLER' }],
    widgets: [{ name: 'sampler_name', label: 'Sampler', kind: 'select', options: ['er_sde', 'res_multistep', 'euler', 'dpmpp_2m'] }],
  },
  {
    type: 'BasicScheduler',
    title: 'Scheduler',
    category: 'Sampling',
    inputs: [{ name: 'model', type: 'MODEL' }],
    outputs: [{ name: 'SIGMAS', type: 'SIGMAS' }],
    widgets: [
      { name: 'scheduler', label: 'Scheduler', kind: 'select', options: ['sgm_uniform', 'simple', 'normal', 'karras'] },
      { name: 'steps', label: 'Steps', kind: 'number', step: 1, min: 1, max: 60 },
      { name: 'denoise', label: 'Denoise', kind: 'number', step: 0.05, min: 0, max: 1 },
    ],
  },
  {
    type: 'ManualSigmas',
    title: 'Manual sigmas',
    category: 'Sampling',
    inputs: [],
    outputs: [{ name: 'SIGMAS', type: 'SIGMAS' }],
    widgets: [{ name: 'sigmas', label: 'Sigma list', kind: 'text' }],
  },
  {
    type: 'SamplerCustomAdvanced',
    title: 'Sampler custom (advanced)',
    category: 'Sampling',
    inputs: [
      { name: 'noise', type: 'NOISE' },
      { name: 'guider', type: 'GUIDER' },
      { name: 'sampler', type: 'SAMPLER' },
      { name: 'sigmas', type: 'SIGMAS' },
      { name: 'latent_image', type: 'LATENT' },
    ],
    outputs: [
      { name: 'output', type: 'LATENT' },
      { name: 'denoised_output', type: 'LATENT' },
    ],
    widgets: [],
  },
  {
    type: 'VAEDecode',
    title: 'Video decode',
    category: 'Decode',
    inputs: [
      { name: 'samples', type: 'LATENT' },
      { name: 'vae', type: 'VAE' },
    ],
    outputs: [{ name: 'IMAGE', type: 'IMAGE' }],
    widgets: [],
  },
  {
    type: 'VAEDecodeAudio',
    title: 'Audio decode',
    category: 'Decode',
    inputs: [
      { name: 'samples', type: 'LATENT' },
      { name: 'vae', type: 'VAE' },
    ],
    outputs: [{ name: 'AUDIO', type: 'AUDIO' }],
    widgets: [],
  },
  {
    type: 'CreateVideo',
    title: 'Mux video',
    category: 'Output',
    inputs: [
      { name: 'images', type: 'IMAGE' },
      { name: 'audio', type: 'AUDIO' },
    ],
    outputs: [{ name: 'VIDEO', type: 'VIDEO' }],
    widgets: [
      { name: 'fps', label: 'FPS', kind: 'number', step: 1, min: 1, max: 60 },
      { name: 'bit_depth', label: 'Bit depth', kind: 'number', step: 1, min: 8, max: 10 },
    ],
  },
  {
    type: 'H3IsolatedSaveVideo',
    title: 'Save MP4 · isolated',
    category: 'Output',
    inputs: [{ name: 'video', type: 'VIDEO' }],
    outputs: [],
    widgets: [{ name: 'filename_prefix', label: 'Prefix', kind: 'text' }],
    blurb: 'Saves after sampling and decoding run in separate processes, freeing VRAM.',
  },
  {
    type: 'SaveVideo',
    title: 'Save video',
    category: 'Output',
    inputs: [{ name: 'video', type: 'VIDEO' }],
    outputs: [],
    widgets: [
      { name: 'filename_prefix', label: 'Prefix', kind: 'text' },
      { name: 'format', label: 'Format', kind: 'select', options: ['mp4', 'webm'] },
      { name: 'format.codec', label: 'Codec', kind: 'select', options: ['h264', 'vp9'] },
    ],
  },
  {
    type: 'H3CheckpointBeforeDecode',
    title: 'Save latents (checkpoint)',
    category: 'Decode',
    inputs: [{ name: 'samples', type: 'LATENT' }],
    outputs: [],
    widgets: [{ name: 'checkpoint_id', label: 'Checkpoint ID', kind: 'text' }],
  },
  {
    type: 'H3LoadDecodeCheckpoint',
    title: 'Load latents (checkpoint)',
    category: 'Decode',
    inputs: [],
    outputs: [{ name: 'samples', type: 'LATENT' }],
    widgets: [{ name: 'checkpoint_id', label: 'Checkpoint ID', kind: 'text' }],
  },
  {
    type: 'LTXAvatarLipSync',
    title: 'LTX-2.5 lip-sync sampler',
    category: 'LTX',
    inputs: [
      { name: 'image', type: 'IMAGE' },
      { name: 'audio', type: 'AUDIO' },
    ],
    outputs: [{ name: 'VIDEO', type: 'VIDEO' }],
    widgets: [
      { name: 'prompt', label: 'Prompt', kind: 'text' },
      { name: 'mode', label: 'Mode', kind: 'select', options: ['a2v', 'i2v', 'av2v'] },
      { name: 'resolution', label: 'Resolution', kind: 'select', options: ['704p', '480p', '384p'] },
      { name: 'steps', label: 'Steps', kind: 'number', step: 1, min: 1, max: 16 },
      { name: 'fps', label: 'FPS', kind: 'number', step: 1, min: 1, max: 60 },
      { name: 'seed', label: 'Seed', kind: 'seed' },
      { name: 'class_type', label: 'Class type (export only)', kind: 'media' },
    ],
    blurb: 'Queued through the notebook\u2019s Gradio endpoint: the audio drives lips, the image drives identity. class_type only affects exported JSON.',
  },
  {
    type: 'CLIPTextEncode',
    title: 'Prompt encode',
    category: 'Conditioning',
    inputs: [{ name: 'clip', type: 'CLIP' }],
    outputs: [{ name: 'CONDITIONING', type: 'CONDITIONING' }],
    widgets: [{ name: 'text', label: 'Text', kind: 'text' }],
  },
];

export const NODE_DEFS: Record<string, NodeDef> = Object.fromEntries(list.map((def) => [def.type, def]));

export const defaultValues = (def: NodeDef): Record<string, string | number | boolean> => {
  const values: Record<string, string | number | boolean> = {};
  for (const widget of def.widgets) {
    if (widget.kind === 'number' || widget.kind === 'seed') values[widget.name] = widget.min ?? 0;
    else if (widget.kind === 'select') values[widget.name] = widget.options?.[0] ?? '';
    else if (widget.kind === 'toggle') values[widget.name] = false;
    else values[widget.name] = '';
  }
  return values;
};

export const CATEGORIES = [...new Set(list.map((def) => def.category))];

export const defsByCategory = () =>
  CATEGORIES.map((category) => ({ category, defs: list.filter((def) => def.category === category) }));
