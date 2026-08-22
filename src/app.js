// Can I Run LLM - frontend logic
// Fetches model info from HuggingFace, hardware from local backend,
// then estimates memory fit + tokens/sec per quantization level.

const GB = 1024 ** 3;

// Known GPU specs: [name, memory bandwidth GB/s, usable FP16 TFLOPS, typical VRAM GB].
// VRAM is a common-variant guess, only used when detection can't read real VRAM.
// Pascal (GTX 10xx) has crippled FP16 so FP32 TFLOPS is used there.
// Apple M-series: VRAM 0 → unified memory, derived from RAM instead.
const GPU_SPECS = [
  ['RTX 5090', 1792, 210, 32], ['RTX 5080', 960, 112, 16], ['RTX 5070 TI', 896, 88, 16], ['RTX 5070', 672, 62, 12],
  ['RTX 5060 TI', 448, 48, 8], ['RTX 5060', 448, 38, 8],
  ['RTX 4090', 1008, 165, 24], ['RTX 4080', 717, 97, 16], ['RTX 4070 TI SUPER', 672, 88, 16],
  ['RTX 4070 TI', 504, 80, 12], ['RTX 4070', 504, 58, 12], ['RTX 4060 TI', 288, 44, 8], ['RTX 4060', 272, 30, 8],
  ['RTX 3090', 936, 71, 24], ['RTX 3080', 760, 60, 10], ['RTX 3070', 448, 40, 8],
  ['RTX 3060 TI', 448, 32, 8], ['RTX 3060', 360, 25, 12], ['RTX 3050', 224, 18, 8],
  ['RTX 2080 TI', 616, 27, 11], ['RTX 2080', 448, 20, 8], ['RTX 2070', 448, 15, 8], ['RTX 2060', 336, 13, 6],
  ['GTX 1660', 336, 10, 6], ['GTX 1650', 128, 6, 4],
  ['GTX 1080 TI', 484, 11, 11], ['GTX 1080', 320, 9, 8], ['GTX 1070', 256, 6.5, 8], ['GTX 1060', 192, 4.4, 6],
  ['M4 MAX', 546, 34, 0], ['M4 PRO', 273, 17, 0], ['M4', 120, 9, 0],
  ['M3 MAX', 400, 28, 0], ['M3 PRO', 150, 14, 0], ['M3', 100, 7, 0],
  ['M2 MAX', 400, 27, 0], ['M2 PRO', 200, 13, 0], ['M2', 100, 7, 0],
  ['M1 MAX', 400, 21, 0], ['M1 PRO', 200, 10, 0], ['M1', 68, 5, 0],
];

const DEFAULT_GPU_BW = 250;
const DEFAULT_GPU_TFLOPS = 20;
const DEFAULT_RAM_BW = 45; // dual-channel DDR4/DDR5 effective, editable
const CPU_GFLOPS_PER_THREAD = 25; // AVX2/AVX-512 FMA heuristic
const DEFAULT_CPU_GFLOPS = 300;

// bpw = effective bits per weight including quant overhead (llama.cpp numbers)
const QUANT_LEVELS = [
  { name: 'FP16', bpw: 16, note: 'Chất lượng gốc' },
  { name: 'Q8_0', bpw: 8.5, note: 'Gần như không mất chất lượng' },
  { name: 'Q6_K', bpw: 6.56, note: 'Mất chất lượng rất ít' },
  { name: 'Q5_K_M', bpw: 5.5, note: 'Cân bằng tốt' },
  { name: 'Q4_K_M', bpw: 4.85, note: 'Phổ biến nhất' },
  { name: 'IQ4_XS', bpw: 4.3, note: 'Nhỏ gọn, chất lượng ổn' },
  { name: 'Q3_K_M', bpw: 3.9, note: 'Bắt đầu mất chất lượng' },
  { name: 'Q2_K', bpw: 3.35, note: 'Mất chất lượng rõ' },
];

// Detect quant type from a GGUF file name
const GGUF_QUANT_RE = /(IQ[1-4]_[A-Z]+|Q[2-8]_K_[SML]|Q[2-8]_K|Q[2-8]_[01]|F16|BF16|F32)/i;

// Memory rule: total = weights*1.05 + context buffer + overhead (CUDA/Vulkan)
const WEIGHT_OVERHEAD = 1.05; // Rule 1: file size ≈ params*bits/8 * 1.05
const RUNTIME_OVERHEAD_GB = 0.8; // CUDA/Vulkan runtime + compute graph
const VRAM_RESERVED_GB = 0.6; // OS / display compositor
const RAM_RESERVED_GB = 4; // OS + apps
const FULL_GPU_HEADROOM_GB = 0.5; // Rule: 100% GPU needs VRAM >= total + 0.5

// Rule 2: minimum context buffer by context length (GB)
const CTX_BUFFER_FLOOR_GB = [
  [2048, 0.75],
  [4096, 1.0],
  [8192, 1.5],
  [16384, 2.0],
  [32768, 2.5],
];

// Inference engine efficiency (llama.cpp/Ollama/vLLM: 0.65-0.80)
const ETA_GPU = 0.7; // memory-bandwidth utilization, GPU decode
const ETA_CPU = 0.6; // memory-bandwidth utilization, CPU decode
const ETA_SPLIT = 0.6; // Amdahl split GPU+RAM: PCIe + sync losses
const FLOPS_UTIL_GPU = 0.6; // achieved vs peak TFLOPS (prefill/compute roof)
const FLOPS_UTIL_CPU = 0.5;

const $ = (id) => document.getElementById(id);

// ---------- Hardware ----------

function guessGpuSpecs(name) {
  const upper = (name || '').toUpperCase();
  const hit = GPU_SPECS.find(([key]) => upper.includes(key));
  return hit
    ? { bw: hit[1], tflops: hit[2], vram: hit[3] }
    : { bw: DEFAULT_GPU_BW, tflops: DEFAULT_GPU_TFLOPS, vram: 0 };
}

// ---------- Browser-side hardware detection (static deploy: Vercel/Netlify...) ----------
// The /api/hardware endpoint only exists when running the local Node server.
// On a static host we detect from browser APIs instead: WebGPU/WebGL for the GPU,
// deviceMemory (capped at 8 by Chrome) for RAM, hardwareConcurrency for CPU threads.

async function getBrowserGpuName() {
  const candidates = [];
  // WebGL first: UNMASKED_RENDERER usually carries the full model name
  // ("NVIDIA GeForce RTX 3050..."), while WebGPU may only say "nvidia ampere".
  try {
    const gl = document.createElement('canvas').getContext('webgl');
    const ext = gl && gl.getExtension('WEBGL_debug_renderer_info');
    const name = ext && String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || '');
    if (name) candidates.push(name);
  } catch { /* ignore */ }
  try {
    if (navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      const info = adapter && (adapter.info ||
        (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null));
      const desc = info && (info.description ||
        [info.vendor, info.architecture].filter(Boolean).join(' '));
      if (desc && desc.trim()) candidates.push(desc.trim());
    }
  } catch { /* ignore */ }

  const isKnown = (raw) => {
    const upper = cleanGpuName(raw).toUpperCase();
    return GPU_SPECS.some(([key]) => upper.includes(key));
  };
  return candidates.find(isKnown) || candidates[0] || '';
}

// "ANGLE (NVIDIA, NVIDIA GeForce RTX 3050 (0x00002582) Direct3D11 ...)" → "NVIDIA GeForce RTX 3050"
function cleanGpuName(raw) {
  let name = raw;
  const angle = raw.match(/ANGLE \((.*)\)/); // greedy: keep nested parens intact
  if (angle) {
    const parts = angle[1].split(',').map((s) => s.trim());
    name = parts.find((p) => /GeForce|Radeon|Arc|Apple|Iris|UHD/i.test(p)) || parts[1] || parts[0];
  }
  return name
    .replace(/\(0x[0-9A-Fa-f]+\)?/g, '')
    .replace(/(Direct3D|D3D|vs_\d|ps_\d).*$/i, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function detectOsFromBrowser(gpuName) {
  const ua = navigator.userAgent;
  if (/Windows/i.test(ua)) return 'windows';
  if (/Macintosh|Mac OS/i.test(ua)) {
    // macOS UA reports Intel even on ARM — the GPU name reveals Apple Silicon
    return /Apple M\d|\bM\d (Pro|Max|Ultra)?/i.test(gpuName) ? 'mac-arm' : 'mac-intel';
  }
  return 'linux';
}

async function detectFromBrowser() {
  const rawGpu = await getBrowserGpuName();
  const gpuName = cleanGpuName(rawGpu);
  const specs = guessGpuSpecs(gpuName);
  const os = detectOsFromBrowser(gpuName);
  // deviceMemory is capped at 8 GB — treat as a floor, user should correct upward
  const ramGB = Number(navigator.deviceMemory) || 16;
  const threads = Number(navigator.hardwareConcurrency) || 8;
  const isAppleSilicon = os === 'mac-arm';
  // Apple unified memory: llama.cpp Metal can use ~65-70% of RAM as "VRAM".
  // Unknown discrete GPU: assume 8 GB (most common) — status asks the user to verify.
  const vramGB = isAppleSilicon ? Math.round(ramGB * 0.65) : specs.vram || 8;

  $('hw-gpu-name').value = gpuName || 'Không detect được GPU';
  $('hw-vram').value = vramGB;
  $('hw-gpu-bw').value = specs.bw;
  $('hw-gpu-flops').value = specs.tflops;
  $('hw-ram').value = ramGB;
  $('hw-ram-bw').value = DEFAULT_RAM_BW;
  $('hw-cpu').value = `~${threads} threads (trình duyệt không đọc được tên CPU)`;
  $('hw-cpu-gflops').value = threads * CPU_GFLOPS_PER_THREAD;
  $('hw-os').value = os;
}

async function loadHardware() {
  const statusEl = $('detect-status');
  try {
    const res = await fetch('/api/hardware');
    const json = await res.json();
    if (!json.success) throw new Error(json.error);
    const hw = json.data;
    const gpu = hw.gpus && hw.gpus[0];
    if (gpu) {
      const specs = guessGpuSpecs(gpu.name);
      $('hw-gpu-name').value = gpu.name;
      $('hw-vram').value = (gpu.vramMB / 1024).toFixed(1);
      $('hw-gpu-bw').value = specs.bw;
      $('hw-gpu-flops').value = specs.tflops;
    } else {
      $('hw-gpu-name').value = 'Không có GPU rời';
      $('hw-vram').value = 0;
      $('hw-gpu-bw').value = DEFAULT_GPU_BW;
      $('hw-gpu-flops').value = DEFAULT_GPU_TFLOPS;
    }
    $('hw-ram').value = Math.round(hw.ramMB / 1024);
    $('hw-ram-bw').value = DEFAULT_RAM_BW;
    $('hw-cpu').value = hw.cpuName;
    $('hw-cpu-gflops').value = hw.threads
      ? hw.threads * CPU_GFLOPS_PER_THREAD
      : DEFAULT_CPU_GFLOPS;
    if (hw.platform === 'darwin') {
      $('hw-os').value = hw.arch === 'arm64' ? 'mac-arm' : 'mac-intel';
    } else if (hw.platform === 'win32') {
      $('hw-os').value = 'windows';
    } else {
      $('hw-os').value = 'linux';
    }
    statusEl.textContent = 'Đã detect tự động';
    statusEl.classList.add('ok');
  } catch (err) {
    // No local backend (static deploy like Vercel) → detect from browser APIs
    try {
      await detectFromBrowser();
      statusEl.textContent = 'Detect từ trình duyệt — kiểm tra lại VRAM/RAM';
      statusEl.classList.add('ok');
    } catch (fallbackErr) {
      statusEl.textContent = 'Không detect được — nhập tay';
      $('hw-gpu-bw').value = DEFAULT_GPU_BW;
      $('hw-ram-bw').value = DEFAULT_RAM_BW;
    }
  }
}

function readHardware() {
  return {
    gpuName: $('hw-gpu-name').value.trim(),
    vramGB: Number($('hw-vram').value) || 0,
    gpuBW: Number($('hw-gpu-bw').value) || DEFAULT_GPU_BW,
    ramGB: Number($('hw-ram').value) || 0,
    ramBW: Number($('hw-ram-bw').value) || DEFAULT_RAM_BW,
    gpuTflops: Number($('hw-gpu-flops').value) || DEFAULT_GPU_TFLOPS,
    cpuGflops: Number($('hw-cpu-gflops').value) || DEFAULT_CPU_GFLOPS,
    cpuName: $('hw-cpu').value.trim(),
    os: $('hw-os').value,
  };
}

// ---------- OS / format compatibility ----------

const OS_LABELS = {
  windows: 'Windows',
  'mac-arm': 'macOS (Apple Silicon)',
  'mac-intel': 'macOS (Intel)',
  linux: 'Linux',
};

// Returns {ok: true} or {ok: false, reason, suggestion}
function checkCompatibility(modelId, info, config, tree, hw) {
  const tags = (info.tags || []).map((t) => String(t).toLowerCase());
  const lib = String(info.library_name || '').toLowerCase();
  const org = modelId.split('/')[0].toLowerCase();
  const osLabel = OS_LABELS[hw.os] || hw.os;
  const hasNvidiaGpu = /nvidia|rtx|gtx|quadro|tesla/i.test(hw.gpuName);

  // MLX / Core ML: Apple-only formats
  const isMlx = lib === 'mlx' || tags.includes('mlx') || org === 'mlx-community';
  const isCoreml =
    lib === 'coreml' || tags.includes('coreml') ||
    tree.some((f) => /\.(mlmodelc|mlpackage)(\/|$)/i.test(f.path));
  if ((isMlx || isCoreml) && hw.os !== 'mac-arm') {
    return {
      ok: false,
      reason: `Model này ở định dạng ${isMlx ? 'MLX' : 'Core ML'} — chỉ chạy trên macOS Apple Silicon, không chạy được trên ${osLabel}.`,
      suggestion: 'Tìm bản GGUF hoặc safetensors của cùng model (VD repo của bartowski, unsloth) để chạy trên máy này.',
    };
  }

  // CUDA-only quant formats: AWQ / GPTQ / EXL2 / bitsandbytes
  const quantMethod = String(
    (config && config.quantization_config && config.quantization_config.quant_method) || ''
  ).toLowerCase();
  const cudaFormats = [];
  if (tags.includes('awq') || quantMethod === 'awq') cudaFormats.push('AWQ');
  if (tags.includes('gptq') || quantMethod === 'gptq') cudaFormats.push('GPTQ');
  if (lib === 'exllamav2' || tags.includes('exl2') || tags.includes('exllamav2')) cudaFormats.push('EXL2');
  if (quantMethod === 'bitsandbytes' || tags.includes('bitsandbytes')) cudaFormats.push('bitsandbytes');

  if (cudaFormats.length > 0) {
    const fmt = cudaFormats.join('/');
    if (hw.os === 'mac-arm' || hw.os === 'mac-intel') {
      return {
        ok: false,
        reason: `Model này ở định dạng ${fmt} — cần GPU NVIDIA (CUDA), không chạy được trên macOS.`,
        suggestion: 'Trên Mac hãy dùng bản GGUF (llama.cpp / Ollama / LM Studio) hoặc MLX.',
      };
    }
    if (!hasNvidiaGpu) {
      return {
        ok: false,
        reason: `Model này ở định dạng ${fmt} — cần GPU NVIDIA (CUDA), nhưng máy này không có GPU NVIDIA.`,
        suggestion: 'Tìm bản GGUF của model để chạy bằng CPU/GPU khác.',
      };
    }
  }

  return { ok: true };
}

// ---------- HuggingFace ----------

function parseModelId(input) {
  let value = input.trim();
  if (!value) return null;
  try {
    if (value.startsWith('http')) {
      const url = new URL(value);
      if (!url.hostname.includes('huggingface.co')) return null;
      const parts = url.pathname.split('/').filter(Boolean);
      if (parts.length < 2) return null;
      value = `${parts[0]}/${parts[1]}`;
    }
  } catch {
    return null;
  }
  return /^[\w.-]+\/[\w.-]+$/.test(value) ? value : null;
}

async function fetchJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function fetchModelData(modelId) {
  const info = await fetchJson(`https://huggingface.co/api/models/${modelId}`).catch((err) => {
    if (String(err.message).includes('401') || String(err.message).includes('403')) {
      throw new Error('Model này là gated/private — không đọc được metadata (thử bản mirror công khai, VD của bartowski/unsloth).');
    }
    throw new Error('Không tìm thấy model. Kiểm tra lại tên hoặc link.');
  });

  const tree = await fetchJson(`https://huggingface.co/api/models/${modelId}/tree/main`).catch(() => []);
  const config = await fetchJson(`https://huggingface.co/${modelId}/resolve/main/config.json`).catch(() => null);

  return { info, tree, config };
}

// Parse "7B" / "1.5b" / "8x7B" from model name as a params fallback
function paramsFromName(modelId) {
  const name = modelId.split('/')[1] || modelId;
  const moe = name.match(/(\d+)x(\d+(?:\.\d+)?)\s*[bB]/);
  if (moe) return Number(moe[1]) * Number(moe[2]) * 1e9;
  const m = name.match(/(\d+(?:\.\d+)?)\s*[bB](?![a-oq-zA-OQ-Z])/);
  if (m) return Number(m[1]) * 1e9;
  const mm = name.match(/(\d+(?:\.\d+)?)\s*[mM](?![a-zA-Z])/);
  if (mm) return Number(mm[1]) * 1e6;
  return null;
}

function resolveParams(info, tree, modelId) {
  if (info.safetensors && info.safetensors.total) {
    return { params: info.safetensors.total, source: 'safetensors metadata' };
  }
  const fromName = paramsFromName(modelId);
  if (fromName) return { params: fromName, source: 'tên model' };

  // Last resort: sum safetensors/bin sizes, assume fp16 (2 bytes/param)
  const weightBytes = tree
    .filter((f) => /\.(safetensors|bin)$/.test(f.path))
    .reduce((sum, f) => sum + (f.size || 0), 0);
  if (weightBytes > 0) return { params: weightBytes / 2, source: 'tổng dung lượng file (ước lượng)' };
  return { params: null, source: null };
}

// KV cache bytes per token (fp16 K+V)
function kvBytesPerToken(config, params) {
  if (config && config.num_hidden_layers) {
    const layers = config.num_hidden_layers;
    const heads = config.num_attention_heads || 32;
    const kvHeads = config.num_key_value_heads || heads;
    const headDim = config.head_dim || (config.hidden_size ? config.hidden_size / heads : 128);
    return 2 * layers * kvHeads * headDim * 2;
  }
  // Heuristic for GQA-era models (Llama-3-8B ≈ 0.13 MB/token)
  if (params) return 0.14 * 1024 * 1024 * Math.pow(params / 8e9, 2 / 3);
  return 0.14 * 1024 * 1024;
}

// Auxiliary GGUF files that are NOT standalone models: vision projectors
// (mmproj), speculative-decoding draft models, adapters/LoRA.
const AUX_GGUF_RE = /(^|[-_.])(mmproj|vision|projector|draft|adapter|lora)([-_.]|$)/i;

function findGgufFiles(tree) {
  const files = tree.filter((f) => f.path.toLowerCase().endsWith('.gguf'));
  const mainFiles = files.filter((f) => !AUX_GGUF_RE.test(f.path.split('/').pop()));
  const auxFiles = files.filter((f) => AUX_GGUF_RE.test(f.path.split('/').pop()));
  // If everything matched as auxiliary, the filter is wrong for this repo — keep all
  const usable = mainFiles.length > 0 ? mainFiles : files;

  // Merge multi-part files (-00001-of-00003) into one logical entry
  const groups = new Map();
  for (const f of usable) {
    const base = f.path.replace(/-\d{5}-of-\d{5}\.gguf$/i, '.gguf');
    const entry = groups.get(base) || { path: base, size: 0 };
    entry.size += f.size || 0;
    groups.set(base, entry);
  }
  return {
    models: [...groups.values()].sort((a, b) => a.size - b.size),
    auxNames: mainFiles.length > 0 ? auxFiles.map((f) => f.path.split('/').pop()) : [],
  };
}

// ---------- Estimation ----------

// Minimum context buffer floor for the chosen context length
function ctxBufferFloor(ctx) {
  let floor = CTX_BUFFER_FLOOR_GB[0][1];
  for (const [len, gb] of CTX_BUFFER_FLOOR_GB) {
    if (ctx >= len) floor = gb;
  }
  return floor;
}

// Roofline model (Berkeley) + transformer inference arithmetic (kipp.ly):
//  - Decode (batch 1) reads ALL weights + KV cache per generated token →
//    t_mem = (weights + kv) / BW; compute roof t_comp = 2*params / FLOPS.
//    t_token = max(t_mem, t_comp)  — memory-bound on GPU, compute can bind on CPU.
//  - Prefill is compute-bound (NVIDIA): rate = FLOPS_eff / (2*params) → TTFT = ctx / rate.
//  - Offload follows llama.cpp -ngl: layers split between VRAM/RAM,
//    KV cache follows its layer; per token both segments run sequentially (Amdahl).
// Memory rule: total = weights + ctx buffer + overhead
//  - 100% GPU:  vramAvail >= total + 0.5 GB
//  - Offload:   total <= vram + ram
//  - OOM:       total > vram + ram
function estimate(weightsGB, kvReadGB, ctxBufGB, ctx, paramsB, hw) {
  const totalGB = weightsGB + ctxBufGB + RUNTIME_OVERHEAD_GB;
  const vramAvail = Math.max(0, hw.vramGB - VRAM_RESERVED_GB);
  const ramAvail = Math.max(0, hw.ramGB - RAM_RESERVED_GB);

  if (totalGB > vramAvail + ramAvail) {
    return { fits: false, toks: 0, placement: 'Tràn VRAM + RAM', totalGB, ttftSec: null };
  }

  const gpuFlopsG = hw.gpuTflops * 1000 * FLOPS_UTIL_GPU; // effective GFLOPS
  const cpuFlopsG = hw.cpuGflops * FLOPS_UTIL_CPU;
  // 2 FLOPs per param per token; paramsB may be null → compute roof unknown
  const tCompGpu = paramsB ? (2 * paramsB) / gpuFlopsG : 0;
  const tCompCpu = paramsB ? (2 * paramsB) / cpuFlopsG : 0;
  const readGB = weightsGB + kvReadGB; // bytes touched per generated token

  // Full GPU: needs headroom on top of total memory
  if (vramAvail >= totalGB + FULL_GPU_HEADROOM_GB) {
    const tMem = readGB / (hw.gpuBW * ETA_GPU);
    const secPerTok = Math.max(tMem, tCompGpu);
    const ttftSec = paramsB ? ctx * tCompGpu : null;
    return { fits: true, toks: 1 / secPerTok, placement: '100% GPU', totalGB, ttftSec };
  }

  // No usable GPU: everything from RAM, CPU compute roof applies
  const vramForModel = Math.max(0, vramAvail - FULL_GPU_HEADROOM_GB);
  if (vramForModel <= 0) {
    const tMem = readGB / (hw.ramBW * ETA_CPU);
    const secPerTok = Math.max(tMem, tCompCpu);
    const ttftSec = paramsB ? ctx * tCompCpu : null;
    return { fits: true, toks: 1 / secPerTok, placement: '100% CPU/RAM', totalGB, ttftSec };
  }

  // Offload split (llama.cpp -ngl): fill VRAM with layers first, rest to RAM.
  // KV cache and compute follow the layer fraction on each side.
  const layerFootprintGB = weightsGB + kvReadGB; // per-layer memory scales with both
  const gpuFrac = Math.min(1, vramForModel / layerFootprintGB);
  const cpuFrac = 1 - gpuFrac;
  const tGpu = Math.max((readGB * gpuFrac) / hw.gpuBW, tCompGpu * gpuFrac);
  const tCpu = Math.max((readGB * cpuFrac) / hw.ramBW, tCompCpu * cpuFrac);
  const secPerTok = (tGpu + tCpu) / ETA_SPLIT;
  const ttftSec = paramsB
    ? ctx * ((2 * paramsB * gpuFrac) / gpuFlopsG + (2 * paramsB * cpuFrac) / cpuFlopsG)
    : null;
  const gpuPct = Math.round(gpuFrac * 100);
  return {
    fits: true,
    toks: 1 / secPerTok,
    placement: gpuPct >= 100 ? '100% GPU (sát giới hạn VRAM)' : `${gpuPct}% GPU + ${100 - gpuPct}% CPU`,
    totalGB,
    ttftSec,
  };
}

function verdictOf(result) {
  if (!result.fits) return { label: 'OOM — Tràn bộ nhớ', cls: 's0', score: 0 };
  const t = result.toks;
  if (t >= 25) return { label: 'Rất mượt', cls: 's5', score: 5 };
  if (t >= 12) return { label: 'Đủ dùng chat', cls: 's4', score: 4 };
  if (t >= 5) return { label: 'Hơi chậm — ổn cho batch', cls: 's3', score: 3 };
  if (t >= 3) return { label: 'Chậm', cls: 's2', score: 2 };
  return { label: 'Rất chậm/lag', cls: 's1', score: 1 };
}

// ---------- Rendering ----------

const ICON_CHART =
  '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/></svg>';
const ICON_LINK =
  '<svg class="icon icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15 3h6v6"/><path d="M10 14 21 3"/><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/></svg>';

function fmtParams(params) {
  if (!params) return '?';
  if (params >= 1e9) return `${(params / 1e9).toFixed(1)}B`;
  return `${(params / 1e6).toFixed(0)}M`;
}

function fmtGB(gb) {
  return `${gb.toFixed(1)} GB`;
}

function fmtToks(toks) {
  if (toks >= 10) return `~${Math.round(toks)} tok/s`;
  if (toks >= 1) return `~${toks.toFixed(1)} tok/s`;
  return `~${toks.toFixed(2)} tok/s`;
}

function escapeHtml(s) {
  const div = document.createElement('div');
  div.textContent = s;
  return div.innerHTML;
}

function renderModelInfo(modelId, info, paramsInfo, config, isGguf) {
  const ctxLen = config && (config.max_position_embeddings || config.n_ctx);
  const arch = config && config.model_type;
  const downloads = info.downloads != null ? info.downloads.toLocaleString('vi-VN') : '?';
  const safeId = escapeHtml(modelId);
  return `
    <div class="model-title">
      <a href="https://huggingface.co/${safeId}" target="_blank" rel="noopener">${ICON_LINK}${safeId}</a>
    </div>
    <div class="meta-grid">
      <div class="meta-box"><div class="k">Số tham số</div><div class="v">${fmtParams(paramsInfo.params)}</div></div>
      <div class="meta-box"><div class="k">Kiến trúc</div><div class="v">${escapeHtml(arch || (isGguf ? 'GGUF' : '?'))}</div></div>
      <div class="meta-box"><div class="k">Context tối đa</div><div class="v">${ctxLen ? ctxLen.toLocaleString('vi-VN') : '?'}</div></div>
      <div class="meta-box"><div class="k">Lượt tải</div><div class="v">${downloads}</div></div>
    </div>
    ${paramsInfo.source && paramsInfo.source !== 'safetensors metadata'
      ? `<p class="warn-note">Số tham số ước lượng từ ${escapeHtml(paramsInfo.source)} — có thể lệch.</p>`
      : ''}
    ${config && config.num_experts_per_tok
      ? '<p class="warn-note">Model MoE: vẫn phải nạp toàn bộ trọng số vào bộ nhớ, nhưng tốc độ thực tế nhanh hơn ước lượng bên dưới.</p>'
      : ''}
  `;
}

function fmtTtft(sec) {
  if (sec == null) return '?';
  if (sec < 1) return `${(sec * 1000).toFixed(0)} ms`;
  if (sec < 60) return `${sec.toFixed(1)} s`;
  return `${(sec / 60).toFixed(1)} phút`;
}

function renderRow(name, note, weightsGB, result, isBest) {
  const verdict = verdictOf(result);
  return `
    <tr class="${isBest ? 'best-row' : ''}">
      <td><strong>${escapeHtml(name)}</strong><div class="file-note" title="${escapeHtml(note || '')}">${escapeHtml(note || '')}</div></td>
      <td>${fmtGB(weightsGB)}</td>
      <td>${fmtGB(result.totalGB)}</td>
      <td class="placement">${result.fits ? escapeHtml(result.placement) : '—'}</td>
      <td class="toks">${result.fits ? fmtToks(result.toks) : '—'}</td>
      <td class="placement">${result.fits ? fmtTtft(result.ttftSec) : '—'}</td>
      <td><span class="badge ${verdict.cls}">${verdict.label}</span></td>
    </tr>
  `;
}

function renderVerdictTable(rows, headline) {
  const header = `
    <tr>
      <th>Quantization</th><th>Trọng số</th><th>Tổng bộ nhớ*</th>
      <th>Phân bổ</th><th>Tốc độ sinh</th><th>TTFT**</th><th>Đánh giá</th>
    </tr>
  `;
  return `
    <div class="card-header"><h2>${ICON_CHART} Kết quả</h2></div>
    ${headline}
    <div class="table-wrap"><table>${header}${rows.join('')}</table></div>
    <p class="hint">
      * Tổng = trọng số (×${WEIGHT_OVERHEAD}) + KV cache/context buffer (tối thiểu 1.0–2.5 GB theo context) + ~${RUNTIME_OVERHEAD_GB} GB overhead CUDA/Vulkan. Chạy 100% GPU cần dư thêm ${FULL_GPU_HEADROOM_GB} GB VRAM.<br/>
      ** TTFT = thời gian xử lý hết prompt (prefill, compute-bound). Tốc độ sinh = roofline max(memory-bound theo trọng số + KV cache, compute-bound theo FLOPS).
    </p>
  `;
}

function buildHeadline(bestRow, allSlow) {
  if (!bestRow) {
    return '<p class="summary-line bad"><strong>Máy này không đủ bộ nhớ</strong> để chạy model ở bất kỳ mức quant nào.</p>';
  }
  const { name, result } = bestRow;
  const verdict = verdictOf(result);
  if (allSlow) {
    return `<p class="summary-line bad"><strong>Không có mức quant nào chạy tốt trên máy này</strong> — nhanh nhất là ${escapeHtml(name)}: ${fmtToks(result.toks)} (${verdict.label}). Nên chọn model nhỏ hơn.</p>`;
  }
  return `<p class="summary-line">Mức tốt nhất nên dùng: <strong>${escapeHtml(name)}</strong> — ${escapeHtml(result.placement)}, ${fmtToks(result.toks)} (${verdict.label})</p>`;
}

// Pick the row to recommend: best verdict score; ties go to higher quality
// (larger weights = better quality). If nothing reaches "usable" (score >= 3),
// recommend the fastest option instead — quality is moot when everything lags.
function pickBest(rowData) {
  let best = null;
  let bestIdx = -1;
  rowData.forEach((row, i) => {
    const score = verdictOf(row.result).score;
    if (score === 0) return;
    const bestScore = best ? verdictOf(best.result).score : -1;
    const isBetter = score > bestScore || (score === bestScore && row.weightsGB > best.weightsGB);
    if (isBetter) {
      best = row;
      bestIdx = i;
    }
  });

  if (best && verdictOf(best.result).score < 3) {
    rowData.forEach((row, i) => {
      if (row.result.fits && row.result.toks > best.result.toks) {
        best = row;
        bestIdx = i;
      }
    });
    return { best, bestIdx, allSlow: true };
  }
  return { best, bestIdx, allSlow: false };
}

// ---------- Main flow ----------

function setStatus(kind, message) {
  const el = $('status');
  if (!kind) {
    el.className = 'status hidden';
    el.textContent = '';
    return;
  }
  el.className = `status ${kind}`;
  el.textContent = message;
}

// Placeholder khối xám nhấp nháy trong lúc chờ HuggingFace API
function showSkeleton() {
  $('model-info-card').innerHTML = `
    <div class="skel skel-title"></div>
    <div class="skel-row">
      <div class="skel skel-box"></div><div class="skel skel-box"></div>
      <div class="skel skel-box"></div><div class="skel skel-box"></div>
    </div>
  `;
  $('verdict-card').innerHTML = `
    <div class="card-header"><h2>${ICON_CHART} Kết quả</h2></div>
    <div class="skel skel-line"></div>
    <div class="skel skel-line short"></div>
    <div class="skel skel-line"></div>
  `;
  revealResults();
}

function revealResults() {
  const results = $('results');
  results.classList.remove('hidden');
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  results.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'start' });
}

async function runCheck() {
  const modelId = parseModelId($('model-input').value);
  if (!modelId) {
    setStatus('error', 'Tên model không hợp lệ. Dùng dạng "org/model-name" hoặc link huggingface.co đầy đủ.');
    return;
  }

  const btn = $('check-btn');
  btn.disabled = true;
  setStatus('loading', `Đang lấy thông tin ${modelId} từ HuggingFace...`);
  showSkeleton();

  try {
    await hardwareReady; // don't compute against empty hardware fields
    const hw = readHardware();
    const ctx = Number($('ctx-select').value);
    const { info, tree, config } = await fetchModelData(modelId);
    const paramsInfo = resolveParams(info, tree, modelId);
    const { models: ggufFiles, auxNames: ggufAuxNames } = findGgufFiles(tree);
    const isGgufRepo = ggufFiles.length > 0;

    // GGUF is cross-platform; only non-GGUF repos can be OS-incompatible
    const compat = isGgufRepo
      ? { ok: true }
      : checkCompatibility(modelId, info, config, tree, readHardware());
    if (!compat.ok) {
      $('model-info-card').innerHTML = renderModelInfo(modelId, info, paramsInfo, config, isGgufRepo);
      $('verdict-card').innerHTML = `
        <div class="card-header"><h2>${ICON_CHART} Kết quả</h2></div>
        <p class="summary-line bad"><strong>Không tương thích:</strong> ${escapeHtml(compat.reason)}</p>
        <p class="hint">${escapeHtml(compat.suggestion)}</p>
      `;
      revealResults();
      setStatus('error', compat.reason);
      return;
    }

    if (!paramsInfo.params && !isGgufRepo) {
      throw new Error('Không xác định được kích thước model (không có safetensors metadata, không có file GGUF).');
    }

    // Context buffer: computed KV cache, but never below the rule-of-thumb floor
    const kvGB = (kvBytesPerToken(config, paramsInfo.params) * ctx) / GB;
    const ctxBufGB = Math.max(kvGB, ctxBufferFloor(ctx));
    const paramsB = paramsInfo.params ? paramsInfo.params / 1e9 : null;
    let rowData;

    if (isGgufRepo) {
      // Real files with real sizes — most accurate (1.05 overhead already in file)
      rowData = ggufFiles.map((f) => {
        const weightsGB = f.size / GB;
        const quantMatch = f.path.match(GGUF_QUANT_RE);
        return {
          name: quantMatch ? quantMatch[1].toUpperCase() : f.path.split('/').pop(),
          note: f.path.split('/').pop(),
          weightsGB,
          result: estimate(weightsGB, kvGB, ctxBufGB, ctx, paramsB, hw),
        };
      });
    } else {
      rowData = QUANT_LEVELS.map((q) => {
        const weightsGB = ((paramsInfo.params * q.bpw) / 8 / 1e9) * WEIGHT_OVERHEAD;
        return {
          name: q.name,
          note: q.note,
          weightsGB,
          result: estimate(weightsGB, kvGB, ctxBufGB, ctx, paramsB, hw),
        };
      });
    }

    const { best, bestIdx, allSlow } = pickBest(rowData);
    const rows = rowData.map((row, i) => renderRow(row.name, row.note, row.weightsGB, row.result, i === bestIdx));

    let infoHtml = renderModelInfo(modelId, info, paramsInfo, config, isGgufRepo);
    if (ggufAuxNames.length > 0) {
      infoHtml += `<p class="warn-note">Đã bỏ qua ${ggufAuxNames.length} file phụ trợ (không phải model độc lập): ${escapeHtml(ggufAuxNames.slice(0, 5).join(', '))}${ggufAuxNames.length > 5 ? '…' : ''}</p>`;
    }
    $('model-info-card').innerHTML = infoHtml;
    $('verdict-card').innerHTML = renderVerdictTable(rows, buildHeadline(best, allSlow));
    revealResults();
    setStatus(null);
  } catch (err) {
    $('results').classList.add('hidden');
    setStatus('error', err.message);
  } finally {
    btn.disabled = false;
  }
}

// ---------- Init ----------

$('check-btn').addEventListener('click', runCheck);
$('model-input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') runCheck();
});
$('ctx-select').addEventListener('change', () => {
  if (!$('results').classList.contains('hidden')) runCheck();
});
document.querySelectorAll('.chip').forEach((chip) => {
  chip.addEventListener('click', () => {
    $('model-input').value = chip.dataset.model;
    runCheck();
  });
});

const hardwareReady = loadHardware();
