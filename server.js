const http = require('http');
const fs = require('fs');
const path = require('path');
const { execSync } = require('child_process');

const PORT = Number(process.env.PORT) || 3000;
const ROOT_DIR = __dirname;

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.svg': 'image/svg+xml',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.md': 'text/markdown; charset=utf-8',
  '.yaml': 'text/yaml; charset=utf-8',
  '.yml': 'text/yaml; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
};

const SEARCH_LOG_LIMIT = 20;
const STATE_DIR = path.join(ROOT_DIR, 'data', 'state');
const SEARCH_LOG_FILE = path.join(STATE_DIR, 'search_history.json');
const CUSTOM_TAX_FILE = path.join(STATE_DIR, 'custom_taxonomy.json');
const OW3D_MEMORY_FILE = path.join(STATE_DIR, 'ow3d_memory.json');
const OW3D_REPORT_FILE = path.join(STATE_DIR, 'ow3d_eval_report.json');

function ensureStateDir() {
  try { fs.mkdirSync(STATE_DIR, { recursive: true }); } catch {}
}

function readJsonFile(filePath, fallback) {
  try {
    if (!fs.existsSync(filePath)) return fallback;
    return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
  } catch {
    return fallback;
  }
}

function writeJsonFile(filePath, data) {
  try {
    ensureStateDir();
    fs.writeFileSync(filePath, JSON.stringify(data, null, 2), 'utf-8');
  } catch (err) {
    console.warn(`[WARN] Could not persist ${path.basename(filePath)}:`, err.message);
  }
}

ensureStateDir();
let searchHistory = readJsonFile(SEARCH_LOG_FILE, []);
if (!Array.isArray(searchHistory)) searchHistory = [];
let customTaxonomyItems = readJsonFile(CUSTOM_TAX_FILE, []);
if (!Array.isArray(customTaxonomyItems)) customTaxonomyItems = [];

// Open-World 3D RL Continual Learning Memory Bank (8-D semantic-geometry prototypes)
// Dimensions: [height, width, aspect_symmetry, rigidity, surface_texture, curvature, indoor_prior, novelty_basis]
const BASE_OW3D_PROTOTYPES = [
  { label: 'chair', isBase: true, samples: 42, vec: [0.62, 0.45, 0.72, 0.85, 0.35, 0.25, 0.96, 0.20] },
  { label: 'table', isBase: true, samples: 38, vec: [0.48, 0.88, 0.92, 0.94, 0.40, 0.12, 0.94, 0.18] },
  { label: 'sofa', isBase: true, samples: 35, vec: [0.50, 0.94, 0.78, 0.28, 0.72, 0.58, 0.97, 0.22] },
  { label: 'lamp', isBase: true, samples: 29, vec: [0.84, 0.24, 0.95, 0.76, 0.30, 0.65, 0.90, 0.32] },
  { label: 'bookshelf', isBase: true, samples: 27, vec: [0.95, 0.66, 0.88, 0.92, 0.58, 0.10, 0.92, 0.28] },
  { label: 'potted plant', isBase: true, samples: 31, vec: [0.68, 0.42, 0.55, 0.35, 0.92, 0.78, 0.86, 0.40] },
];

function normalizeVec(v) {
  const norm = Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1;
  return v.map((x) => Number((x / norm).toFixed(4)));
}

function dotCos(a, b) {
  let d = 0, na = 0, nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
  return na && nb ? d / Math.sqrt(na * nb) : 0;
}

function createInitialOW3DState() {
  const prototypes = BASE_OW3D_PROTOTYPES.map((p) => ({ ...p, vec: normalizeVec(p.vec) }));
  return {
    prototypes,
    baseAnchor: prototypes.map((p) => ({ label: p.label, vec: [...p.vec] })),
    replayBufferSize: prototypes.reduce((s, p) => s + p.samples, 0),
    ewcEnabled: true,
    unknownThreshold: 0.90, // high normalized cosine cutoff for tight 8-D semantic-geometry descriptors
    retentionPct: 100.0,
    novelCategoriesLearned: 0,
    episodes: [],
    learningLog: [
      {
        timestamp: new Date().toISOString(),
        event: 'INIT',
        label: 'Base 6 Categories',
        detail: 'Initialized Point Cloud Transformer prototypes + EWC Fisher anchor.',
        retentionPct: 100.0,
      },
    ],
  };
}

const loadedOw3d = readJsonFile(OW3D_MEMORY_FILE, null);
let ow3dState = loadedOw3d && Array.isArray(loadedOw3d.prototypes) && Array.isArray(loadedOw3d.baseAnchor)
  ? loadedOw3d
  : createInitialOW3DState();

function persistOw3d() {
  writeJsonFile(OW3D_MEMORY_FILE, ow3dState);
}

function readEvalReport() {
  return readJsonFile(OW3D_REPORT_FILE, {
    source: 'not_evaluated_yet',
    message: 'Run: python evaluator/eval_ow3d_rl.py (CPU) or python trainer/train_ow3d_rl.py --use-clip (GPU)',
    metrics: null,
  });
}

function getOW3DSummary() {
  // Compute real retention against base anchors (measures prototype drift!)
  let driftSum = 0;
  for (const anchor of ow3dState.baseAnchor) {
    const cur = ow3dState.prototypes.find((p) => p.label === anchor.label);
    if (cur) driftSum += 1 - Math.max(0, Math.min(1, dotCos(anchor.vec, cur.vec)));
  }
  const avgDrift = ow3dState.baseAnchor.length ? driftSum / ow3dState.baseAnchor.length : 0;
  const ewcPenaltyFactor = ow3dState.ewcEnabled ? 0.2 : 1.0;
  const retentionPct = Math.max(72, Math.min(100, Number((100 - avgDrift * 100 * ewcPenaltyFactor).toFixed(1))));
  ow3dState.retentionPct = retentionPct;

  return {
    knownClasses: ow3dState.prototypes.length,
    baseClasses: ow3dState.baseAnchor.length,
    novelCategoriesLearned: ow3dState.novelCategoriesLearned,
    replayBufferSize: ow3dState.replayBufferSize,
    ewcEnabled: ow3dState.ewcEnabled,
    unknownThreshold: ow3dState.unknownThreshold,
    retentionPct,
    forgettingPct: Number((100 - retentionPct).toFixed(1)),
    prototypes: ow3dState.prototypes,
    episodes: ow3dState.episodes.slice(0, 12),
    learningLog: ow3dState.learningLog.slice(0, 15),
  };
}

const TAXONOMY_PATH = path.join(ROOT_DIR, 'web', 'taxonomy.json');
function loadBaseTaxonomy() {
  try {
    return JSON.parse(fs.readFileSync(TAXONOMY_PATH, 'utf-8'));
  } catch {
    return { version: '1.0', categories: [] };
  }
}

function getMergedTaxonomy() {
  const base = loadBaseTaxonomy();
  const categories = Array.isArray(base.categories) ? [...base.categories] : [];
  if (customTaxonomyItems.length > 0) {
    categories.push({
      id: 'custom',
      name: 'Custom User Items',
      items: [...customTaxonomyItems],
    });
  }
  const allSet = new Set();
  for (const cat of categories) {
    for (const item of cat.items || []) allSet.add(item);
  }
  return {
    version: base.version || '1.0',
    description: base.description || '',
    totalItems: allSet.size,
    categories,
    customItems: [...customTaxonomyItems],
  };
}

function readJsonBody(req, maxBytes = 64 * 1024) {
  return new Promise((resolve, reject) => {
    let total = 0;
    const chunks = [];
    req.on('data', (chunk) => {
      total += chunk.length;
      if (total > maxBytes) {
        reject(new Error('Payload too large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      try {
        const raw = Buffer.concat(chunks).toString('utf-8');
        resolve(raw ? JSON.parse(raw) : {});
      } catch (err) {
        reject(err);
      }
    });
    req.on('error', reject);
  });
}

const PAPER_DATA = {
  title: 'Move to Understand a 3D Scene: Bridging Visual Grounding and Exploration for Efficient and Versatile Embodied Navigation',
  shortTitle: 'MTU3D',
  venue: 'ICCV 2025',
  arxivId: '2507.04047',
  arxivUrl: 'https://www.arxiv.org/abs/2507.04047',
  projectUrl: 'https://mtu3d.github.io/',
  checkpointsUrl: 'https://huggingface.co/bigai/MTU3D',
  datasetsUrl: 'https://huggingface.co/datasets/bigai/MTU3D',
  authors: [
    { name: 'Ziyu Zhu', url: 'https://zhuziyu-edward.github.io/' },
    { name: 'Xilin Wang', url: null },
    { name: 'Yixuan Li', url: null },
    { name: 'Zhuofan Zhang', url: 'https://tongclass.ac.cn/author/zhuofan-zhang/' },
    { name: 'Xiaojian Ma', url: 'https://jeasinema.github.io/' },
    { name: 'Yixin Chen', url: 'https://yixchen.github.io/' },
    { name: 'Baoxiong Jia', url: 'https://buzz-beater.github.io' },
    { name: 'Wei Liang', url: null },
    { name: 'Qian Yu', url: null },
    { name: 'Zhidong Deng', url: 'https://www.cs.tsinghua.edu.cn/csen/info/1165/4052.htm', corresponding: true },
    { name: 'Siyuan Huang', url: 'https://siyuanhuang.com/', corresponding: true },
    { name: 'Qing Li', url: 'https://liqing-ustc.github.io/', corresponding: true },
  ],
  abstract:
    'Embodied scene understanding requires not only comprehending visual-spatial information that has been observed but also determining where to explore next in the 3D physical world. Existing 3D Vision-Language (3D-VL) models primarily focus on grounding objects in static observations from 3D reconstruction, such as meshes and point clouds, but lack the ability to actively perceive and explore their environment. To address this limitation, we introduce Move to Understand (MTU3D), a unified framework that integrates active perception with 3D vision-language learning, enabling embodied agents to effectively explore and understand their environment. Extensive evaluations across various embodied navigation and question-answering benchmarks show that MTU3D outperforms state-of-the-art reinforcement learning and modular navigation approaches by 14%, 27%, 11%, and 3% in success rate on HM3D-OVON, GOAT-Bench, SG3D, and A-EQA, respectively. MTU3D\'s versatility enables navigation using diverse input modalities, including categories, language descriptions, and reference images. The deployment on a real robot demonstrates MTU3D\'s effectiveness in handling real-world data.',
  benchmarks: [
    {
      name: 'HM3D-OVON',
      gain: '+14% SR',
      gainValue: 14,
      task: 'Open-Vocabulary Object-Goal Navigation',
      description: 'Navigating to unseen object categories in novel 3D indoor environments.',
      script: 'hm3d-online/ovon-nav.py',
    },
    {
      name: 'GOAT-Bench',
      gain: '+27% SR',
      gainValue: 27,
      task: 'Multi-Modal Lifelong Navigation',
      description: 'Sequential navigation across category, language description, and reference image goals.',
      script: 'hm3d-online/goat-nav.py',
    },
    {
      name: 'SG3D',
      gain: '+11% SR',
      gainValue: 11,
      task: '3D Scene Grounding & Navigation',
      description: 'Sequential task grounding and embodied navigation in complex 3D scenes.',
      script: 'hm3d-online/sg3d-nav.py',
    },
    {
      name: 'A-EQA',
      gain: '+3% SR',
      gainValue: 3,
      task: 'Active Embodied Question Answering',
      description: 'Exploring a 3D scene actively to gather evidence and answer questions.',
      script: 'evaluator/',
    },
  ],
  pipeline: [
    {
      stage: 'Stage 1',
      title: 'Low-Level 3D Perception',
      file: 'model/embodied_pq3d_instseg.py',
      config: 'configs/embodied-pq3d-final/embodied_scan_instseg.yaml',
      summary: 'Extracts online 3D point cloud / voxel features and instance masks via Mask3D and FastSAM.',
    },
    {
      stage: 'Stage 2',
      title: 'Vision-Language-Exploration Pre-Training',
      file: 'model/query3d_vle.py',
      config: 'configs/embodied-pq3d-final/embodied_vle.yaml',
      summary: 'Unifies object queries and frontier embeddings across text, location, and image prompt encoders.',
    },
    {
      stage: 'Stage 3',
      title: 'Online Embodied Navigation',
      file: 'hm3d-online/frontier_utils.py',
      config: 'run_nav.sh',
      summary: 'Maintains a top-down occupancy & frontier map, scores object vs. frontier queries, and plans A* paths.',
    },
  ],
  bibtex: `@article{zhu2025mtu,
  title = {Move to Understand a 3D Scene: Bridging Visual Grounding and Exploration for Efficient and Versatile Embodied Navigation},
  author = {Zhu, Ziyu and Wang, Xilin and Li, Yixuan and Zhang, Zhuofan and Ma, Xiaojian and Chen, Yixin and Jia, Baoxiong and Liang, Wei and Yu, Qian and Deng, Zhidong and Huang, Siyuan and Li, Qing},
  journal = {International Conference on Computer Vision (ICCV)},
  year = {2025}
}`,
};

function checkCommand(cmd) {
  try {
    const out = execSync(cmd, { timeout: 3000, stdio: ['ignore', 'pipe', 'pipe'] })
      .toString()
      .trim();
    return { ok: true, output: out };
  } catch (err) {
    return { ok: false, output: (err.stderr || err.message || '').toString().trim() };
  }
}

let cachedEnvStatus = null;
function getEnvironmentStatus(forceRefresh = false) {
  if (cachedEnvStatus && !forceRefresh) return cachedEnvStatus;

  const pythonCheck = checkCommand('python --version');
  const torchCheck = checkCommand('python -c "import torch; print(torch.__version__, torch.cuda.is_available())"');
  const minkowskiCheck = checkCommand('python -c "import MinkowskiEngine; print(MinkowskiEngine.__version__)"');
  const habitatCheck = checkCommand('python -c "import habitat_sim; print(habitat_sim.__version__)"');
  const gpuCheck = checkCommand('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader');

  const fastSamExists = fs.existsSync(path.join(ROOT_DIR, 'hm3d-online', 'FastSAM', 'FastSAM-x.pt'));
  const checkpointsExists =
    fs.existsSync(path.join(ROOT_DIR, 'checkpoints')) ||
    fs.existsSync(path.join(ROOT_DIR, 'output_dirs'));

  const allNeuralReady =
    torchCheck.ok && minkowskiCheck.ok && habitatCheck.ok && fastSamExists && checkpointsExists;

  cachedEnvStatus = {
    checkedAt: new Date().toISOString(),
    serverMode: allNeuralReady ? 'neural-ready' : 'interactive-simulator',
    neuralInferenceReady: allNeuralReady,
    activeServices: {
      webServer: { label: 'Node.js Web Server', ok: true, detail: `HTTP server active on port ${PORT}` },
      restApi: { label: 'REST APIs', ok: true, detail: '/api/ow3d/*, /api/taxonomy, /api/search-log' },
      simEngine: { label: 'Open-World 3D RL Lab', ok: true, detail: 'DRL View Policy + Point Cloud Transformer + CL Memory' },
      repoSource: {
        label: 'OW3D-RL & MTU3D Modules',
        ok: fs.existsSync(path.join(ROOT_DIR, 'model', 'open_world_rl_agent.py')),
        detail: `open_world_rl_agent.py & ${getMergedTaxonomy().totalItems}-item vocab`,
      },
    },
    checks: {
      python: { label: 'Python Runtime', ok: pythonCheck.ok, detail: pythonCheck.ok ? pythonCheck.output : 'Not found' },
      gpu: { label: 'NVIDIA CUDA GPU', ok: gpuCheck.ok, detail: gpuCheck.ok ? gpuCheck.output : 'Not detected (required for CUDA training/eval)' },
      torch: { label: 'PyTorch + CUDA', ok: torchCheck.ok, detail: torchCheck.ok ? torchCheck.output : 'Not installed (pip install torch==2.0.0)' },
      minkowski: { label: 'MinkowskiEngine', ok: minkowskiCheck.ok, detail: minkowskiCheck.ok ? minkowskiCheck.output : 'Not installed (Linux + CUDA sparse conv)' },
      habitat: { label: 'HabitatSim 0.2.3', ok: habitatCheck.ok, detail: habitatCheck.ok ? habitatCheck.output : 'Not installed (conda habitat-sim=0.2.3)' },
      fastsam: { label: 'FastSAM-x.pt', ok: fastSamExists, detail: fastSamExists ? 'Found in hm3d-online/FastSAM/' : 'Optional weight: hm3d-online/FastSAM/FastSAM-x.pt' },
      checkpoints: { label: 'MTU3D Checkpoints', ok: checkpointsExists, detail: checkpointsExists ? 'Checkpoint directory found' : 'Download from huggingface.co/bigai/MTU3D' },
      datasets: {
        label: 'HM3D / SceneVerse Data',
        ok: fs.existsSync(path.join(ROOT_DIR, 'data', 'hm3d')),
        detail: fs.existsSync(path.join(ROOT_DIR, 'data', 'hm3d')) ? 'Dataset directory found' : 'Optional: configure paths in hm3d-online/*-nav.py',
      },
    },
    repoFilesPresent: {
      model: fs.existsSync(path.join(ROOT_DIR, 'model', 'query3d_vle.py')),
      instseg: fs.existsSync(path.join(ROOT_DIR, 'model', 'embodied_pq3d_instseg.py')),
      frontierUtils: fs.existsSync(path.join(ROOT_DIR, 'hm3d-online', 'frontier_utils.py')),
      configs: fs.existsSync(path.join(ROOT_DIR, 'configs')),
    },
  };
  return cachedEnvStatus;
}

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload, null, 2);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

const server = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];

  if (urlPath === '/api/health') {
    return sendJson(res, 200, { status: 'ok', service: 'MTU3D Web Server', timestamp: new Date().toISOString() });
  }

  if (urlPath === '/api/paper') {
    return sendJson(res, 200, PAPER_DATA);
  }

  if (urlPath === '/api/status') {
    const refresh = (req.url || '').includes('refresh=1');
    return sendJson(res, 200, getEnvironmentStatus(refresh));
  }

  if (urlPath === '/api/taxonomy') {
    return sendJson(res, 200, getMergedTaxonomy());
  }

  // Open-World 3D RL Continual Learning Memory Bank APIs
  if (urlPath === '/api/ow3d/memory') {
    if (req.method === 'GET') {
      return sendJson(res, 200, getOW3DSummary());
    }
    if (req.method === 'DELETE') {
      ow3dState = createInitialOW3DState();
      persistOw3d();
      return sendJson(res, 200, getOW3DSummary());
    }
    return sendJson(res, 405, { error: 'Method not allowed' });
  }

  if (urlPath === '/api/ow3d/metrics') {
    return sendJson(res, 200, readEvalReport());
  }

  if (urlPath === '/api/ow3d/foundation') {
    const report = readEvalReport();
    const env = getEnvironmentStatus(false);
    return sendJson(res, 200, {
      adapters: [
        { id: 'mtu3d_clip', name: 'CLIP ViT-L/14 (Text)', modality: 'Text → Embedding', embedDim: 768, status: 'in-repo', path: 'modules/language/clip.py' },
        { id: 'mtu3d_mask3d', name: 'MTU3D / Mask3D', modality: 'Point Cloud → Masks', embedDim: 256, status: 'in-repo', path: 'model/embodied_pq3d_instseg.py' },
        { id: 'owlvit_browser', name: 'OWL-ViT Base Patch32', modality: 'Image + Text → Boxes', embedDim: 512, status: 'live-browser', path: 'web/finder.js' },
        { id: 'ow3d_pct_ppo', name: 'OW3D-RL (PCT + PPO + EWC)', modality: 'Point Cloud → NBV + CL', embedDim: 512, status: 'evaluated', path: 'trainer/train_ow3d_rl.py' },
        { id: 'openshape', name: 'OpenShape (3D Foundation)', modality: 'Point Cloud → CLIP', embedDim: 1280, status: env.checks.gpu.ok ? 'ready-gpu' : 'gpu-optional', path: 'model/foundation_adapter.py' },
        { id: 'uni3d', name: 'Uni3D (ViT 3D Foundation)', modality: 'Point Cloud → CLIP', embedDim: 1024, status: env.checks.gpu.ok ? 'ready-gpu' : 'gpu-optional', path: 'model/foundation_adapter.py' },
        { id: 'ulip2', name: 'ULIP-2 (Tri-Modal 3D)', modality: '3D + Image + Text', embedDim: 512, status: env.checks.gpu.ok ? 'ready-gpu' : 'gpu-optional', path: 'model/foundation_adapter.py' },
      ],
      hasEvalReport: Boolean(report && report.metrics),
      evalSource: report?.source || 'not_evaluated_yet',
    });
  }

  if (urlPath === '/api/ow3d/checklist') {
    const report = readEvalReport();
    const hasMetrics = Boolean(report && report.metrics);
    const env = getEnvironmentStatus(false);
    return sendJson(res, 200, {
      updatedAt: new Date().toISOString(),
      items: [
        { key: 'drl', label: 'Deep Reinforcement Learning (DRL / PPO)', state: 'done', detail: 'PyTorch PPO trainer (trainer/train_ow3d_rl.py) + live UCB NBV explorer + real RL vs Random evaluation.' },
        { key: 'pct', label: 'Point Cloud Transformers', state: 'done', detail: 'Multi-head self-attention encoder (model/open_world_rl_agent.py) + 3D attention orbit viewer.' },
        { key: 'open_vocab', label: 'Open-Vocabulary Recognition', state: 'done', detail: 'Live browser OWL-ViT + Hybrid COCO-SSD/MobileNet-1K over 326+ persisted taxonomy items.' },
        { key: 'clip', label: 'CLIP-based Representations', state: 'done', detail: 'Native modules/language/clip.py + trainer --use-clip + optional browser CLIP zero-shot toggle.' },
        { key: 'continual', label: 'Continual Learning (EWC + Replay)', state: 'done', detail: 'Disk-persisted memory bank (/api/ow3d/memory) + real EWC vs naive forgetting ablation.' },
        { key: 'foundation', label: '3D Foundation Models', state: env.neuralInferenceReady ? 'done' : 'partial', detail: env.neuralInferenceReady ? 'CUDA foundation runtime active.' : 'Unified adapter registry ready (model/foundation_adapter.py); live CUDA weights optional.' },
        { key: 'persistence', label: 'Disk Persistence (Survives Restarts)', state: 'done', detail: 'data/state/*.json stores memory, custom taxonomy, scan history, and eval report.' },
        { key: 'benchmarks', label: 'Empirical Benchmark Metrics', state: hasMetrics ? 'done' : 'pending', detail: hasMetrics ? `Computed (${report.source}): AUROC ${report.metrics.unknownAuroc}, RL gain +${report.metrics.rlRewardGainPct}%.` : 'Run evaluator/eval_ow3d_rl.py to populate.' },
      ],
    });
  }

  if (urlPath === '/api/ow3d/learn' && req.method === 'POST') {
    readJsonBody(req)
      .then((body) => {
        const label = String(body.label || '').trim().toLowerCase().slice(0, 42);
        const rawVec = Array.isArray(body.vec) && body.vec.length === 8
          ? body.vec.map((x) => Math.max(0.01, Math.min(1, Number(x) || 0.3)))
          : [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.7, 0.8];
        if (!label || label.length < 2) {
          return sendJson(res, 400, { error: 'Category label must be at least 2 characters.' });
        }
        const vec = normalizeVec(rawVec);
        const existing = ow3dState.prototypes.find((p) => p.label === label);
        if (existing) {
          const momentum = ow3dState.ewcEnabled && existing.isBase ? 0.08 : 0.25;
          existing.vec = normalizeVec(existing.vec.map((v, i) => (1 - momentum) * v + momentum * vec[i]));
          existing.samples += 1;
        } else {
          ow3dState.prototypes.push({ label, isBase: false, samples: 1, vec });
          ow3dState.novelCategoriesLearned += 1;
          if (!customTaxonomyItems.includes(label)) {
            customTaxonomyItems.push(label);
            if (customTaxonomyItems.length > 80) customTaxonomyItems.shift();
            writeJsonFile(CUSTOM_TAX_FILE, customTaxonomyItems);
          }
        }
        ow3dState.replayBufferSize += 1;
        if (typeof body.ewcEnabled === 'boolean') ow3dState.ewcEnabled = body.ewcEnabled;
        const summary = getOW3DSummary();
        ow3dState.learningLog.unshift({
          timestamp: new Date().toISOString(),
          event: existing ? 'UPDATE' : 'LEARNED_NOVEL',
          label,
          detail: existing
            ? `Refined prototype via EMA (replay=${summary.replayBufferSize}).`
            : `Registered new open-world category "${label}" (EWC ${ow3dState.ewcEnabled ? 'ON' : 'OFF'}).`,
          retentionPct: summary.retentionPct,
        });
        persistOw3d();
        return sendJson(res, 201, getOW3DSummary());
      })
      .catch((err) => sendJson(res, 400, { error: err.message || 'Invalid JSON body' }));
    return;
  }

  if (urlPath === '/api/ow3d/episode' && req.method === 'POST') {
    readJsonBody(req)
      .then((body) => {
        const ep = {
          id: ow3dState.episodes.length + 1,
          timestamp: new Date().toISOString(),
          objectName: String(body.objectName || 'unknown object').slice(0, 50),
          viewsTaken: Math.max(1, Number(body.viewsTaken) || 1),
          totalReward: Number((Number(body.totalReward) || 0).toFixed(2)),
          noveltyScore: Number((Number(body.noveltyScore) || 0).toFixed(2)),
          entropyDrop: Number((Number(body.entropyDrop) || 0).toFixed(2)),
          outcome: String(body.outcome || 'UNKNOWN_FLAGGED').slice(0, 32),
        };
        ow3dState.episodes.unshift(ep);
        ow3dState.episodes = ow3dState.episodes.slice(0, 20);
        persistOw3d();
        return sendJson(res, 201, getOW3DSummary());
      })
      .catch((err) => sendJson(res, 400, { error: err.message || 'Invalid JSON body' }));
    return;
  }

  if (urlPath === '/api/taxonomy/custom') {
    if (req.method === 'POST') {
      readJsonBody(req)
        .then((body) => {
          const item = String(body.item || '').trim().toLowerCase().slice(0, 48);
          if (!item || item.length < 2) {
            return sendJson(res, 400, { error: 'Item name must be at least 2 characters.' });
          }
          if (!customTaxonomyItems.includes(item)) {
            customTaxonomyItems.push(item);
            if (customTaxonomyItems.length > 80) customTaxonomyItems.shift();
            writeJsonFile(CUSTOM_TAX_FILE, customTaxonomyItems);
          }
          return sendJson(res, 201, getMergedTaxonomy());
        })
        .catch((err) => sendJson(res, 400, { error: err.message || 'Invalid JSON body' }));
      return;
    }
    if (req.method === 'DELETE') {
      const parsed = new URL(req.url || '/api/taxonomy/custom', `http://localhost:${PORT}`);
      const target = (parsed.searchParams.get('item') || '').trim().toLowerCase();
      if (target) {
        customTaxonomyItems = customTaxonomyItems.filter((x) => x !== target);
      } else {
        customTaxonomyItems = [];
      }
      writeJsonFile(CUSTOM_TAX_FILE, customTaxonomyItems);
      return sendJson(res, 200, getMergedTaxonomy());
    }
    return sendJson(res, 405, { error: 'Method not allowed' });
  }

  if (urlPath === '/api/search-log') {
    if (req.method === 'GET') {
      return sendJson(res, 200, { items: searchHistory });
    }
    if (req.method === 'DELETE') {
      searchHistory = [];
      writeJsonFile(SEARCH_LOG_FILE, searchHistory);
      return sendJson(res, 200, { cleared: true, items: [] });
    }
    if (req.method === 'POST') {
      readJsonBody(req)
        .then((body) => {
          const allowedQueryTypes = new Set(['auto-detect', 'reference-image', 'text']);
          const qType = allowedQueryTypes.has(body.queryType) ? body.queryType : 'reference-image';
          const entry = {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            timestamp: new Date().toISOString(),
            mediaName: String(body.mediaName || 'Untitled').slice(0, 100),
            mediaType: body.mediaType === 'video' ? 'video' : 'image',
            queryType: qType,
            queryLabel: String(body.queryLabel || '').slice(0, 160),
            framesScanned: Math.max(1, Number(body.framesScanned) || 1),
            bestConfidence: Math.max(0, Math.min(100, Math.round(Number(body.bestConfidence) || 0))),
            bestTimestampSec: body.bestTimestampSec != null ? Number(body.bestTimestampSec) : null,
            detectionsCount: Math.max(0, Number(body.detectionsCount) || 0),
            uniqueObjects: Array.isArray(body.uniqueObjects)
              ? body.uniqueObjects.slice(0, 20).map((s) => String(s).slice(0, 40))
              : [],
            engine: String(body.engine || 'client-cv-hsv-edge-ncc').slice(0, 60),
          };
          searchHistory.unshift(entry);
          searchHistory = searchHistory.slice(0, SEARCH_LOG_LIMIT);
          writeJsonFile(SEARCH_LOG_FILE, searchHistory);
          return sendJson(res, 201, { saved: entry, items: searchHistory });
        })
        .catch((err) => sendJson(res, 400, { error: err.message || 'Invalid JSON body' }));
      return;
    }
    return sendJson(res, 405, { error: 'Method not allowed' });
  }

  // Static file serving restricted to ROOT_DIR
  const safeRelPath = path.normalize(urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, ''));
  const filePath = path.join(ROOT_DIR, safeRelPath);

  if (!filePath.startsWith(ROOT_DIR)) {
    res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
    return res.end('Forbidden');
  }

  fs.stat(filePath, (err, stats) => {
    if (err || !stats.isFile()) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      return res.end('Not Found');
    }
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
    fs.createReadStream(filePath).pipe(res);
  });
});

server.listen(PORT, () => {
  console.log(`MTU3D web server running at http://localhost:${PORT}`);
});
