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
let searchHistory = [];
let customTaxonomyItems = [];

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
      restApi: { label: 'REST APIs', ok: true, detail: '/api/paper, /api/status, /api/taxonomy, /api/search-log' },
      simEngine: { label: 'Multi-Model Room Scanner', ok: true, detail: 'COCO-SSD Mv2 + Tiling + MobileNet-1K + OWL-ViT' },
      repoSource: {
        label: 'MTU3D Source Modules',
        ok: fs.existsSync(path.join(ROOT_DIR, 'model', 'query3d_vle.py')),
        detail: `model/query3d_vle.py & ${getMergedTaxonomy().totalItems}-item taxonomy`,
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
