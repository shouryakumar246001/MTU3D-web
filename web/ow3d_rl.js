(() => {
  // 8-D semantic-geometry descriptors matching server.js BASE_OW3D_PROTOTYPES
  // [height, width, aspect_symmetry, rigidity, surface_texture, curvature, indoor_prior, novelty_basis]
  const OBJECT_CATALOG = [
    // Known Base Categories (in initial memory bank)
    { id: 'chair', name: 'Wooden Chair', category: 'chair', knownBase: true, shape: 'chair', vec: [0.62, 0.45, 0.72, 0.85, 0.35, 0.25, 0.96, 0.20] },
    { id: 'table', name: 'Dining Table', category: 'table', knownBase: true, shape: 'table', vec: [0.48, 0.88, 0.92, 0.94, 0.40, 0.12, 0.94, 0.18] },
    { id: 'sofa', name: 'Lounge Sofa', category: 'sofa', knownBase: true, shape: 'sofa', vec: [0.50, 0.94, 0.78, 0.28, 0.72, 0.58, 0.97, 0.22] },
    { id: 'lamp', name: 'Floor Lamp', category: 'lamp', knownBase: true, shape: 'lamp', vec: [0.84, 0.24, 0.95, 0.76, 0.30, 0.65, 0.90, 0.32] },
    { id: 'bookshelf', name: 'Tall Bookshelf', category: 'bookshelf', knownBase: true, shape: 'bookshelf', vec: [0.95, 0.66, 0.88, 0.92, 0.58, 0.10, 0.92, 0.28] },
    { id: 'plant', name: 'Potted Plant', category: 'potted plant', knownBase: true, shape: 'plant', vec: [0.68, 0.42, 0.55, 0.35, 0.92, 0.78, 0.86, 0.40] },
    // Unseen Open-World Objects (initially flagged UNKNOWN -> user can teach CL Memory!)
    { id: 'drone', name: 'Quadcopter Drone', category: 'quadcopter drone', knownBase: false, shape: 'drone', vec: [0.18, 0.86, 0.96, 0.82, 0.22, 0.84, 0.18, 0.96] },
    { id: 'telescope', name: 'Tripod Telescope', category: 'telescope', knownBase: false, shape: 'telescope', vec: [0.88, 0.38, 0.40, 0.94, 0.18, 0.90, 0.34, 0.92] },
    { id: 'espresso', name: 'Espresso Machine', category: 'espresso machine', knownBase: false, shape: 'machine', vec: [0.42, 0.44, 0.60, 0.96, 0.15, 0.32, 0.80, 0.88] },
    { id: 'robotarm', name: '6-DOF Robot Arm', category: 'robot arm', knownBase: false, shape: 'robotarm', vec: [0.82, 0.52, 0.22, 0.98, 0.12, 0.72, 0.45, 0.98] },
    { id: 'vrheadset', name: 'Spatial VR Headset', category: 'vr headset', knownBase: false, shape: 'headset', vec: [0.20, 0.38, 0.85, 0.68, 0.28, 0.94, 0.55, 0.95] },
  ];

  // 6 Discrete Next-Best-View (NBV) spherical actions for DRL policy
  const VIEWPOINTS = [
    { id: 0, name: 'Front', yaw: 0.0, pitch: 0.25 },
    { id: 1, name: 'Right 65°', yaw: 1.15, pitch: 0.28 },
    { id: 2, name: 'Back 180°', yaw: Math.PI, pitch: 0.3 },
    { id: 3, name: 'Left -65°', yaw: -1.15, pitch: 0.28 },
    { id: 4, name: 'Top-Front', yaw: 0.45, pitch: 0.92 },
    { id: 5, name: 'Rear-High', yaw: -2.2, pitch: 0.78 },
  ];

  function escapeHtml(s) {
    return String(s ?? '')
      .replace(/&/g, '&amp;').replace(/</g, '&lt;')
      .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function normVec(v) {
    const n = Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1;
    return v.map((x) => x / n);
  }

  function cosine(a, b) {
    let d = 0, na = 0, nb = 0;
    for (let i = 0; i < Math.min(a.length, b.length); i++) {
      d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i];
    }
    return na && nb ? d / Math.sqrt(na * nb) : 0;
  }

  function seededRand(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  function addBoxPoints(pts, rand, cx, cy, cz, sx, sy, sz, count) {
    for (let i = 0; i < count; i++) {
      const f = Math.floor(rand() * 6);
      let x = (rand() - 0.5) * sx;
      let y = (rand() - 0.5) * sy;
      let z = (rand() - 0.5) * sz;
      if (f === 0) x = -sx / 2; else if (f === 1) x = sx / 2;
      else if (f === 2) y = -sy / 2; else if (f === 3) y = sy / 2;
      else if (f === 4) z = -sz / 2; else z = sz / 2;
      pts.push({ x: cx + x, y: cy + y, z: cz + z });
    }
  }

  function addCylPoints(pts, rand, cx, cy, cz, r, h, count, axis = 'y') {
    for (let i = 0; i < count; i++) {
      const a = rand() * Math.PI * 2;
      const t = (rand() - 0.5) * h;
      const rad = r * (0.85 + rand() * 0.15);
      if (axis === 'y') pts.push({ x: cx + Math.cos(a) * rad, y: cy + t, z: cz + Math.sin(a) * rad });
      else if (axis === 'z') pts.push({ x: cx + Math.cos(a) * rad, y: cy + Math.sin(a) * rad, z: cz + t });
      else pts.push({ x: cx + t, y: cy + Math.cos(a) * rad, z: cz + Math.sin(a) * rad });
    }
  }

  function generatePointCloud(shape) {
    const rand = seededRand(shape.split('').reduce((a, c) => a * 31 + c.charCodeAt(0), 7));
    const pts = [];
    if (shape === 'chair') {
      addBoxPoints(pts, rand, 0, -0.05, 0, 0.72, 0.08, 0.72, 95); // seat
      addBoxPoints(pts, rand, 0, 0.42, -0.32, 0.72, 0.85, 0.08, 95); // backrest
      for (const sx of [-0.3, 0.3]) for (const sz of [-0.3, 0.3]) addBoxPoints(pts, rand, sx, -0.45, sz, 0.07, 0.75, 0.07, 24);
    } else if (shape === 'table') {
      addBoxPoints(pts, rand, 0, 0.25, 0, 1.4, 0.1, 0.85, 160);
      for (const sx of [-0.6, 0.6]) for (const sz of [-0.34, 0.34]) addBoxPoints(pts, rand, sx, -0.22, sz, 0.09, 0.86, 0.09, 32);
    } else if (shape === 'sofa') {
      addBoxPoints(pts, rand, 0, -0.15, 0.08, 1.55, 0.35, 0.72, 130);
      addBoxPoints(pts, rand, 0, 0.22, -0.26, 1.55, 0.56, 0.18, 95);
      addBoxPoints(pts, rand, -0.74, 0.04, 0, 0.18, 0.46, 0.72, 36);
      addBoxPoints(pts, rand, 0.74, 0.04, 0, 0.18, 0.46, 0.72, 36);
    } else if (shape === 'lamp') {
      addCylPoints(pts, rand, 0, -0.7, 0, 0.28, 0.08, 55);
      addCylPoints(pts, rand, 0, 0, 0, 0.04, 1.35, 85);
      addCylPoints(pts, rand, 0, 0.66, 0, 0.34, 0.38, 145);
    } else if (shape === 'bookshelf') {
      addBoxPoints(pts, rand, 0, 0, 0, 0.95, 1.55, 0.36, 180);
      for (const sy of [-0.45, 0, 0.45]) addBoxPoints(pts, rand, 0, sy, 0.02, 0.88, 0.05, 0.32, 32);
    } else if (shape === 'plant') {
      addCylPoints(pts, rand, 0, -0.45, 0, 0.28, 0.45, 80);
      for (let i = 0; i < 200; i++) {
        const a = rand() * Math.PI * 2;
        const r = Math.pow(rand(), 0.55) * 0.52;
        const y = 0.05 + rand() * 0.75;
        pts.push({ x: Math.cos(a) * r, y, z: Math.sin(a) * r });
      }
    } else if (shape === 'drone') {
      addBoxPoints(pts, rand, 0, 0, 0, 0.45, 0.14, 0.45, 70);
      for (const sx of [-0.58, 0.58]) for (const sz of [-0.58, 0.58]) {
        addCylPoints(pts, rand, sx, 0.1, sz, 0.26, 0.04, 42);
        addBoxPoints(pts, rand, sx * 0.55, 0.02, sz * 0.55, 0.52, 0.06, 0.06, 14);
      }
    } else if (shape === 'telescope') {
      addCylPoints(pts, rand, 0, 0.42, 0, 0.14, 1.18, 130, 'z');
      for (const a of [0, 2.09, 4.18]) {
        for (let i = 0; i < 50; i++) {
          const t = rand();
          pts.push({ x: Math.cos(a) * t * 0.55, y: 0.3 - t * 1.05, z: Math.sin(a) * t * 0.55 });
        }
      }
    } else if (shape === 'machine') {
      addBoxPoints(pts, rand, 0, -0.05, -0.1, 0.66, 0.85, 0.6, 145);
      addBoxPoints(pts, rand, 0, -0.38, 0.28, 0.64, 0.14, 0.34, 55);
      addCylPoints(pts, rand, -0.14, -0.2, 0.28, 0.1, 0.2, 35);
      addCylPoints(pts, rand, 0.14, 0.12, 0.24, 0.08, 0.18, 35);
    } else if (shape === 'robotarm') {
      addCylPoints(pts, rand, 0, -0.62, 0, 0.34, 0.22, 60);
      addBoxPoints(pts, rand, 0.1, -0.15, 0, 0.16, 0.78, 0.16, 75);
      addBoxPoints(pts, rand, 0.38, 0.32, 0, 0.68, 0.14, 0.14, 70);
      addCylPoints(pts, rand, 0.72, 0.26, 0, 0.12, 0.26, 50);
    } else {
      // VR headset
      addBoxPoints(pts, rand, 0, 0, 0.22, 0.72, 0.36, 0.32, 130);
      addCylPoints(pts, rand, 0, 0, -0.18, 0.36, 0.08, 95);
      addBoxPoints(pts, rand, 0, 0.22, -0.05, 0.12, 0.06, 0.55, 38);
    }

    // Assign spatial patch tokens (12 patches) + initial unobserved status
    const patches = [];
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * Math.PI * 2;
      patches.push({ x: Math.cos(a) * 0.45, y: ((i % 3) - 1) * 0.35, z: Math.sin(a) * 0.45 });
    }
    return pts.map((p) => {
      let bestP = 0, bestD = Infinity;
      for (let i = 0; i < patches.length; i++) {
        const d = Math.hypot(p.x - patches[i].x, p.y - patches[i].y, p.z - patches[i].z);
        if (d < bestD) { bestD = d; bestP = i; }
      }
      return { ...p, patchId: bestP, seen: false };
    });
  }

  function initOW3DLab() {
    const root = document.getElementById('open-world-rl');
    if (!root) return;

    const objSelect = document.getElementById('ow-object-select');
    const imgInput = document.getElementById('ow-img-input');
    const imgDrop = document.getElementById('ow-img-drop');
    const imgPreviewWrap = document.getElementById('ow-img-preview-wrap');
    const imgPreview = document.getElementById('ow-img-preview');
    const imgNameEl = document.getElementById('ow-img-name');
    const imgStatusEl = document.getElementById('ow-img-status');
    const threshSlider = document.getElementById('ow-thresh');
    const threshVal = document.getElementById('ow-thresh-val');
    const ewcToggle = document.getElementById('ow-ewc-toggle');
    const btnRunEp = document.getElementById('ow-btn-run');
    const btnStep = document.getElementById('ow-btn-step');
    const btnResetObj = document.getElementById('ow-btn-reset-obj');
    const pctCanvas = document.getElementById('ow-pct-canvas');
    const pctCtx = pctCanvas.getContext('2d');
    const rewardCanvas = document.getElementById('ow-reward-canvas');
    const rewardCtx = rewardCanvas.getContext('2d');
    const vpListEl = document.getElementById('ow-vp-list');
    const simListEl = document.getElementById('ow-sim-list');
    const predBannerEl = document.getElementById('ow-pred-banner');
    const learnInput = document.getElementById('ow-learn-input');
    const btnLearn = document.getElementById('ow-btn-learn');
    const btnResetMem = document.getElementById('ow-btn-reset-mem');
    const logListEl = document.getElementById('ow-log-list');

    const kpiKnown = document.getElementById('ow-kpi-known');
    const kpiNovel = document.getElementById('ow-kpi-novel');
    const kpiRetention = document.getElementById('ow-kpi-retention');
    const kpiReplay = document.getElementById('ow-kpi-replay');
    const kpiCov = document.getElementById('ow-kpi-cov');
    const kpiEntropy = document.getElementById('ow-kpi-entropy');

    const state = {
      selectedObj: OBJECT_CATALOG[6], // Start on unseen "Quadcopter Drone" to showcase unknown detection!
      pts: [],
      yaw: 0.45,
      pitch: 0.32,
      targetYaw: 0.45,
      targetPitch: 0.32,
      visitedViews: new Set(),
      activeView: 0,
      stepCount: 0,
      rewards: [],
      qValues: VIEWPOINTS.map(() => 0.45),
      attentionPatch: 0,
      memory: { prototypes: [], knownClasses: 6, novelCategoriesLearned: 0, retentionPct: 100, forgettingPct: 0, replayBufferSize: 202, learningLog: [] },
      threshold: 0.90,
      running: false,
      timer: null,
      dragging: false,
      lastMouse: null,
    };

    // Populate selector
    objSelect.innerHTML = [
      `<optgroup label="Unseen / Open-World Objects (Initially Unknown)">
        ${OBJECT_CATALOG.filter((o) => !o.knownBase).map((o) => `<option value="${o.id}" ${o.id === state.selectedObj.id ? 'selected' : ''}>${o.name} (Novel)</option>`).join('')}
      </optgroup>`,
      `<optgroup label="Known Base Categories (In Memory Bank)">
        ${OBJECT_CATALOG.filter((o) => o.knownBase).map((o) => `<option value="${o.id}">${o.name} (Base)</option>`).join('')}
      </optgroup>`,
    ].join('');

    function computeCurrentEmbedding() {
      const cov = state.pts.length ? state.pts.filter((p) => p.seen).length / state.pts.length : 0;
      const base = state.selectedObj.vec;
      // Partially observed point cloud injects realistic view-uncertainty noise
      const noiseScale = Math.max(0, (1 - cov) * 0.22);
      const noisy = base.map((v, i) => Math.max(0.02, v + Math.sin(i * 2.1 + state.stepCount) * noiseScale));
      return normVec(noisy);
    }

    function classifyNow() {
      const emb = computeCurrentEmbedding();
      const protos = state.memory.prototypes || [];
      const ranked = protos
        .map((p) => ({ label: p.label, isBase: p.isBase, sim: cosine(emb, p.vec) }))
        .sort((a, b) => b.sim - a.sim);
      const best = ranked[0] || { label: 'none', sim: 0 };
      const isUnknown = best.sim < state.threshold;
      const novelty = Math.max(0, Math.min(1, 1 - best.sim));

      // Normalized softmax entropy across prototypes
      let entropy = 1;
      if (ranked.length > 1) {
        const logits = ranked.map((r) => Math.exp(r.sim * 12));
        const sumL = logits.reduce((a, b) => a + b, 0) || 1;
        const probs = logits.map((x) => x / sumL);
        entropy = -probs.reduce((s, p) => s + p * Math.log(Math.max(1e-8, p)), 0) / Math.log(ranked.length);
      }
      return { emb, ranked, best, isUnknown, novelty, entropy };
    }

    function observeFromViewpoint(vp) {
      const cosY = Math.cos(vp.yaw), sinY = Math.sin(vp.yaw);
      const cosP = Math.cos(vp.pitch), sinP = Math.sin(vp.pitch);
      const camDir = { x: sinY * cosP, y: sinP, z: cosY * cosP };
      let newlySeen = 0;
      let dominantPatch = 0;
      let maxDot = -9;

      for (const p of state.pts) {
        const len = Math.hypot(p.x, p.y, p.z) || 1;
        const dot = (p.x * camDir.x + p.y * camDir.y + p.z * camDir.z) / len;
        if (dot > -0.18) {
          if (!p.seen) { p.seen = true; newlySeen++; }
          if (dot > maxDot) { maxDot = dot; dominantPatch = p.patchId; }
        }
      }
      state.attentionPatch = dominantPatch;
      return newlySeen / Math.max(1, state.pts.length);
    }

    function getCoverage() {
      return state.pts.length ? state.pts.filter((p) => p.seen).length / state.pts.length : 0;
    }

    function renderPointCloud() {
      const W = pctCanvas.width;
      const H = pctCanvas.height;
      pctCtx.clearRect(0, 0, W, H);
      pctCtx.fillStyle = '#070709';
      pctCtx.fillRect(0, 0, W, H);

      // Subtle reference grid floor
      pctCtx.strokeStyle = 'rgba(255,255,255,0.045)';
      pctCtx.lineWidth = 1;
      for (let g = -4; g <= 4; g++) {
        pctCtx.beginPath();
        pctCtx.moveTo(W * 0.1 + ((g + 4) / 8) * W * 0.8, H * 0.78);
        pctCtx.lineTo(W * 0.25 + ((g + 4) / 8) * W * 0.5, H * 0.62);
        pctCtx.stroke();
      }

      const cosY = Math.cos(state.yaw), sinY = Math.sin(state.yaw);
      const cosP = Math.cos(state.pitch), sinP = Math.sin(state.pitch);
      const scale = Math.min(W, H) * 0.62;

      const projected = state.pts.map((p) => {
        const x1 = p.x * cosY - p.z * sinY;
        const z1 = p.x * sinY + p.z * cosY;
        const y2 = p.y * cosP - z1 * sinP;
        const z2 = p.y * sinP + z1 * cosP;
        const persp = 2.6 / (2.6 - z2 * 0.65);
        return {
          sx: W / 2 + x1 * scale * persp,
          sy: H / 2 - y2 * scale * persp,
          z: z2,
          seen: p.seen,
          patchId: p.patchId,
          rgb: p.rgb || null,
          r: Math.max(1.4, (p.seen ? 2.8 : 1.7) * persp),
        };
      });

      // Draw Transformer self-attention arcs between anchor patch centroid & correlated patches
      const centroids = [];
      for (let i = 0; i < 12; i++) {
        const group = projected.filter((p) => p.patchId === i);
        if (!group.length) continue;
        centroids.push({
          id: i,
          x: group.reduce((s, p) => s + p.sx, 0) / group.length,
          y: group.reduce((s, p) => s + p.sy, 0) / group.length,
          seenFrac: group.filter((p) => p.seen).length / group.length,
        });
      }
      const anchor = centroids.find((c) => c.id === state.attentionPatch) || centroids[0];
      if (anchor) {
        for (const c of centroids) {
          if (c.id === anchor.id) continue;
          const attnW = Math.max(0.08, c.seenFrac * 0.32);
          pctCtx.strokeStyle = `rgba(245, 245, 247, ${attnW})`;
          pctCtx.lineWidth = c.seenFrac > 0.5 ? 1.2 : 0.7;
          pctCtx.beginPath();
          pctCtx.moveTo(anchor.x, anchor.y);
          pctCtx.quadraticCurveTo((anchor.x + c.x) / 2, (anchor.y + c.y) / 2 - 18, c.x, c.y);
          pctCtx.stroke();
        }
      }

      // Depth-sorted point cloud rendering (renders real RGB colors for uploaded images!)
      projected.sort((a, b) => a.z - b.z);
      for (const p of projected) {
        if (p.seen) {
          if (p.rgb) {
            const isFocus = p.patchId === state.attentionPatch;
            pctCtx.fillStyle = isFocus
              ? '#ffffff'
              : `rgba(${p.rgb[0]},${p.rgb[1]},${p.rgb[2]},0.95)`;
          } else {
            const lum = Math.min(255, Math.max(145, Math.round(190 + p.z * 55)));
            const isFocus = p.patchId === state.attentionPatch;
            pctCtx.fillStyle = isFocus ? '#ffffff' : `rgba(${lum},${lum},${lum},0.92)`;
          }
        } else {
          pctCtx.fillStyle = 'rgba(113,113,122,0.34)';
        }
        pctCtx.beginPath();
        pctCtx.arc(p.sx, p.sy, p.r, 0, Math.PI * 2);
        pctCtx.fill();
      }

      // Corner HUD
      const covPct = Math.round(getCoverage() * 100);
      pctCtx.fillStyle = 'rgba(245,245,247,0.85)';
      pctCtx.font = '11px SFMono-Regular, Consolas, monospace';
      pctCtx.fillText(`PCT TOKENS: 12 · PTS: ${state.pts.length} · COV: ${covPct}%`, 14, 22);
      pctCtx.fillStyle = 'rgba(161,161,170,0.85)';
      pctCtx.fillText(`DRAG TO ORBIT · VIEW: ${VIEWPOINTS[state.activeView].name.toUpperCase()}`, 14, H - 14);
    }

    function renderRewardChart() {
      const W = rewardCanvas.width;
      const H = rewardCanvas.height;
      rewardCtx.clearRect(0, 0, W, H);
      rewardCtx.fillStyle = '#070709';
      rewardCtx.fillRect(0, 0, W, H);

      rewardCtx.strokeStyle = 'rgba(255,255,255,0.06)';
      for (let i = 1; i <= 3; i++) {
        const y = (H * i) / 4;
        rewardCtx.beginPath(); rewardCtx.moveTo(0, y); rewardCtx.lineTo(W, y); rewardCtx.stroke();
      }

      if (!state.rewards.length) {
        rewardCtx.fillStyle = '#71717a';
        rewardCtx.font = '11px SFMono-Regular, Consolas, monospace';
        rewardCtx.fillText('Run RL Episode or Step NBV to plot cumulative reward', 14, H / 2 + 4);
        return;
      }

      const cum = [];
      let sum = 0;
      for (const r of state.rewards) { sum += r; cum.push(sum); }
      const maxR = Math.max(1.2, ...cum);
      const minR = Math.min(0, ...cum);
      const span = Math.max(0.5, maxR - minR);

      rewardCtx.strokeStyle = '#f5f5f7';
      rewardCtx.lineWidth = 2;
      rewardCtx.beginPath();
      cum.forEach((v, idx) => {
        const x = 18 + (cum.length === 1 ? (W - 36) / 2 : (idx / (cum.length - 1)) * (W - 36));
        const y = H - 18 - ((v - minR) / span) * (H - 36);
        if (idx === 0) rewardCtx.moveTo(x, y); else rewardCtx.lineTo(x, y);
      });
      rewardCtx.stroke();

      cum.forEach((v, idx) => {
        const x = 18 + (cum.length === 1 ? (W - 36) / 2 : (idx / (cum.length - 1)) * (W - 36));
        const y = H - 18 - ((v - minR) / span) * (H - 36);
        rewardCtx.fillStyle = '#ffffff';
        rewardCtx.beginPath(); rewardCtx.arc(x, y, 3.2, 0, Math.PI * 2); rewardCtx.fill();
      });

      rewardCtx.fillStyle = '#d4d4d8';
      rewardCtx.font = '10px SFMono-Regular, Consolas, monospace';
      rewardCtx.fillText(`CUMULATIVE R: ${sum.toFixed(2)}`, 12, 16);
    }

    function renderUI() {
      const cls = classifyNow();
      const covPct = Math.round(getCoverage() * 100);

      kpiKnown.textContent = String(state.memory.knownClasses ?? 6);
      kpiNovel.textContent = String(state.memory.novelCategoriesLearned ?? 0);
      kpiRetention.textContent = `${Number(state.memory.retentionPct ?? 100).toFixed(1)}%`;
      kpiReplay.textContent = String(state.memory.replayBufferSize ?? 0);
      kpiCov.textContent = `${covPct}%`;
      kpiEntropy.textContent = cls.entropy.toFixed(2);

      // Prediction / Unknown rejection banner
      if (cls.isUnknown) {
        predBannerEl.className = 'ow-pred-banner is-unknown';
        predBannerEl.innerHTML = `
          <div>
            <strong>UNKNOWN CATEGORY FLAGGED</strong>
            <span>Nearest known: "${escapeHtml(cls.best.label)}" (cos ${cls.best.sim.toFixed(3)} &lt; τ ${state.threshold.toFixed(2)}) · Novelty ${(cls.novelty * 100).toFixed(0)}%</span>
          </div>
          <span class="pill">Ready to Learn</span>`;
        if (!learnInput.value) learnInput.value = state.selectedObj.category;
      } else {
        predBannerEl.className = 'ow-pred-banner is-known';
        predBannerEl.innerHTML = `
          <div>
            <strong>RECOGNIZED: ${escapeHtml(cls.best.label.toUpperCase())}</strong>
            <span>Cosine similarity ${cls.best.sim.toFixed(3)} ≥ τ ${state.threshold.toFixed(2)} · Continual memory match</span>
          </div>
          <span class="pill lime">Known</span>`;
      }

      // Viewpoint policy action list
      const maxQ = Math.max(0.01, ...state.qValues);
      vpListEl.innerHTML = VIEWPOINTS.map((vp, idx) => {
        const visited = state.visitedViews.has(idx);
        const pct = Math.round((state.qValues[idx] / maxQ) * 100);
        return `<button type="button" class="ow-vp-row ${idx === state.activeView ? 'active' : ''}" data-vp="${idx}">
          <span>${vp.name}${visited ? ' · seen' : ''}</span>
          <div class="ow-vp-track"><i style="width:${Math.max(10, pct)}%"></i></div>
          <small>Q=${state.qValues[idx].toFixed(2)}</small>
        </button>`;
      }).join('');

      // Similarity bars against CLIP-style prototype memory bank
      simListEl.innerHTML = cls.ranked.slice(0, 8).map((r) => {
        const pct = Math.max(2, Math.round(r.sim * 100));
        const pass = r.sim >= state.threshold;
        return `<div class="ow-sim-row ${pass ? 'is-pass' : ''}">
          <span>${escapeHtml(r.label)}${r.isBase ? '' : ' *'}</span>
          <div class="ow-vp-track"><i style="width:${pct}%"></i></div>
          <small>${r.sim.toFixed(2)}</small>
        </div>`;
      }).join('');

      // Continual learning log
      const logs = state.memory.learningLog || [];
      logListEl.innerHTML = logs.slice(0, 6).map((l) => `
        <div class="ow-log-row">
          <span class="vf-hist-tag">${escapeHtml(l.event)}</span>
          <strong>${escapeHtml(l.label)}</strong>
          <span>${escapeHtml(l.detail)}</span>
          <small>${Number(l.retentionPct ?? 100).toFixed(1)}%</small>
        </div>`).join('');

      renderPointCloud();
      renderRewardChart();
    }

    function takeRLStep(forcedVpIdx = null) {
      const beforeCls = classifyNow();
      let pick = forcedVpIdx;
      if (pick === null) {
        // UCB-style exploration policy preferring unseen viewpoints with highest Q-value
        let bestScore = -Infinity;
        for (let i = 0; i < VIEWPOINTS.length; i++) {
          const bonus = state.visitedViews.has(i) ? 0 : 0.65;
          const ucb = state.qValues[i] + bonus + Math.random() * 0.08;
          if (ucb > bestScore) { bestScore = ucb; pick = i; }
        }
      }

      const vp = VIEWPOINTS[pick];
      state.activeView = pick;
      state.targetYaw = vp.yaw;
      state.targetPitch = vp.pitch;
      state.visitedViews.add(pick);
      state.stepCount += 1;

      const infoGain = observeFromViewpoint(vp);
      const afterCls = classifyNow();
      const entropyDrop = Math.max(0, beforeCls.entropy - afterCls.entropy);
      // R = α·InfoGain + β·NoveltyScore + γ·EntropyReduction - δ·StepCost
      const reward = 1.6 * infoGain + 0.9 * afterCls.novelty + 1.0 * entropyDrop - 0.08;
      state.rewards.push(reward);
      state.qValues[pick] = Number((state.qValues[pick] + 0.35 * (reward - state.qValues[pick])).toFixed(3));

      renderUI();
      return afterCls;
    }

    function stopEpisode() {
      state.running = false;
      btnRunEp.textContent = 'Run RL Episode';
      if (state.timer) { clearInterval(state.timer); state.timer = null; }
    }

    function resetObjectEpisode() {
      stopEpisode();
      state.pts = state.selectedObj.customPts
        ? state.selectedObj.customPts.map((p) => ({ ...p, seen: false }))
        : generatePointCloud(state.selectedObj.shape);
      state.visitedViews = new Set();
      state.activeView = 0;
      state.stepCount = 0;
      state.rewards = [];
      state.qValues = VIEWPOINTS.map(() => 0.45);
      observeFromViewpoint(VIEWPOINTS[0]);
      state.visitedViews.add(0);
      learnInput.value = state.selectedObj.knownBase ? '' : state.selectedObj.category;
      renderUI();
    }

    // Real 2D Image -> 3D RGB Point Cloud + 8-D Semantic-Geometry Descriptor
    function buildPointCloudFromImage(img) {
      const workW = 96;
      const workH = Math.max(48, Math.round((img.height / Math.max(1, img.width)) * workW));
      const c = document.createElement('canvas');
      c.width = workW;
      c.height = workH;
      const ctx = c.getContext('2d');
      ctx.drawImage(img, 0, 0, workW, workH);
      const { data } = ctx.getImageData(0, 0, workW, workH);

      // Estimate background color from image corners
      const cornerCoords = [[1, 1], [workW - 2, 1], [1, workH - 2], [workW - 2, workH - 2]];
      let bgR = 0, bgG = 0, bgB = 0;
      for (const [cx, cy] of cornerCoords) {
        const idx = (cy * workW + cx) * 4;
        bgR += data[idx]; bgG += data[idx + 1]; bgB += data[idx + 2];
      }
      bgR /= 4; bgG /= 4; bgB /= 4;

      const pts = [];
      let edgeSum = 0, satSum = 0, lumSum = 0, lumSq = 0, fgCount = 0;
      let minX = workW, maxX = 0, minY = workH, maxY = 0;
      const step = Math.max(2, Math.floor(Math.sqrt((workW * workH) / 340)));

      for (let y = 1; y < workH - 1; y += step) {
        for (let x = 1; x < workW - 1; x += step) {
          const idx = (y * workW + x) * 4;
          const r = data[idx], g = data[idx + 1], b = data[idx + 2];
          const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;

          const idxR = (y * workW + (x + 1)) * 4;
          const idxD = ((y + 1) * workW + x) * 4;
          const lumR = (0.299 * data[idxR] + 0.587 * data[idxR + 1] + 0.114 * data[idxR + 2]) / 255;
          const lumD = (0.299 * data[idxD] + 0.587 * data[idxD + 1] + 0.114 * data[idxD + 2]) / 255;
          const grad = Math.hypot(lumR - lum, lumD - lum);

          const bgDist = Math.hypot(r - bgR, g - bgG, b - bgB) / 441.67;
          const nx = (x / workW - 0.5) * 1.9;
          const ny = -(y / workH - 0.5) * (1.9 * (workH / workW));
          const radial = Math.max(0, 1 - Math.hypot(x / workW - 0.5, y / workH - 0.5) * 1.55);

          // Foreground relief estimation (keeps object silhouette + strong edges)
          const isFg = bgDist > 0.14 || grad > 0.08 || radial > 0.25;
          if (!isFg) continue;

          fgCount++;
          edgeSum += grad;
          lumSum += lum;
          lumSq += lum * lum;
          const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
          satSum += mx === 0 ? 0 : (mx - mn) / mx;
          if (x < minX) minX = x; if (x > maxX) maxX = x;
          if (y < minY) minY = y; if (y > maxY) maxY = y;

          const zFront = (lum * 0.42 + grad * 0.9 + radial * 0.45) - 0.35;
          // Mirror subtle back-shell point so 360° orbit has real 3D volume
          pts.push({ x: nx, y: ny, z: zFront, rgb: [r, g, b] });
          if (pts.length < 440 && (fgCount % 3 === 0)) {
            pts.push({ x: nx * 0.92, y: ny * 0.92, z: -Math.abs(zFront) * 0.55 - 0.12, rgb: [Math.round(r * 0.72), Math.round(g * 0.72), Math.round(b * 0.72)] });
          }
        }
      }

      // Assign 12 spatial Transformer patch tokens
      const patches = [];
      for (let i = 0; i < 12; i++) {
        const a = (i / 12) * Math.PI * 2;
        patches.push({ x: Math.cos(a) * 0.45, y: ((i % 3) - 1) * 0.35, z: Math.sin(a) * 0.45 });
      }
      const cloud = pts.map((p) => {
        let bestP = 0, bestD = Infinity;
        for (let i = 0; i < patches.length; i++) {
          const d = Math.hypot(p.x - patches[i].x, p.y - patches[i].y, p.z - patches[i].z);
          if (d < bestD) { bestD = d; bestP = i; }
        }
        return { ...p, patchId: bestP, seen: false };
      });

      const n = Math.max(1, fgCount);
      const meanLum = lumSum / n;
      const lumStd = Math.sqrt(Math.max(0, lumSq / n - meanLum * meanLum));
      const boxW = Math.max(0.15, (maxX - minX) / workW);
      const boxH = Math.max(0.15, (maxY - minY) / workH);
      const meanEdge = Math.min(1, (edgeSum / n) * 4.5);
      const meanSat = satSum / n;
      const aspectSym = Math.min(1, Math.min(boxW, boxH) / Math.max(boxW, boxH));

      const vec = normVec([
        boxH,
        boxW,
        aspectSym,
        Math.min(1, 0.35 + meanEdge * 0.65),
        Math.min(1, lumStd * 2.2),
        Math.min(1, 0.25 + meanSat * 0.8),
        Math.min(1, 0.45 + meanLum * 0.45),
        Math.min(1, 0.65 + (1 - aspectSym) * 0.35),
      ]);

      return { cloud, vec };
    }

    async function tryAutoSuggestLabel(imgEl) {
      try {
        if (!window.cocoSsd) return null;
        const model = await window.cocoSsd.load({ base: 'mobilenet_v2' });
        const preds = await model.detect(imgEl, 3, 0.25);
        if (preds && preds.length) {
          preds.sort((a, b) => b.score - a.score);
          return { label: preds[0].class.toLowerCase(), score: preds[0].score };
        }
      } catch {}
      return null;
    }

    async function handleUploadedImage(file) {
      if (!file || !file.type.startsWith('image/')) return;
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.onload = async () => {
        imgPreview.src = url;
        imgNameEl.textContent = file.name;
        imgStatusEl.textContent = 'Lifting image → 3D point cloud…';
        imgPreviewWrap.hidden = false;

        const { cloud, vec } = buildPointCloudFromImage(img);
        const suggestedName = file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim().toLowerCase().slice(0, 32) || 'uploaded object';

        const uploadedObj = {
          id: 'uploaded_ow3d',
          name: `Uploaded: ${file.name}`,
          category: suggestedName,
          knownBase: false,
          shape: 'uploaded',
          vec,
          customPts: cloud,
        };

        const idx = OBJECT_CATALOG.findIndex((o) => o.id === 'uploaded_ow3d');
        if (idx >= 0) OBJECT_CATALOG[idx] = uploadedObj;
        else OBJECT_CATALOG.unshift(uploadedObj);

        let opt = objSelect.querySelector('option[value="uploaded_ow3d"]');
        if (!opt) {
          opt = document.createElement('option');
          opt.value = 'uploaded_ow3d';
          objSelect.insertBefore(opt, objSelect.firstChild);
        }
        opt.textContent = `Uploaded: ${file.name} (${cloud.length} pts)`;
        objSelect.value = 'uploaded_ow3d';
        state.selectedObj = uploadedObj;

        resetObjectEpisode();
        imgStatusEl.textContent = `${cloud.length} 3D pts lifted · Checking AI label…`;

        // Try neural label suggestion via COCO-SSD if loaded in browser
        const aiHint = await tryAutoSuggestLabel(img);
        if (aiHint) {
          uploadedObj.category = aiHint.label;
          learnInput.value = aiHint.label;
          imgStatusEl.textContent = `${cloud.length} 3D pts · AI hint: ${aiHint.label} (${Math.round(aiHint.score * 100)}%)`;
        } else {
          learnInput.value = suggestedName;
          imgStatusEl.textContent = `${cloud.length} 3D pts · Ready for RL exploration`;
        }
        renderUI();
        setTimeout(() => URL.revokeObjectURL(url), 5000);
      };
      img.onerror = () => {
        imgStatusEl.textContent = 'Could not decode image file.';
        URL.revokeObjectURL(url);
      };
      img.src = url;
    }

    async function runEpisode() {
      if (state.running) { stopEpisode(); return; }
      resetObjectEpisode();
      state.running = true;
      btnRunEp.textContent = 'Stop Episode';

      let steps = 0;
      state.timer = setInterval(async () => {
        steps += 1;
        const cls = takeRLStep();
        if (steps >= 4 || getCoverage() >= 0.92) {
          stopEpisode();
          const totalR = state.rewards.reduce((a, b) => a + b, 0);
          try {
            const res = await fetch('/api/ow3d/episode', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                objectName: state.selectedObj.name,
                viewsTaken: state.visitedViews.size,
                totalReward: totalR,
                noveltyScore: cls.novelty,
                entropyDrop: Math.max(0, 1 - cls.entropy),
                outcome: cls.isUnknown ? 'UNKNOWN_FLAGGED' : `MATCH_${cls.best.label}`,
              }),
            });
            if (res.ok) { state.memory = await res.json(); renderUI(); }
          } catch {}
        }
      }, 650);
    }

    async function loadMemory() {
      try {
        const res = await fetch('/api/ow3d/memory');
        if (res.ok) state.memory = await res.json();
      } catch {}
      renderUI();
    }

    async function loadBenchmarkPanel() {
      const sourceEl = document.getElementById('ow-eval-source');
      const metricsEl = document.getElementById('ow-metrics-grid');
      const noteEl = document.getElementById('ow-eval-note');
      const foundEl = document.getElementById('ow-foundation-list');
      const checkEl = document.getElementById('ow-checklist-grid');

      try {
        const [mRes, fRes, cRes] = await Promise.all([
          fetch('/api/ow3d/metrics'),
          fetch('/api/ow3d/foundation'),
          fetch('/api/ow3d/checklist'),
        ]);
        if (mRes.ok && metricsEl) {
          const r = await mRes.json();
          if (r.metrics) {
            const m = r.metrics;
            if (sourceEl) sourceEl.textContent = r.device || r.source;
            const cards = [
              { lbl: 'Base Acc (Before CL)', val: `${m.baseAccBeforePct}%` },
              { lbl: 'Base Acc (With EWC)', val: `${m.baseAccAfterEwcPct}%` },
              { lbl: 'Base Acc (No EWC)', val: `${m.baseAccAfterNaivePct}%` },
              { lbl: 'Novel Class Acc', val: `${m.novelAccPct}%` },
              { lbl: 'Unknown AUROC', val: Number(m.unknownAuroc).toFixed(4) },
              { lbl: 'Unknown FPR@95', val: Number(m.unknownFpr95).toFixed(4) },
              { lbl: 'Forgetting (EWC)', val: `${m.forgettingWithEwcPct}%` },
              { lbl: 'Forgetting (Naive)', val: `${m.forgettingWithoutEwcPct}%` },
              { lbl: 'RL vs Random Gain', val: `${m.rlRewardGainPct >= 0 ? '+' : ''}${m.rlRewardGainPct}%` },
            ];
            metricsEl.innerHTML = cards.map((c) => `
              <div class="ow-metric-tile">
                <span>${escapeHtml(c.lbl)}</span>
                <strong>${escapeHtml(c.val)}</strong>
              </div>`).join('');
            if (noteEl) noteEl.textContent = r.note || '';
          } else if (metricsEl) {
            if (sourceEl) sourceEl.textContent = 'Not evaluated yet';
            metricsEl.innerHTML = `<div class="ow-eval-note">${escapeHtml(r.message || '')}</div>`;
          }
        }
        if (fRes.ok && foundEl) {
          const f = await fRes.json();
          foundEl.innerHTML = (f.adapters || []).map((a) => `
            <div class="ow-found-row">
              <div>
                <strong>${escapeHtml(a.name)}</strong>
                <small>${escapeHtml(a.modality)} · ${a.embedDim}-D · <code>${escapeHtml(a.path)}</code></small>
              </div>
              <span class="vf-src-badge">${escapeHtml(a.status)}</span>
            </div>`).join('');
        }
        if (cRes.ok && checkEl) {
          const c = await cRes.json();
          checkEl.innerHTML = (c.items || []).map((it) => {
            const mark = it.state === 'done' ? '[x]' : it.state === 'partial' ? '[~]' : '[ ]';
            return `<div class="ow-check-row ${it.state === 'done' ? 'is-done' : ''}">
              <span class="ow-check-mark">${mark}</span>
              <div>
                <strong>${escapeHtml(it.label)}</strong>
                <small>${escapeHtml(it.detail)}</small>
              </div>
            </div>`;
          }).join('');
        }
      } catch {}
    }

    // Smooth orbit animation loop
    function animate() {
      if (!state.dragging) {
        state.yaw += (state.targetYaw - state.yaw) * 0.1;
        state.pitch += (state.targetPitch - state.pitch) * 0.1;
      }
      renderPointCloud();
      requestAnimationFrame(animate);
    }

    // Drag to orbit 3D point cloud
    pctCanvas.addEventListener('mousedown', (e) => { state.dragging = true; state.lastMouse = { x: e.clientX, y: e.clientY }; });
    window.addEventListener('mousemove', (e) => {
      if (!state.dragging || !state.lastMouse) return;
      state.yaw += (e.clientX - state.lastMouse.x) * 0.012;
      state.pitch = Math.max(-0.9, Math.min(1.2, state.pitch + (e.clientY - state.lastMouse.y) * 0.012));
      state.targetYaw = state.yaw;
      state.targetPitch = state.pitch;
      state.lastMouse = { x: e.clientX, y: e.clientY };
    });
    window.addEventListener('mouseup', () => { state.dragging = false; });

    // Events
    if (imgDrop && imgInput) {
      imgDrop.addEventListener('click', () => imgInput.click());
      imgInput.addEventListener('change', (e) => handleUploadedImage(e.target.files?.[0]));
      imgDrop.addEventListener('dragover', (e) => { e.preventDefault(); imgDrop.classList.add('drag'); });
      imgDrop.addEventListener('dragleave', () => imgDrop.classList.remove('drag'));
      imgDrop.addEventListener('drop', (e) => {
        e.preventDefault();
        imgDrop.classList.remove('drag');
        handleUploadedImage(e.dataTransfer.files?.[0]);
      });
    }

    objSelect.addEventListener('change', () => {
      state.selectedObj = OBJECT_CATALOG.find((o) => o.id === objSelect.value) || OBJECT_CATALOG[0];
      resetObjectEpisode();
    });
    threshSlider.addEventListener('input', () => {
      state.threshold = Number(threshSlider.value) / 100;
      threshVal.textContent = state.threshold.toFixed(2);
      renderUI();
    });
    btnRunEp.addEventListener('click', runEpisode);
    btnStep.addEventListener('click', () => takeRLStep());
    btnResetObj.addEventListener('click', resetObjectEpisode);

    vpListEl.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-vp]');
      if (!btn) return;
      takeRLStep(Number(btn.dataset.vp));
    });

    btnLearn.addEventListener('click', async () => {
      const label = (learnInput.value || state.selectedObj.category).trim().toLowerCase();
      if (label.length < 2) return;
      const emb = computeCurrentEmbedding();
      try {
        const res = await fetch('/api/ow3d/learn', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ label, vec: emb, ewcEnabled: ewcToggle.checked }),
        });
        if (res.ok) {
          state.memory = await res.json();
          learnInput.value = '';
          renderUI();
        }
      } catch {}
    });

    btnResetMem.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/ow3d/memory', { method: 'DELETE' });
        if (res.ok) { state.memory = await res.json(); renderUI(); }
      } catch {}
    });

    // Boot
    resetObjectEpisode();
    loadMemory();
    loadBenchmarkPanel();
    animate();
  }

  document.addEventListener('DOMContentLoaded', initOW3DLab);
})();
