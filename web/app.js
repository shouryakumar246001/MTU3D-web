(() => {
  const GRID_W = 24;
  const GRID_H = 18;
  const FOV = Math.PI / 2;
  const MAX_RANGE = 8.5;

  const SCENES = {
    apartment: {
      name: 'Apartment Suite',
      start: { x: 2.5, y: 2.5, angle: 0.3 },
      walls: [
        ...Array.from({ length: GRID_W }, (_, x) => [x, 0]),
        ...Array.from({ length: GRID_W }, (_, x) => [x, GRID_H - 1]),
        ...Array.from({ length: GRID_H }, (_, y) => [0, y]),
        ...Array.from({ length: GRID_H }, (_, y) => [GRID_W - 1, y]),
        [8, 1], [8, 2], [8, 3], [8, 6], [8, 7], [8, 8],
        [1, 9], [2, 9], [3, 9], [6, 9], [7, 9], [8, 9], [9, 9], [10, 9], [11, 9], [12, 9], [15, 9], [16, 9], [17, 9], [18, 9], [19, 9], [22, 9],
        [15, 10], [15, 11], [15, 12], [15, 15], [15, 16],
        [16, 1], [16, 2], [16, 3], [16, 6], [16, 7], [16, 8],
      ],
      objects: [
        { id: 'obj1', category: 'sofa', label: 'Brown Leather Sofa', desc: 'brown leather sofa in the living room', color: '#a1623b', x: 3.5, y: 6.5, r: 0.65, h: 0.65 },
        { id: 'obj2', category: 'tv', label: 'OLED TV Stand', desc: 'black television screen on wooden stand', color: '#3b82f6', x: 6.5, y: 6.5, r: 0.45, h: 0.75 },
        { id: 'obj3', category: 'plant', label: 'Potted Monstera', desc: 'tall green potted plant near the corner', color: '#22c55e', x: 2.0, y: 7.5, r: 0.35, h: 0.85 },
        { id: 'obj4', category: 'refrigerator', label: 'Steel Refrigerator', desc: 'tall silver refrigerator in the kitchen', color: '#94a3b8', x: 10.5, y: 2.2, r: 0.5, h: 1.0 },
        { id: 'obj5', category: 'dining table', label: 'Oak Dining Table', desc: 'wooden dining table in the center room', color: '#d97706', x: 12.5, y: 5.5, r: 0.7, h: 0.55 },
        { id: 'obj6', category: 'bookshelf', label: 'Tall Bookshelf', desc: 'wooden bookshelf filled with books', color: '#b45309', x: 21.0, y: 2.5, r: 0.45, h: 0.95 },
        { id: 'obj7', category: 'desk', label: 'Workstation Desk', desc: 'modern study desk with monitor', color: '#64748b', x: 19.5, y: 6.5, r: 0.55, h: 0.55 },
        { id: 'obj8', category: 'bed', label: 'Queen Bed', desc: 'white queen bed in the master bedroom', color: '#e2e8f0', x: 4.5, y: 14.5, r: 0.8, h: 0.5 },
        { id: 'obj9', category: 'armchair', label: 'Teal Armchair', desc: 'cozy teal reading armchair', color: '#14b8a6', x: 11.5, y: 14.5, r: 0.45, h: 0.65 },
        { id: 'obj10', category: 'lamp', label: 'Floor Lamp', desc: 'warm standing floor lamp in the study', color: '#facc15', x: 21.0, y: 14.5, r: 0.3, h: 0.95 },
      ],
    },
    loft: {
      name: 'Modern Loft',
      start: { x: 2.5, y: 15.0, angle: -0.6 },
      walls: [
        ...Array.from({ length: GRID_W }, (_, x) => [x, 0]),
        ...Array.from({ length: GRID_W }, (_, x) => [x, GRID_H - 1]),
        ...Array.from({ length: GRID_H }, (_, y) => [0, y]),
        ...Array.from({ length: GRID_H }, (_, y) => [GRID_W - 1, y]),
        [10, 1], [10, 2], [10, 3], [10, 4], [10, 5], [10, 8], [10, 9], [10, 10],
        [1, 11], [2, 11], [3, 11], [4, 11], [7, 11], [8, 11], [9, 11], [10, 11],
        [15, 7], [15, 8], [15, 9], [15, 10], [15, 11], [15, 12], [15, 15], [15, 16],
      ],
      objects: [
        { id: 'l1', category: 'sofa', label: 'Sectional Sofa', desc: 'large grey sectional sofa in main loft', color: '#9ca3af', x: 5.5, y: 5.5, r: 0.75, h: 0.6 },
        { id: 'l2', category: 'tv', label: 'Wall Display', desc: 'wide television screen opposite the sofa', color: '#3b82f6', x: 2.0, y: 5.5, r: 0.4, h: 0.8 },
        { id: 'l3', category: 'plant', label: 'Fiddle Leaf Fig', desc: 'green indoor plant near loft entrance', color: '#22c55e', x: 8.5, y: 14.5, r: 0.35, h: 0.9 },
        { id: 'l4', category: 'dining table', label: 'Glass Table', desc: 'minimalist dining table in open kitchen', color: '#38bdf8', x: 14.5, y: 3.5, r: 0.65, h: 0.55 },
        { id: 'l5', category: 'refrigerator', label: 'Matte Fridge', desc: 'dark matte refrigerator in kitchen', color: '#475569', x: 21.0, y: 2.5, r: 0.5, h: 1.0 },
        { id: 'l6', category: 'bed', label: 'Loft Bed', desc: 'platform bed in quiet sleeping zone', color: '#f1f5f9', x: 20.5, y: 13.5, r: 0.8, h: 0.5 },
        { id: 'l7', category: 'desk', label: 'Architect Desk', desc: 'drafting desk near the window', color: '#d97706', x: 12.5, y: 14.5, r: 0.55, h: 0.55 },
        { id: 'l8', category: 'bookshelf', label: 'Steel Bookcase', desc: 'industrial bookshelf with folders', color: '#b45309', x: 18.0, y: 8.5, r: 0.45, h: 0.95 },
        { id: 'l9', category: 'lamp', label: 'Arc Lamp', desc: 'yellow arc floor lamp', color: '#facc15', x: 7.5, y: 2.5, r: 0.3, h: 0.95 },
      ],
    },
    studio: {
      name: 'Research Studio',
      start: { x: 12.0, y: 15.0, angle: -Math.PI / 2 },
      walls: [
        ...Array.from({ length: GRID_W }, (_, x) => [x, 0]),
        ...Array.from({ length: GRID_W }, (_, x) => [x, GRID_H - 1]),
        ...Array.from({ length: GRID_H }, (_, y) => [0, y]),
        ...Array.from({ length: GRID_H }, (_, y) => [GRID_W - 1, y]),
        [7, 1], [7, 2], [7, 3], [7, 6], [7, 7], [7, 8], [7, 9], [7, 10],
        [16, 1], [16, 2], [16, 3], [16, 6], [16, 7], [16, 8], [16, 9], [16, 10],
        [8, 10], [9, 10], [10, 10], [13, 10], [14, 10], [15, 10],
      ],
      objects: [
        { id: 's1', category: 'desk', label: 'Robotics Workbench', desc: 'robotics desk with sensors and tools', color: '#64748b', x: 3.5, y: 3.0, r: 0.6, h: 0.6 },
        { id: 's2', category: 'bookshelf', label: 'Manuals Shelf', desc: 'brown bookshelf in robotics bay', color: '#b45309', x: 2.5, y: 13.5, r: 0.45, h: 0.95 },
        { id: 's3', category: 'sofa', label: 'Lounge Sofa', desc: 'blue lounge sofa in break area', color: '#60a5fa', x: 11.5, y: 3.0, r: 0.7, h: 0.6 },
        { id: 's4', category: 'tv', label: 'Presentation Monitor', desc: 'large presentation screen in lounge', color: '#3b82f6', x: 11.5, y: 7.5, r: 0.45, h: 0.8 },
        { id: 's5', category: 'plant', label: 'Studio Fern', desc: 'green fern plant by the doorway', color: '#22c55e', x: 19.5, y: 14.5, r: 0.35, h: 0.85 },
        { id: 's6', category: 'refrigerator', label: 'Mini Fridge', desc: 'silver mini fridge in breakroom', color: '#94a3b8', x: 21.0, y: 2.5, r: 0.45, h: 0.9 },
        { id: 's7', category: 'dining table', label: 'Conference Table', desc: 'amber conference table', color: '#d97706', x: 20.0, y: 7.0, r: 0.7, h: 0.55 },
        { id: 's8', category: 'armchair', label: 'Reading Chair', desc: 'teal armchair in quiet corner', color: '#14b8a6', x: 4.5, y: 8.5, r: 0.45, h: 0.65 },
        { id: 's9', category: 'lamp', label: 'Studio Lamp', desc: 'tall studio lamp', color: '#facc15', x: 18.5, y: 12.0, r: 0.3, h: 0.95 },
      ],
    },
  };

  function escapeHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function normalizeAngle(a) {
    while (a > Math.PI) a -= Math.PI * 2;
    while (a < -Math.PI) a += Math.PI * 2;
    return a;
  }

  function lerpAngle(cur, target, t) {
    return cur + normalizeAngle(target - cur) * t;
  }

  // Deterministic semantic segmentation palette
  const SEG_COLORS = ['#e4e4e7', '#93c5fd', '#c4b5fd', '#a5b4fc', '#cbd5e1', '#7dd3fc', '#d4d4d8', '#f5f5f7'];
  function segColorFor(cat) {
    let h = 0;
    const s = String(cat || 'obj');
    for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0;
    return SEG_COLORS[Math.abs(h) % SEG_COLORS.length];
  }

  // DOM refs
  const canvas3d = document.getElementById('canvas-3d');
  const ctx3d = canvas3d.getContext('2d');
  const canvas2d = document.getElementById('canvas-2d');
  const ctx2d = canvas2d.getContext('2d');

  const sceneSelect = document.getElementById('scene-select');
  const policySelect = document.getElementById('policy-select');
  const categorySelect = document.getElementById('category-select');
  const languageInput = document.getElementById('language-input');
  const languagePresets = document.getElementById('language-presets');
  const refImagesEl = document.getElementById('ref-images');
  const qaInput = document.getElementById('qa-input');
  const qaPresets = document.getElementById('qa-presets');
  const qaAnswer = document.getElementById('qa-answer');
  const speedSelect = document.getElementById('speed-select');
  const btnPlay = document.getElementById('btn-play');
  const btnStep = document.getElementById('btn-step');
  const btnScan = document.getElementById('btn-scan');
  const btnReset = document.getElementById('btn-reset');
  const simLog = document.getElementById('sim-log');
  const seenChipsEl = document.getElementById('sim-seen-chips');

  const goalOverlay = document.getElementById('sim-goal-overlay');
  const goalBadge = document.getElementById('sim-goal-badge');
  const goalTitle = document.getElementById('sim-goal-title');
  const goalStats = document.getElementById('sim-goal-stats');

  const telState = document.getElementById('tel-state');
  const telSteps = document.getElementById('tel-steps');
  const telDist = document.getElementById('tel-dist');
  const telExplored = document.getElementById('tel-explored');
  const telObjects = document.getElementById('tel-objects');
  const telSpl = document.getElementById('tel-spl');
  const camStatus = document.getElementById('cam-status');
  const mapStatus = document.getElementById('map-status');

  // Sim state
  let mode = 'category';
  let sensorMode = 'rgb';
  let selectedRefId = null;
  let running = false;
  let scanning = false;
  let timer = null;
  let scanTimer = null;
  let hoverCell = null;
  let pulsePhase = 0;
  let sim = null;

  // Smooth visual pose interpolation
  const visPose = { x: 2.5, y: 2.5, angle: 0.3 };

  function buildGrid(scene) {
    const grid = Array.from({ length: GRID_H }, () => Array(GRID_W).fill(0));
    for (const [wx, wy] of scene.walls) {
      if (wy >= 0 && wy < GRID_H && wx >= 0 && wx < GRID_W) grid[wy][wx] = 1;
    }
    return grid;
  }

  function isBlocked(grid, x, y, margin = 0) {
    if (margin > 0) {
      const checks = [
        [x - margin, y], [x + margin, y],
        [x, y - margin], [x, y + margin],
      ];
      for (const [cx, cy] of checks) {
        const gx = Math.floor(cx);
        const gy = Math.floor(cy);
        if (gx < 0 || gx >= GRID_W || gy < 0 || gy >= GRID_H || grid[gy][gx] === 1) return true;
      }
      return false;
    }
    const gx = Math.floor(x);
    const gy = Math.floor(y);
    if (gx < 0 || gx >= GRID_W || gy < 0 || gy >= GRID_H) return true;
    return grid[gy][gx] === 1;
  }

  // 8-Directional A* with Octile Heuristic + Corner-Cutting Prevention + Line-of-Sight Smoothing
  function hasLineOfSight(grid, x1, y1, x2, y2) {
    const dist = Math.hypot(x2 - x1, y2 - y1);
    if (dist < 0.05) return true;
    const steps = Math.ceil(dist / 0.14);
    for (let i = 1; i < steps; i++) {
      const t = i / steps;
      const px = x1 + (x2 - x1) * t;
      const py = y1 + (y2 - y1) * t;
      if (isBlocked(grid, px, py, 0.1)) return false;
    }
    return true;
  }

  function smoothPath(grid, path, sx, sy) {
    if (path.length <= 2) return path;
    const out = [];
    let anchor = { x: sx, y: sy };
    let i = 0;
    while (i < path.length) {
      let farthest = i;
      for (let j = path.length - 1; j > i; j--) {
        if (hasLineOfSight(grid, anchor.x, anchor.y, path[j].x, path[j].y)) {
          farthest = j;
          break;
        }
      }
      out.push(path[farthest]);
      anchor = path[farthest];
      i = farthest + 1;
    }
    return out;
  }

  function octileHeuristic(ax, ay, bx, by) {
    const dx = Math.abs(bx - ax);
    const dy = Math.abs(by - ay);
    return Math.max(dx, dy) + (Math.SQRT2 - 1) * Math.min(dx, dy);
  }

  function aStar(grid, sx, sy, tx, ty, allowUnexplored = true, explored = null, smooth = true) {
    if (tx < 0 || tx >= GRID_W || ty < 0 || ty >= GRID_H || grid[ty][tx] === 1) return [];
    if (sx === tx && sy === ty) return [];
    const key = (x, y) => `${x},${y}`;
    const open = [{ x: sx, y: sy, g: 0, f: octileHeuristic(sx, sy, tx, ty) }];
    const came = new Map();
    const gScore = new Map([[key(sx, sy), 0]]);
    const closed = new Set();
    const dirs = [
      [1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1],
      [1, 1, Math.SQRT2], [-1, 1, Math.SQRT2], [1, -1, Math.SQRT2], [-1, -1, Math.SQRT2],
    ];

    while (open.length > 0) {
      open.sort((a, b) => a.f - b.f);
      const cur = open.shift();
      const ck = key(cur.x, cur.y);
      if (closed.has(ck)) continue;
      if (cur.x === tx && cur.y === ty) {
        const raw = [];
        let k = ck;
        while (came.has(k)) {
          const [px, py] = k.split(',').map(Number);
          raw.unshift({ x: px + 0.5, y: py + 0.5 });
          k = came.get(k);
        }
        return smooth ? smoothPath(grid, raw, sx + 0.5, sy + 0.5) : raw;
      }
      closed.add(ck);
      for (const [dx, dy, moveCost] of dirs) {
        const nx = cur.x + dx;
        const ny = cur.y + dy;
        if (nx < 0 || nx >= GRID_W || ny < 0 || ny >= GRID_H) continue;
        if (grid[ny][nx] === 1) continue;
        // Prevent diagonal corner-cutting through walls
        if (dx !== 0 && dy !== 0 && (grid[cur.y][nx] === 1 || grid[ny][cur.x] === 1)) continue;
        if (!allowUnexplored && explored && !explored[ny][nx]) continue;
        const nk = key(nx, ny);
        if (closed.has(nk)) continue;
        const unexploredPenalty = explored && !explored[ny][nx] ? 1.28 : 1.0;
        const tg = cur.g + moveCost * unexploredPenalty;
        if (tg < (gScore.get(nk) ?? Infinity)) {
          came.set(nk, ck);
          gScore.set(nk, tg);
          open.push({ x: nx, y: ny, g: tg, f: tg + octileHeuristic(nx, ny, tx, ty) });
        }
      }
    }
    return [];
  }

  // Exact DDA Raycaster (eliminates wall gaps and banding artifacts!)
  function castRayDDA(grid, ox, oy, angle, maxDist) {
    const dx = Math.cos(angle);
    const dy = Math.sin(angle);
    let mapX = Math.floor(ox);
    let mapY = Math.floor(oy);

    const deltaDistX = dx === 0 ? 1e30 : Math.abs(1 / dx);
    const deltaDistY = dy === 0 ? 1e30 : Math.abs(1 / dy);

    let stepX, sideDistX;
    if (dx < 0) {
      stepX = -1;
      sideDistX = (ox - mapX) * deltaDistX;
    } else {
      stepX = 1;
      sideDistX = (mapX + 1.0 - ox) * deltaDistX;
    }

    let stepY, sideDistY;
    if (dy < 0) {
      stepY = -1;
      sideDistY = (oy - mapY) * deltaDistY;
    } else {
      stepY = 1;
      sideDistY = (mapY + 1.0 - oy) * deltaDistY;
    }

    let side = 0;
    let dist = 0;
    for (let iter = 0; iter < 64; iter++) {
      if (sideDistX < sideDistY) {
        sideDistX += deltaDistX;
        mapX += stepX;
        side = 0;
        dist = sideDistX - deltaDistX;
      } else {
        sideDistY += deltaDistY;
        mapY += stepY;
        side = 1;
        dist = sideDistY - deltaDistY;
      }
      if (dist > maxDist) return { dist: maxDist, side, hit: false, wallX: 0 };
      if (mapX < 0 || mapX >= GRID_W || mapY < 0 || mapY >= GRID_H || grid[mapY][mapX] === 1) {
        const hitX = side === 0 ? oy + dist * dy : ox + dist * dx;
        return { dist: Math.max(0.08, dist), side, hit: true, wallX: hitX - Math.floor(hitX) };
      }
    }
    return { dist: maxDist, side, hit: false, wallX: 0 };
  }

  const STOP_WORDS = new Set([
    'the', 'is', 'are', 'was', 'were', 'where', 'what', 'which', 'who', 'how', 'many',
    'find', 'locate', 'show', 'look', 'for', 'near', 'next', 'with', 'without', 'and',
    'that', 'this', 'from', 'into', 'onto', 'over', 'under', 'about', 'around', 'there',
    'room', 'scene', 'area', 'zone', 'color', 'kind', 'type', 'object', 'objects',
  ]);

  const SYNONYMS = {
    couch: ['sofa', 'loveseat', 'sectional'],
    sofa: ['couch', 'loveseat', 'sectional'],
    fridge: ['refrigerator', 'freezer'],
    refrigerator: ['fridge', 'freezer'],
    tv: ['television', 'monitor', 'screen', 'display'],
    television: ['tv', 'monitor', 'screen'],
    monitor: ['tv', 'screen', 'display'],
    plant: ['monstera', 'fern', 'fig', 'houseplant', 'tree'],
    lamp: ['light', 'floor lamp', 'arc lamp'],
    desk: ['workbench', 'workstation', 'table'],
    bookshelf: ['bookcase', 'shelf', 'rack'],
    armchair: ['chair', 'reading chair', 'recliner'],
    chair: ['armchair', 'seat', 'stool'],
    bed: ['mattress', 'queen bed', 'loft bed'],
    table: ['dining table', 'oak table', 'glass table', 'conference table'],
  };

  function stemWord(w) {
    if (w.length > 4 && w.endsWith('es')) return w.slice(0, -2);
    if (w.length > 3 && w.endsWith('s')) return w.slice(0, -1);
    return w;
  }

  function levenshtein(a, b) {
    if (a === b) return 0;
    const m = a.length, n = b.length;
    if (Math.abs(m - n) > 2) return 99;
    const dp = Array.from({ length: m + 1 }, (_, i) => [i]);
    for (let j = 1; j <= n; j++) dp[0][j] = j;
    for (let i = 1; i <= m; i++) {
      for (let j = 1; j <= n; j++) {
        dp[i][j] = Math.min(
          dp[i - 1][j] + 1,
          dp[i][j - 1] + 1,
          dp[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)
        );
      }
    }
    return dp[m][n];
  }

  // Enhanced Multi-Cue Grounding Scorer (Synonyms + Stemming + Fuzzy Typos + Multi-Frame Boost)
  function scoreObject(obj) {
    const obsBoost = sim && sim.obsCounts ? Math.min(0.06, ((sim.obsCounts.get(obj.id) || 0) - 1) * 0.015) : 0;
    if (mode === 'category') {
      const target = (categorySelect.value || '').toLowerCase();
      const cat = obj.category.toLowerCase();
      if (cat === target || (SYNONYMS[target] || []).includes(cat)) return Math.min(0.99, 0.92 + Math.max(0, obsBoost));
      return 0.05;
    }
    if (mode === 'image') {
      return obj.id === selectedRefId ? Math.min(0.99, 0.94 + Math.max(0, obsBoost)) : 0.04;
    }
    const qSource = mode === 'qa' ? qaInput.value : languageInput.value;
    const q = (qSource || '').toLowerCase().trim();
    if (!q) return 0.1;

    const rawTokens = q.replace(/[?.,!']/g, '').split(/\s+/).filter((t) => t.length >= 2);
    const tokens = rawTokens.filter((t) => !STOP_WORDS.has(t));
    if (!tokens.length) return 0.1;

    const cat = obj.category.toLowerCase();
    const haystack = `${cat} ${obj.label} ${obj.desc}`.toLowerCase();
    const hayWords = haystack.replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean).map(stemWord);

    let bonus = q.includes(cat) ? 0.56 : 0;
    // Check synonym expansion
    for (const tok of tokens) {
      const st = stemWord(tok);
      const syns = SYNONYMS[st] || SYNONYMS[tok] || [];
      if (syns.some((s) => haystack.includes(s))) bonus = Math.max(bonus, 0.48);
    }

    let scoreSum = 0;
    for (const tok of tokens) {
      const st = stemWord(tok);
      if (haystack.includes(st)) {
        scoreSum += 1.0;
      } else if ((SYNONYMS[st] || []).some((s) => haystack.includes(s))) {
        scoreSum += 0.9;
      } else if (st.length >= 4 && hayWords.some((hw) => levenshtein(st, hw) <= (st.length >= 7 ? 2 : 1))) {
        scoreSum += 0.78; // typo-tolerant match!
      }
    }

    if (scoreSum === 0 && bonus === 0) return 0.06;
    const rawScore = bonus + (scoreSum / tokens.length) * 0.74 + Math.max(0, obsBoost);
    return Math.min(0.99, Math.max(0.14, rawScore));
  }

  function computeOptimalDist() {
    let bestLen = Infinity;
    for (const o of sim.scene.objects) {
      if (scoreObject(o) < 0.65) continue;
      const p = aStar(sim.grid, Math.floor(sim.agent.x), Math.floor(sim.agent.y), Math.floor(o.x), Math.floor(o.y), true, null, true);
      if (p.length > 0) {
        let len = Math.hypot(p[0].x - sim.agent.x, p[0].y - sim.agent.y);
        for (let i = 1; i < p.length; i++) len += Math.hypot(p[i].x - p[i - 1].x, p[i].y - p[i - 1].y);
        if (len < bestLen) bestLen = len;
      }
    }
    if (!isFinite(bestLen)) {
      const o = sim.scene.objects[0];
      if (!o) return 1;
      const p = aStar(sim.grid, Math.floor(sim.agent.x), Math.floor(sim.agent.y), Math.floor(o.x), Math.floor(o.y), true, null, true);
      if (!p.length) return 1;
      let len = Math.hypot(p[0].x - sim.agent.x, p[0].y - sim.agent.y);
      for (let i = 1; i < p.length; i++) len += Math.hypot(p[i].x - p[i - 1].x, p[i].y - p[i - 1].y);
      return Math.max(1, len);
    }
    return Math.max(1, bestLen);
  }

  function updateQaAnswer() {
    if (mode !== 'qa') return;
    const q = (qaInput.value || '').toLowerCase().trim();
    if (!q) {
      qaAnswer.textContent = 'Enter a question about the scene and press Start.';
      return;
    }
    const seenObjs = sim.scene.objects.filter((o) => sim.discovered.has(o.id));
    if (q.includes('how many')) {
      const doneNote = sim.done ? ' (Complete)' : ' (Exploring…)';
      qaAnswer.textContent = `Evidence: ${seenObjs.length}/${sim.scene.objects.length} objects seen${doneNote}: ${seenObjs.map((o) => o.category).join(', ') || 'none yet'}.`;
      return;
    }
    let best = null;
    let bestScore = 0;
    for (const o of seenObjs) {
      const s = scoreObject(o);
      if (s > bestScore) { bestScore = s; best = o; }
    }
    if (best && bestScore >= 0.55) {
      const dist = Math.hypot(best.x - sim.agent.x, best.y - sim.agent.y).toFixed(1);
      qaAnswer.textContent = `Answer: "${best.label}" (${best.desc}) at (${best.x.toFixed(1)}, ${best.y.toFixed(1)}), ${dist}m away.`;
    } else {
      qaAnswer.textContent = `Exploring (${sim.discovered.size}/${sim.scene.objects.length} seen)… Gathering observations.`;
    }
  }

  function logMessage(msg, cls = '', tag = null) {
    const row = document.createElement('div');
    row.className = `log-entry ${cls}`;
    const label = tag || `STEP ${String(sim.steps).padStart(2, '0')}`;
    row.innerHTML = `<span class="log-tag">${escapeHtml(label)}</span><span>${escapeHtml(msg)}</span>`;
    simLog.prepend(row);
    while (simLog.children.length > 48) simLog.removeChild(simLog.lastChild);
  }

  function observe() {
    const { grid, explored, agent, scene, discovered } = sim;
    const rays = 84;
    for (let i = 0; i < rays; i++) {
      const rayAngle = agent.angle - FOV / 2 + (FOV * i) / (rays - 1);
      for (let d = 0.16; d <= MAX_RANGE; d += 0.18) {
        const rx = agent.x + Math.cos(rayAngle) * d;
        const ry = agent.y + Math.sin(rayAngle) * d;
        const gx = Math.floor(rx);
        const gy = Math.floor(ry);
        if (gx < 0 || gx >= GRID_W || gy < 0 || gy >= GRID_H) break;
        explored[gy][gx] = true;
        if (grid[gy][gx] === 1) break;

        for (const obj of scene.objects) {
          if (Math.hypot(rx - obj.x, ry - obj.y) <= obj.r + 0.38 && hasLineOfSight(grid, agent.x, agent.y, obj.x, obj.y)) {
            if (!sim.obsCounts) sim.obsCounts = new Map();
            sim.obsCounts.set(obj.id, (sim.obsCounts.get(obj.id) || 0) + 1);
            if (!discovered.has(obj.id)) {
              discovered.add(obj.id);
              const conf = scoreObject(obj);
              if (conf >= 0.65) {
                logMessage(`Grounded "${obj.label}" (conf ${conf.toFixed(2)}) — planning smoothed A* route`, 'highlight', 'GROUND');
              } else {
                logMessage(`Perceived "${obj.label}" (${obj.category})`, '', 'SEEN');
              }
            }
          }
        }
      }
    }
  }

  // Computes clustered frontiers WITH real information-gain counts (unexplored cells within radius)
  function findFrontiers() {
    const { grid, explored } = sim;
    const raw = [];
    const dirs = [[1, 0], [-1, 0], [0, 1], [0, -1]];
    for (let y = 1; y < GRID_H - 1; y++) {
      for (let x = 1; x < GRID_W - 1; x++) {
        if (!explored[y][x] || grid[y][x] === 1) continue;
        let adj = 0;
        for (const [dx, dy] of dirs) {
          if (!explored[y + dy][x + dx] && grid[y + dy][x + dx] === 0) adj++;
        }
        if (adj > 0) {
          // Local 3-cell radius unknown count = true information gain proxy
          let gain = 0;
          for (let oy = -2; oy <= 2; oy++) {
            for (let ox = -2; ox <= 2; ox++) {
              const nx = x + ox;
              const ny = y + oy;
              if (nx >= 0 && nx < GRID_W && ny >= 0 && ny < GRID_H && !explored[ny][nx] && grid[ny][nx] === 0) {
                gain += 1;
              }
            }
          }
          raw.push({ x: x + 0.5, y: y + 0.5, gx: x, gy: y, gain });
        }
      }
    }

    // Cluster nearby frontier points, keeping highest-gain representative
    raw.sort((a, b) => b.gain - a.gain);
    const clustered = [];
    for (const f of raw) {
      if (!clustered.some((c) => Math.hypot(c.x - f.x, c.y - f.y) < 2.2)) {
        clustered.push(f);
      }
    }
    return clustered;
  }

  function showGoalOverlay(badge, title, stats) {
    if (!goalOverlay) return;
    goalBadge.textContent = badge;
    goalTitle.textContent = title;
    goalStats.textContent = stats;
    goalOverlay.hidden = false;
  }

  function hideGoalOverlay() {
    if (goalOverlay) goalOverlay.hidden = true;
  }

  // MTU3D Geodesic Dual-Objective Frontier Scoring (A* cost + heading alignment + info gain)
  function pickBestFrontier(frontiers) {
    const policy = policySelect ? policySelect.value : 'mtu3d';
    const candidates = frontiers.filter((f) => !sim.skippedFrontiers.has(`${f.gx},${f.gy}`));
    const pool = candidates.length ? candidates : frontiers;
    const sx = Math.floor(sim.agent.x);
    const sy = Math.floor(sim.agent.y);

    let best = pool[0];
    let bestScore = -Infinity;
    for (const f of pool) {
      const path = aStar(sim.grid, sx, sy, f.gx, f.gy, true, sim.explored, true);
      if (!path.length && (sx !== f.gx || sy !== f.gy)) continue;
      let geoDist = path.length ? Math.hypot(path[0].x - sim.agent.x, path[0].y - sim.agent.y) : 0.2;
      for (let i = 1; i < path.length; i++) {
        geoDist += Math.hypot(path[i].x - path[i - 1].x, path[i].y - path[i - 1].y);
      }
      const turnAngle = Math.abs(normalizeAngle(Math.atan2(f.y - sim.agent.y, f.x - sim.agent.x) - sim.agent.angle));
      const headingBonus = Math.cos(turnAngle) * 0.45; // smooth forward exploration avoids backtracking
      const score = policy === 'nearest'
        ? -geoDist
        : f.gain * 0.56 - geoDist * 0.68 + headingBonus;
      if (score > bestScore) { bestScore = score; best = f; }
    }
    return best;
  }

  function stepAutonomous() {
    if (sim.done) return;
    sim.steps += 1;

    // 1. Check manual click-to-navigate waypoint first
    if (sim.manualGoal) {
      sim.policyState = 'WAYPOINT';
      const distToGoal = Math.hypot(sim.agent.x - (sim.manualGoal.gx + 0.5), sim.agent.y - (sim.manualGoal.gy + 0.5));
      if (distToGoal <= 0.65) {
        logMessage(`Arrived at waypoint (${sim.manualGoal.gx}, ${sim.manualGoal.gy})`, 'success', 'ARRIVED');
        sim.manualGoal = null;
        sim.path = [];
        stopAuto();
        renderAll();
        return;
      }
      const path = aStar(sim.grid, Math.floor(sim.agent.x), Math.floor(sim.agent.y), sim.manualGoal.gx, sim.manualGoal.gy, true, sim.explored);
      moveAlongPath(path, { x: sim.manualGoal.gx, y: sim.manualGoal.gy });
      return;
    }

    // 2. Check discovered objects for grounded target
    let groundedTarget = null;
    let bestScore = 0;
    for (const obj of sim.scene.objects) {
      if (!sim.discovered.has(obj.id)) continue;
      const s = scoreObject(obj);
      if (s > bestScore) { bestScore = s; groundedTarget = obj; }
    }

    const frontiers = findFrontiers();
    sim.frontiers = frontiers;

    const isCountingQa = mode === 'qa' && (qaInput.value || '').toLowerCase().includes('how many');
    let goalPt = null;
    sim.activeFrontier = null;

    if (!isCountingQa && groundedTarget && bestScore >= 0.65) {
      sim.policyState = 'GROUNDED';
      goalPt = { x: Math.floor(groundedTarget.x), y: Math.floor(groundedTarget.y) };
      if (Math.hypot(sim.agent.x - groundedTarget.x, sim.agent.y - groundedTarget.y) <= groundedTarget.r + 0.95) {
        sim.done = true;
        sim.policyState = mode === 'qa' ? 'ANSWERED' : 'REACHED';
        const spl = sim.optimalDist / Math.max(sim.optimalDist, sim.actualDist, 0.01);
        telSpl.textContent = spl.toFixed(2);
        const badge = mode === 'qa' ? 'QUESTION ANSWERED' : 'GOAL REACHED';
        showGoalOverlay(badge, groundedTarget.label, `SPL ${spl.toFixed(2)} · ${sim.steps} steps · ${sim.actualDist.toFixed(1)}m`);
        logMessage(`${badge}: ${groundedTarget.label}! SPL = ${spl.toFixed(2)}`, 'success', 'DONE');
        stopAuto();
        renderAll();
        return;
      }
    } else if (frontiers.length > 0) {
      sim.policyState = 'EXPLORING';
      const bestF = pickBestFrontier(frontiers);
      sim.activeFrontier = bestF;
      goalPt = { x: bestF.gx, y: bestF.gy };
    } else {
      sim.done = true;
      sim.policyState = isCountingQa ? 'ANSWERED' : 'COMPLETE';
      const msg = isCountingQa
        ? `Observed ${sim.discovered.size}/${sim.scene.objects.length} objects across the full scene.`
        : 'All reachable frontiers explored.';
      showGoalOverlay(sim.policyState, `${sim.discovered.size}/${sim.scene.objects.length} Objects Mapped`, `${sim.steps} steps · ${sim.actualDist.toFixed(1)}m`);
      logMessage(msg, 'success', 'COMPLETE');
      stopAuto();
      renderAll();
      return;
    }

    const path = aStar(sim.grid, Math.floor(sim.agent.x), Math.floor(sim.agent.y), goalPt.x, goalPt.y, true, sim.explored);
    moveAlongPath(path, goalPt);
  }

  function moveAlongPath(path, goalPt) {
    sim.path = path;
    if (path.length > 0) {
      const next = path[0];
      const dx = next.x - sim.agent.x;
      const dy = next.y - sim.agent.y;
      const targetAngle = Math.atan2(dy, dx);
      sim.agent.angle = targetAngle;
      const dist = Math.hypot(dx, dy);
      const stepSize = Math.min(0.62, dist);
      const nx = sim.agent.x + Math.cos(targetAngle) * stepSize;
      const ny = sim.agent.y + Math.sin(targetAngle) * stepSize;
      if (!isBlocked(sim.grid, nx, ny, 0.14)) {
        sim.agent.x = nx;
        sim.agent.y = ny;
        sim.actualDist += stepSize;
        sim.trail.push({ x: nx, y: ny });
        if (sim.trail.length > 260) sim.trail.shift();
        sim.stallCount = 0;
      } else {
        sim.agent.x = next.x;
        sim.agent.y = next.y;
        sim.actualDist += dist;
        sim.trail.push({ x: next.x, y: next.y });
      }
    } else {
      if (sim.policyState === 'EXPLORING' && goalPt) {
        sim.skippedFrontiers.add(`${goalPt.x},${goalPt.y}`);
      } else if (sim.manualGoal) {
        logMessage('Selected cell is unreachable.', 'highlight', 'BLOCKED');
        sim.manualGoal = null;
        stopAuto();
      }
      sim.agent.angle += 0.6;
      sim.stallCount += 1;
      if (sim.stallCount > 24) {
        sim.done = true;
        sim.policyState = 'COMPLETE';
        stopAuto();
      }
    }
    observe();
    sim.frontiers = findFrontiers();
    renderUI();
  }

  function render3D() {
    const w = canvas3d.width;
    const h = canvas3d.height;
    ctx3d.clearRect(0, 0, w, h);

    const camX = visPose.x;
    const camY = visPose.y;
    const camA = visPose.angle;

    // Ceiling & floor background
    if (sensorMode === 'depth') {
      ctx3d.fillStyle = '#050506';
      ctx3d.fillRect(0, 0, w, h);
    } else {
      const ceilGrad = ctx3d.createLinearGradient(0, 0, 0, h / 2);
      ceilGrad.addColorStop(0, '#050506');
      ceilGrad.addColorStop(1, '#121215');
      ctx3d.fillStyle = ceilGrad;
      ctx3d.fillRect(0, 0, w, h / 2);

      const floorGrad = ctx3d.createLinearGradient(0, h / 2, 0, h);
      floorGrad.addColorStop(0, '#101013');
      floorGrad.addColorStop(1, '#1d1d22');
      ctx3d.fillStyle = floorGrad;
      ctx3d.fillRect(0, h / 2, w, h / 2);

      // Subtle horizon grid lines on floor for strong depth perception
      ctx3d.strokeStyle = 'rgba(255, 255, 255, 0.045)';
      ctx3d.lineWidth = 1;
      for (let i = 1; i <= 5; i++) {
        const t = (i / 5) * (i / 5);
        const y = h / 2 + t * (h / 2);
        ctx3d.beginPath();
        ctx3d.moveTo(0, y);
        ctx3d.lineTo(w, y);
        ctx3d.stroke();
      }
    }

    const numCols = 214;
    const colW = w / numCols;
    const zBuffer = new Array(numCols).fill(MAX_RANGE);

    // Exact DDA Raycast Walls
    for (let i = 0; i < numCols; i++) {
      const rayAngle = camA - FOV / 2 + (FOV * i) / (numCols - 1);
      const hit = castRayDDA(sim.grid, camX, camY, rayAngle, MAX_RANGE);
      const corrected = Math.max(0.12, hit.dist * Math.cos(rayAngle - camA));
      zBuffer[i] = corrected;

      if (!hit.hit) continue;
      const wallH = Math.min(h * 1.45, (h * 0.94) / corrected);
      const topY = (h - wallH) / 2;

      if (sensorMode === 'depth') {
        const normD = Math.max(0, Math.min(1, 1 - corrected / MAX_RANGE));
        const g = Math.floor(Math.pow(normD, 1.15) * 245);
        ctx3d.fillStyle = `rgb(${g},${g},${g})`;
        ctx3d.fillRect(i * colW, topY, colW + 0.8, wallH);
      } else if (sensorMode === 'semantic') {
        const base = hit.side === 1 ? 34 : 46;
        const fade = Math.max(18, Math.floor(base * (1 - corrected / (MAX_RANGE * 1.5))));
        ctx3d.fillStyle = `rgb(${fade},${fade},${fade + 4})`;
        ctx3d.fillRect(i * colW, topY, colW + 0.8, wallH);
      } else {
        const sideFactor = hit.side === 1 ? 0.78 : 1.0;
        const seam = hit.wallX < 0.035 || hit.wallX > 0.965 ? 0.8 : 1.0;
        const shade = Math.max(18, Math.floor((148 - corrected * 14.5) * sideFactor * seam));
        ctx3d.fillStyle = `rgb(${shade},${shade},${Math.min(255, shade + 4)})`;
        ctx3d.fillRect(i * colW, topY, colW + 0.8, wallH);

        // Crisp baseboard & ceiling trim line
        if (wallH < h * 1.2) {
          ctx3d.fillStyle = `rgba(255,255,255,${Math.max(0.03, 0.14 - corrected * 0.015)})`;
          ctx3d.fillRect(i * colW, topY, colW + 0.8, 1.5);
          ctx3d.fillStyle = 'rgba(0,0,0,0.45)';
          ctx3d.fillRect(i * colW, topY + wallH - Math.max(2, wallH * 0.055), colW + 0.8, Math.max(2, wallH * 0.055));
        }
      }
    }

    // Project 3D Objects
    const visibleObjs = [];
    for (const obj of sim.scene.objects) {
      const dx = obj.x - camX;
      const dy = obj.y - camY;
      const dist = Math.hypot(dx, dy);
      if (dist > MAX_RANGE) continue;
      const relAngle = normalizeAngle(Math.atan2(dy, dx) - camA);
      if (Math.abs(relAngle) > FOV * 0.62) continue;
      visibleObjs.push({ obj, dist, relAngle });
    }
    visibleObjs.sort((a, b) => b.dist - a.dist);

    for (const { obj, dist, relAngle } of visibleObjs) {
      const screenX = (0.5 + relAngle / FOV) * w;
      const colIdx = Math.max(0, Math.min(numCols - 1, Math.floor((screenX / w) * numCols)));
      if (dist > zBuffer[colIdx] + 0.32) continue;

      const corrD = Math.max(0.35, dist * Math.cos(relAngle));
      const boxH = Math.min(h * 0.86, ((h * 0.86) / corrD) * obj.h);
      const boxW = Math.min(w * 0.44, ((h * 0.86) / corrD) * (obj.r * 1.45));
      const bx = screenX - boxW / 2;
      const by = h / 2 + (h * 0.44) / corrD - boxH;

      const conf = scoreObject(obj);
      const isTarget = conf >= 0.65;

      if (sensorMode === 'depth') {
        const g = Math.min(255, Math.floor(Math.max(0, 1 - corrD / MAX_RANGE) * 255));
        ctx3d.fillStyle = `rgb(${g},${g},${g})`;
        ctx3d.fillRect(bx, by, boxW, boxH);
      } else if (sensorMode === 'semantic') {
        ctx3d.fillStyle = isTarget ? '#ffffff' : segColorFor(obj.category);
        ctx3d.globalAlpha = 0.88;
        ctx3d.fillRect(bx, by, boxW, boxH);
        ctx3d.globalAlpha = 1;
      } else if (obj._img && obj._img.complete && obj._img.naturalWidth > 0) {
        // Real cropped object billboard from uploaded image/video
        ctx3d.fillStyle = 'rgba(0,0,0,0.45)';
        ctx3d.fillRect(bx - 2, by - 2, boxW + 4, boxH + 4);
        ctx3d.drawImage(obj._img, bx, by, boxW, boxH);
      } else {
        // Clean multi-part architectural silhouette
        ctx3d.globalAlpha = 0.94;
        ctx3d.fillStyle = obj.color;
        if (obj.category === 'sofa' || obj.category === 'armchair') {
          ctx3d.fillRect(bx, by + boxH * 0.35, boxW, boxH * 0.65);
          ctx3d.fillRect(bx + boxW * 0.08, by, boxW * 0.84, boxH * 0.42);
          ctx3d.fillStyle = 'rgba(0,0,0,0.24)';
          ctx3d.fillRect(bx, by + boxH * 0.35, boxW * 0.14, boxH * 0.65);
          ctx3d.fillRect(bx + boxW * 0.86, by + boxH * 0.35, boxW * 0.14, boxH * 0.65);
        } else if (obj.category === 'tv') {
          ctx3d.fillStyle = '#18181b';
          ctx3d.fillRect(bx, by, boxW, boxH * 0.68);
          ctx3d.fillStyle = obj.color;
          ctx3d.fillRect(bx + 3, by + 3, Math.max(2, boxW - 6), Math.max(2, boxH * 0.68 - 6));
          ctx3d.fillStyle = '#3f3f46';
          ctx3d.fillRect(bx + boxW * 0.38, by + boxH * 0.68, boxW * 0.24, boxH * 0.32);
        } else if (obj.category === 'plant') {
          ctx3d.fillStyle = '#78350f';
          ctx3d.fillRect(bx + boxW * 0.25, by + boxH * 0.62, boxW * 0.5, boxH * 0.38);
          ctx3d.fillStyle = obj.color;
          ctx3d.beginPath();
          ctx3d.arc(screenX, by + boxH * 0.4, boxW * 0.44, 0, Math.PI * 2);
          ctx3d.fill();
        } else if (obj.category === 'lamp') {
          ctx3d.fillStyle = '#a1a1aa';
          ctx3d.fillRect(screenX - 2, by + boxH * 0.32, 4, boxH * 0.68);
          ctx3d.fillStyle = obj.color;
          ctx3d.beginPath();
          ctx3d.moveTo(bx + boxW * 0.15, by + boxH * 0.35);
          ctx3d.lineTo(bx + boxW * 0.85, by + boxH * 0.35);
          ctx3d.lineTo(bx + boxW * 0.68, by);
          ctx3d.lineTo(bx + boxW * 0.32, by);
          ctx3d.closePath();
          ctx3d.fill();
        } else {
          ctx3d.fillRect(bx, by, boxW, boxH);
          ctx3d.fillStyle = 'rgba(255,255,255,0.14)';
          ctx3d.fillRect(bx, by, boxW, Math.max(3, boxH * 0.12));
        }
        ctx3d.globalAlpha = 1;
      }

      // Sleek L-bracket targeting reticles
      const cl = Math.min(12, Math.min(boxW, boxH) * 0.28);
      ctx3d.strokeStyle = isTarget ? '#ffffff' : 'rgba(244, 244, 245, 0.55)';
      ctx3d.lineWidth = isTarget ? 2.4 : 1.3;
      ctx3d.beginPath();
      // TL
      ctx3d.moveTo(bx, by + cl); ctx3d.lineTo(bx, by); ctx3d.lineTo(bx + cl, by);
      // TR
      ctx3d.moveTo(bx + boxW - cl, by); ctx3d.lineTo(bx + boxW, by); ctx3d.lineTo(bx + boxW, by + cl);
      // BL
      ctx3d.moveTo(bx, by + boxH - cl); ctx3d.lineTo(bx, by + boxH); ctx3d.lineTo(bx + cl, by + boxH);
      // BR
      ctx3d.moveTo(bx + boxW - cl, by + boxH); ctx3d.lineTo(bx + boxW, by + boxH); ctx3d.lineTo(bx + boxW, by + boxH - cl);
      ctx3d.stroke();

      // Label pill with distance in meters
      const tagText = isTarget
        ? `TARGET · ${obj.category.toUpperCase()} · ${dist.toFixed(1)}m`
        : `${obj.category} · ${dist.toFixed(1)}m`;
      ctx3d.font = '600 10px SFMono-Regular, Consolas, monospace';
      const tw = ctx3d.measureText(tagText).width + 12;
      const ly = Math.max(28, by - 20);
      const lx = Math.max(6, Math.min(w - tw - 6, bx));
      ctx3d.fillStyle = isTarget ? '#f5f5f7' : 'rgba(9, 9, 11, 0.82)';
      ctx3d.fillRect(lx, ly, tw, 17);
      ctx3d.fillStyle = isTarget ? '#09090b' : '#f4f4f5';
      ctx3d.fillText(tagText, lx + 6, ly + 12);
    }

    // Center reticle
    ctx3d.strokeStyle = 'rgba(255, 255, 255, 0.38)';
    ctx3d.lineWidth = 1;
    ctx3d.beginPath();
    ctx3d.moveTo(w / 2 - 9, h / 2); ctx3d.lineTo(w / 2 - 3, h / 2);
    ctx3d.moveTo(w / 2 + 3, h / 2); ctx3d.lineTo(w / 2 + 9, h / 2);
    ctx3d.moveTo(w / 2, h / 2 - 9); ctx3d.lineTo(w / 2, h / 2 - 3);
    ctx3d.moveTo(w / 2, h / 2 + 3); ctx3d.lineTo(w / 2, h / 2 + 9);
    ctx3d.stroke();

    // Top compass strip (N / E / S / W)
    const compassW = 200;
    const cx0 = (w - compassW) / 2;
    ctx3d.fillStyle = 'rgba(9, 9, 11, 0.72)';
    ctx3d.fillRect(cx0, 8, compassW, 20);
    ctx3d.strokeStyle = 'rgba(255,255,255,0.12)';
    ctx3d.strokeRect(cx0, 8, compassW, 20);
    const deg = Math.round((((camA * 180) / Math.PI) % 360 + 360) % 360);
    const cardinals = ['E', 'SE', 'S', 'SW', 'W', 'NW', 'N', 'NE'];
    const card = cardinals[Math.round(deg / 45) % 8];
    ctx3d.fillStyle = '#f5f5f7';
    ctx3d.font = '600 10px SFMono-Regular, Consolas, monospace';
    ctx3d.textAlign = 'center';
    ctx3d.fillText(`${card} · ${String(deg).padStart(3, '0')}° · ${sensorMode.toUpperCase()}`, w / 2, 22);
    ctx3d.textAlign = 'left';

    camStatus.textContent = `Pose (${sim.agent.x.toFixed(1)}, ${sim.agent.y.toFixed(1)}) · ${visibleObjs.length} in FOV · DDA`;
  }

  function render2D() {
    const w = canvas2d.width;
    const h = canvas2d.height;
    const cw = w / GRID_W;
    const ch = h / GRID_H;
    ctx2d.clearRect(0, 0, w, h);

    // Base occupancy grid
    for (let y = 0; y < GRID_H; y++) {
      for (let x = 0; x < GRID_W; x++) {
        if (!sim.explored[y][x]) ctx2d.fillStyle = '#060607';
        else if (sim.grid[y][x] === 1) ctx2d.fillStyle = '#52525b';
        else ctx2d.fillStyle = '#141418';
        ctx2d.fillRect(x * cw, y * ch, cw + 0.5, ch + 0.5);
      }
    }

    // Fine tactical gridlines on explored free cells
    ctx2d.strokeStyle = 'rgba(255,255,255,0.035)';
    ctx2d.lineWidth = 0.7;
    for (let x = 0; x <= GRID_W; x++) {
      ctx2d.beginPath(); ctx2d.moveTo(x * cw, 0); ctx2d.lineTo(x * cw, h); ctx2d.stroke();
    }
    for (let y = 0; y <= GRID_H; y++) {
      ctx2d.beginPath(); ctx2d.moveTo(0, y * ch); ctx2d.lineTo(w, y * ch); ctx2d.stroke();
    }

    // Hover cell highlight for click-to-navigate
    if (hoverCell && !isBlocked(sim.grid, hoverCell.gx + 0.5, hoverCell.gy + 0.5)) {
      ctx2d.fillStyle = 'rgba(255,255,255,0.09)';
      ctx2d.fillRect(hoverCell.gx * cw, hoverCell.gy * ch, cw, ch);
      ctx2d.strokeStyle = 'rgba(255,255,255,0.45)';
      ctx2d.lineWidth = 1;
      ctx2d.strokeRect(hoverCell.gx * cw + 0.5, hoverCell.gy * ch + 0.5, cw - 1, ch - 1);
    }

    // Candidate frontiers (sized by information gain)
    for (const f of sim.frontiers) {
      const rad = Math.max(3, Math.min(6.2, 2.5 + f.gain * 0.2));
      ctx2d.fillStyle = 'rgba(255, 255, 255, 0.58)';
      ctx2d.beginPath();
      ctx2d.arc(f.x * cw, f.y * ch, rad, 0, Math.PI * 2);
      ctx2d.fill();

      // Pulsing ring on actively selected frontier
      if (sim.activeFrontier && f.gx === sim.activeFrontier.gx && f.gy === sim.activeFrontier.gy) {
        const pulse = 7 + Math.sin(pulsePhase) * 3;
        ctx2d.strokeStyle = 'rgba(255,255,255,0.75)';
        ctx2d.lineWidth = 1.4;
        ctx2d.beginPath();
        ctx2d.arc(f.x * cw, f.y * ch, pulse, 0, Math.PI * 2);
        ctx2d.stroke();
      }
    }

    // Manual waypoint pin
    if (sim.manualGoal) {
      const mx = (sim.manualGoal.gx + 0.5) * cw;
      const my = (sim.manualGoal.gy + 0.5) * ch;
      ctx2d.strokeStyle = '#ffffff';
      ctx2d.lineWidth = 2;
      ctx2d.beginPath(); ctx2d.arc(mx, my, 8, 0, Math.PI * 2); ctx2d.stroke();
    }

    // A* Path with waypoint ticks
    if (sim.path.length > 0) {
      ctx2d.strokeStyle = '#ffffff';
      ctx2d.lineWidth = 2;
      ctx2d.setLineDash([5, 4]);
      ctx2d.beginPath();
      ctx2d.moveTo(visPose.x * cw, visPose.y * ch);
      for (const p of sim.path) ctx2d.lineTo(p.x * cw, p.y * ch);
      ctx2d.stroke();
      ctx2d.setLineDash([]);
    }

    // Trajectory trail
    if (sim.trail.length > 1) {
      ctx2d.strokeStyle = 'rgba(255, 255, 255, 0.25)';
      ctx2d.lineWidth = 1.5;
      ctx2d.beginPath();
      ctx2d.moveTo(sim.trail[0].x * cw, sim.trail[0].y * ch);
      for (const p of sim.trail) ctx2d.lineTo(p.x * cw, p.y * ch);
      ctx2d.stroke();
    }

    // Perceived objects (true fog-of-war!)
    for (const obj of sim.scene.objects) {
      if (!sim.discovered.has(obj.id)) continue;
      const isTarget = scoreObject(obj) >= 0.65;
      ctx2d.fillStyle = obj.color;
      ctx2d.beginPath();
      ctx2d.arc(obj.x * cw, obj.y * ch, Math.max(4.5, obj.r * cw * 0.72), 0, Math.PI * 2);
      ctx2d.fill();
      if (isTarget) {
        const ring = 9 + Math.sin(pulsePhase * 1.4) * 2.5;
        ctx2d.strokeStyle = '#ffffff';
        ctx2d.lineWidth = 2;
        ctx2d.beginPath();
        ctx2d.arc(obj.x * cw, obj.y * ch, ring, 0, Math.PI * 2);
        ctx2d.stroke();
      }
    }

    // Agent FOV cone
    ctx2d.fillStyle = 'rgba(255, 255, 255, 0.1)';
    ctx2d.beginPath();
    ctx2d.moveTo(visPose.x * cw, visPose.y * ch);
    ctx2d.arc(visPose.x * cw, visPose.y * ch, MAX_RANGE * cw * 0.56, visPose.angle - FOV / 2, visPose.angle + FOV / 2);
    ctx2d.closePath();
    ctx2d.fill();

    // Agent directional chevron arrow
    ctx2d.save();
    ctx2d.translate(visPose.x * cw, visPose.y * ch);
    ctx2d.rotate(visPose.angle);
    ctx2d.fillStyle = '#ffffff';
    ctx2d.beginPath();
    ctx2d.moveTo(8, 0);
    ctx2d.lineTo(-5.5, 5.2);
    ctx2d.lineTo(-3, 0);
    ctx2d.lineTo(-5.5, -5.2);
    ctx2d.closePath();
    ctx2d.fill();
    ctx2d.restore();

    mapStatus.textContent = `${sim.frontiers.length} frontiers · ${sim.path.length} A* pts`;
  }

  function renderSeenChips() {
    if (!seenChipsEl) return;
    const seenObjs = sim.scene.objects.filter((o) => sim.discovered.has(o.id));
    if (!seenObjs.length) {
      seenChipsEl.innerHTML = '<span class="sim-seen-empty">No objects perceived yet — press Start or 360° Scan.</span>';
      return;
    }
    seenChipsEl.innerHTML = seenObjs
      .map((o) => {
        const isTarget = scoreObject(o) >= 0.65;
        const d = Math.hypot(o.x - sim.agent.x, o.y - sim.agent.y).toFixed(1);
        return `<button type="button" class="sim-seen-chip ${isTarget ? 'is-target' : ''}" data-nav-obj="${escapeHtml(o.id)}" title="Click to navigate to ${escapeHtml(o.label)}">
          <i style="background:${escapeHtml(o.color)}"></i>${escapeHtml(o.category)} <small>${d}m</small>
        </button>`;
      })
      .join('');
  }

  function renderTelemetry() {
    let freeTotal = 0;
    let exploredCount = 0;
    for (let y = 0; y < GRID_H; y++) {
      for (let x = 0; x < GRID_W; x++) {
        if (sim.grid[y][x] === 0) {
          freeTotal++;
          if (sim.explored[y][x]) exploredCount++;
        }
      }
    }
    telState.textContent = sim.policyState;
    telSteps.textContent = String(sim.steps);
    telDist.textContent = sim.actualDist.toFixed(1);
    telExplored.textContent = `${Math.round((exploredCount / Math.max(1, freeTotal)) * 100)}%`;
    telObjects.textContent = `${sim.discovered.size}/${sim.scene.objects.length}`;
  }

  function renderUI() {
    renderTelemetry();
    renderSeenChips();
    updateQaAnswer();
  }

  // Smooth continuous animation loop (60fps glide & frontier pulse)
  function animateSim() {
    pulsePhase += 0.08;
    if (sim) {
      visPose.x += (sim.agent.x - visPose.x) * 0.24;
      visPose.y += (sim.agent.y - visPose.y) * 0.24;
      visPose.angle = lerpAngle(visPose.angle, sim.agent.angle, 0.24);
      render3D();
      render2D();
    }
    requestAnimationFrame(animateSim);
  }

  function populateGoalControls(scene) {
    const categories = [...new Set(scene.objects.map((o) => o.category))];
    categorySelect.innerHTML = categories.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join('');

    const presets = scene.objects.slice(0, 4);
    languagePresets.innerHTML = presets
      .map((o) => `<button class="chip" type="button" data-desc="${escapeHtml(o.desc)}">${escapeHtml(o.category)}</button>`)
      .join('');
    languageInput.value = presets[0] ? presets[0].desc : '';

    const qaExamples = [
      `Where is the ${scene.objects[0]?.category || 'sofa'}?`,
      `Where is the ${scene.objects[Math.min(3, scene.objects.length - 1)]?.category || 'table'}?`,
      'How many objects are in this scene?',
    ];
    qaPresets.innerHTML = qaExamples
      .map((q) => `<button class="chip" type="button" data-q="${escapeHtml(q)}">${escapeHtml(q)}</button>`)
      .join('');
    qaInput.value = qaExamples[0];

    selectedRefId = scene.objects[0]?.id || null;
    refImagesEl.innerHTML = scene.objects
      .slice(0, 6)
      .map(
        (o, idx) => `
        <button class="ref-card ${idx === 0 ? 'active' : ''}" type="button" data-id="${escapeHtml(o.id)}">
          ${
            o.thumb
              ? `<img class="ref-thumb-img" src="${o.thumb}" alt="${escapeHtml(o.label)}">`
              : `<div class="ref-swatch" style="background:${escapeHtml(o.color)}">${escapeHtml(o.category.toUpperCase())}</div>`
          }
          <span>${escapeHtml(o.label)}</span>
        </button>`
      )
      .join('');
  }

  // Expose live sync hook for uploaded images & videos from Room Scanner (web/finder.js)
  window.MTU3D_SYNC_UPLOADED_SCENE = function syncUploadedScene(payload, scrollToSim = false) {
    if (!payload || !Array.isArray(payload.objects) || !payload.objects.length) return;
    payload.objects.forEach((o) => {
      if (o.thumb) {
        const img = new Image();
        img.src = o.thumb;
        o._img = img;
      }
    });
    SCENES.uploaded = payload;
    let opt = sceneSelect.querySelector('option[value="uploaded"]');
    if (!opt) {
      opt = document.createElement('option');
      opt.value = 'uploaded';
      sceneSelect.insertBefore(opt, sceneSelect.firstChild);
    }
    const kind = payload.mediaType === 'video' ? `Video · ${payload.frameCount}f` : 'Image';
    opt.textContent = `Uploaded (${kind}): ${payload.mediaName} (${payload.objects.length} objs)`;
    sceneSelect.value = 'uploaded';

    const banner = document.getElementById('sim-synced-banner');
    const bTitle = document.getElementById('sim-banner-title');
    const bText = document.getElementById('sim-banner-text');
    const bPill = document.getElementById('sim-banner-pill');
    if (banner) banner.classList.add('sim-synced-active');
    if (bTitle) bTitle.textContent = `Synced from ${payload.mediaType === 'video' ? 'Video' : 'Image'}`;
    if (bText) bText.textContent = `"${payload.mediaName}" — ${payload.objects.length} detected objects mapped into 3D space with real crops.`;
    if (bPill) bPill.textContent = payload.mediaType === 'video' ? `${payload.frameCount} frames → walkthrough` : 'Live 3D layout';

    resetSim(true);
    logMessage(`Synced "${payload.mediaName}" (${payload.objects.length} objects) into 3D Simulator.`, 'success', 'SYNCED');
    if (scrollToSim) {
      const el = document.getElementById('simulator');
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  function resetSim(repopulate = false) {
    stopAuto();
    stopScan();
    hideGoalOverlay();
    const scene = SCENES[sceneSelect.value] || SCENES.apartment;
    if (repopulate) populateGoalControls(scene);
    const grid = buildGrid(scene);
    const explored = Array.from({ length: GRID_H }, () => Array(GRID_W).fill(false));

    sim = {
      scene,
      grid,
      explored,
      agent: { ...scene.start },
      discovered: new Set(),
      obsCounts: new Map(),
      frontiers: [],
      activeFrontier: null,
      manualGoal: null,
      skippedFrontiers: new Set(),
      stallCount: 0,
      path: [],
      trail: [{ x: scene.start.x, y: scene.start.y }],
      steps: 0,
      actualDist: 0,
      optimalDist: 1,
      policyState: 'READY',
      done: false,
    };
    sim.optimalDist = computeOptimalDist();
    visPose.x = scene.start.x;
    visPose.y = scene.start.y;
    visPose.angle = scene.start.angle;

    telSpl.textContent = '—';
    simLog.innerHTML = '';
    observe();
    sim.frontiers = findFrontiers();
    logMessage(`Initialized "${scene.name}". Press Start, 360° Scan, or click any map cell.`, '', 'INIT');
    renderUI();
  }

  function startAuto() {
    if (running) { stopAuto(); return; }
    stopScan();
    hideGoalOverlay();
    if (sim.done) resetSim(false);
    sim.optimalDist = computeOptimalDist();
    running = true;
    btnPlay.textContent = 'Pause Exploration';
    timer = setInterval(stepAutonomous, Number(speedSelect.value));
  }

  function stopAuto() {
    running = false;
    btnPlay.textContent = 'Start Exploration';
    if (timer) { clearInterval(timer); timer = null; }
  }

  function stopScan() {
    scanning = false;
    if (btnScan) btnScan.textContent = '360° Scan';
    if (scanTimer) { clearInterval(scanTimer); scanTimer = null; }
  }

  function run360Scan() {
    if (scanning) { stopScan(); return; }
    stopAuto();
    hideGoalOverlay();
    scanning = true;
    if (btnScan) btnScan.textContent = 'Scanning…';
    sim.policyState = 'SCANNING';
    let ticks = 0;
    logMessage('Performing 360° active perception sweep…', 'highlight', 'SCAN');
    scanTimer = setInterval(() => {
      ticks += 1;
      sim.agent.angle += Math.PI / 6;
      observe();
      sim.frontiers = findFrontiers();
      renderUI();
      if (ticks >= 12) {
        stopScan();
        sim.policyState = sim.done ? 'COMPLETE' : 'READY';
        logMessage(`Sweep complete — ${sim.discovered.size}/${sim.scene.objects.length} objects seen, ${sim.frontiers.length} frontiers mapped.`, 'success', 'SCAN OK');
        renderUI();
      }
    }, 95);
  }

  // Event wiring
  document.querySelectorAll('.mode-tab[data-mode]').forEach((tab) => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.mode-tab[data-mode]').forEach((t) => t.classList.remove('active'));
      tab.classList.add('active');
      mode = tab.dataset.mode;
      document.getElementById('mode-category').hidden = mode !== 'category';
      document.getElementById('mode-language').hidden = mode !== 'language';
      document.getElementById('mode-image').hidden = mode !== 'image';
      document.getElementById('mode-qa').hidden = mode !== 'qa';
      sim.done = false;
      sim.manualGoal = null;
      hideGoalOverlay();
      sim.optimalDist = computeOptimalDist();
      renderUI();
    });
  });

  document.querySelectorAll('.sim-sensor-tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.sim-sensor-tab').forEach((t) => t.classList.remove('active'));
      tab.classList.add('active');
      sensorMode = tab.dataset.sensor || 'rgb';
    });
  });

  languagePresets.addEventListener('click', (e) => {
    const btn = e.target.closest('.chip');
    if (!btn) return;
    languageInput.value = btn.dataset.desc;
    sim.done = false;
    hideGoalOverlay();
    renderUI();
  });

  qaPresets.addEventListener('click', (e) => {
    const btn = e.target.closest('.chip');
    if (!btn) return;
    qaInput.value = btn.dataset.q;
    sim.done = false;
    hideGoalOverlay();
    renderUI();
  });
  qaInput.addEventListener('input', () => renderUI());

  refImagesEl.addEventListener('click', (e) => {
    const card = e.target.closest('.ref-card');
    if (!card) return;
    document.querySelectorAll('.ref-card').forEach((c) => c.classList.remove('active'));
    card.classList.add('active');
    selectedRefId = card.dataset.id;
    sim.done = false;
    hideGoalOverlay();
    renderUI();
  });

  sceneSelect.addEventListener('change', () => resetSim(true));
  categorySelect.addEventListener('change', () => { sim.done = false; hideGoalOverlay(); sim.optimalDist = computeOptimalDist(); renderUI(); });
  languageInput.addEventListener('input', () => { sim.done = false; hideGoalOverlay(); renderUI(); });
  speedSelect.addEventListener('change', () => {
    if (running) { stopAuto(); startAuto(); }
  });
  btnPlay.addEventListener('click', startAuto);
  btnStep.addEventListener('click', () => { stopAuto(); stopScan(); hideGoalOverlay(); stepAutonomous(); });
  if (btnScan) btnScan.addEventListener('click', run360Scan);
  btnReset.addEventListener('click', () => resetSim(false));

  // Click any perceived object chip to navigate directly to it
  if (seenChipsEl) {
    seenChipsEl.addEventListener('click', (e) => {
      const chip = e.target.closest('[data-nav-obj]');
      if (!chip) return;
      const obj = sim.scene.objects.find((o) => o.id === chip.dataset.navObj);
      if (!obj) return;
      stopAuto();
      stopScan();
      hideGoalOverlay();
      sim.done = false;
      sim.manualGoal = { gx: Math.floor(obj.x), gy: Math.floor(obj.y) };
      logMessage(`Manual A* route set to "${obj.label}"`, 'highlight', 'ROUTE');
      startAuto();
    });
  }

  // Interactive 2D Map hover + click-to-navigate
  canvas2d.addEventListener('mousemove', (e) => {
    const rect = canvas2d.getBoundingClientRect();
    const gx = Math.floor(((e.clientX - rect.left) / rect.width) * GRID_W);
    const gy = Math.floor(((e.clientY - rect.top) / rect.height) * GRID_H);
    hoverCell = gx >= 0 && gx < GRID_W && gy >= 0 && gy < GRID_H ? { gx, gy } : null;
  });
  canvas2d.addEventListener('mouseleave', () => { hoverCell = null; });
  canvas2d.addEventListener('click', (e) => {
    const rect = canvas2d.getBoundingClientRect();
    const gx = Math.floor(((e.clientX - rect.left) / rect.width) * GRID_W);
    const gy = Math.floor(((e.clientY - rect.top) / rect.height) * GRID_H);
    if (gx < 0 || gx >= GRID_W || gy < 0 || gy >= GRID_H || sim.grid[gy][gx] === 1) return;
    stopAuto();
    stopScan();
    hideGoalOverlay();
    sim.done = false;
    sim.manualGoal = { gx, gy };
    sim.path = aStar(sim.grid, Math.floor(sim.agent.x), Math.floor(sim.agent.y), gx, gy, true, sim.explored);
    logMessage(`Navigating via A* to cell (${gx}, ${gy})`, 'highlight', 'WAYPOINT');
    startAuto();
  });

  // Manual WASD / Arrow steering
  window.addEventListener('keydown', (e) => {
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
    const key = e.key.toLowerCase();
    let moved = false;
    if (key === 'w' || e.key === 'ArrowUp') {
      const nx = sim.agent.x + Math.cos(sim.agent.angle) * 0.35;
      const ny = sim.agent.y + Math.sin(sim.agent.angle) * 0.35;
      if (!isBlocked(sim.grid, nx, ny, 0.14)) {
        sim.agent.x = nx; sim.agent.y = ny;
        sim.actualDist += 0.35;
        sim.trail.push({ x: nx, y: ny });
        moved = true;
      }
    } else if (key === 's' || e.key === 'ArrowDown') {
      const nx = sim.agent.x - Math.cos(sim.agent.angle) * 0.35;
      const ny = sim.agent.y - Math.sin(sim.agent.angle) * 0.35;
      if (!isBlocked(sim.grid, nx, ny, 0.14)) {
        sim.agent.x = nx; sim.agent.y = ny;
        sim.actualDist += 0.35;
        sim.trail.push({ x: nx, y: ny });
        moved = true;
      }
    } else if (key === 'a' || e.key === 'ArrowLeft') {
      sim.agent.angle -= 0.2;
      moved = true;
    } else if (key === 'd' || e.key === 'ArrowRight') {
      sim.agent.angle += 0.2;
      moved = true;
    }
    if (moved) {
      e.preventDefault();
      stopAuto();
      stopScan();
      hideGoalOverlay();
      sim.manualGoal = null;
      sim.steps += 1;
      sim.policyState = 'MANUAL';
      observe();
      sim.frontiers = findFrontiers();
      renderUI();
    }
  });

  // Load paper & environment status from Node backend
  async function loadPaper() {
    try {
      const res = await fetch('/api/paper');
      const data = await res.json();
      document.getElementById('abstract-text').textContent = data.abstract;
      document.getElementById('bibtex-text').textContent = data.bibtex;

      document.getElementById('authors-list').innerHTML = data.authors
        .map((a) => {
          const name = a.corresponding ? `${a.name}<sup>✉</sup>` : a.name;
          return a.url ? `<a href="${a.url}" target="_blank" rel="noreferrer">${name}</a>` : name;
        })
        .join(', ');

      document.getElementById('benchmarks-grid').innerHTML = data.benchmarks
        .map(
          (b) => `
          <article class="card">
            <div class="card-tag">${b.name}</div>
            <div class="bench-gain">${b.gain}</div>
            <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, b.gainValue * 3.4)}%"></div></div>
            <h3>${b.task}</h3>
            <p>${b.description}</p>
            <span class="code-ref">${b.script}</span>
          </article>`
        )
        .join('');

      document.getElementById('pipeline-grid').innerHTML = data.pipeline
        .map(
          (p) => `
          <article class="card">
            <div class="card-tag">${p.stage}</div>
            <h3>${p.title}</h3>
            <p>${p.summary}</p>
            <span class="code-ref">${p.file}</span>
          </article>`
        )
        .join('');
    } catch {
      document.getElementById('abstract-text').textContent =
        'Start the local server (`node server.js`) to load live paper metadata and environment checks.';
    }
  }

  const SETUP_COMMANDS = {
    env: `conda create -n mtu3d python=3.8 -y\nconda activate mtu3d\npip3 install torch==2.0.0 torchvision==0.15.1\npython3 -m pip install nvidia-cudnn-cu11==8.7.0.84\npip3 install -r requirements.txt`,
    minkowski: `git clone https://github.com/NVIDIA/MinkowskiEngine.git\nsudo apt install python3-distutils\nconda install openblas-devel -c anaconda\ncd MinkowskiEngine\npython setup.py install --blas_include_dirs=\${CONDA_PREFIX}/include --blas=openblas`,
    habitat: `cd hm3d-online && git clone https://github.com/CASIA-IVA-Lab/FastSAM.git\ncd FastSAM && pip install -r requirements.txt && cd ../..\nconda install habitat-sim=0.2.3 headless -c conda-forge -c aihabitat -y\ngit clone --branch v0.2.3 https://github.com/facebookresearch/habitat-lab.git\ncd habitat-lab && pip install -e habitat-lab && pip install -e habitat-baselines`,
    run: `# Stage 1 & 2 Training\npython3 run.py --config-path configs/embodied-pq3d-final --config-name embodied_scan_instseg.yaml\npython3 run.py --config-path configs/embodied-pq3d-final --config-name embodied_vle.yaml\n\n# Online Navigation Evaluation\nbash run_nav.sh`,
  };

  function renderSetupCmd(key) {
    document.getElementById('setup-cmd-box').textContent = SETUP_COMMANDS[key] || SETUP_COMMANDS.env;
  }

  document.getElementById('setup-tabs').addEventListener('click', (e) => {
    const btn = e.target.closest('.chip');
    if (!btn) return;
    document.querySelectorAll('#setup-tabs .chip').forEach((c) => c.classList.remove('active'));
    btn.classList.add('active');
    renderSetupCmd(btn.dataset.setup);
  });

  document.getElementById('btn-copy-setup').addEventListener('click', async () => {
    const text = document.getElementById('setup-cmd-box').textContent;
    await navigator.clipboard.writeText(text);
    const btn = document.getElementById('btn-copy-setup');
    btn.textContent = 'Copied ✓';
    setTimeout(() => (btn.textContent = 'Copy Commands'), 1500);
  });

  async function loadStatus(refresh = false) {
    const activeEl = document.getElementById('active-services-grid');
    const gridEl = document.getElementById('status-grid');
    const heroPill = document.getElementById('hero-mode-pill');
    try {
      const res = await fetch(`/api/status${refresh ? '?refresh=1' : ''}`);
      const data = await res.json();
      heroPill.innerHTML = data.neuralInferenceReady ? '<i></i>NEURAL READY' : '<i></i>ACTIVE';

      activeEl.innerHTML = Object.values(data.activeServices || {})
        .map(
          (s) => `
          <div class="status-item is-active">
            <div class="status-top">
              <strong>${s.label}</strong>
              <span class="status-badge ok">${s.ok ? 'ACTIVE' : 'OFFLINE'}</span>
            </div>
            <div class="status-detail">${s.detail}</div>
          </div>`
        )
        .join('');

      gridEl.innerHTML = Object.values(data.checks)
        .map(
          (c) => `
          <div class="status-item ${c.ok ? 'is-active' : ''}">
            <div class="status-top">
              <strong>${c.label}</strong>
              <span class="status-badge ${c.ok ? 'ok' : 'optional'}">${c.ok ? 'READY' : 'OPTIONAL'}</span>
            </div>
            <div class="status-detail">${c.detail}</div>
          </div>`
        )
        .join('');
    } catch {
      heroPill.innerHTML = '<i></i>STATIC';
      gridEl.innerHTML = '<div class="status-item">Run <code>node server.js</code> to inspect local PyTorch, CUDA, and checkpoint status.</div>';
    }
  }

  // Bento Hero quick search & "+ Add Item" triggers
  const bentoSearch = document.getElementById('bento-quick-search');
  if (bentoSearch) {
    bentoSearch.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter') return;
      const q = bentoSearch.value.trim();
      const vocabCard = document.getElementById('vf-vocab-card');
      const vocabSearch = document.getElementById('vf-vocab-search');
      if (vocabCard) {
        vocabCard.open = true;
        if (vocabSearch) {
          vocabSearch.value = q;
          vocabSearch.dispatchEvent(new Event('input'));
        }
        vocabCard.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    });
  }

  const bentoAddBtn = document.getElementById('bento-add-vocab-btn');
  if (bentoAddBtn) {
    bentoAddBtn.addEventListener('click', () => {
      const vocabCard = document.getElementById('vf-vocab-card');
      const newItem = document.getElementById('vf-vocab-new-item');
      if (vocabCard) {
        vocabCard.open = true;
        vocabCard.scrollIntoView({ behavior: 'smooth', block: 'center' });
        setTimeout(() => newItem && newItem.focus(), 350);
      }
    });
  }

  document.getElementById('btn-copy-bibtex').addEventListener('click', async () => {
    const text = document.getElementById('bibtex-text').textContent;
    if (!text) return;
    await navigator.clipboard.writeText(text);
    const btn = document.getElementById('btn-copy-bibtex');
    btn.textContent = 'Copied ✓';
    setTimeout(() => (btn.textContent = 'Copy BibTeX'), 1500);
  });

  document.getElementById('btn-refresh-status').addEventListener('click', () => loadStatus(true));

  // Boot
  renderSetupCmd('env');
  resetSim(true);
  loadPaper();
  loadStatus(false);
  animateSim();
})();
