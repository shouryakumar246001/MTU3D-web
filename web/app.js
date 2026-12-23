(() => {
  const GRID_W = 24;
  const GRID_H = 18;
  const FOV = Math.PI / 2;
  const MAX_RANGE = 7.5;

  const SCENES = {
    apartment: {
      name: 'Apartment Suite',
      start: { x: 2.5, y: 2.5, angle: 0.2 },
      walls: [
        // Outer border
        ...Array.from({ length: GRID_W }, (_, x) => [x, 0]),
        ...Array.from({ length: GRID_W }, (_, x) => [x, GRID_H - 1]),
        ...Array.from({ length: GRID_H }, (_, y) => [0, y]),
        ...Array.from({ length: GRID_H }, (_, y) => [GRID_W - 1, y]),
        // Living / Kitchen divider (doorway at y=4,5)
        [8, 1], [8, 2], [8, 3], [8, 6], [8, 7], [8, 8],
        // Hallway horizontal wall (doorways at x=4,5 and x=13,14 and x=20,21)
        [1, 9], [2, 9], [3, 9], [6, 9], [7, 9], [8, 9], [9, 9], [10, 9], [11, 9], [12, 9], [15, 9], [16, 9], [17, 9], [18, 9], [19, 9], [22, 9],
        // Bedroom / Study divider (doorway at y=13,14)
        [15, 10], [15, 11], [15, 12], [15, 15], [15, 16],
        // Kitchen / Dining divider (doorway at y=4,5)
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

  // DOM refs
  const canvas3d = document.getElementById('canvas-3d');
  const ctx3d = canvas3d.getContext('2d');
  const canvas2d = document.getElementById('canvas-2d');
  const ctx2d = canvas2d.getContext('2d');

  const sceneSelect = document.getElementById('scene-select');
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
  const btnReset = document.getElementById('btn-reset');
  const simLog = document.getElementById('sim-log');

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
  let selectedRefId = null;
  let running = false;
  let timer = null;
  let sim = null;

  function buildGrid(scene) {
    const grid = Array.from({ length: GRID_H }, () => Array(GRID_W).fill(0));
    for (const [wx, wy] of scene.walls) {
      if (wy >= 0 && wy < GRID_H && wx >= 0 && wx < GRID_W) grid[wy][wx] = 1;
    }
    return grid;
  }

  function isBlocked(grid, x, y) {
    const gx = Math.floor(x);
    const gy = Math.floor(y);
    if (gx < 0 || gx >= GRID_W || gy < 0 || gy >= GRID_H) return true;
    return grid[gy][gx] === 1;
  }

  function aStar(grid, sx, sy, tx, ty, allowUnexplored = true, explored = null) {
    const key = (x, y) => `${x},${y}`;
    const open = [{ x: sx, y: sy, g: 0, f: Math.hypot(tx - sx, ty - sy) }];
    const came = new Map();
    const gScore = new Map([[key(sx, sy), 0]]);
    const closed = new Set();
    const dirs = [[1, 0], [-1, 0], [0, 1], [0, -1]];

    while (open.length > 0) {
      open.sort((a, b) => a.f - b.f);
      const cur = open.shift();
      const ck = key(cur.x, cur.y);
      if (cur.x === tx && cur.y === ty) {
        const path = [];
        let k = ck;
        while (came.has(k)) {
          const [px, py] = k.split(',').map(Number);
          path.unshift({ x: px + 0.5, y: py + 0.5 });
          k = came.get(k);
        }
        return path;
      }
      closed.add(ck);
      for (const [dx, dy] of dirs) {
        const nx = cur.x + dx;
        const ny = cur.y + dy;
        if (nx < 0 || nx >= GRID_W || ny < 0 || ny >= GRID_H) continue;
        if (grid[ny][nx] === 1) continue;
        if (!allowUnexplored && explored && !explored[ny][nx]) continue;
        const nk = key(nx, ny);
        if (closed.has(nk)) continue;
        const stepCost = explored && !explored[ny][nx] ? 1.4 : 1.0;
        const tg = cur.g + stepCost;
        if (tg < (gScore.get(nk) ?? Infinity)) {
          came.set(nk, ck);
          gScore.set(nk, tg);
          open.push({ x: nx, y: ny, g: tg, f: tg + Math.hypot(tx - nx, ty - ny) });
        }
      }
    }
    return [];
  }

  const STOP_WORDS = new Set([
    'the', 'is', 'are', 'was', 'were', 'where', 'what', 'which', 'who', 'how', 'many',
    'find', 'locate', 'show', 'look', 'for', 'near', 'next', 'with', 'without', 'and',
    'that', 'this', 'from', 'into', 'onto', 'over', 'under', 'about', 'around', 'there',
    'room', 'scene', 'area', 'zone', 'color', 'kind', 'type', 'object', 'objects',
  ]);

  function scoreObject(obj) {
    if (mode === 'category') {
      return obj.category.toLowerCase() === categorySelect.value.toLowerCase() ? 0.96 : 0.05;
    }
    if (mode === 'image') {
      return obj.id === selectedRefId ? 0.98 : 0.04;
    }
    const qSource = mode === 'qa' ? qaInput.value : languageInput.value;
    const q = (qSource || '').toLowerCase().trim();
    if (!q) return 0.1;
    const rawTokens = q.replace(/[?.,!]/g, '').split(/\s+/).filter((t) => t.length >= 2);
    const tokens = rawTokens.filter((t) => !STOP_WORDS.has(t));
    if (!tokens.length) return 0.1;
    const cat = obj.category.toLowerCase();
    const haystack = `${cat} ${obj.label} ${obj.desc}`.toLowerCase();
    // Exact category phrase match bonus (e.g. "dining table", "refrigerator", "sofa")
    const catBonus = q.includes(cat) ? 0.55 : 0;
    let hits = 0;
    for (const t of tokens) {
      if (haystack.includes(t)) hits += 1;
    }
    if (hits === 0 && catBonus === 0) return 0.08;
    return Math.min(0.97, Math.max(0.15, catBonus + (hits / tokens.length) * 0.78));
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
      const doneNote = sim.done ? ' (Exploration complete)' : ' (Still exploring…)';
      qaAnswer.textContent = `Evidence: ${seenObjs.length} of ${sim.scene.objects.length} objects observed${doneNote}: ${seenObjs.map((o) => o.category).join(', ') || 'none yet'}.`;
      return;
    }
    let best = null;
    let bestScore = 0;
    for (const o of seenObjs) {
      const s = scoreObject(o);
      if (s > bestScore) {
        bestScore = s;
        best = o;
      }
    }
    if (best && bestScore >= 0.55) {
      const dist = Math.hypot(best.x - sim.agent.x, best.y - sim.agent.y).toFixed(1);
      qaAnswer.textContent = `Answer: Found "${best.label}" (${best.desc}) at (${best.x.toFixed(1)}, ${best.y.toFixed(1)}), ${dist}m away.`;
    } else {
      qaAnswer.textContent = `Exploring (${sim.discovered.size}/${sim.scene.objects.length} objects seen)… Gathering more observations to answer.`;
    }
  }

  function getTargetObject() {
    const objs = sim.scene.objects;
    let best = objs[0];
    let bestScore = -1;
    for (const o of objs) {
      const s = scoreObject(o);
      if (s > bestScore) {
        bestScore = s;
        best = o;
      }
    }
    return best;
  }

  function logMessage(msg, cls = '') {
    const div = document.createElement('div');
    div.className = `log-entry ${cls}`;
    div.textContent = msg;
    simLog.prepend(div);
    while (simLog.children.length > 40) simLog.removeChild(simLog.lastChild);
  }

  function observe() {
    const { grid, explored, agent, scene, discovered } = sim;
    const rays = 72;
    for (let i = 0; i < rays; i++) {
      const rayAngle = agent.angle - FOV / 2 + (FOV * i) / (rays - 1);
      for (let d = 0.2; d <= MAX_RANGE; d += 0.2) {
        const rx = agent.x + Math.cos(rayAngle) * d;
        const ry = agent.y + Math.sin(rayAngle) * d;
        const gx = Math.floor(rx);
        const gy = Math.floor(ry);
        if (gx < 0 || gx >= GRID_W || gy < 0 || gy >= GRID_H) break;
        explored[gy][gx] = true;
        if (grid[gy][gx] === 1) break;

        for (const obj of scene.objects) {
          if (!discovered.has(obj.id) && Math.hypot(rx - obj.x, ry - obj.y) <= obj.r + 0.35) {
            discovered.add(obj.id);
            const conf = scoreObject(obj);
            if (conf >= 0.65) {
              logMessage(`[Step ${sim.steps}] Grounded "${obj.label}" (conf ${conf.toFixed(2)}) — switching to target navigation`, 'highlight');
            } else {
              logMessage(`[Step ${sim.steps}] Perceived "${obj.label}" (${obj.category})`);
            }
          }
        }
      }
    }
  }

  function findFrontiers() {
    const { grid, explored } = sim;
    const frontiers = [];
    const dirs = [[1, 0], [-1, 0], [0, 1], [0, -1]];
    for (let y = 1; y < GRID_H - 1; y++) {
      for (let x = 1; x < GRID_W - 1; x++) {
        if (!explored[y][x] || grid[y][x] === 1) continue;
        let adjUnexplored = 0;
        for (const [dx, dy] of dirs) {
          if (!explored[y + dy][x + dx]) adjUnexplored++;
        }
        if (adjUnexplored > 0) frontiers.push({ x: x + 0.5, y: y + 0.5, gx: x, gy: y });
      }
    }
    // Downsample/cluster nearby frontiers
    const clustered = [];
    for (const f of frontiers) {
      if (!clustered.some((c) => Math.hypot(c.x - f.x, c.y - f.y) < 2.1)) {
        clustered.push(f);
      }
    }
    return clustered;
  }

  function stepAutonomous() {
    if (sim.done) return;
    sim.steps += 1;

    // Check discovered objects for target match
    let groundedTarget = null;
    let bestScore = 0;
    for (const obj of sim.scene.objects) {
      if (!sim.discovered.has(obj.id)) continue;
      const s = scoreObject(obj);
      if (s > bestScore) {
        bestScore = s;
        groundedTarget = obj;
      }
    }

    const frontiers = findFrontiers();
    sim.frontiers = frontiers;

    const isCountingQa = mode === 'qa' && (qaInput.value || '').toLowerCase().includes('how many');
    let goalPt = null;
    if (!isCountingQa && groundedTarget && bestScore >= 0.65) {
      sim.policyState = 'GROUNDED';
      goalPt = { x: Math.floor(groundedTarget.x), y: Math.floor(groundedTarget.y) };
      if (Math.hypot(sim.agent.x - groundedTarget.x, sim.agent.y - groundedTarget.y) <= groundedTarget.r + 0.95) {
        sim.done = true;
        sim.policyState = mode === 'qa' ? 'ANSWERED' : 'REACHED';
        const spl = sim.optimalDist / Math.max(sim.optimalDist, sim.actualDist, 0.01);
        telSpl.textContent = spl.toFixed(2);
        logMessage(`[Step ${sim.steps}] ${mode === 'qa' ? 'Evidence gathered' : 'Goal reached'}: ${groundedTarget.label}! SPL = ${spl.toFixed(2)}`, 'success');
        stopAuto();
        renderAll();
        return;
      }
    } else if (frontiers.length > 0) {
      sim.policyState = 'EXPLORING';
      // Sort frontiers by distance and pick first reachable one not skipped
      const sorted = [...frontiers].sort(
        (a, b) => Math.hypot(a.x - sim.agent.x, a.y - sim.agent.y) - Math.hypot(b.x - sim.agent.x, b.y - sim.agent.y)
      );
      const pick = sorted.find((f) => !sim.skippedFrontiers.has(`${f.gx},${f.gy}`)) || sorted[0];
      if (!sim.skippedFrontiers.has(`${pick.gx},${pick.gy}`) && sorted.length === 1 && sim.lastPos) {
        if (Math.hypot(sim.agent.x - sim.lastPos.x, sim.agent.y - sim.lastPos.y) < 0.05) {
          sim.stallCount += 1;
        }
      }
      goalPt = { x: pick.gx, y: pick.gy };
    } else {
      sim.done = true;
      sim.policyState = isCountingQa ? 'ANSWERED' : 'EXHAUSTED';
      if (isCountingQa) {
        logMessage(`[Step ${sim.steps}] Exploration complete — observed ${sim.discovered.size}/${sim.scene.objects.length} objects.`, 'success');
      } else {
        logMessage(`[Step ${sim.steps}] All frontiers explored. Target not confidently matched.`, 'highlight');
      }
      stopAuto();
      renderAll();
      return;
    }

    const sx = Math.floor(sim.agent.x);
    const sy = Math.floor(sim.agent.y);
    const path = aStar(sim.grid, sx, sy, goalPt.x, goalPt.y, true, sim.explored);
    sim.path = path;

    if (path.length > 0) {
      const next = path[0];
      const dx = next.x - sim.agent.x;
      const dy = next.y - sim.agent.y;
      const targetAngle = Math.atan2(dy, dx);
      sim.agent.angle = targetAngle;
      const dist = Math.hypot(dx, dy);
      const stepSize = Math.min(0.65, dist);
      sim.agent.x += Math.cos(targetAngle) * stepSize;
      sim.agent.y += Math.sin(targetAngle) * stepSize;
      sim.actualDist += stepSize;
      sim.trail.push({ x: sim.agent.x, y: sim.agent.y });
      sim.stallCount = 0;
    } else {
      // Mark unreachable frontier & scan
      if (sim.policyState === 'EXPLORING') {
        sim.skippedFrontiers.add(`${goalPt.x},${goalPt.y}`);
      }
      sim.agent.angle += 0.55;
      sim.stallCount += 1;
      if (sim.stallCount > 25) {
        sim.done = true;
        sim.policyState = 'EXHAUSTED';
        stopAuto();
      }
    }
    sim.lastPos = { x: sim.agent.x, y: sim.agent.y };

    observe();
    renderAll();
  }

  function render3D() {
    const w = canvas3d.width;
    const h = canvas3d.height;
    ctx3d.clearRect(0, 0, w, h);

    // Ceiling & floor (monochrome obsidian slate)
    const ceilGrad = ctx3d.createLinearGradient(0, 0, 0, h / 2);
    ceilGrad.addColorStop(0, '#070708');
    ceilGrad.addColorStop(1, '#121215');
    ctx3d.fillStyle = ceilGrad;
    ctx3d.fillRect(0, 0, w, h / 2);

    const floorGrad = ctx3d.createLinearGradient(0, h / 2, 0, h);
    floorGrad.addColorStop(0, '#121215');
    floorGrad.addColorStop(1, '#1f1f24');
    ctx3d.fillStyle = floorGrad;
    ctx3d.fillRect(0, h / 2, w, h / 2);

    const numCols = 160;
    const colW = w / numCols;
    const zBuffer = new Array(numCols).fill(Infinity);

    for (let i = 0; i < numCols; i++) {
      const rayAngle = sim.agent.angle - FOV / 2 + (FOV * i) / (numCols - 1);
      const cosA = Math.cos(rayAngle);
      const sinA = Math.sin(rayAngle);
      let hitDist = MAX_RANGE;

      for (let d = 0.08; d <= MAX_RANGE; d += 0.06) {
        const rx = sim.agent.x + cosA * d;
        const ry = sim.agent.y + sinA * d;
        if (isBlocked(sim.grid, rx, ry)) {
          hitDist = d;
          break;
        }
      }

      const corrected = hitDist * Math.cos(rayAngle - sim.agent.angle);
      zBuffer[i] = corrected;
      if (hitDist < MAX_RANGE) {
        const wallH = Math.min(h * 1.4, (h * 0.92) / Math.max(0.25, corrected));
        const shade = Math.max(22, Math.floor(138 - corrected * 16));
        ctx3d.fillStyle = `rgb(${shade}, ${shade}, ${Math.min(255, shade + 4)})`;
        ctx3d.fillRect(i * colW, (h - wallH) / 2, colW + 1, wallH);
      }
    }

    // Project 3D objects
    const visibleObjs = [];
    for (const obj of sim.scene.objects) {
      const dx = obj.x - sim.agent.x;
      const dy = obj.y - sim.agent.y;
      const dist = Math.hypot(dx, dy);
      if (dist > MAX_RANGE) continue;
      let relAngle = Math.atan2(dy, dx) - sim.agent.angle;
      while (relAngle > Math.PI) relAngle -= Math.PI * 2;
      while (relAngle < -Math.PI) relAngle += Math.PI * 2;
      if (Math.abs(relAngle) > FOV * 0.62) continue;
      visibleObjs.push({ obj, dist, relAngle });
    }
    visibleObjs.sort((a, b) => b.dist - a.dist);

    for (const { obj, dist, relAngle } of visibleObjs) {
      const screenX = (0.5 + relAngle / FOV) * w;
      const colIdx = Math.max(0, Math.min(numCols - 1, Math.floor((screenX / w) * numCols)));
      if (dist > zBuffer[colIdx] + 0.35) continue;

      const boxH = Math.min(h * 0.9, ((h * 0.85) / Math.max(0.35, dist)) * obj.h);
      const boxW = Math.min(w * 0.45, ((h * 0.85) / Math.max(0.35, dist)) * (obj.r * 1.4));
      const bx = screenX - boxW / 2;
      const by = h / 2 + (h * 0.42) / Math.max(0.35, dist) - boxH;

      // Render real cropped photo billboard for objects from uploaded image/video!
      ctx3d.globalAlpha = 0.95;
      if (obj._img && obj._img.complete && obj._img.naturalWidth > 0) {
        ctx3d.drawImage(obj._img, bx, by, boxW, boxH);
      } else {
        ctx3d.fillStyle = obj.color;
        if (obj.category === 'sofa' || obj.category === 'armchair') {
          ctx3d.fillRect(bx, by + boxH * 0.35, boxW, boxH * 0.65);
          ctx3d.fillRect(bx + boxW * 0.08, by, boxW * 0.84, boxH * 0.42);
          ctx3d.fillStyle = 'rgba(0,0,0,0.22)';
          ctx3d.fillRect(bx, by + boxH * 0.35, boxW * 0.14, boxH * 0.65);
          ctx3d.fillRect(bx + boxW * 0.86, by + boxH * 0.35, boxW * 0.14, boxH * 0.65);
        } else if (obj.category === 'tv') {
          ctx3d.fillStyle = '#1e293b';
          ctx3d.fillRect(bx, by, boxW, boxH * 0.68);
          ctx3d.fillStyle = obj.color;
          ctx3d.fillRect(bx + 3, by + 3, Math.max(2, boxW - 6), Math.max(2, boxH * 0.68 - 6));
          ctx3d.fillStyle = '#475569';
          ctx3d.fillRect(bx + boxW * 0.38, by + boxH * 0.68, boxW * 0.24, boxH * 0.32);
        } else if (obj.category === 'plant') {
          ctx3d.fillStyle = '#92400e';
          ctx3d.fillRect(bx + boxW * 0.25, by + boxH * 0.62, boxW * 0.5, boxH * 0.38);
          ctx3d.fillStyle = obj.color;
          ctx3d.beginPath();
          ctx3d.arc(screenX, by + boxH * 0.4, boxW * 0.45, 0, Math.PI * 2);
          ctx3d.fill();
        } else if (obj.category === 'lamp') {
          ctx3d.fillStyle = '#94a3b8';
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
          ctx3d.fillStyle = 'rgba(255,255,255,0.12)';
          ctx3d.fillRect(bx, by, boxW, Math.max(3, boxH * 0.12));
        }
      }
      ctx3d.globalAlpha = 1;

      const conf = scoreObject(obj);
      const isTarget = conf >= 0.65;
      ctx3d.strokeStyle = isTarget ? '#f5f5f7' : 'rgba(244, 244, 245, 0.42)';
      ctx3d.lineWidth = isTarget ? 2.5 : 1.1;
      ctx3d.strokeRect(bx, by, boxW, boxH);

      ctx3d.fillStyle = isTarget ? '#f5f5f7' : '#09090b';
      const tagText = isTarget ? `TARGET: ${obj.category.toUpperCase()} (${conf.toFixed(2)})` : obj.category;
      ctx3d.font = 'bold 11px Consolas, monospace';
      const tw = ctx3d.measureText(tagText).width + 10;
      ctx3d.fillRect(bx, Math.max(6, by - 18), tw, 16);
      ctx3d.fillStyle = isTarget ? '#09090b' : '#f4f4f5';
      ctx3d.fillText(tagText, bx + 5, Math.max(18, by - 6));
    }

    // HUD Crosshair & Heading Compass
    ctx3d.strokeStyle = 'rgba(245, 245, 247, 0.4)';
    ctx3d.lineWidth = 1;
    ctx3d.beginPath();
    ctx3d.moveTo(w / 2 - 8, h / 2);
    ctx3d.lineTo(w / 2 + 8, h / 2);
    ctx3d.moveTo(w / 2, h / 2 - 8);
    ctx3d.lineTo(w / 2, h / 2 + 8);
    ctx3d.stroke();

    const deg = Math.round((((sim.agent.angle * 180) / Math.PI) % 360 + 360) % 360);
    ctx3d.fillStyle = 'rgba(9, 9, 11, 0.78)';
    ctx3d.fillRect(w / 2 - 42, 8, 84, 20);
    ctx3d.fillStyle = '#f5f5f7';
    ctx3d.font = 'bold 11px Consolas, monospace';
    ctx3d.textAlign = 'center';
    ctx3d.fillText(`HDG ${deg}°`, w / 2, 22);
    ctx3d.textAlign = 'left';

    camStatus.textContent = `Pose (${sim.agent.x.toFixed(1)}, ${sim.agent.y.toFixed(1)}) · ${visibleObjs.length} in FOV`;
  }

  function render2D() {
    const w = canvas2d.width;
    const h = canvas2d.height;
    const cw = w / GRID_W;
    const ch = h / GRID_H;
    ctx2d.clearRect(0, 0, w, h);

    for (let y = 0; y < GRID_H; y++) {
      for (let x = 0; x < GRID_W; x++) {
        if (!sim.explored[y][x]) {
          ctx2d.fillStyle = '#070709';
        } else if (sim.grid[y][x] === 1) {
          ctx2d.fillStyle = '#3f3f46';
        } else {
          ctx2d.fillStyle = '#151518';
        }
        ctx2d.fillRect(x * cw, y * ch, cw + 0.5, ch + 0.5);
      }
    }

    // Frontiers (crisp white dots)
    for (const f of sim.frontiers) {
      ctx2d.fillStyle = 'rgba(255, 255, 255, 0.72)';
      ctx2d.beginPath();
      ctx2d.arc(f.x * cw, f.y * ch, 4.0, 0, Math.PI * 2);
      ctx2d.fill();
    }

    // A* Path
    if (sim.path.length > 0) {
      ctx2d.strokeStyle = '#f5f5f7';
      ctx2d.lineWidth = 2;
      ctx2d.setLineDash([4, 3]);
      ctx2d.beginPath();
      ctx2d.moveTo(sim.agent.x * cw, sim.agent.y * ch);
      for (const p of sim.path) ctx2d.lineTo(p.x * cw, p.y * ch);
      ctx2d.stroke();
      ctx2d.setLineDash([]);
    }

    // Trail
    if (sim.trail.length > 1) {
      ctx2d.strokeStyle = 'rgba(244, 244, 245, 0.3)';
      ctx2d.lineWidth = 1.6;
      ctx2d.beginPath();
      ctx2d.moveTo(sim.trail[0].x * cw, sim.trail[0].y * ch);
      for (const p of sim.trail) ctx2d.lineTo(p.x * cw, p.y * ch);
      ctx2d.stroke();
    }

    // Objects (true fog-of-war: only show once perceived!)
    for (const obj of sim.scene.objects) {
      const seen = sim.discovered.has(obj.id);
      if (!seen) continue;
      const isTarget = scoreObject(obj) >= 0.65;
      ctx2d.fillStyle = obj.color;
      ctx2d.beginPath();
      ctx2d.arc(obj.x * cw, obj.y * ch, obj.r * cw * 0.75, 0, Math.PI * 2);
      ctx2d.fill();
      if (isTarget) {
        ctx2d.strokeStyle = '#f5f5f7';
        ctx2d.lineWidth = 2.2;
        ctx2d.stroke();
      }
    }

    // Agent FOV cone + marker
    ctx2d.fillStyle = 'rgba(245, 245, 247, 0.12)';
    ctx2d.beginPath();
    ctx2d.moveTo(sim.agent.x * cw, sim.agent.y * ch);
    ctx2d.arc(sim.agent.x * cw, sim.agent.y * ch, MAX_RANGE * cw * 0.55, sim.agent.angle - FOV / 2, sim.agent.angle + FOV / 2);
    ctx2d.closePath();
    ctx2d.fill();

    ctx2d.fillStyle = '#f5f5f7';
    ctx2d.beginPath();
    ctx2d.arc(sim.agent.x * cw, sim.agent.y * ch, 5.5, 0, Math.PI * 2);
    ctx2d.fill();

    mapStatus.textContent = `${sim.frontiers.length} frontiers · ${sim.path.length} A* waypoints`;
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

  function renderAll() {
    render3D();
    render2D();
    renderTelemetry();
    updateQaAnswer();
  }

  function populateGoalControls(scene) {
    const categories = [...new Set(scene.objects.map((o) => o.category))];
    categorySelect.innerHTML = categories.map((c) => `<option value="${c}">${c}</option>`).join('');

    const presets = scene.objects.slice(0, 4);
    languagePresets.innerHTML = presets
      .map((o) => `<button class="chip" type="button" data-desc="${o.desc}">${o.category}</button>`)
      .join('');
    languageInput.value = presets[0].desc;

    const qaExamples = [
      `Where is the ${scene.objects[0].category}?`,
      `Where is the ${scene.objects[3]?.category || 'table'}?`,
      'How many objects are in this scene?',
    ];
    qaPresets.innerHTML = qaExamples
      .map((q) => `<button class="chip" type="button" data-q="${q}">${q}</button>`)
      .join('');
    qaInput.value = qaExamples[0];

    selectedRefId = scene.objects[0].id;
    refImagesEl.innerHTML = scene.objects
      .slice(0, 6)
      .map(
        (o, idx) => `
        <button class="ref-card ${idx === 0 ? 'active' : ''}" type="button" data-id="${o.id}">
          ${
            o.thumb
              ? `<img class="ref-thumb-img" src="${o.thumb}" alt="${o.label}">`
              : `<div class="ref-swatch" style="background:${o.color}">${o.category.toUpperCase()}</div>`
          }
          <span>${o.label}</span>
        </button>`
      )
      .join('');
  }

  // Expose live sync hook for uploaded images & videos from Room Scanner (web/finder.js)
  window.MTU3D_SYNC_UPLOADED_SCENE = function syncUploadedScene(payload, scrollToSim = false) {
    if (!payload || !Array.isArray(payload.objects) || !payload.objects.length) return;

    // Preload real object crop thumbnails so 3D view renders crisp image billboards
    payload.objects.forEach((o) => {
      if (o.thumb) {
        const img = new Image();
        img.onload = () => { if (sim && sim.scene === payload) render3D(); };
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
    logMessage(`Synced "${payload.mediaName}" (${payload.objects.length} objects) from Room Scanner into 3D Simulator.`, 'success');

    if (scrollToSim) {
      const el = document.getElementById('simulator');
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  function resetSim(repopulate = false) {
    stopAuto();
    const scene = SCENES[sceneSelect.value];
    if (repopulate) populateGoalControls(scene);
    const grid = buildGrid(scene);
    const explored = Array.from({ length: GRID_H }, () => Array(GRID_W).fill(false));
    const targetObj = scene.objects[0];
    const optPath = aStar(grid, Math.floor(scene.start.x), Math.floor(scene.start.y), Math.floor(targetObj.x), Math.floor(targetObj.y), true);

    sim = {
      scene,
      grid,
      explored,
      agent: { ...scene.start },
      discovered: new Set(),
      frontiers: [],
      skippedFrontiers: new Set(),
      lastPos: null,
      stallCount: 0,
      path: [],
      trail: [{ x: scene.start.x, y: scene.start.y }],
      steps: 0,
      actualDist: 0,
      optimalDist: Math.max(1, optPath.length),
      policyState: 'READY',
      done: false,
    };
    telSpl.textContent = '—';
    simLog.innerHTML = '';
    observe();
    sim.frontiers = findFrontiers();
    logMessage(`Initialized "${scene.name}". Select a Category, Language, or Image goal and press Start.`);
    renderAll();
  }

  function startAuto() {
    if (running) {
      stopAuto();
      return;
    }
    if (sim.done) resetSim(false);
    // Recompute optimal path for currently selected target
    const target = getTargetObject();
    const optPath = aStar(sim.grid, Math.floor(sim.agent.x), Math.floor(sim.agent.y), Math.floor(target.x), Math.floor(target.y), true);
    sim.optimalDist = Math.max(1, optPath.length);
    running = true;
    btnPlay.textContent = '⏸ Pause Exploration';
    timer = setInterval(stepAutonomous, Number(speedSelect.value));
  }

  function stopAuto() {
    running = false;
    btnPlay.textContent = '▶ Start Autonomous Exploration';
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
  }

  // Event wiring (scoped strictly to Simulator mode tabs, not Room Scanner tabs)
  document.querySelectorAll('.mode-tab[data-mode]').forEach((tab) => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.mode-tab[data-mode]').forEach((t) => t.classList.remove('active'));
      tab.classList.add('active');
      mode = tab.dataset.mode;
      document.getElementById('mode-category').hidden = mode !== 'category';
      document.getElementById('mode-language').hidden = mode !== 'language';
      document.getElementById('mode-image').hidden = mode !== 'image';
      document.getElementById('mode-qa').hidden = mode !== 'qa';
      renderAll();
    });
  });

  languagePresets.addEventListener('click', (e) => {
    const btn = e.target.closest('.chip');
    if (!btn) return;
    languageInput.value = btn.dataset.desc;
    renderAll();
  });

  qaPresets.addEventListener('click', (e) => {
    const btn = e.target.closest('.chip');
    if (!btn) return;
    qaInput.value = btn.dataset.q;
    renderAll();
  });
  qaInput.addEventListener('input', () => renderAll());

  refImagesEl.addEventListener('click', (e) => {
    const card = e.target.closest('.ref-card');
    if (!card) return;
    document.querySelectorAll('.ref-card').forEach((c) => c.classList.remove('active'));
    card.classList.add('active');
    selectedRefId = card.dataset.id;
    renderAll();
  });

  sceneSelect.addEventListener('change', () => resetSim(true));
  categorySelect.addEventListener('change', () => renderAll());
  languageInput.addEventListener('input', () => renderAll());
  speedSelect.addEventListener('change', () => {
    if (running) {
      stopAuto();
      startAuto();
    }
  });
  btnPlay.addEventListener('click', startAuto);
  btnStep.addEventListener('click', () => {
    stopAuto();
    stepAutonomous();
  });
  btnReset.addEventListener('click', () => resetSim(false));

  // Manual WASD / Arrow steering
  window.addEventListener('keydown', (e) => {
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
    const key = e.key.toLowerCase();
    let moved = false;
    if (key === 'w' || e.key === 'ArrowUp') {
      const nx = sim.agent.x + Math.cos(sim.agent.angle) * 0.35;
      const ny = sim.agent.y + Math.sin(sim.agent.angle) * 0.35;
      if (!isBlocked(sim.grid, nx, ny)) {
        sim.agent.x = nx;
        sim.agent.y = ny;
        sim.actualDist += 0.35;
        sim.trail.push({ x: nx, y: ny });
        moved = true;
      }
    } else if (key === 's' || e.key === 'ArrowDown') {
      const nx = sim.agent.x - Math.cos(sim.agent.angle) * 0.35;
      const ny = sim.agent.y - Math.sin(sim.agent.angle) * 0.35;
      if (!isBlocked(sim.grid, nx, ny)) {
        sim.agent.x = nx;
        sim.agent.y = ny;
        sim.actualDist += 0.35;
        sim.trail.push({ x: nx, y: ny });
        moved = true;
      }
    } else if (key === 'a' || e.key === 'ArrowLeft') {
      sim.agent.angle -= 0.18;
      moved = true;
    } else if (key === 'd' || e.key === 'ArrowRight') {
      sim.agent.angle += 0.18;
      moved = true;
    }
    if (moved) {
      e.preventDefault();
      sim.steps += 1;
      observe();
      sim.frontiers = findFrontiers();
      renderAll();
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
      // Fallback if opened without server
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
})();
