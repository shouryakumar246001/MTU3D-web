(() => {
  const MAX_WORK_DIM = 400;
  const PATCH_DIM = 12;

  const COLOR_PROFILES = {
    red: { hues: [[0, 18], [340, 360]], minS: 0.28, minV: 0.18, maxV: 1, hex: '#ef4444' },
    orange: { hues: [[14, 42]], minS: 0.3, minV: 0.25, maxV: 1, hex: '#f97316' },
    yellow: { hues: [[38, 68]], minS: 0.25, minV: 0.35, maxV: 1, hex: '#eab308' },
    green: { hues: [[72, 165]], minS: 0.2, minV: 0.15, maxV: 1, hex: '#22c55e' },
    teal: { hues: [[160, 200]], minS: 0.2, minV: 0.18, maxV: 1, hex: '#14b8a6' },
    cyan: { hues: [[165, 205]], minS: 0.22, minV: 0.22, maxV: 1, hex: '#06b6d4' },
    blue: { hues: [[195, 258]], minS: 0.22, minV: 0.15, maxV: 1, hex: '#3b82f6' },
    purple: { hues: [[255, 305]], minS: 0.2, minV: 0.15, maxV: 1, hex: '#a855f7' },
    pink: { hues: [[300, 345]], minS: 0.2, minV: 0.28, maxV: 1, hex: '#ec4899' },
    brown: { hues: [[12, 42]], minS: 0.22, minV: 0.12, maxV: 0.68, hex: '#a1623b' },
    wood: { hues: [[16, 44]], minS: 0.22, minV: 0.18, maxV: 0.78, hex: '#b45309' },
    wooden: { hues: [[16, 44]], minS: 0.22, minV: 0.18, maxV: 0.78, hex: '#b45309' },
    oak: { hues: [[20, 48]], minS: 0.2, minV: 0.25, maxV: 0.85, hex: '#d97706' },
    white: { hues: [], maxS: 0.22, minV: 0.76, maxV: 1, hex: '#f1f5f9' },
    gray: { hues: [], maxS: 0.22, minV: 0.28, maxV: 0.78, hex: '#94a3b8' },
    grey: { hues: [], maxS: 0.22, minV: 0.28, maxV: 0.78, hex: '#94a3b8' },
    black: { hues: [], maxS: 1, minV: 0, maxV: 0.24, hex: '#1e293b' },
    dark: { hues: [], maxS: 1, minV: 0, maxV: 0.3, hex: '#334155' },
  };

  // Object-to-color hint fallback when user types object names without explicit color
  const OBJECT_HINTS = {
    plant: 'green',
    tree: 'green',
    leaf: 'green',
    fern: 'green',
    sofa: 'brown',
    couch: 'brown',
    table: 'wood',
    desk: 'wood',
    bookshelf: 'brown',
    shelf: 'brown',
    lamp: 'yellow',
    light: 'yellow',
    tv: 'blue',
    screen: 'blue',
    monitor: 'blue',
    bed: 'white',
    fridge: 'gray',
    refrigerator: 'gray',
    armchair: 'red',
    chair: 'red',
  };

  function rgbToHsv(r, g, b) {
    const rn = r / 255;
    const gn = g / 255;
    const bn = b / 255;
    const max = Math.max(rn, gn, bn);
    const min = Math.min(rn, gn, bn);
    const d = max - min;
    let h = 0;
    if (d !== 0) {
      if (max === rn) h = ((gn - bn) / d) % 6;
      else if (max === gn) h = (bn - rn) / d + 2;
      else h = (rn - gn) / d + 4;
      h *= 60;
      if (h < 0) h += 360;
    }
    const s = max === 0 ? 0 : d / max;
    return [h, s, max];
  }

  function extractFeatures(imgData, rx, ry, rw, rh, needTemplate = true) {
    const { data, width, height } = imgData;
    const x0 = Math.max(0, Math.floor(rx));
    const y0 = Math.max(0, Math.floor(ry));
    const x1 = Math.min(width, Math.floor(rx + rw));
    const y1 = Math.min(height, Math.floor(ry + rh));
    const w = Math.max(1, x1 - x0);
    const h = Math.max(1, y1 - y0);

    // 36 chromatic bins (12 H x 3 S) + 4 grayscale value bins = 40
    const hsvHist = new Float32Array(40);
    const edgeHist = new Float32Array(8);
    const stride = Math.max(1, Math.floor(Math.min(w, h) / 28));
    let samples = 0;
    let edgeSum = 0;

    for (let y = y0; y < y1; y += stride) {
      for (let x = x0; x < x1; x += stride) {
        const idx = (y * width + x) * 4;
        const r = data[idx];
        const g = data[idx + 1];
        const b = data[idx + 2];
        const [hue, sat, val] = rgbToHsv(r, g, b);
        if (sat < 0.16) {
          const vBin = Math.min(3, Math.floor(val * 4));
          hsvHist[36 + vBin] += 1;
        } else {
          const hBin = Math.min(11, Math.floor(hue / 30));
          const sBin = Math.min(2, Math.floor(sat * 3));
          hsvHist[hBin * 3 + sBin] += 1;
        }
        samples++;

        // Compact Sobel gradient on neighbors
        if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
          const lum = (px, py) => {
            const p = (py * width + px) * 4;
            return 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
          };
          const gx = lum(x + 1, y) - lum(x - 1, y);
          const gy = lum(x, y + 1) - lum(x, y - 1);
          const mag = Math.hypot(gx, gy);
          if (mag > 14) {
            let ang = Math.atan2(gy, gx) + Math.PI; // [0, 2PI]
            const eBin = Math.min(7, Math.floor((ang / (Math.PI * 2)) * 8));
            edgeHist[eBin] += mag;
            edgeSum += mag;
          }
        }
      }
    }

    if (samples > 0) {
      for (let i = 0; i < hsvHist.length; i++) hsvHist[i] /= samples;
    }
    if (edgeSum > 0) {
      for (let i = 0; i < edgeHist.length; i++) edgeHist[i] /= edgeSum;
    }
    const edgeDensity = samples > 0 ? Math.min(1, edgeSum / (samples * 180)) : 0;

    let template = null;
    if (needTemplate) {
      template = new Float32Array(PATCH_DIM * PATCH_DIM * 3);
      for (let py = 0; py < PATCH_DIM; py++) {
        for (let px = 0; px < PATCH_DIM; px++) {
          const sx = Math.min(width - 1, x0 + Math.floor(((px + 0.5) / PATCH_DIM) * w));
          const sy = Math.min(height - 1, y0 + Math.floor(((py + 0.5) / PATCH_DIM) * h));
          const idx = (sy * width + sx) * 4;
          const out = (py * PATCH_DIM + px) * 3;
          template[out] = data[idx] / 255;
          template[out + 1] = data[idx + 1] / 255;
          template[out + 2] = data[idx + 2] / 255;
        }
      }
    }

    return { hsvHist, edgeHist, edgeDensity, template };
  }

  function histIntersection(a, b) {
    let sum = 0;
    for (let i = 0; i < a.length; i++) sum += Math.min(a[i], b[i]);
    return sum;
  }

  function cosineSim(a, b) {
    let dot = 0;
    let na = 0;
    let nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    if (na === 0 || nb === 0) return 0;
    return dot / Math.sqrt(na * nb);
  }

  function nccSim(a, b) {
    let meanA = 0;
    let meanB = 0;
    const n = a.length;
    for (let i = 0; i < n; i++) {
      meanA += a[i];
      meanB += b[i];
    }
    meanA /= n;
    meanB /= n;
    let num = 0;
    let denA = 0;
    let denB = 0;
    for (let i = 0; i < n; i++) {
      const da = a[i] - meanA;
      const db = b[i] - meanB;
      num += da * db;
      denA += da * da;
      denB += db * db;
    }
    if (denA < 1e-6 || denB < 1e-6) return 0.5;
    return Math.max(0, Math.min(1, (num / Math.sqrt(denA * denB) + 1) / 2));
  }

  function iou(a, b) {
    const x1 = Math.max(a.x, b.x);
    const y1 = Math.max(a.y, b.y);
    const x2 = Math.min(a.x + a.w, b.x + b.w);
    const y2 = Math.min(a.y + a.h, b.y + b.h);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const union = a.w * a.h + b.w * b.h - inter;
    return union > 0 ? inter / union : 0;
  }

  function nms(boxes, topK = 3, iouThresh = 0.35) {
    const sorted = [...boxes].sort((a, b) => b.score - a.score);
    const kept = [];
    for (const box of sorted) {
      if (kept.every((k) => iou(k, box) <= iouThresh)) {
        kept.push(box);
        if (kept.length >= topK) break;
      }
    }
    return kept;
  }

  function resolveTextProfiles(text) {
    const tokens = (text || '').toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean);
    const matched = [];
    for (const t of tokens) {
      if (COLOR_PROFILES[t]) matched.push({ token: t, profile: COLOR_PROFILES[t] });
      else if (OBJECT_HINTS[t]) matched.push({ token: t, profile: COLOR_PROFILES[OBJECT_HINTS[t]] });
    }
    if (matched.length === 0) return [{ token: 'blue', profile: COLOR_PROFILES.blue }];
    return matched;
  }

  function matchesColorProfile(hue, sat, val, profile) {
    if (val < profile.minV || val > profile.maxV) return false;
    if (profile.maxS !== undefined && sat > profile.maxS) return false;
    if (profile.minS !== undefined && sat < profile.minS) return false;
    if (profile.hues.length === 0) return true;
    return profile.hues.some(([lo, hi]) => hue >= lo && hue <= hi);
  }

  function buildTextMask(imgData, text) {
    const { data, width, height } = imgData;
    const profiles = resolveTextProfiles(text);
    // Build integral image of pixel match ratio for O(1) window scoring!
    const integral = new Float32Array((width + 1) * (height + 1));
    for (let y = 0; y < height; y++) {
      let rowSum = 0;
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const [h, s, v] = rgbToHsv(data[idx], data[idx + 1], data[idx + 2]);
        let hit = 0;
        for (const { profile } of profiles) {
          if (matchesColorProfile(h, s, v, profile)) {
            hit = 1;
            break;
          }
        }
        rowSum += hit;
        integral[(y + 1) * (width + 1) + (x + 1)] = integral[y * (width + 1) + (x + 1)] + rowSum;
      }
    }
    return { integral, width, height, profiles };
  }

  function queryIntegral(integral, strideW, x, y, w, h) {
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    const x1 = Math.floor(x + w);
    const y1 = Math.floor(y + h);
    return (
      integral[y1 * strideW + x1] -
      integral[y0 * strideW + x1] -
      integral[y1 * strideW + x0] +
      integral[y0 * strideW + x0]
    );
  }

  function searchFrame({ imgData, queryMode, refFeatures, refAspect, textQuery, topK, threshold }) {
    const { width, height } = imgData;
    const candidates = [];
    const gridCols = 24;
    const gridRows = 18;
    const heatmap = new Float32Array(gridCols * gridRows);
    const heatCounts = new Float32Array(gridCols * gridRows);

    if (queryMode === 'image' && refFeatures) {
      const scales = [0.2, 0.3, 0.44, 0.6];
      for (const s of scales) {
        let winH = Math.max(24, Math.floor(Math.min(width, height) * s));
        let winW = Math.max(24, Math.floor(winH * refAspect));
        if (winW > width * 0.9) {
          winW = Math.floor(width * 0.9);
          winH = Math.max(20, Math.floor(winW / refAspect));
        }
        if (winH > height * 0.9) continue;

        const stepX = Math.max(10, Math.floor(winW * 0.28));
        const stepY = Math.max(10, Math.floor(winH * 0.28));

        for (let y = 0; y <= height - winH; y += stepY) {
          for (let x = 0; x <= width - winW; x += stepX) {
            const f = extractFeatures(imgData, x, y, winW, winH, true);
            const colorSim = histIntersection(refFeatures.hsvHist, f.hsvHist);
            const edgeSim = cosineSim(refFeatures.edgeHist, f.edgeHist);
            const templateSim = nccSim(refFeatures.template, f.template);
            const score = 0.45 * colorSim + 0.25 * edgeSim + 0.30 * templateSim;

            if (score >= threshold) {
              candidates.push({
                x, y, w: winW, h: winH,
                score,
                colorSim,
                edgeSim,
                templateSim,
              });
            }
            // Accumulate coarse heatmap
            const gx0 = Math.floor((x / width) * gridCols);
            const gy0 = Math.floor((y / height) * gridRows);
            const gx1 = Math.min(gridCols - 1, Math.floor(((x + winW) / width) * gridCols));
            const gy1 = Math.min(gridRows - 1, Math.floor(((y + winH) / height) * gridRows));
            for (let gy = gy0; gy <= gy1; gy++) {
              for (let gx = gx0; gx <= gx1; gx++) {
                const gi = gy * gridCols + gx;
                heatmap[gi] = Math.max(heatmap[gi], score);
                heatCounts[gi] += 1;
              }
            }
          }
        }
      }
    } else {
      const { integral, profiles } = buildTextMask(imgData, textQuery);
      const strideW = width + 1;
      const scales = [
        [0.18, 0.18],
        [0.26, 0.22],
        [0.22, 0.30],
        [0.36, 0.28],
      ];
      for (const [sw, sh] of scales) {
        const winW = Math.max(24, Math.floor(width * sw));
        const winH = Math.max(24, Math.floor(height * sh));
        const stepX = Math.max(8, Math.floor(winW * 0.25));
        const stepY = Math.max(8, Math.floor(winH * 0.25));
        for (let y = 0; y <= height - winH; y += stepY) {
          for (let x = 0; x <= width - winW; x += stepX) {
            const sum = queryIntegral(integral, strideW, x, y, winW, winH);
            const ratio = sum / (winW * winH);
            if (ratio < 0.08) continue;
            // Mild preference for tight matches over huge sparse boxes
            const score = Math.min(0.98, ratio * 1.18 + (ratio > 0.55 ? 0.08 : 0));
            if (score >= threshold) {
              candidates.push({
                x, y, w: winW, h: winH,
                score,
                colorSim: ratio,
                edgeSim: 0,
                templateSim: 0,
                hintTokens: profiles.map((p) => p.token).join(', '),
              });
            }
            const gx0 = Math.floor((x / width) * gridCols);
            const gy0 = Math.floor((y / height) * gridRows);
            const gx1 = Math.min(gridCols - 1, Math.floor(((x + winW) / width) * gridCols));
            const gy1 = Math.min(gridRows - 1, Math.floor(((y + winH) / height) * gridRows));
            for (let gy = gy0; gy <= gy1; gy++) {
              for (let gx = gx0; gx <= gx1; gx++) {
                heatmap[gy * gridCols + gx] = Math.max(heatmap[gy * gridCols + gx], score);
              }
            }
          }
        }
      }
    }

    const detections = nms(candidates, topK, 0.35);
    return {
      detections,
      bestScore: detections.length ? detections[0].score : 0,
      heatmap,
      gridCols,
      gridRows,
    };
  }

  function formatTime(sec) {
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${String(m).padStart(2, '0')}:${s.toFixed(1).padStart(4, '0')}`;
  }

  // Synthesize crisp demo indoor room scenes so users can test immediately
  function drawDemoRoom(ctx, w, h, offsetX = 0) {
    ctx.fillStyle = '#18201d';
    ctx.fillRect(0, 0, w, h);

    // Wall & baseboard
    const wallGrad = ctx.createLinearGradient(0, 0, 0, h * 0.68);
    wallGrad.addColorStop(0, '#2a3330');
    wallGrad.addColorStop(1, '#39433f');
    ctx.fillStyle = wallGrad;
    ctx.fillRect(0, 0, w, h * 0.68);

    // Floor
    const floorGrad = ctx.createLinearGradient(0, h * 0.68, 0, h);
    floorGrad.addColorStop(0, '#5a4636');
    floorGrad.addColorStop(1, '#382c22');
    ctx.fillStyle = floorGrad;
    ctx.fillRect(0, h * 0.68, w, h * 0.32);

    ctx.save();
    ctx.translate(-offsetX, 0);

    // Window (light blue sky)
    ctx.fillStyle = '#7dd3fc';
    ctx.fillRect(42, 34, 96, 78);
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 4;
    ctx.strokeRect(42, 34, 96, 78);

    // Potted green plant
    ctx.fillStyle = '#92400e';
    ctx.fillRect(156, 152, 32, 34);
    ctx.fillStyle = '#22c55e';
    ctx.beginPath();
    ctx.arc(172, 128, 28, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#16a34a';
    ctx.beginPath();
    ctx.arc(158, 138, 18, 0, Math.PI * 2);
    ctx.arc(186, 138, 18, 0, Math.PI * 2);
    ctx.fill();

    // Brown leather sofa
    ctx.fillStyle = '#8b4513';
    ctx.fillRect(210, 138, 126, 48);
    ctx.fillStyle = '#a0522d';
    ctx.fillRect(218, 114, 110, 34);
    ctx.fillStyle = '#6f360e';
    ctx.fillRect(204, 130, 14, 56);
    ctx.fillRect(330, 130, 14, 56);

    // Yellow floor lamp
    ctx.fillStyle = '#cbd5e1';
    ctx.fillRect(368, 92, 5, 98);
    ctx.fillStyle = '#eab308';
    ctx.beginPath();
    ctx.moveTo(348, 96);
    ctx.lineTo(392, 96);
    ctx.lineTo(382, 62);
    ctx.lineTo(358, 62);
    ctx.closePath();
    ctx.fill();

    // Blue TV / Monitor on stand (further right for video pan)
    ctx.fillStyle = '#1e293b';
    ctx.fillRect(428, 74, 112, 68);
    ctx.fillStyle = '#2563eb';
    ctx.fillRect(435, 81, 98, 54);
    ctx.fillStyle = '#475569';
    ctx.fillRect(472, 142, 24, 16);
    ctx.fillRect(436, 158, 96, 30);

    // Red accent armchair
    ctx.fillStyle = '#dc2626';
    ctx.fillRect(574, 124, 74, 62);
    ctx.fillStyle = '#b91c1c';
    ctx.fillRect(580, 102, 62, 30);

    // Wooden dining table
    ctx.fillStyle = '#b45309';
    ctx.fillRect(680, 134, 118, 16);
    ctx.fillRect(692, 150, 10, 42);
    ctx.fillRect(776, 150, 10, 42);

    ctx.restore();
  }

  function initFinder() {
    const root = document.getElementById('visual-finder');
    if (!root) return;

    const sceneInput = document.getElementById('vf-scene-input');
    const sceneDrop = document.getElementById('vf-scene-drop');
    const refInput = document.getElementById('vf-ref-input');
    const refDrop = document.getElementById('vf-ref-drop');
    const refPreview = document.getElementById('vf-ref-preview');
    const textInput = document.getElementById('vf-text-input');
    const textChips = document.getElementById('vf-text-chips');
    const queryTabs = document.querySelectorAll('.vf-qtab');
    const btnDemoImage = document.getElementById('vf-demo-image');
    const btnDemoVideo = document.getElementById('vf-demo-video');
    const btnRun = document.getElementById('vf-btn-run');
    const btnCrop = document.getElementById('vf-btn-crop');
    const btnExport = document.getElementById('vf-btn-export');
    const btnClearLog = document.getElementById('vf-clear-log');
    const chkHeatmap = document.getElementById('vf-chk-heatmap');
    const chkBoxes = document.getElementById('vf-chk-boxes');
    const rngTopK = document.getElementById('vf-topk');
    const rngThresh = document.getElementById('vf-thresh');
    const lblTopK = document.getElementById('vf-topk-val');
    const lblThresh = document.getElementById('vf-thresh-val');

    const viewerCanvas = document.getElementById('vf-canvas');
    const viewerCtx = viewerCanvas.getContext('2d');
    const progressWrap = document.getElementById('vf-progress-wrap');
    const progressBar = document.getElementById('vf-progress-bar');
    const progressText = document.getElementById('vf-progress-text');
    const resultSummary = document.getElementById('vf-summary');
    const timelineWrap = document.getElementById('vf-timeline-wrap');
    const timelineBars = document.getElementById('vf-timeline-bars');
    const matchesStrip = document.getElementById('vf-matches-strip');
    const historyList = document.getElementById('vf-history-list');

    const state = {
      mediaType: 'image',
      mediaName: 'None loaded',
      frames: [], // { canvas, imgData, timestampSec, result }
      activeFrameIdx: 0,
      queryMode: 'image',
      refCanvas: null,
      refFeatures: null,
      refAspect: 1,
      cropMode: false,
      dragStart: null,
      dragCur: null,
    };

    function setRefFromCanvas(canvas, label = 'Custom crop') {
      state.refCanvas = canvas;
      state.refAspect = Math.max(0.4, Math.min(2.5, canvas.width / Math.max(1, canvas.height)));
      const ctx = canvas.getContext('2d');
      const data = ctx.getImageData(0, 0, canvas.width, canvas.height);
      state.refFeatures = extractFeatures(data, 0, 0, canvas.width, canvas.height, true);
      refPreview.src = canvas.toDataURL('image/png');
      refPreview.hidden = false;
      refPreview.title = label;
    }

    function loadRefImageFromUrl(url, label = 'Reference image') {
      return new Promise((resolve) => {
        const img = new Image();
        img.onload = () => {
          const c = document.createElement('canvas');
          const scale = Math.min(1, 160 / Math.max(img.width, img.height));
          c.width = Math.max(16, Math.round(img.width * scale));
          c.height = Math.max(16, Math.round(img.height * scale));
          c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
          setRefFromCanvas(c, label);
          resolve();
        };
        img.src = url;
      });
    }

    function scaleToWorkCanvas(source, sw, sh) {
      const scale = Math.min(1, MAX_WORK_DIM / Math.max(sw, sh));
      const c = document.createElement('canvas');
      c.width = Math.max(32, Math.round(sw * scale));
      c.height = Math.max(32, Math.round(sh * scale));
      const ctx = c.getContext('2d');
      ctx.drawImage(source, 0, 0, c.width, c.height);
      return { canvas: c, imgData: ctx.getImageData(0, 0, c.width, c.height) };
    }

    function renderActiveFrame() {
      const frame = state.frames[state.activeFrameIdx];
      if (!frame) {
        viewerCanvas.width = 640;
        viewerCanvas.height = 320;
        viewerCtx.fillStyle = '#090f0e';
        viewerCtx.fillRect(0, 0, 640, 320);
        viewerCtx.fillStyle = '#7e8c81';
        viewerCtx.font = '14px Consolas, monospace';
        viewerCtx.textAlign = 'center';
        viewerCtx.fillText('Upload an image/video or click a Demo button above', 320, 160);
        viewerCtx.textAlign = 'left';
        return;
      }

      const { canvas: src, result, timestampSec } = frame;
      viewerCanvas.width = src.width;
      viewerCanvas.height = src.height;
      viewerCtx.drawImage(src, 0, 0);

      // Optional heatmap overlay
      if (result && chkHeatmap.checked && result.heatmap) {
        const cw = src.width / result.gridCols;
        const ch = src.height / result.gridRows;
        for (let gy = 0; gy < result.gridRows; gy++) {
          for (let gx = 0; gx < result.gridCols; gx++) {
            const v = result.heatmap[gy * result.gridCols + gx];
            if (v < 0.28) continue;
            const alpha = Math.min(0.48, (v - 0.25) * 0.7);
            viewerCtx.fillStyle = v > 0.65 ? `rgba(203, 243, 106, ${alpha})` : `rgba(110, 231, 183, ${alpha * 0.7})`;
            viewerCtx.fillRect(gx * cw, gy * ch, cw + 0.5, ch + 0.5);
          }
        }
      }

      // Bounding boxes
      if (result && chkBoxes.checked && result.detections.length > 0) {
        result.detections.forEach((d, idx) => {
          const isTop = idx === 0;
          viewerCtx.strokeStyle = isTop ? '#cbf36a' : '#6ee7b7';
          viewerCtx.lineWidth = isTop ? 3 : 2;
          viewerCtx.strokeRect(d.x, d.y, d.w, d.h);

          const label = `#${idx + 1} ${Math.round(d.score * 100)}%`;
          viewerCtx.font = 'bold 11px Consolas, monospace';
          const tw = viewerCtx.measureText(label).width + 10;
          const ly = Math.max(0, d.y - 18);
          viewerCtx.fillStyle = isTop ? '#cbf36a' : '#10b981';
          viewerCtx.fillRect(d.x, ly, tw, 17);
          viewerCtx.fillStyle = '#0b100f';
          viewerCtx.fillText(label, d.x + 5, ly + 12);
        });
      }

      // Frame stamp
      if (state.mediaType === 'video') {
        viewerCtx.fillStyle = 'rgba(11, 16, 15, 0.76)';
        viewerCtx.fillRect(8, 8, 128, 22);
        viewerCtx.fillStyle = '#cbf36a';
        viewerCtx.font = 'bold 11px Consolas, monospace';
        viewerCtx.fillText(`FRAME ${state.activeFrameIdx + 1}/${state.frames.length} · ${formatTime(timestampSec)}`, 14, 23);
      }

      // Live crop selection box
      if (state.cropMode && state.dragStart && state.dragCur) {
        const rx = Math.min(state.dragStart.x, state.dragCur.x);
        const ry = Math.min(state.dragStart.y, state.dragCur.y);
        const rw = Math.abs(state.dragCur.x - state.dragStart.x);
        const rh = Math.abs(state.dragCur.y - state.dragStart.y);
        viewerCtx.strokeStyle = '#fbbf77';
        viewerCtx.lineWidth = 2;
        viewerCtx.setLineDash([5, 3]);
        viewerCtx.strokeRect(rx, ry, rw, rh);
        viewerCtx.setLineDash([]);
      }
    }

    function renderResultsPanel() {
      const hasResults = state.frames.some((f) => f.result);
      if (!hasResults) {
        resultSummary.innerHTML = 'Loaded <strong>' + state.mediaName + '</strong> (' + state.frames.length + ' frame' + (state.frames.length === 1 ? '' : 's') + '). Click <strong>Find Target</strong> to search.';
        timelineWrap.hidden = true;
        matchesStrip.innerHTML = '';
        return;
      }

      const ranked = state.frames
        .map((f, idx) => ({ idx, score: f.result ? f.result.bestScore : 0, ts: f.timestampSec, count: f.result ? f.result.detections.length : 0 }))
        .sort((a, b) => b.score - a.score);
      const best = ranked[0];
      const activeRes = state.frames[state.activeFrameIdx]?.result;
      const topDet = activeRes?.detections?.[0];

      let breakdown = '';
      if (topDet && state.queryMode === 'image') {
        breakdown = ` · Color ${Math.round(topDet.colorSim * 100)}% · Edge ${Math.round(topDet.edgeSim * 100)}% · Template ${Math.round(topDet.templateSim * 100)}%`;
      } else if (topDet && state.queryMode === 'text') {
        breakdown = ` · Matched cues: ${topDet.hintTokens || textInput.value}`;
      }

      resultSummary.innerHTML =
        best.score > 0
          ? `<strong>Best match: ${Math.round(best.score * 100)}%</strong>${state.mediaType === 'video' ? ` at ${formatTime(best.ts)} (Frame ${best.idx + 1})` : ''} · ${best.count} box(es)${breakdown}`
          : 'No regions met the confidence threshold. Try lowering the threshold slider or choosing a different crop/color cue.';

      if (state.mediaType === 'video' && state.frames.length > 1) {
        timelineWrap.hidden = false;
        timelineBars.innerHTML = state.frames
          .map((f, idx) => {
            const pct = Math.round((f.result?.bestScore || 0) * 100);
            const isActive = idx === state.activeFrameIdx;
            return `<button type="button" class="vf-tbar ${isActive ? 'active' : ''}" data-idx="${idx}" title="Frame ${idx + 1} (${formatTime(f.timestampSec)}) — ${pct}%">
              <span class="vf-tbar-fill" style="height:${Math.max(8, pct)}%"></span>
              <small>${pct}%</small>
            </button>`;
          })
          .join('');
      } else {
        timelineWrap.hidden = true;
      }

      const topFrames = ranked.slice(0, Math.min(6, state.frames.length));
      matchesStrip.innerHTML = topFrames
        .map((item) => {
          const thumbUrl = state.frames[item.idx].canvas.toDataURL('image/jpeg', 0.65);
          const pct = Math.round(item.score * 100);
          return `<button type="button" class="vf-match-card ${item.idx === state.activeFrameIdx ? 'active' : ''}" data-idx="${item.idx}">
            <img src="${thumbUrl}" alt="Frame ${item.idx + 1}">
            <span>${state.mediaType === 'video' ? formatTime(item.ts) : 'Scene'} · <b>${pct}%</b></span>
          </button>`;
        })
        .join('');
    }

    async function saveSearchLog(entry) {
      try {
        const res = await fetch('/api/search-log', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(entry),
        });
        const data = await res.json();
        renderHistory(data.items || []);
      } catch {
        // Offline / static mode
      }
    }

    async function loadHistory() {
      try {
        const res = await fetch('/api/search-log');
        const data = await res.json();
        renderHistory(data.items || []);
      } catch {
        historyList.innerHTML = '<div class="vf-hist-empty">Start Node server to persist search history.</div>';
      }
    }

    function renderHistory(items) {
      if (!items.length) {
        historyList.innerHTML = '<div class="vf-hist-empty">No grounding runs logged yet.</div>';
        return;
      }
      historyList.innerHTML = items
        .slice(0, 8)
        .map(
          (i) => `<div class="vf-hist-row">
            <span class="vf-hist-tag">${i.mediaType.toUpperCase()}</span>
            <strong>${i.mediaName}</strong>
            <span>${i.queryType === 'text' ? `"${i.queryLabel}"` : 'Reference Image'}</span>
            <b>${i.bestConfidence}%</b>
            <small>${i.framesScanned} frame${i.framesScanned === 1 ? '' : 's'}</small>
          </div>`
        )
        .join('');
    }

    async function runSearch() {
      if (!state.frames.length) {
        resultSummary.textContent = 'Please upload an image/video or click a Demo button first.';
        return;
      }
      if (state.queryMode === 'image' && !state.refFeatures) {
        resultSummary.textContent = 'Upload a Reference Image or click "Draw Box on Scene" to crop a target first.';
        return;
      }

      const topK = Number(rngTopK.value);
      const threshold = Number(rngThresh.value) / 100;
      progressWrap.hidden = false;
      btnRun.disabled = true;

      let bestIdx = 0;
      let bestScore = -1;
      for (let i = 0; i < state.frames.length; i++) {
        progressText.textContent = `Scanning frame ${i + 1} / ${state.frames.length}…`;
        progressBar.style.width = `${Math.round(((i + 1) / state.frames.length) * 100)}%`;
        await new Promise((r) => setTimeout(r, 0));

        const res = searchFrame({
          imgData: state.frames[i].imgData,
          queryMode: state.queryMode,
          refFeatures: state.refFeatures,
          refAspect: state.refAspect,
          textQuery: textInput.value,
          topK,
          threshold,
        });
        state.frames[i].result = res;
        if (res.bestScore > bestScore) {
          bestScore = res.bestScore;
          bestIdx = i;
        }
      }

      state.activeFrameIdx = bestIdx;
      progressWrap.hidden = true;
      btnRun.disabled = false;
      renderActiveFrame();
      renderResultsPanel();

      const bestFrame = state.frames[bestIdx];
      await saveSearchLog({
        mediaName: state.mediaName,
        mediaType: state.mediaType,
        queryType: state.queryMode,
        queryLabel: state.queryMode === 'text' ? textInput.value : 'Cropped / uploaded target',
        framesScanned: state.frames.length,
        bestConfidence: Math.round(Math.max(0, bestScore) * 100),
        bestTimestampSec: state.mediaType === 'video' ? bestFrame.timestampSec : null,
        detectionsCount: bestFrame.result?.detections?.length || 0,
      });
    }

    async function loadSceneFile(file) {
      if (!file) return;
      state.mediaName = file.name;
      state.frames = [];
      state.activeFrameIdx = 0;

      if (file.type.startsWith('video/')) {
        state.mediaType = 'video';
        progressWrap.hidden = false;
        progressText.textContent = 'Decoding video frames…';
        progressBar.style.width = '10%';

        const url = URL.createObjectURL(file);
        const video = document.createElement('video');
        video.src = url;
        video.muted = true;
        video.playsInline = true;

        await new Promise((resolve, reject) => {
          video.onloadedmetadata = resolve;
          video.onerror = () => reject(new Error('Unsupported video codec in this browser'));
        }).catch((err) => {
          progressWrap.hidden = true;
          resultSummary.textContent = `Could not decode video: ${err.message}. Try MP4 (H.264) or WEBM.`;
        });

        if (!video.duration || !isFinite(video.duration)) {
          URL.revokeObjectURL(url);
          progressWrap.hidden = true;
          return;
        }

        const count = Math.min(16, Math.max(4, Math.ceil(video.duration * 1.5)));
        for (let i = 0; i < count; i++) {
          const t = Math.min(video.duration - 0.05, ((i + 0.5) / count) * video.duration);
          await new Promise((resolve) => {
            const onSeek = () => {
              video.removeEventListener('seeked', onSeek);
              resolve();
            };
            video.addEventListener('seeked', onSeek);
            video.currentTime = Math.max(0, t);
            setTimeout(resolve, 1200);
          });
          const scaled = scaleToWorkCanvas(video, video.videoWidth || 480, video.videoHeight || 270);
          state.frames.push({ ...scaled, timestampSec: t, result: null });
          progressText.textContent = `Extracted frame ${i + 1} / ${count} (${formatTime(t)})`;
          progressBar.style.width = `${Math.round(((i + 1) / count) * 100)}%`;
        }
        URL.revokeObjectURL(url);
        progressWrap.hidden = true;
      } else {
        state.mediaType = 'image';
        const url = URL.createObjectURL(file);
        const img = new Image();
        await new Promise((resolve) => {
          img.onload = resolve;
          img.src = url;
        });
        const scaled = scaleToWorkCanvas(img, img.width, img.height);
        state.frames = [{ ...scaled, timestampSec: 0, result: null }];
        URL.revokeObjectURL(url);
      }

      renderActiveFrame();
      renderResultsPanel();
      if ((state.queryMode === 'image' && state.refFeatures) || state.queryMode === 'text') {
        runSearch();
      }
    }

    function loadDemoImage() {
      const c = document.createElement('canvas');
      c.width = 400;
      c.height = 240;
      drawDemoRoom(c.getContext('2d'), 400, 240, 0);
      state.mediaType = 'image';
      state.mediaName = 'Demo Living Room.png';
      state.frames = [{ canvas: c, imgData: c.getContext('2d').getImageData(0, 0, c.width, c.height), timestampSec: 0, result: null }];
      state.activeFrameIdx = 0;

      // Auto-crop the green plant or brown sofa as reference target
      const ref = document.createElement('canvas');
      ref.width = 56;
      ref.height = 68;
      ref.getContext('2d').drawImage(c, 144, 102, 56, 82, 0, 0, 56, 68);
      setRefFromCanvas(ref, 'Demo potted plant crop');

      renderActiveFrame();
      runSearch();
    }

    function loadDemoVideo() {
      state.mediaType = 'video';
      state.mediaName = 'Demo Room Walkthrough.mp4 (synthetic 12 frames)';
      state.frames = [];
      const total = 12;
      for (let i = 0; i < total; i++) {
        const c = document.createElement('canvas');
        c.width = 400;
        c.height = 240;
        const offsetX = (i / (total - 1)) * 420;
        drawDemoRoom(c.getContext('2d'), 400, 240, offsetX);
        state.frames.push({
          canvas: c,
          imgData: c.getContext('2d').getImageData(0, 0, c.width, c.height),
          timestampSec: i * 0.8,
          result: null,
        });
      }
      state.activeFrameIdx = 0;

      // Crop the red armchair from frame 9 as reference target!
      const ref = document.createElement('canvas');
      ref.width = 64;
      ref.height = 64;
      ref.getContext('2d').drawImage(state.frames[9].canvas, 224, 98, 78, 86, 0, 0, 64, 64);
      setRefFromCanvas(ref, 'Demo red armchair crop');

      renderActiveFrame();
      runSearch();
    }

    // Event bindings
    queryTabs.forEach((tab) => {
      tab.addEventListener('click', () => {
        queryTabs.forEach((t) => t.classList.remove('active'));
        tab.classList.add('active');
        state.queryMode = tab.dataset.qmode;
        document.getElementById('vf-q-image').hidden = state.queryMode !== 'image';
        document.getElementById('vf-q-text').hidden = state.queryMode !== 'text';
      });
    });

    textChips.addEventListener('click', (e) => {
      const chip = e.target.closest('.chip');
      if (!chip) return;
      textInput.value = chip.dataset.query;
      if (state.frames.length) runSearch();
    });

    sceneDrop.addEventListener('click', () => sceneInput.click());
    sceneInput.addEventListener('change', (e) => loadSceneFile(e.target.files?.[0]));
    sceneDrop.addEventListener('dragover', (e) => { e.preventDefault(); sceneDrop.classList.add('drag'); });
    sceneDrop.addEventListener('dragleave', () => sceneDrop.classList.remove('drag'));
    sceneDrop.addEventListener('drop', (e) => {
      e.preventDefault();
      sceneDrop.classList.remove('drag');
      loadSceneFile(e.dataTransfer.files?.[0]);
    });

    refDrop.addEventListener('click', () => refInput.click());
    refInput.addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const url = URL.createObjectURL(file);
      await loadRefImageFromUrl(url, file.name);
      URL.revokeObjectURL(url);
      if (state.frames.length) runSearch();
    });

    btnDemoImage.addEventListener('click', loadDemoImage);
    btnDemoVideo.addEventListener('click', loadDemoVideo);
    btnRun.addEventListener('click', runSearch);
    chkHeatmap.addEventListener('change', renderActiveFrame);
    chkBoxes.addEventListener('change', renderActiveFrame);
    rngTopK.addEventListener('input', () => (lblTopK.textContent = rngTopK.value));
    rngThresh.addEventListener('input', () => (lblThresh.textContent = `${rngThresh.value}%`));

    btnCrop.addEventListener('click', () => {
      if (!state.frames.length) return;
      state.cropMode = !state.cropMode;
      btnCrop.classList.toggle('primary', state.cropMode);
      btnCrop.textContent = state.cropMode ? '✂ Drag on frame to crop…' : '✂ Draw Box on Scene';
      viewerCanvas.style.cursor = state.cropMode ? 'crosshair' : 'default';
    });

    function canvasPos(e) {
      const rect = viewerCanvas.getBoundingClientRect();
      return {
        x: ((e.clientX - rect.left) / rect.width) * viewerCanvas.width,
        y: ((e.clientY - rect.top) / rect.height) * viewerCanvas.height,
      };
    }

    viewerCanvas.addEventListener('mousedown', (e) => {
      if (!state.cropMode || !state.frames.length) return;
      state.dragStart = canvasPos(e);
      state.dragCur = state.dragStart;
    });
    viewerCanvas.addEventListener('mousemove', (e) => {
      if (!state.cropMode || !state.dragStart) return;
      state.dragCur = canvasPos(e);
      renderActiveFrame();
    });
    window.addEventListener('mouseup', () => {
      if (!state.cropMode || !state.dragStart || !state.dragCur) return;
      const rx = Math.min(state.dragStart.x, state.dragCur.x);
      const ry = Math.min(state.dragStart.y, state.dragCur.y);
      const rw = Math.abs(state.dragCur.x - state.dragStart.x);
      const rh = Math.abs(state.dragCur.y - state.dragStart.y);
      state.dragStart = null;
      state.dragCur = null;
      state.cropMode = false;
      btnCrop.classList.remove('primary');
      btnCrop.textContent = '✂ Draw Box on Scene';
      viewerCanvas.style.cursor = 'default';

      if (rw >= 14 && rh >= 14) {
        const src = state.frames[state.activeFrameIdx].canvas;
        const c = document.createElement('canvas');
        c.width = Math.round(rw);
        c.height = Math.round(rh);
        c.getContext('2d').drawImage(src, rx, ry, rw, rh, 0, 0, c.width, c.height);
        setRefFromCanvas(c, 'Cropped from scene');
        state.queryMode = 'image';
        queryTabs.forEach((t) => t.classList.toggle('active', t.dataset.qmode === 'image'));
        document.getElementById('vf-q-image').hidden = false;
        document.getElementById('vf-q-text').hidden = true;
        runSearch();
      } else {
        renderActiveFrame();
      }
    });

    timelineBars.addEventListener('click', (e) => {
      const btn = e.target.closest('.vf-tbar');
      if (!btn) return;
      state.activeFrameIdx = Number(btn.dataset.idx);
      renderActiveFrame();
      renderResultsPanel();
    });

    matchesStrip.addEventListener('click', (e) => {
      const btn = e.target.closest('.vf-match-card');
      if (!btn) return;
      state.activeFrameIdx = Number(btn.dataset.idx);
      renderActiveFrame();
      renderResultsPanel();
    });

    btnExport.addEventListener('click', () => {
      if (!state.frames.length) return;
      renderActiveFrame();
      const a = document.createElement('a');
      a.download = `mtu3d-match-frame-${state.activeFrameIdx + 1}.png`;
      a.href = viewerCanvas.toDataURL('image/png');
      a.click();
    });

    btnClearLog.addEventListener('click', async () => {
      try {
        await fetch('/api/search-log', { method: 'DELETE' });
      } catch {}
      renderHistory([]);
    });

    // Boot with empty canvas & fetch persisted log
    renderActiveFrame();
    loadHistory();
  }

  document.addEventListener('DOMContentLoaded', initFinder);
})();
